"""Core Lakehouse manager unifying Zarr v3 signals and Parquet/DuckDB/Polars tables."""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import fsspec
import numpy as np
import polars as pl
from pydantic import BaseModel

from bci_longitudinal.lineage.preprocessing import apply_preprocessing
from bci_longitudinal.schema.models import (
    SCHEMA_VERSION,
    BiomarkerRecord,
    ClinicalAssessment,
    DerivedDataset,
    EventMarker,
    InterventionParams,
    PreprocessingConfig,
    RecordingStream,
    Session,
    SignalModality,
    Subject,
)
from bci_longitudinal.storage.zarr_store import SignalZarrStore, StorageDType, _is_remote_uri

TModel = TypeVar("TModel", bound=BaseModel)

# Explicit Polars schemas for all 7 Lakehouse tables (guarantees stable Parquet types)
TABLE_SCHEMAS: dict[str, dict[str, pl.DataType]] = {
    "subjects": {
        "subject_id": pl.String,
        "cohort": pl.String,
        "site_id": pl.String,
        "sex": pl.String,
        "birth_year": pl.Int32,
        "etiology": pl.String,
        "lesion_level_or_territory": pl.String,
        "lesion_onset_date": pl.Date,
        "enrollment_date": pl.Date,
        "dominant_hand": pl.String,
        "baseline_notes": pl.String,
        "metadata_json": pl.String,
    },
    "clinical_assessments": {
        "assessment_id": pl.String,
        "subject_id": pl.String,
        "assessment_date": pl.Date,
        "days_since_enrollment": pl.Int32,
        "timepoint_label": pl.String,
        "evaluator_id": pl.String,
        "wisci_ii": pl.Int32,
        "asia_grade": pl.String,
        "asia_motor_uems": pl.Int32,
        "asia_motor_lems": pl.Int32,
        "asia_sensory_lt": pl.Int32,
        "asia_sensory_pp": pl.Int32,
        "fugl_meyer_ue": pl.Int32,
        "fugl_meyer_le": pl.Int32,
        "nihss": pl.Int32,
        "barthel_mbi": pl.Int32,
        "mrs": pl.Int32,
        "ashworth_spasticity_max": pl.Float32,
        "medications": pl.List(pl.String),
        "therapist_notes": pl.String,
        "structural_imaging_ref": pl.String,
    },
    "sessions": {
        "session_id": pl.String,
        "subject_id": pl.String,
        "session_index": pl.Int32,
        "session_datetime_utc": pl.Datetime("us", "UTC"),
        "protocol_phase": pl.String,
        "nearest_assessment_id": pl.String,
        "duration_sec": pl.Float64,
        "operator_id": pl.String,
        "impedance_ok": pl.Boolean,
        "clinical_notes": pl.String,
    },
    "recording_streams": {
        "stream_id": pl.String,
        "subject_id": pl.String,
        "session_id": pl.String,
        "modality": pl.String,
        "sampling_rate_hz": pl.Float64,
        "n_channels": pl.Int32,
        "n_samples": pl.Int64,
        "duration_sec": pl.Float64,
        "channel_names": pl.List(pl.String),
        "channel_units": pl.List(pl.String),
        "start_timestamp_utc": pl.Datetime("us", "UTC"),
        "zarr_path": pl.String,
        "source_file": pl.String,
        "source_sha256": pl.String,
        "hardware_device": pl.String,
        "reference_scheme": pl.String,
        "bids_metadata_json": pl.String,
    },
    "intervention_params": {
        "intervention_id": pl.String,
        "subject_id": pl.String,
        "session_id": pl.String,
        "intervention_type": pl.String,
        "start_offset_sec": pl.Float64,
        "end_offset_sec": pl.Float64,
        "target_muscle_or_region": pl.String,
        "frequency_hz": pl.Float64,
        "pulse_width_us": pl.Float64,
        "amplitude_ma": pl.Float64,
        "vr_environment": pl.String,
        "assistance_level_pct": pl.Float64,
        "extra_params_json": pl.String,
    },
    "event_markers": {
        "event_id": pl.String,
        "subject_id": pl.String,
        "session_id": pl.String,
        "stream_id": pl.String,
        "domain": pl.String,
        "label": pl.String,
        "onset_sec": pl.Float64,
        "duration_sec": pl.Float64,
        "onset_sample": pl.Int64,
        "value": pl.Float64,
        "payload_json": pl.String,
    },
    "derived_datasets": {
        "derived_id": pl.String,
        "parent_stream_id": pl.String,
        "subject_id": pl.String,
        "session_id": pl.String,
        "pipeline_name": pl.String,
        "pipeline_version": pl.String,
        "bandpass_low_hz": pl.Float64,
        "bandpass_high_hz": pl.Float64,
        "notch_hz": pl.Float64,
        "target_sampling_rate_hz": pl.Float64,
        "n_channels": pl.Int32,
        "n_samples": pl.Int64,
        "sampling_rate_hz": pl.Float64,
        "spatial_reference": pl.String,
        "zarr_path": pl.String,
        "config_hash": pl.String,
        "created_at_utc": pl.Datetime("us", "UTC"),
        "extra_steps_json": pl.String,
    },
    "biomarker_features": {
        "biomarker_id": pl.String,
        "stream_id": pl.String,
        "subject_id": pl.String,
        "session_id": pl.String,
        "derived_pipeline": pl.String,
        "feature_version": pl.String,
        "rel_delta": pl.Float64,
        "rel_theta": pl.Float64,
        "rel_alpha_mu": pl.Float64,
        "rel_beta": pl.Float64,
        "rel_gamma": pl.Float64,
        "erd_mu_pct": pl.Float64,
        "erd_beta_pct": pl.Float64,
        "bsi_1_30hz": pl.Float64,
        "cmc_beta_max": pl.Float64,
        "computed_at_utc": pl.Datetime("us", "UTC"),
        "extra_metrics_json": pl.String,
    },
}

TABLE_PRIMARY_KEYS: dict[str, str] = {
    "subjects": "subject_id",
    "clinical_assessments": "assessment_id",
    "sessions": "session_id",
    "recording_streams": "stream_id",
    "intervention_params": "intervention_id",
    "event_markers": "event_id",
    "derived_datasets": "derived_id",
    "biomarker_features": "biomarker_id",
}

_JSON_FIELD_MAP: dict[str, tuple[str, str]] = {
    "subjects": ("metadata", "metadata_json"),
    "recording_streams": ("bids_metadata", "bids_metadata_json"),
    "intervention_params": ("extra_params", "extra_params_json"),
    "event_markers": ("payload", "payload_json"),
    "derived_datasets": ("extra_steps", "extra_steps_json"),
    "biomarker_features": ("extra_metrics", "extra_metrics_json"),
}


def _model_to_row(table_name: str, model: BaseModel) -> dict[str, Any]:
    row = model.model_dump(mode="python")
    # Normalize StrEnum values to plain str for Parquet/Polars compatibility
    for k, v in list(row.items()):
        if hasattr(v, "value") and isinstance(v, str):
            row[k] = str(v)

    if table_name in _JSON_FIELD_MAP:
        src_field, dst_field = _JSON_FIELD_MAP[table_name]
        raw_val = row.pop(src_field, None)
        row[dst_field] = json.dumps(raw_val if raw_val is not None else {}, sort_keys=True)
    return row


class BCILakehouse:
    """Lightweight 4-layer BCI Longitudinal Lakehouse backed by Zarr v3 + Parquet.

    Works seamlessly on local directories as well as cloud object storage URIs
    (``s3://``, ``gs://``, ``abfs://``, ``memory://``) via ``fsspec``.
    """

    def __init__(
        self,
        root_dir: str | Path,
        storage_options: dict[str, Any] | None = None,
    ) -> None:
        self.storage_options = dict(storage_options or {})
        self.is_remote = _is_remote_uri(root_dir)

        if self.is_remote:
            assert isinstance(root_dir, str)
            self.root_uri = root_dir.rstrip("/")
            self.root_dir: Path | str = self.root_uri
            self._fs, self._fs_root = fsspec.core.url_to_fs(
                self.root_uri, **self.storage_options
            )
            self._fs_root = self._fs_root.rstrip("/")
            self._fs.makedirs(f"{self._fs_root}/tables", exist_ok=True)
            self.tables_dir: Path | str = f"{self.root_uri}/tables"
            signals_target: str | Path = f"{self.root_uri}/signals.zarr"
            derived_target: str | Path = f"{self.root_uri}/derived.zarr"
        else:
            raw_str = str(root_dir)
            if raw_str.startswith("file://"):
                raw_str = raw_str[len("file://") :]
            local_root = Path(raw_str)
            self.root_dir = local_root
            self.root_uri = str(local_root)
            self._fs = None
            self._fs_root = ""
            self.tables_dir = local_root / "tables"
            self.tables_dir.mkdir(parents=True, exist_ok=True)
            signals_target = local_root / "signals.zarr"
            derived_target = local_root / "derived.zarr"

        self.signals_store = SignalZarrStore(
            signals_target, storage_options=self.storage_options
        )
        self.derived_store = SignalZarrStore(
            derived_target, storage_options=self.storage_options
        )
        self._ensure_manifest()

    def _ensure_manifest(self) -> None:
        manifest = {
            "name": "bci-longitudinal-lakehouse",
            "schema_version": SCHEMA_VERSION,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "storage": {
                "backend": "fsspec" if self.is_remote else "local",
                "raw_signals": "signals.zarr (Zarr v3 + Sharding + Blosc2/Zstd)",
                "derived_signals": "derived.zarr (Zarr v3 + Sharding + Blosc2/Zstd)",
                "tables": "tables/*.parquet (Apache Parquet)",
            },
        }
        payload = json.dumps(manifest, indent=2) + "\n"
        if self.is_remote:
            assert self._fs is not None
            manifest_fs_path = f"{self._fs_root}/lakehouse_manifest.json"
            if not self._fs.exists(manifest_fs_path):
                with self._fs.open(manifest_fs_path, "wb") as f:
                    f.write(payload.encode("utf-8"))
        else:
            assert isinstance(self.root_dir, Path)
            manifest_path = self.root_dir / "lakehouse_manifest.json"
            if not manifest_path.exists():
                manifest_path.write_text(payload, encoding="utf-8")

    def table_path(self, table_name: str) -> Path:
        if table_name not in TABLE_SCHEMAS:
            raise ValueError(f"Unknown Lakehouse table: '{table_name}'")
        if self.is_remote:
            return Path(f"{self._fs_root}/tables/{table_name}.parquet")
        assert isinstance(self.tables_dir, Path)
        return self.tables_dir / f"{table_name}.parquet"

    def table_exists(self, table_name: str) -> bool:
        if table_name not in TABLE_SCHEMAS:
            raise ValueError(f"Unknown Lakehouse table: '{table_name}'")
        if self.is_remote:
            assert self._fs is not None
            return bool(self._fs.exists(f"{self._fs_root}/tables/{table_name}.parquet"))
        return self.table_path(table_name).exists()

    def read_table_bytes(self, table_name: str) -> bytes | None:
        """Read raw Parquet file bytes for hashing or cloud-agnostic inspection."""
        if not self.table_exists(table_name):
            return None
        if self.is_remote:
            assert self._fs is not None
            with self._fs.open(f"{self._fs_root}/tables/{table_name}.parquet", "rb") as f:
                return f.read()
        return self.table_path(table_name).read_bytes()

    def load_table(self, table_name: str) -> pl.DataFrame:
        """Load a Lakehouse Parquet table into a Polars DataFrame (schema-evolution safe)."""
        schema = TABLE_SCHEMAS[table_name]
        if not self.table_exists(table_name):
            return pl.DataFrame(schema=schema)
        if self.is_remote:
            raw_bytes = self.read_table_bytes(table_name)
            assert raw_bytes is not None
            df = pl.read_parquet(io.BytesIO(raw_bytes))
        else:
            df = pl.read_parquet(self.table_path(table_name))
        missing = [
            pl.lit(None).cast(dtype).alias(col)
            for col, dtype in schema.items()
            if col not in df.columns
        ]
        if missing:
            df = df.with_columns(missing)
        return df.select(list(schema.keys()))

    def scan_table(self, table_name: str) -> pl.LazyFrame:
        """Return a Polars LazyFrame scanning a Lakehouse Parquet table."""
        schema = TABLE_SCHEMAS[table_name]
        if not self.table_exists(table_name):
            return pl.DataFrame(schema=schema).lazy()
        if self.is_remote:
            return self.load_table(table_name).lazy()
        return pl.scan_parquet(self.table_path(table_name))

    def _upsert_records(self, table_name: str, records: Sequence[BaseModel]) -> int:
        if not records:
            return 0
        schema = TABLE_SCHEMAS[table_name]
        pk = TABLE_PRIMARY_KEYS[table_name]
        rows = [_model_to_row(table_name, rec) for rec in records]
        new_df = pl.DataFrame(rows, schema=schema)

        if self.table_exists(table_name):
            existing_df = self.load_table(table_name)
            combined = pl.concat([existing_df, new_df], how="vertical")
            combined = combined.unique(subset=[pk], keep="last", maintain_order=True)
        else:
            combined = new_df.unique(subset=[pk], keep="last", maintain_order=True)

        if self.is_remote:
            assert self._fs is not None
            buf = io.BytesIO()
            combined.write_parquet(buf, compression="zstd")
            with self._fs.open(f"{self._fs_root}/tables/{table_name}.parquet", "wb") as f:
                f.write(buf.getvalue())
        else:
            combined.write_parquet(self.table_path(table_name), compression="zstd")
        return len(new_df)

    # ------------------------------------------------------------------
    # Typed table upserts (all validated by Pydantic v2 before writing)
    # ------------------------------------------------------------------
    def upsert_subjects(self, subjects: Sequence[Subject]) -> int:
        return self._upsert_records("subjects", subjects)

    def upsert_assessments(self, assessments: Sequence[ClinicalAssessment]) -> int:
        return self._upsert_records("clinical_assessments", assessments)

    def upsert_sessions(self, sessions: Sequence[Session]) -> int:
        return self._upsert_records("sessions", sessions)

    def upsert_streams(self, streams: Sequence[RecordingStream]) -> int:
        return self._upsert_records("recording_streams", streams)

    def upsert_interventions(self, interventions: Sequence[InterventionParams]) -> int:
        return self._upsert_records("intervention_params", interventions)

    def upsert_events(self, events: Sequence[EventMarker]) -> int:
        return self._upsert_records("event_markers", events)

    def upsert_derived(self, derived: Sequence[DerivedDataset]) -> int:
        return self._upsert_records("derived_datasets", derived)

    def upsert_biomarkers(self, biomarkers: Sequence[BiomarkerRecord]) -> int:
        return self._upsert_records("biomarker_features", biomarkers)

    # ------------------------------------------------------------------
    # Signal read / write helpers
    # ------------------------------------------------------------------
    def write_raw_signal(
        self,
        stream: RecordingStream,
        data: np.ndarray,
        chunk_sec: float = 4.0,
        chunks_per_shard: int = 16,
        overwrite: bool = False,
        storage_dtype: StorageDType = "float32",
    ) -> RecordingStream:
        """Persist immutable raw signal array into Zarr v3 and register its RecordingStream row."""
        attrs = {
            "schema_version": SCHEMA_VERSION,
            "stream_id": stream.stream_id,
            "subject_id": stream.subject_id,
            "session_id": stream.session_id,
            "modality": str(stream.modality),
            "sampling_rate_hz": stream.sampling_rate_hz,
            "channel_names": stream.channel_names,
            "channel_units": stream.channel_units,
            "start_timestamp_utc": stream.start_timestamp_utc.isoformat(),
            "source_file": stream.source_file or "",
            "source_sha256": stream.source_sha256 or "",
            "bids": {
                "SamplingFrequency": stream.sampling_rate_hz,
                "EEGReference": str(stream.reference_scheme),
                **stream.bids_metadata,
            },
        }
        self.signals_store.write_signal(
            zarr_path=stream.zarr_path,
            data=data,
            sampling_rate_hz=stream.sampling_rate_hz,
            attrs=attrs,
            chunk_sec=chunk_sec,
            chunks_per_shard=chunks_per_shard,
            overwrite=overwrite,
            storage_dtype=storage_dtype,
        )
        self.upsert_streams([stream])
        return stream

    def read_signal_window(
        self,
        zarr_path: str,
        start_sample: int,
        end_sample: int,
        derived: bool = False,
        channel_indices: list[int] | None = None,
    ) -> np.ndarray:
        """Read a temporal window ``[start_sample, end_sample)`` from raw or derived Zarr v3."""
        store = self.derived_store if derived else self.signals_store
        return store.read_window(
            zarr_path=zarr_path,
            start_sample=start_sample,
            end_sample=end_sample,
            channel_indices=channel_indices,
        )

    # ------------------------------------------------------------------
    # Lineage / Feature Store materialization
    # ------------------------------------------------------------------
    def materialize_derived(
        self,
        stream_id: str,
        config: PreprocessingConfig,
        overwrite: bool = False,
        storage_dtype: StorageDType = "float32",
    ) -> DerivedDataset:
        """Compute and persist a versioned DerivedDataset from an immutable raw stream."""
        streams_df = self.load_table("recording_streams").filter(pl.col("stream_id") == stream_id)
        if streams_df.is_empty():
            raise KeyError(f"RecordingStream '{stream_id}' not found in Lakehouse")

        row = streams_df.to_dicts()[0]
        config_hash = config.compute_config_hash(parent_stream_id=stream_id)
        derived_id = f"drv-{stream_id}-{config.pipeline_name}-{config_hash[:10]}"
        zarr_path = f"{config.pipeline_name}/{config_hash[:12]}/{derived_id}"

        # Idempotent reuse if already materialized and not overwriting
        existing_derived = self.load_table("derived_datasets").filter(
            (pl.col("parent_stream_id") == stream_id) & (pl.col("config_hash") == config_hash)
        )
        if (
            not overwrite
            and not existing_derived.is_empty()
            and self.derived_store.exists(zarr_path)
        ):
            rec = existing_derived.to_dicts()[0]
            rec["extra_steps"] = json.loads(rec.pop("extra_steps_json", "[]"))
            return DerivedDataset(**rec)

        raw_data = self.signals_store.read_full(row["zarr_path"])
        processed, new_fs = apply_preprocessing(
            data=raw_data,
            sampling_rate_hz=float(row["sampling_rate_hz"]),
            config=config,
            channel_names=row["channel_names"],
        )

        record = DerivedDataset(
            derived_id=derived_id,
            parent_stream_id=stream_id,
            subject_id=row["subject_id"],
            session_id=row["session_id"],
            pipeline_name=config.pipeline_name,
            pipeline_version=config.pipeline_version,
            bandpass_low_hz=config.bandpass_low_hz,
            bandpass_high_hz=config.bandpass_high_hz,
            notch_hz=config.notch_hz,
            target_sampling_rate_hz=config.target_sampling_rate_hz,
            n_channels=int(processed.shape[0]),
            n_samples=int(processed.shape[1]),
            sampling_rate_hz=new_fs,
            spatial_reference=config.spatial_reference,
            zarr_path=zarr_path,
            config_hash=config_hash,
            extra_steps=config.extra_steps,
        )

        self.derived_store.write_signal(
            zarr_path=zarr_path,
            data=processed,
            sampling_rate_hz=new_fs,
            attrs={
                "schema_version": SCHEMA_VERSION,
                "derived_id": derived_id,
                "parent_stream_id": stream_id,
                "pipeline_name": config.pipeline_name,
                "pipeline_version": config.pipeline_version,
                "config_hash": config_hash,
                "sampling_rate_hz": new_fs,
                "channel_names": row["channel_names"],
                "spatial_reference": str(config.spatial_reference),
            },
            overwrite=True,
            storage_dtype=storage_dtype,
        )
        self.upsert_derived([record])
        return record

    def materialize_derived_all(
        self,
        config: PreprocessingConfig,
        modality: SignalModality = SignalModality.EEG,
        overwrite: bool = False,
        storage_dtype: StorageDType = "float32",
    ) -> list[DerivedDataset]:
        """Materialize a preprocessing pipeline across all streams of a given modality."""
        streams_df = self.load_table("recording_streams").filter(
            pl.col("modality") == str(modality)
        )
        results: list[DerivedDataset] = []
        for stream_id in streams_df["stream_id"].to_list():
            results.append(
                self.materialize_derived(
                    stream_id,
                    config,
                    overwrite=overwrite,
                    storage_dtype=storage_dtype,
                )
            )
        return results

    def summary(self) -> dict[str, Any]:
        """Return high-level counts and longitudinal coverage metrics for the Lakehouse."""
        counts = {name: self.load_table(name).height for name in TABLE_SCHEMAS}
        subjects_df = self.load_table("subjects")
        streams_df = self.load_table("recording_streams")
        sessions_df = self.load_table("sessions")

        cohorts = sorted(subjects_df["cohort"].unique().to_list()) if subjects_df.height else []
        etiologies = (
            sorted(subjects_df["etiology"].unique().to_list()) if subjects_df.height else []
        )
        modalities = (
            sorted(streams_df["modality"].unique().to_list()) if streams_df.height else []
        )
        total_recording_sec = (
            float(streams_df["duration_sec"].sum()) if streams_df.height else 0.0
        )

        date_range: dict[str, str | None] = {"min_session_utc": None, "max_session_utc": None}
        if sessions_df.height:
            min_dt = sessions_df["session_datetime_utc"].min()
            max_dt = sessions_df["session_datetime_utc"].max()
            date_range["min_session_utc"] = min_dt.isoformat() if min_dt else None
            date_range["max_session_utc"] = max_dt.isoformat() if max_dt else None

        return {
            "root_dir": str(self.root_dir),
            "schema_version": SCHEMA_VERSION,
            "counts": counts,
            "cohorts": cohorts,
            "etiologies": etiologies,
            "modalities": modalities,
            "total_recording_sec": round(total_recording_sec, 2),
            "longitudinal_span": date_range,
        }
