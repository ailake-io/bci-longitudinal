"""DuckDB + Polars Lazy query engine for longitudinal clinical-to-signal joins."""

from __future__ import annotations

from typing import Any

import duckdb
import polars as pl
from pydantic import BaseModel, ConfigDict

from bci_longitudinal.schema.models import AISGrade, Etiology, SignalModality
from bci_longitudinal.storage.lakehouse import TABLE_SCHEMAS, BCILakehouse


class ClinicalFilter(BaseModel):
    """Declarative clinical and cohort filter for querying streams and ML windows."""

    model_config = ConfigDict(extra="forbid")

    cohorts: list[str] | None = None
    site_ids: list[str] | None = None
    etiologies: list[Etiology | str] | None = None
    subject_ids: list[str] | None = None
    modalities: list[SignalModality | str] | None = None
    protocol_phases: list[str] | None = None

    min_wisci_ii: int | None = None
    max_wisci_ii: int | None = None
    asia_grades: list[AISGrade | str] | None = None
    min_asia_motor_lems: int | None = None
    max_asia_motor_lems: int | None = None
    min_fugl_meyer_ue: int | None = None
    max_fugl_meyer_ue: int | None = None
    min_fugl_meyer_le: int | None = None
    max_fugl_meyer_le: int | None = None
    min_nihss: int | None = None
    max_nihss: int | None = None
    min_barthel_mbi: int | None = None
    max_barthel_mbi: int | None = None
    min_mrs: int | None = None
    max_mrs: int | None = None
    max_assessment_gap_days: int | None = None


class LakehouseQueryEngine:
    """SQL (DuckDB) + Lazy DataFrame (Polars) query layer over a BCILakehouse."""

    def __init__(self, lakehouse: BCILakehouse) -> None:
        self.lakehouse = lakehouse

    def _connect_duckdb(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(database=":memory:")
        for table_name in TABLE_SCHEMAS:
            path = self.lakehouse.table_path(table_name)
            if path.exists():
                df = self.lakehouse.load_table(table_name)
                con.register(f"__tbl_{table_name}", df.to_arrow())
                con.execute(f"CREATE VIEW {table_name} AS SELECT * FROM __tbl_{table_name}")
            else:
                empty_df = self.lakehouse.load_table(table_name)
                con.register(f"__empty_{table_name}", empty_df.to_arrow())
                con.execute(f"CREATE VIEW {table_name} AS SELECT * FROM __empty_{table_name}")
        return con

    def sql(self, query: str, params: list[Any] | None = None) -> pl.DataFrame:
        """Execute an arbitrary DuckDB SQL query against all Lakehouse Parquet views."""
        with self._connect_duckdb() as con:
            rel = con.sql(query, params=params) if params else con.sql(query)
            if hasattr(rel, "pl"):
                return rel.pl()
            if hasattr(rel, "to_arrow_table"):
                return pl.from_arrow(rel.to_arrow_table())
            return pl.from_arrow(rel.fetch_arrow_table())

    def query_longitudinal_streams(
        self,
        clinical_filter: ClinicalFilter | None = None,
        derived_pipeline: str | None = None,
    ) -> pl.DataFrame:
        """Join streams, sessions, subjects, and nearest clinical assessment via DuckDB.

        For each session, matches either its explicit ``nearest_assessment_id`` or the
        temporally closest ``ClinicalAssessment`` for the same ``subject_id`` (preferring
        assessments on or before the session date on ties).
        """
        base_sql = """
        WITH ranked_assessments AS (
            SELECT
                st.stream_id,
                st.subject_id,
                st.session_id,
                st.modality,
                st.sampling_rate_hz,
                st.n_channels,
                st.n_samples,
                st.duration_sec,
                st.channel_names,
                st.start_timestamp_utc,
                st.zarr_path,
                ses.session_index,
                ses.session_datetime_utc,
                ses.protocol_phase,
                sub.cohort,
                sub.site_id,
                sub.sex,
                sub.etiology,
                sub.lesion_level_or_territory,
                sub.enrollment_date,
                ca.assessment_id,
                ca.assessment_date,
                ca.timepoint_label,
                ca.wisci_ii,
                ca.asia_grade,
                ca.asia_motor_uems,
                ca.asia_motor_lems,
                ca.fugl_meyer_ue,
                ca.fugl_meyer_le,
                ca.nihss,
                ca.barthel_mbi,
                ca.mrs,
                ca.ashworth_spasticity_max,
                CASE
                    WHEN ca.assessment_date IS NULL THEN NULL
                    ELSE ABS(
                        DATEDIFF('day', CAST(ses.session_datetime_utc AS DATE), ca.assessment_date)
                    )
                END AS assessment_gap_days,
                ROW_NUMBER() OVER (
                    PARTITION BY st.stream_id
                    ORDER BY
                        CASE
                            WHEN ses.nearest_assessment_id IS NOT NULL
                                 AND ca.assessment_id = ses.nearest_assessment_id THEN 0
                            ELSE 1
                        END,
                        CASE
                            WHEN ca.assessment_date IS NULL THEN 1000000
                            ELSE ABS(
                                DATEDIFF(
                                    'day',
                                    CAST(ses.session_datetime_utc AS DATE),
                                    ca.assessment_date
                                )
                            )
                        END ASC,
                        CASE
                            WHEN ca.assessment_date <= CAST(ses.session_datetime_utc AS DATE) THEN 0
                            ELSE 1
                        END ASC
                ) AS rn
            FROM recording_streams st
            JOIN sessions ses ON st.session_id = ses.session_id
            JOIN subjects sub ON st.subject_id = sub.subject_id
            LEFT JOIN clinical_assessments ca ON ca.subject_id = st.subject_id
        )
        SELECT * EXCLUDE (rn)
        FROM ranked_assessments
        WHERE rn = 1
        ORDER BY subject_id, session_index, stream_id
        """
        df = self.sql(base_sql)
        if df.is_empty():
            return df

        lf = df.lazy()

        # Optional join to a specific DerivedDataset pipeline in the Feature Store
        if derived_pipeline is not None:
            derived_lf = (
                self.lakehouse.scan_table("derived_datasets")
                .filter(pl.col("pipeline_name") == derived_pipeline)
                .sort("created_at_utc", descending=True)
                .unique(subset=["parent_stream_id"], keep="first")
                .select(
                    pl.col("parent_stream_id").alias("stream_id"),
                    pl.col("derived_id"),
                    pl.col("zarr_path").alias("derived_zarr_path"),
                    pl.col("sampling_rate_hz").alias("derived_sampling_rate_hz"),
                    pl.col("n_samples").alias("derived_n_samples"),
                    pl.col("config_hash").alias("derived_config_hash"),
                )
            )
            lf = (
                lf.join(derived_lf, on="stream_id", how="inner")
                .with_columns(
                    pl.col("derived_zarr_path").alias("active_zarr_path"),
                    pl.col("derived_sampling_rate_hz").alias("active_sampling_rate_hz"),
                    pl.col("derived_n_samples").alias("active_n_samples"),
                    pl.lit(True).alias("is_derived"),
                )
            )
        else:
            lf = lf.with_columns(
                pl.lit(None, dtype=pl.String).alias("derived_id"),
                pl.col("zarr_path").alias("active_zarr_path"),
                pl.col("sampling_rate_hz").alias("active_sampling_rate_hz"),
                pl.col("n_samples").alias("active_n_samples"),
                pl.lit(False).alias("is_derived"),
            )

        if clinical_filter is not None:
            lf = self._apply_clinical_filter(lf, clinical_filter)

        return lf.collect()

    @staticmethod
    def _apply_clinical_filter(lf: pl.LazyFrame, f: ClinicalFilter) -> pl.LazyFrame:
        if f.cohorts:
            lf = lf.filter(pl.col("cohort").is_in(f.cohorts))
        if f.site_ids:
            lf = lf.filter(pl.col("site_id").is_in(f.site_ids))
        if f.etiologies:
            lf = lf.filter(pl.col("etiology").is_in([str(e) for e in f.etiologies]))
        if f.subject_ids:
            lf = lf.filter(pl.col("subject_id").is_in(f.subject_ids))
        if f.modalities:
            lf = lf.filter(pl.col("modality").is_in([str(m) for m in f.modalities]))
        if f.protocol_phases:
            lf = lf.filter(pl.col("protocol_phase").is_in(f.protocol_phases))

        if f.min_wisci_ii is not None:
            lf = lf.filter(pl.col("wisci_ii") >= f.min_wisci_ii)
        if f.max_wisci_ii is not None:
            lf = lf.filter(pl.col("wisci_ii") <= f.max_wisci_ii)
        if f.asia_grades:
            lf = lf.filter(pl.col("asia_grade").is_in([str(g) for g in f.asia_grades]))
        if f.min_asia_motor_lems is not None:
            lf = lf.filter(pl.col("asia_motor_lems") >= f.min_asia_motor_lems)
        if f.max_asia_motor_lems is not None:
            lf = lf.filter(pl.col("asia_motor_lems") <= f.max_asia_motor_lems)
        if f.min_fugl_meyer_ue is not None:
            lf = lf.filter(pl.col("fugl_meyer_ue") >= f.min_fugl_meyer_ue)
        if f.max_fugl_meyer_ue is not None:
            lf = lf.filter(pl.col("fugl_meyer_ue") <= f.max_fugl_meyer_ue)
        if f.min_fugl_meyer_le is not None:
            lf = lf.filter(pl.col("fugl_meyer_le") >= f.min_fugl_meyer_le)
        if f.max_fugl_meyer_le is not None:
            lf = lf.filter(pl.col("fugl_meyer_le") <= f.max_fugl_meyer_le)
        if f.min_nihss is not None:
            lf = lf.filter(pl.col("nihss") >= f.min_nihss)
        if f.max_nihss is not None:
            lf = lf.filter(pl.col("nihss") <= f.max_nihss)
        if f.min_barthel_mbi is not None:
            lf = lf.filter(pl.col("barthel_mbi") >= f.min_barthel_mbi)
        if f.max_barthel_mbi is not None:
            lf = lf.filter(pl.col("barthel_mbi") <= f.max_barthel_mbi)
        if f.min_mrs is not None:
            lf = lf.filter(pl.col("mrs") >= f.min_mrs)
        if f.max_mrs is not None:
            lf = lf.filter(pl.col("mrs") <= f.max_mrs)
        if f.max_assessment_gap_days is not None:
            lf = lf.filter(pl.col("assessment_gap_days") <= f.max_assessment_gap_days)
        return lf

    def query_subject_trajectories(self, subject_id: str | None = None) -> pl.DataFrame:
        """Return longitudinal clinical progression trajectories ordered by date."""
        where_clause = "WHERE sub.subject_id = ?" if subject_id else ""
        params = [subject_id] if subject_id else []
        return self.sql(
            f"""
            SELECT
                sub.subject_id,
                sub.cohort,
                sub.etiology,
                sub.lesion_level_or_territory,
                ca.assessment_id,
                ca.assessment_date,
                ca.days_since_enrollment,
                ca.timepoint_label,
                ca.wisci_ii,
                ca.asia_grade,
                ca.asia_motor_uems,
                ca.asia_motor_lems,
                ca.fugl_meyer_ue,
                ca.fugl_meyer_le,
                ca.nihss,
                ca.barthel_mbi,
                ca.mrs,
                ca.ashworth_spasticity_max
            FROM subjects sub
            JOIN clinical_assessments ca ON sub.subject_id = ca.subject_id
            {where_clause}
            ORDER BY sub.subject_id, ca.assessment_date
            """,
            params=params,
        )

    def build_window_index(
        self,
        window_sec: float,
        stride_sec: float | None = None,
        clinical_filter: ClinicalFilter | None = None,
        derived_pipeline: str | None = None,
        event_labels: list[str] | None = None,
        event_offset_sec: float = 0.0,
    ) -> pl.DataFrame:
        """Build a memory-efficient tabular index of N-second signal windows.

        Does NOT load raw EEG/sEMG samples into RAM. Each row contains the exact
        Zarr v3 path and sample slice ``[start_sample, end_sample)`` plus linked
        longitudinal clinical metadata.
        """
        if window_sec <= 0:
            raise ValueError("window_sec must be strictly positive")
        effective_stride = stride_sec if stride_sec is not None else window_sec
        if effective_stride <= 0:
            raise ValueError("stride_sec must be strictly positive")

        streams_df = self.query_longitudinal_streams(
            clinical_filter=clinical_filter,
            derived_pipeline=derived_pipeline,
        )

        window_schema = {
            "window_id": pl.String,
            "subject_id": pl.String,
            "session_id": pl.String,
            "session_index": pl.Int32,
            "session_datetime_utc": pl.Datetime("us", "UTC"),
            "stream_id": pl.String,
            "cohort": pl.String,
            "etiology": pl.String,
            "protocol_phase": pl.String,
            "zarr_path": pl.String,
            "is_derived": pl.Boolean,
            "sampling_rate_hz": pl.Float64,
            "n_channels": pl.Int32,
            "start_sample": pl.Int64,
            "end_sample": pl.Int64,
            "start_sec": pl.Float64,
            "end_sec": pl.Float64,
            "event_label": pl.String,
            "wisci_ii": pl.Int32,
            "asia_grade": pl.String,
            "asia_motor_lems": pl.Int32,
            "fugl_meyer_ue": pl.Int32,
            "fugl_meyer_le": pl.Int32,
            "nihss": pl.Int32,
            "barthel_mbi": pl.Int32,
            "mrs": pl.Int32,
        }

        if streams_df.is_empty():
            return pl.DataFrame(schema=window_schema)

        rows: list[dict[str, Any]] = []

        if event_labels is not None:
            events_df = (
                self.lakehouse.scan_table("event_markers")
                .filter(pl.col("label").is_in(event_labels))
                .collect()
            )
            events_by_stream: dict[str, list[dict[str, Any]]] = {}
            for ev in events_df.to_dicts():
                events_by_stream.setdefault(ev["stream_id"], []).append(ev)

            for st in streams_df.to_dicts():
                fs = float(st["active_sampling_rate_hz"])
                total_samples = int(st["active_n_samples"])
                win_samples = int(round(window_sec * fs))
                if win_samples <= 0 or win_samples > total_samples:
                    continue

                for idx, ev in enumerate(events_by_stream.get(st["stream_id"], [])):
                    start_sec = float(ev["onset_sec"]) + event_offset_sec
                    start_sample = int(round(start_sec * fs))
                    end_sample = start_sample + win_samples
                    if start_sample < 0 or end_sample > total_samples:
                        continue
                    rows.append(
                        _make_window_row(
                            st=st,
                            window_id=f"{st['stream_id']}-ev-{idx:05d}",
                            fs=fs,
                            start_sample=start_sample,
                            end_sample=end_sample,
                            event_label=str(ev["label"]),
                        )
                    )
        else:
            for st in streams_df.to_dicts():
                fs = float(st["active_sampling_rate_hz"])
                total_samples = int(st["active_n_samples"])
                win_samples = int(round(window_sec * fs))
                step_samples = max(1, int(round(effective_stride * fs)))
                if win_samples <= 0 or win_samples > total_samples:
                    continue

                w_idx = 0
                start_sample = 0
                while start_sample + win_samples <= total_samples:
                    end_sample = start_sample + win_samples
                    rows.append(
                        _make_window_row(
                            st=st,
                            window_id=f"{st['stream_id']}-w-{w_idx:05d}",
                            fs=fs,
                            start_sample=start_sample,
                            end_sample=end_sample,
                            event_label=None,
                        )
                    )
                    start_sample += step_samples
                    w_idx += 1

        if not rows:
            return pl.DataFrame(schema=window_schema)
        return pl.DataFrame(rows, schema=window_schema)


def _make_window_row(
    st: dict[str, Any],
    window_id: str,
    fs: float,
    start_sample: int,
    end_sample: int,
    event_label: str | None,
) -> dict[str, Any]:
    return {
        "window_id": window_id,
        "subject_id": st["subject_id"],
        "session_id": st["session_id"],
        "session_index": int(st["session_index"]),
        "session_datetime_utc": st["session_datetime_utc"],
        "stream_id": st["stream_id"],
        "cohort": st["cohort"],
        "etiology": st["etiology"],
        "protocol_phase": st["protocol_phase"],
        "zarr_path": st["active_zarr_path"],
        "is_derived": bool(st["is_derived"]),
        "sampling_rate_hz": fs,
        "n_channels": int(st["n_channels"]),
        "start_sample": start_sample,
        "end_sample": end_sample,
        "start_sec": start_sample / fs,
        "end_sec": end_sample / fs,
        "event_label": event_label,
        "wisci_ii": st["wisci_ii"],
        "asia_grade": st["asia_grade"],
        "asia_motor_lems": st["asia_motor_lems"],
        "fugl_meyer_ue": st["fugl_meyer_ue"],
        "fugl_meyer_le": st["fugl_meyer_le"],
        "nihss": st["nihss"],
        "barthel_mbi": st["barthel_mbi"],
        "mrs": st["mrs"],
    }
