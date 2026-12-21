"""EDF/BDF electrophysiology and longitudinal clinical CSV ingestors."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import edfio
import numpy as np
import polars as pl
from scipy.signal import resample_poly

from bci_longitudinal.schema.models import (
    AISGrade,
    BiologicalSex,
    ClinicalAssessment,
    Etiology,
    EventDomain,
    EventMarker,
    RecordingStream,
    Session,
    SignalModality,
    SpatialReference,
    Subject,
)
from bci_longitudinal.storage.lakehouse import BCILakehouse
from bci_longitudinal.storage.zarr_store import StorageDType


@dataclass(frozen=True)
class IngestionResult:
    """Summary returned after ingesting an EDF/BDF recording into the Lakehouse."""

    stream: RecordingStream
    session: Session
    n_events_ingested: int


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_optional_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    if isinstance(val, float) and np.isnan(val):
        return None
    return int(val)


def _parse_optional_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, float) and np.isnan(val):
        return None
    return float(val)


def _parse_optional_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _parse_date(val: Any) -> date:
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    if isinstance(val, datetime):
        return val.date()
    return date.fromisoformat(str(val).strip())


def ingest_clinical_csv(
    lakehouse: BCILakehouse,
    csv_path: str | Path,
) -> tuple[list[Subject], list[ClinicalAssessment]]:
    """Ingest a longitudinal clinical CSV into validated Subject & ClinicalAssessment tables.

    Expected columns (extra optional columns are ignored or mapped cleanly):
    - Subject fields: ``subject_id``, ``cohort``, ``site_id``, ``sex``, ``birth_year``,
      ``etiology``, ``lesion_level_or_territory``, ``lesion_onset_date``, ``enrollment_date``,
      ``dominant_hand``, ``baseline_notes``
    - Assessment fields: ``assessment_id``, ``assessment_date``, ``timepoint_label``,
      ``evaluator_id``, ``wisci_ii``, ``asia_grade``, ``asia_motor_uems``, ``asia_motor_lems``,
      ``asia_sensory_lt``, ``asia_sensory_pp``, ``fugl_meyer_ue``, ``fugl_meyer_le``,
      ``ashworth_spasticity_max``, ``medications`` (pipe-delimited ``|``), ``therapist_notes``,
      ``structural_imaging_ref``
    """
    df = pl.read_csv(csv_path, try_parse_dates=True)
    subjects_by_id: dict[str, Subject] = {}
    assessments: list[ClinicalAssessment] = []

    for row in df.to_dicts():
        subject_id = str(row["subject_id"]).strip()
        enrollment_date = _parse_date(row["enrollment_date"])
        lesion_onset_raw = row.get("lesion_onset_date")
        lesion_onset_date = (
            _parse_date(lesion_onset_raw) if _parse_optional_str(lesion_onset_raw) else None
        )

        if subject_id not in subjects_by_id:
            subjects_by_id[subject_id] = Subject(
                subject_id=subject_id,
                cohort=str(row.get("cohort") or "DEFAULT-COHORT").strip(),
                site_id=str(row.get("site_id") or "SITE-01").strip(),
                sex=BiologicalSex(str(row.get("sex") or "U").strip().upper()),
                birth_year=_parse_optional_int(row.get("birth_year")),
                etiology=Etiology(str(row["etiology"]).strip().upper()),
                lesion_level_or_territory=_parse_optional_str(row.get("lesion_level_or_territory")),
                lesion_onset_date=lesion_onset_date,
                enrollment_date=enrollment_date,
                dominant_hand=_parse_optional_str(row.get("dominant_hand")),  # type: ignore[arg-type]
                baseline_notes=_parse_optional_str(row.get("baseline_notes")),
            )

        assessment_id = _parse_optional_str(row.get("assessment_id"))
        assessment_date_raw = row.get("assessment_date")
        if assessment_id and _parse_optional_str(assessment_date_raw):
            assessment_date = _parse_date(assessment_date_raw)
            days_since = (assessment_date - enrollment_date).days
            days_since_val = _parse_optional_int(row.get("days_since_enrollment"))
            if days_since_val is None and days_since >= 0:
                days_since_val = days_since

            meds_raw = _parse_optional_str(row.get("medications"))
            medications = [m.strip() for m in meds_raw.split("|") if m.strip()] if meds_raw else []
            asia_raw = _parse_optional_str(row.get("asia_grade"))

            assessments.append(
                ClinicalAssessment(
                    assessment_id=assessment_id,
                    subject_id=subject_id,
                    assessment_date=assessment_date,
                    days_since_enrollment=days_since_val,
                    timepoint_label=_parse_optional_str(row.get("timepoint_label")),
                    evaluator_id=_parse_optional_str(row.get("evaluator_id")),
                    wisci_ii=_parse_optional_int(row.get("wisci_ii")),
                    asia_grade=AISGrade(asia_raw.upper()) if asia_raw else None,
                    asia_motor_uems=_parse_optional_int(row.get("asia_motor_uems")),
                    asia_motor_lems=_parse_optional_int(row.get("asia_motor_lems")),
                    asia_sensory_lt=_parse_optional_int(row.get("asia_sensory_lt")),
                    asia_sensory_pp=_parse_optional_int(row.get("asia_sensory_pp")),
                    fugl_meyer_ue=_parse_optional_int(row.get("fugl_meyer_ue")),
                    fugl_meyer_le=_parse_optional_int(row.get("fugl_meyer_le")),
                    nihss=_parse_optional_int(row.get("nihss")),
                    barthel_mbi=_parse_optional_int(row.get("barthel_mbi") or row.get("mbi")),
                    mrs=_parse_optional_int(row.get("mrs")),
                    ashworth_spasticity_max=_parse_optional_float(
                        row.get("ashworth_spasticity_max")
                    ),
                    medications=medications,
                    therapist_notes=_parse_optional_str(row.get("therapist_notes")),
                    structural_imaging_ref=_parse_optional_str(row.get("structural_imaging_ref")),
                )
            )

    subjects = list(subjects_by_id.values())
    lakehouse.upsert_subjects(subjects)
    lakehouse.upsert_assessments(assessments)
    return subjects, assessments


def ingest_edf_recording(
    lakehouse: BCILakehouse,
    edf_path: str | Path,
    subject_id: str,
    session_id: str,
    session_index: int = 1,
    protocol_phase: str = "closed_loop_bci",
    modality: SignalModality = SignalModality.EEG,
    session_datetime_utc: datetime | None = None,
    nearest_assessment_id: str | None = None,
    stream_id: str | None = None,
    hardware_device: str | None = None,
    reference_scheme: SpatialReference = SpatialReference.RAW,
    power_line_hz: int = 60,
    overwrite: bool = False,
    storage_dtype: StorageDType = "float32",
) -> IngestionResult:
    """Ingest a standard EDF/EDF+/BDF/BDF+ file into Zarr v3 + Parquet tables.

    Automatically extracts:
    - All continuous channels aligned to the primary sampling frequency
    - Source SHA-256 checksum for immutable provenance
    - Embedded EDF+/BDF+ annotations as ``EventMarker`` rows
    """
    path = Path(edf_path)
    if not path.exists():
        raise FileNotFoundError(f"EDF/BDF file not found: {path}")

    edf = edfio.read_edf(path)
    if not edf.signals:
        raise ValueError(f"No signal channels found in {path}")

    # Determine primary sampling rate (highest frequency among channels)
    sampling_rates = [float(sig.sampling_frequency) for sig in edf.signals]
    target_fs = max(sampling_rates)

    channel_arrays: list[np.ndarray] = []
    channel_names: list[str] = []
    channel_units: list[str] = []

    for idx, sig in enumerate(edf.signals):
        sig_data = np.asarray(sig.data, dtype=np.float64)
        sig_fs = float(sig.sampling_frequency)
        if not np.isclose(sig_fs, target_fs, rtol=1e-6):
            # Upsample lower-rate auxiliary channels to align multidimensional block
            up = int(round(target_fs))
            down = int(round(sig_fs))
            sig_data = resample_poly(sig_data, up=up, down=down)
        channel_arrays.append(sig_data)
        channel_names.append((sig.label or f"CH{idx + 1}").strip())
        channel_units.append((sig.physical_dimension or "uV").strip())

    min_len = min(len(arr) for arr in channel_arrays)
    stacked = np.stack([arr[:min_len] for arr in channel_arrays], axis=0).astype(np.float32)
    n_channels, n_samples = stacked.shape
    duration_sec = float(n_samples / target_fs)

    # Determine recording start timestamp
    if session_datetime_utc is None:
        rec_start = getattr(edf, "startdate", None)
        rec_time = getattr(edf, "starttime", None)
        if rec_start is not None and rec_time is not None:
            start_dt = datetime.combine(rec_start, rec_time, tzinfo=UTC)
        else:
            start_dt = datetime.now(UTC)
    else:
        start_dt = (
            session_datetime_utc.replace(tzinfo=UTC)
            if session_datetime_utc.tzinfo is None
            else session_datetime_utc.astimezone(UTC)
        )

    resolved_stream_id = (
        stream_id or f"str-{subject_id}-{session_id}-{str(modality).lower()}"
    )
    zarr_path = f"{subject_id}/{session_id}/{resolved_stream_id}"

    session = Session(
        session_id=session_id,
        subject_id=subject_id,
        session_index=session_index,
        session_datetime_utc=start_dt,
        protocol_phase=protocol_phase,
        nearest_assessment_id=nearest_assessment_id,
        duration_sec=duration_sec,
        impedance_ok=True,
    )
    lakehouse.upsert_sessions([session])

    stream = RecordingStream(
        stream_id=resolved_stream_id,
        subject_id=subject_id,
        session_id=session_id,
        modality=modality,
        sampling_rate_hz=target_fs,
        n_channels=n_channels,
        n_samples=n_samples,
        duration_sec=duration_sec,
        channel_names=channel_names,
        channel_units=channel_units,
        start_timestamp_utc=start_dt,
        zarr_path=zarr_path,
        source_file=path.name,
        source_sha256=_sha256_file(path),
        hardware_device=hardware_device or getattr(edf.recording, "equipment_code", None) or None,
        reference_scheme=reference_scheme,
        bids_metadata={
            "PowerLineFrequency": power_line_hz,
            "RecordingDuration": duration_sec,
            "SourceFormat": path.suffix.lstrip(".").upper() or "EDF",
        },
    )
    lakehouse.write_raw_signal(
        stream=stream,
        data=stacked,
        overwrite=overwrite,
        storage_dtype=storage_dtype,
    )

    # Extract embedded EDF+ annotations into EventMarker layer
    events: list[EventMarker] = []
    for idx, ann in enumerate(getattr(edf, "annotations", []) or []):
        label = str(ann.text).strip()
        if not label:
            continue
        onset = max(0.0, float(ann.onset))
        dur = max(0.0, float(ann.duration or 0.0))
        domain = _infer_event_domain(label)
        events.append(
            EventMarker(
                event_id=f"evt-{resolved_stream_id}-{idx:04d}",
                subject_id=subject_id,
                session_id=session_id,
                stream_id=resolved_stream_id,
                domain=domain,
                label=label,
                onset_sec=onset,
                duration_sec=dur,
                onset_sample=int(round(onset * target_fs)),
            )
        )
    if events:
        lakehouse.upsert_events(events)

    return IngestionResult(stream=stream, session=session, n_events_ingested=len(events))


def _infer_event_domain(label: str) -> EventDomain:
    upper = label.upper()
    if upper.startswith("VR_") or "VR" in upper:
        return EventDomain.VR
    if upper.startswith("FES_") or "FES" in upper:
        return EventDomain.FES
    if "EXO" in upper or "ROBOT" in upper or "GAIT_STEP" in upper:
        return EventDomain.ROBOTICS
    if "ARTIFACT" in upper or "BLINK" in upper:
        return EventDomain.ARTIFACT
    return EventDomain.CLINICAL_CUE
