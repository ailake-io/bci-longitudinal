"""Official connector for Liu et al. (2024) Acute Stroke Motor Imagery EEG (Scientific Data)."""

from __future__ import annotations

import csv
import time
import urllib.request
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import edfio
import numpy as np

from bci_longitudinal.schema.models import (
    BiologicalSex,
    ClinicalAssessment,
    Etiology,
    EventDomain,
    EventMarker,
    InterventionParams,
    InterventionType,
    RecordingStream,
    Session,
    SignalModality,
    SpatialReference,
    Subject,
)
from bci_longitudinal.storage.lakehouse import BCILakehouse
from bci_longitudinal.storage.zarr_store import StorageDType

# Figshare DOI: 10.6084/m9.figshare.21679035 (Liu et al., Scientific Data 2024)
LIU2024_URLS: dict[str, str] = {
    "participants.tsv": "https://ndownloader.figshare.com/files/42345150",
    "events.tsv": "https://ndownloader.figshare.com/files/38516084",
    "channels.tsv": "https://ndownloader.figshare.com/files/38516069",
    "edffile.zip": "https://ndownloader.figshare.com/files/38516654",
}

_NON_EEG_LABELS = {"HEOL", "HEOR", ""}


@dataclass(frozen=True)
class Liu2024FetchResult:
    """Summary returned after ingesting the Liu et al. (2024) Acute Stroke EEG cohort."""

    lakehouse_dir: Path
    cache_dir: Path
    subjects: list[str]
    n_streams: int
    n_events: int
    n_assessments: int
    storage_dtype: StorageDType


def _download_with_retry(
    url: str,
    dest: Path,
    timeout_sec: float = 120.0,
    max_retries: int = 3,
) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": (
                        "bci-longitudinal/0.4.0 "
                        "(+https://github.com/ailake-io/bci-longitudinal)"
                    )
                },
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp, tmp.open("wb") as out:
                while chunk := resp.read(1024 * 512):
                    out.write(chunk)
            tmp.replace(dest)
            return dest
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt + 1 < max_retries:
                time.sleep(1.5 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def _load_liu2024_events_template(events_tsv: Path) -> list[dict[str, Any]]:
    template: list[dict[str, Any]] = []
    with events_tsv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            val = int(float(row["value"]))
            trial_type = int(float(row["trial_type"]))
            onset_sec = max(0.0, (float(row["onset"]) - 1.0) / 1000.0)
            dur_sec = float(row["duration"]) / 1000.0
            if val == 2:
                label = "MI_LEFT_HAND" if trial_type == 1 else "MI_RIGHT_HAND"
            elif val == 3:
                label = "REST"
            else:
                continue  # skip pre-trial instruction cue (val == 1)
            template.append({"onset_sec": onset_sec, "duration_sec": dur_sec, "label": label})
    return template


def ingest_liu2024_from_dir(
    raw_dir: str | Path,
    output_dir: str | Path,
    subjects: Sequence[int] | None = None,
    storage_dtype: StorageDType = "int16",
    include_eog: bool = False,
    overwrite: bool = True,
) -> Liu2024FetchResult:
    """Ingest an already-downloaded Liu et al. (2024) dataset directory into a BCILakehouse.

    Populates typed acute stroke clinical scales (``nihss``, ``barthel_mbi``, ``mrs``),
    stroke lesion location, paralysis side, 30 scalp EEG channels @ 500 Hz, and 80 real
    motor-imagery / rest trials per patient.
    """
    src = Path(raw_dir)
    participants_tsv = src / "participants.tsv"
    events_tsv = src / "events.tsv"
    if not participants_tsv.exists() or not events_tsv.exists():
        raise FileNotFoundError(f"Expected participants.tsv and events.tsv in {src}")

    # Extract edffile.zip if EDFs have not yet been unpacked
    edfs_root = src / "edfs"
    if not any(edfs_root.rglob("*.edf")) and (src / "edffile.zip").exists():
        edfs_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src / "edffile.zip") as zf:
            zf.extractall(edfs_root)

    # Index available EDF files by subject ID (e.g. sub-01)
    edf_by_sub: dict[str, Path] = {}
    for p in src.rglob("*_task-motor-imagery_eeg.edf"):
        sub_tag = p.name.split("_")[0]
        edf_by_sub[sub_tag] = p

    wanted_ids = {f"sub-{s:02d}" for s in subjects} if subjects is not None else None
    events_template = _load_liu2024_events_template(events_tsv)

    lake = BCILakehouse(output_dir)
    sub_models: list[Subject] = []
    asm_models: list[ClinicalAssessment] = []
    ses_models: list[Session] = []
    int_models: list[InterventionParams] = []
    ev_models: list[EventMarker] = []
    ingested_ids: list[str] = []
    n_streams = 0

    base_date = date(2023, 6, 1)
    with participants_tsv.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for idx, row in enumerate(reader, start=1):
            sub_id = row["Participant_ID"].strip()
            if wanted_ids is not None and sub_id not in wanted_ids:
                continue
            edf_path = edf_by_sub.get(sub_id)
            if edf_path is None:
                continue

            sex = BiologicalSex.M if row["Gender"].strip().lower() == "male" else BiologicalSex.F
            age = int(float(row["Age"]))
            days_post_stroke = max(1, int(float(row["Duration"])))
            nihss = int(float(row["NIHSS"]))
            mbi = int(float(row["MBI"]))
            mrs = int(float(row["mRS"]))
            location = row["StrokeLocation"].strip()
            paralysis = row["ParalysisSide"].strip().lower()
            handedness = row["Handedness"].strip().lower()

            enroll_dt = base_date + timedelta(days=idx)
            onset_dt = enroll_dt - timedelta(days=days_post_stroke)

            sub_models.append(
                Subject(
                    subject_id=sub_id,
                    cohort="LIU2024-ACUTE-STROKE",
                    site_id="CN-BJ-XUANWU",
                    sex=sex,
                    birth_year=max(1900, min(2026, 2023 - age)),
                    etiology=Etiology.STROKE_ISCHEMIC,
                    lesion_level_or_territory=location,
                    lesion_onset_date=onset_dt,
                    enrollment_date=enroll_dt,
                    dominant_hand="left" if handedness == "left" else "right",
                    baseline_notes=f"ParalysisSide={paralysis}; Duration={days_post_stroke}d",
                    metadata={
                        "source_dataset": "Liu2024_ScientificData_10.6084/m9.figshare.21679035",
                        "days_post_stroke": days_post_stroke,
                        "paralysis_side": paralysis,
                        "is_first_stroke": row.get("IsFirstTime", "").strip().lower() == "yes",
                    },
                )
            )

            asm_id = f"asm-{sub_id}-acute"
            asm_models.append(
                ClinicalAssessment(
                    assessment_id=asm_id,
                    subject_id=sub_id,
                    assessment_date=enroll_dt,
                    days_since_enrollment=0,
                    timepoint_label=f"D{days_post_stroke}_acute",
                    nihss=nihss,
                    barthel_mbi=mbi,
                    mrs=mrs,
                    therapist_notes=f"Acute stroke evaluation (day {days_post_stroke} post-onset).",
                )
            )

            edf = edfio.read_edf(edf_path)
            eeg_sigs = [
                sig
                for sig in edf.signals
                if sig.label.strip().upper() not in _NON_EEG_LABELS
            ]
            fs = float(eeg_sigs[0].sampling_frequency)
            ch_names = [sig.label.strip() for sig in eeg_sigs]
            ch_units = [(sig.physical_dimension or "uV").strip() for sig in eeg_sigs]
            data = np.stack([np.asarray(sig.data, dtype=np.float32) for sig in eeg_sigs], axis=0)
            n_ch, n_samp = data.shape
            dur_sec = float(n_samp / fs)

            session_id = f"ses-{sub_id}-001"
            stream_id = f"str-{sub_id}-{session_id}-eeg"
            start_dt = datetime(enroll_dt.year, enroll_dt.month, enroll_dt.day, 10, 0, tzinfo=UTC)

            ses_models.append(
                Session(
                    session_id=session_id,
                    subject_id=sub_id,
                    session_index=1,
                    session_datetime_utc=start_dt,
                    protocol_phase="acute_stroke_mi_video",
                    nearest_assessment_id=asm_id,
                    duration_sec=dur_sec,
                    impedance_ok=True,
                )
            )

            stream = RecordingStream(
                stream_id=stream_id,
                subject_id=sub_id,
                session_id=session_id,
                modality=SignalModality.EEG,
                sampling_rate_hz=fs,
                n_channels=n_ch,
                n_samples=n_samp,
                duration_sec=dur_sec,
                channel_names=ch_names,
                channel_units=ch_units,
                start_timestamp_utc=start_dt,
                zarr_path=f"{sub_id}/{session_id}/{stream_id}",
                source_file=edf_path.name,
                hardware_device="ZhenTec-NT1-Wireless-30ch",
                reference_scheme=SpatialReference.RAW,
                bids_metadata={"PowerLineFrequency": 50, "SourceFormat": "EDF"},
            )
            lake.write_raw_signal(
                stream=stream,
                data=data,
                overwrite=overwrite,
                storage_dtype=storage_dtype,
            )
            n_streams += 1

            if include_eog:
                eog_sigs = [
                    sig for sig in edf.signals if sig.label.strip().upper() in {"HEOL", "HEOR"}
                ]
                if eog_sigs:
                    eog_data = np.stack(
                        [np.asarray(sig.data, dtype=np.float32) for sig in eog_sigs], axis=0
                    )
                    eog_id = f"str-{sub_id}-{session_id}-eog"
                    eog_stream = RecordingStream(
                        stream_id=eog_id,
                        subject_id=sub_id,
                        session_id=session_id,
                        modality=SignalModality.EOG,
                        sampling_rate_hz=float(eog_sigs[0].sampling_frequency),
                        n_channels=eog_data.shape[0],
                        n_samples=eog_data.shape[1],
                        duration_sec=float(eog_data.shape[1] / eog_sigs[0].sampling_frequency),
                        channel_names=[s.label.strip() for s in eog_sigs],
                        channel_units=[(s.physical_dimension or "uV").strip() for s in eog_sigs],
                        start_timestamp_utc=start_dt,
                        zarr_path=f"{sub_id}/{session_id}/{eog_id}",
                        source_file=edf_path.name,
                        hardware_device="ZhenTec-NT1-Wireless-EOG",
                        reference_scheme=SpatialReference.BIPOLAR,
                    )
                    lake.write_raw_signal(
                        stream=eog_stream,
                        data=eog_data,
                        overwrite=overwrite,
                        storage_dtype=storage_dtype,
                    )
                    n_streams += 1

            int_models.append(
                InterventionParams(
                    intervention_id=f"int-{session_id}-mi-video",
                    subject_id=sub_id,
                    session_id=session_id,
                    intervention_type=InterventionType.MOTOR_IMAGERY,
                    start_offset_sec=0.0,
                    end_offset_sec=dur_sec,
                    extra_params={"video_guided": True, "paralysis_side": paralysis},
                )
            )

            for ev_i, ev in enumerate(events_template):
                if ev["onset_sec"] + ev["duration_sec"] <= dur_sec:
                    ev_models.append(
                        EventMarker(
                            event_id=f"evt-{stream_id}-{ev_i:04d}",
                            subject_id=sub_id,
                            session_id=session_id,
                            stream_id=stream_id,
                            domain=EventDomain.CLINICAL_CUE,
                            label=ev["label"],
                            onset_sec=ev["onset_sec"],
                            duration_sec=ev["duration_sec"],
                            onset_sample=int(round(ev["onset_sec"] * fs)),
                        )
                    )

            ingested_ids.append(sub_id)

    lake.upsert_subjects(sub_models)
    lake.upsert_assessments(asm_models)
    lake.upsert_sessions(ses_models)
    lake.upsert_interventions(int_models)
    lake.upsert_events(ev_models)

    return Liu2024FetchResult(
        lakehouse_dir=Path(output_dir),
        cache_dir=src,
        subjects=ingested_ids,
        n_streams=n_streams,
        n_events=len(ev_models),
        n_assessments=len(asm_models),
        storage_dtype=storage_dtype,
    )


def fetch_liu2024_stroke(
    output_dir: str | Path,
    subjects: Sequence[int] | None = None,
    cache_dir: str | Path | None = None,
    storage_dtype: StorageDType = "int16",
    include_eog: bool = False,
) -> Liu2024FetchResult:
    """Download (with local cache & retry) and ingest the Liu et al. (2024) Acute Stroke dataset."""
    root = Path(output_dir)
    resolved_cache = Path(cache_dir) if cache_dir else (root / "_raw_sources" / "liu2024_stroke")
    resolved_cache.mkdir(parents=True, exist_ok=True)

    for fname, url in LIU2024_URLS.items():
        _download_with_retry(url, resolved_cache / fname)

    return ingest_liu2024_from_dir(
        raw_dir=resolved_cache,
        output_dir=root,
        subjects=subjects,
        storage_dtype=storage_dtype,
        include_eog=include_eog,
    )
