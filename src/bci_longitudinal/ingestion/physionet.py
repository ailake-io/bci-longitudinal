"""Real public EEG dataset fetcher & ingestor for PhysioNet EEGMMI (eegmmidb v1.0.0)."""

from __future__ import annotations

import time as _time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from bci_longitudinal.ingestion.edf_ingestor import ingest_edf_recording
from bci_longitudinal.schema.models import (
    AISGrade,
    BiologicalSex,
    ClinicalAssessment,
    Etiology,
    EventMarker,
    InterventionParams,
    InterventionType,
    SignalModality,
    Subject,
)
from bci_longitudinal.storage.lakehouse import BCILakehouse
from bci_longitudinal.storage.zarr_store import StorageDType

PHYSIONET_EEGMMI_BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0"

# Standard PhysioNet EEGMMI run taxonomy (Schalk et al., 2004)
RUN_PROTOCOL_PHASES: dict[int, str] = {
    1: "baseline_eyes_open",
    2: "baseline_eyes_closed",
    3: "motor_execution_lr_fist",
    4: "motor_imagery_lr_fist",
    5: "motor_execution_fists_feet",
    6: "motor_imagery_fists_feet",
    7: "motor_execution_lr_fist",
    8: "motor_imagery_lr_fist",
    9: "motor_execution_fists_feet",
    10: "motor_imagery_fists_feet",
    11: "motor_execution_lr_fist",
    12: "motor_imagery_lr_fist",
    13: "motor_execution_fists_feet",
    14: "motor_imagery_fists_feet",
}

_CANONICAL_1010_MAP: dict[str, str] = {
    "fp1": "Fp1",
    "fpz": "Fpz",
    "fp2": "Fp2",
    "af7": "AF7",
    "af3": "AF3",
    "afz": "AFz",
    "af4": "AF4",
    "af8": "AF8",
    "f7": "F7",
    "f5": "F5",
    "f3": "F3",
    "f1": "F1",
    "fz": "Fz",
    "f2": "F2",
    "f4": "F4",
    "f6": "F6",
    "f8": "F8",
    "ft7": "FT7",
    "fc5": "FC5",
    "fc3": "FC3",
    "fc1": "FC1",
    "fcz": "FCz",
    "fc2": "FC2",
    "fc4": "FC4",
    "fc6": "FC6",
    "ft8": "FT8",
    "t7": "T7",
    "t9": "T9",
    "t10": "T10",
    "c5": "C5",
    "c3": "C3",
    "c1": "C1",
    "cz": "Cz",
    "c2": "C2",
    "c4": "C4",
    "c6": "C6",
    "t8": "T8",
    "tp7": "TP7",
    "cp5": "CP5",
    "cp3": "CP3",
    "cp1": "CP1",
    "cpz": "CPz",
    "cp2": "CP2",
    "cp4": "CP4",
    "cp6": "CP6",
    "tp8": "TP8",
    "p7": "P7",
    "p5": "P5",
    "p3": "P3",
    "p1": "P1",
    "pz": "Pz",
    "p2": "P2",
    "p4": "P4",
    "p6": "P6",
    "p8": "P8",
    "po7": "PO7",
    "po3": "PO3",
    "poz": "POz",
    "po4": "PO4",
    "po8": "PO8",
    "o1": "O1",
    "oz": "Oz",
    "o2": "O2",
    "iz": "Iz",
}


def normalize_physionet_channel_name(raw_name: str) -> str:
    """Convert PhysioNet EDF channel names (e.g. ``Fc5.``, ``Cz..``) to standard 10-10 labels."""
    cleaned = raw_name.strip().rstrip(".")
    return _CANONICAL_1010_MAP.get(cleaned.lower(), cleaned)


def map_physionet_annotation(run: int, raw_label: str) -> str:
    """Map PhysioNet ``T0``/``T1``/``T2`` markers to canonical BCI task labels."""
    code = raw_label.strip().upper()
    if code == "T0":
        return "REST"
    if run in (3, 7, 11):
        return {"T1": "ME_LEFT_HAND", "T2": "ME_RIGHT_HAND"}.get(code, code)
    if run in (4, 8, 12):
        return {"T1": "MI_LEFT_HAND", "T2": "MI_RIGHT_HAND"}.get(code, code)
    if run in (5, 9, 13):
        return {"T1": "ME_BOTH_FISTS", "T2": "ME_BOTH_FEET"}.get(code, code)
    if run in (6, 10, 14):
        return {"T1": "MI_BOTH_FISTS", "T2": "MI_BOTH_FEET"}.get(code, code)
    return code


@dataclass(frozen=True)
class PhysioNetFetchResult:
    """Summary of downloaded and ingested PhysioNet EEGMMI recordings."""

    lakehouse_dir: Path
    cache_dir: Path
    subjects: list[str]
    runs: list[int]
    downloaded_files: list[Path]
    n_streams: int
    n_events: int
    n_assessments: int


def download_physionet_edf(
    subject_num: int,
    run_num: int,
    cache_dir: str | Path,
    base_url: str = PHYSIONET_EEGMMI_BASE_URL,
    timeout_sec: float = 45.0,
    max_retries: int = 3,
) -> Path:
    """Download (or reuse cached) a single EDF+ file from PhysioNet EEGMMI with retry."""
    if not (1 <= subject_num <= 109):
        raise ValueError(f"PhysioNet EEGMMI subject_num must be in 1..109, got {subject_num}")
    if not (1 <= run_num <= 14):
        raise ValueError(f"PhysioNet EEGMMI run_num must be in 1..14, got {run_num}")

    subj_tag = f"S{subject_num:03d}"
    filename = f"{subj_tag}R{run_num:02d}.edf"
    dest_dir = Path(cache_dir) / subj_tag
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / filename

    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path

    url = f"{base_url.rstrip('/')}/{subj_tag}/{filename}"
    tmp_path = dest_path.with_suffix(".edf.part")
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
            with (
                urllib.request.urlopen(req, timeout=timeout_sec) as resp,
                tmp_path.open("wb") as out,
            ):
                while chunk := resp.read(1024 * 256):
                    out.write(chunk)
            tmp_path.replace(dest_path)
            return dest_path
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            tmp_path.unlink(missing_ok=True)
            if attempt + 1 < max_retries:
                _time.sleep(1.5 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def fetch_physionet_eegmmi(
    output_dir: str | Path,
    subjects: Sequence[int] = (1, 2, 3),
    runs: Sequence[int] = (4, 8, 12),
    cache_dir: str | Path | None = None,
    normalize_channel_names: bool = True,
    simulate_longitudinal_clinical: bool = True,
    base_url: str = PHYSIONET_EEGMMI_BASE_URL,
    seed: int = 42,
    storage_dtype: StorageDType = "float32",
) -> PhysioNetFetchResult:
    """Download real 64-channel human EEG EDF+ recordings from PhysioNet EEGMMI into a Lakehouse.

    Each PhysioNet run (e.g., runs 4, 8, 12 = Motor Imagery Left vs. Right Fist) is ingested
    as a longitudinal session spaced across months so that users without private clinical data
    can test Zarr v3 storage, QC, MNE-Python interoperability, and subject-strict PyTorch
    DataLoaders on genuine human electrophysiology.

    When ``simulate_longitudinal_clinical=True``, companion clinical assessments (WISCI-II,
    ASIA/LEMS, Fugl-Meyer) are generated and explicitly marked with
    ``clinical_scales_simulated=True`` in ``Subject.metadata``.
    """
    root = Path(output_dir)
    resolved_cache = (
        Path(cache_dir) if cache_dir else (root / "_raw_sources" / "physionet_eegmmidb")
    )
    resolved_cache.mkdir(parents=True, exist_ok=True)

    lake = BCILakehouse(root)
    rng = np.random.default_rng(seed)
    base_enroll = date(2026, 1, 12)

    subject_models: list[Subject] = []
    assessment_models: list[ClinicalAssessment] = []
    intervention_models: list[InterventionParams] = []
    downloaded_files: list[Path] = []
    ingested_subject_ids: list[str] = []

    total_streams = 0
    total_events = 0

    for idx, subj_num in enumerate(subjects, start=1):
        subject_id = f"sub-P{subj_num:03d}"
        ingested_subject_ids.append(subject_id)
        is_sci = (idx % 2) == 1
        enroll_date = base_enroll + timedelta(days=(idx - 1) * 7)

        subject_models.append(
            Subject(
                subject_id=subject_id,
                cohort="PHYSIONET-EEGMMI-WANR" if is_sci else "PHYSIONET-EEGMMI-STROKE",
                site_id="PHYSIONET-PUBLIC",
                sex=BiologicalSex.U,
                etiology=Etiology.SCI_TRAUMATIC if is_sci else Etiology.STROKE_ISCHEMIC,
                lesion_level_or_territory="T6" if is_sci else "Left MCA",
                enrollment_date=enroll_date,
                baseline_notes=(
                    "Real 64-ch human EEG from PhysioNet EEGMMI v1.0.0; "
                    "clinical scales simulated for longitudinal testing."
                ),
                metadata={
                    "source_dataset": "physionet_eegmmidb_v1.0.0",
                    "physionet_subject": f"S{subj_num:03d}",
                    "clinical_scales_simulated": simulate_longitudinal_clinical,
                },
            )
        )

        # Ingest each requested run as a sequential longitudinal session
        n_runs = len(runs)
        for run_idx, run_num in enumerate(runs, start=1):
            progress = (run_idx - 1) / max(1, n_runs - 1)
            session_day = enroll_date + timedelta(days=int(round(progress * 180)))
            session_dt = datetime.combine(session_day, time(10, 0, 0), tzinfo=UTC)
            session_id = f"ses-{subject_id}-R{run_num:02d}"

            edf_path = download_physionet_edf(
                subject_num=subj_num,
                run_num=run_num,
                cache_dir=resolved_cache,
                base_url=base_url,
            )
            downloaded_files.append(edf_path)

            assessment_id: str | None = None
            if simulate_longitudinal_clinical:
                assessment_id = f"asm-{subject_id}-M{int(round(progress * 6))}"
                assessment_models.append(
                    ClinicalAssessment(
                        assessment_id=assessment_id,
                        subject_id=subject_id,
                        assessment_date=session_day,
                        days_since_enrollment=(session_day - enroll_date).days,
                        timepoint_label=f"M{int(round(progress * 6))}",
                        evaluator_id="sim-clinician-01",
                        wisci_ii=min(20, int(2 + round(progress * 11))) if is_sci else None,
                        asia_grade=(
                            (AISGrade.C if progress >= 0.5 else AISGrade.B) if is_sci else None
                        ),
                        asia_motor_uems=50 if is_sci else None,
                        asia_motor_lems=(
                            min(50, int(8 + round(progress * rng.integers(14, 24))))
                            if is_sci
                            else None
                        ),
                        fugl_meyer_ue=(
                            None
                            if is_sci
                            else min(66, int(18 + round(progress * rng.integers(16, 28))))
                        ),
                        fugl_meyer_le=(
                            None
                            if is_sci
                            else min(34, int(14 + round(progress * rng.integers(6, 12))))
                        ),
                        ashworth_spasticity_max=2.0 if progress < 0.5 else 1.5,
                        therapist_notes=(
                            "Simulated longitudinal milestone paired with PhysioNet EEG."
                        ),
                    )
                )

            phase = RUN_PROTOCOL_PHASES.get(run_num, f"physionet_run_{run_num:02d}")
            res = ingest_edf_recording(
                lakehouse=lake,
                edf_path=edf_path,
                subject_id=subject_id,
                session_id=session_id,
                session_index=run_idx,
                protocol_phase=phase,
                modality=SignalModality.EEG,
                session_datetime_utc=session_dt,
                nearest_assessment_id=assessment_id,
                hardware_device="BCI2000-64ch",
                power_line_hz=60,
                overwrite=True,
                storage_dtype=storage_dtype,
            )
            total_streams += 1

            # Optionally normalize PhysioNet channel labels (e.g. 'C3..' -> 'C3') for MNE montage
            if normalize_channel_names:
                norm_names = [
                    normalize_physionet_channel_name(ch) for ch in res.stream.channel_names
                ]
                updated_stream = res.stream.model_copy(update={"channel_names": norm_names})
                lake.upsert_streams([updated_stream])
                z_arr = lake.signals_store.open_array(res.stream.zarr_path)
                # Update Zarr attrs in read-write mode
                import zarr

                root_grp = zarr.open_group(lake.signals_store.store_path, mode="a")
                root_grp[res.stream.zarr_path].attrs["channel_names"] = norm_names
                _ = z_arr  # verify array exists

            # Remap raw PhysioNet T0/T1/T2 markers to canonical BCI task labels
            ev_df = lake.load_table("event_markers").filter(
                pl.col("stream_id") == res.stream.stream_id
            )
            if not ev_df.is_empty():
                remapped: list[EventMarker] = []
                for row in ev_df.to_dicts():
                    remapped.append(
                        EventMarker(
                            event_id=row["event_id"],
                            subject_id=row["subject_id"],
                            session_id=row["session_id"],
                            stream_id=row["stream_id"],
                            domain=row["domain"],
                            label=map_physionet_annotation(run_num, str(row["label"])),
                            onset_sec=float(row["onset_sec"]),
                            duration_sec=float(row["duration_sec"]),
                            onset_sample=row["onset_sample"],
                            value=row["value"],
                            payload={"raw_physionet_code": row["label"], "run": run_num},
                        )
                    )
                lake.upsert_events(remapped)
                total_events += len(remapped)

            intervention_models.append(
                InterventionParams(
                    intervention_id=f"int-{session_id}-mi",
                    subject_id=subject_id,
                    session_id=session_id,
                    intervention_type=InterventionType.MOTOR_IMAGERY,
                    start_offset_sec=0.0,
                    end_offset_sec=res.stream.duration_sec,
                    extra_params={"physionet_run": run_num, "protocol_phase": phase},
                )
            )

    lake.upsert_subjects(subject_models)
    if assessment_models:
        lake.upsert_assessments(assessment_models)
    if intervention_models:
        lake.upsert_interventions(intervention_models)

    return PhysioNetFetchResult(
        lakehouse_dir=root,
        cache_dir=resolved_cache,
        subjects=ingested_subject_ids,
        runs=list(runs),
        downloaded_files=downloaded_files,
        n_streams=total_streams,
        n_events=total_events,
        n_assessments=len(assessment_models),
    )
