"""Synthetic longitudinal clinical BCI cohort generator (real EDF+ files + clinical CSV)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import edfio
import numpy as np

from bci_longitudinal.ingestion.edf_ingestor import ingest_clinical_csv, ingest_edf_recording
from bci_longitudinal.schema.models import (
    Etiology,
    EventDomain,
    EventMarker,
    InterventionParams,
    InterventionType,
    RecordingStream,
    SignalModality,
    SpatialReference,
)
from bci_longitudinal.storage.lakehouse import BCILakehouse

DEFAULT_EEG_CHANNELS = ["Fp1", "Fp2", "C3", "Cz", "C4", "P3", "Pz", "P4"]


@dataclass(frozen=True)
class SyntheticDatasetResult:
    """Artifacts and statistics generated for a synthetic longitudinal Lakehouse."""

    lakehouse_dir: Path
    raw_sources_dir: Path
    clinical_csv_path: Path
    n_subjects: int
    n_assessments: int
    n_sessions: int
    n_streams: int
    n_events: int
    n_interventions: int


def _simulate_eeg_recording(
    rng: np.random.Generator,
    n_channels: int,
    duration_sec: float,
    sampling_rate_hz: float,
    recovery_progress: float,
) -> tuple[np.ndarray, list[edfio.EdfAnnotation]]:
    """Simulate realistic multi-channel EEG with alpha/mu rhythms and trial-locked ERD."""
    n_samples = int(round(duration_sec * sampling_rate_hz))
    t = np.arange(n_samples, dtype=np.float64) / sampling_rate_hz

    signals = np.zeros((n_channels, n_samples), dtype=np.float64)
    for ch in range(n_channels):
        phase_alpha = rng.uniform(0, 2 * np.pi)
        phase_beta = rng.uniform(0, 2 * np.pi)
        alpha = (18.0 + 4.0 * recovery_progress) * np.sin(2 * np.pi * 10.0 * t + phase_alpha)
        beta = 8.0 * np.sin(2 * np.pi * 20.0 * t + phase_beta)
        powerline = 4.0 * np.sin(2 * np.pi * 60.0 * t)
        pink_like = rng.normal(0.0, 6.0, size=n_samples)
        signals[ch] = alpha + beta + powerline + pink_like

    # Create structured motor-imagery / gait trials every 6 seconds
    annotations: list[edfio.EdfAnnotation] = []
    trial_labels = ["MI_LEFT_HAND", "MI_RIGHT_HAND", "GAIT_IMAGERY", "REST"]
    onset = 2.0
    trial_idx = 0
    while onset + 4.0 <= duration_sec:
        label = trial_labels[trial_idx % len(trial_labels)]
        annotations.append(edfio.EdfAnnotation(onset=onset, duration=3.0, text=label))

        # Apply subtle Event-Related Desynchronization (ERD) on C3/Cz/C4 (indices 2,3,4)
        s0 = int(round(onset * sampling_rate_hz))
        s1 = int(round((onset + 3.0) * sampling_rate_hz))
        erd_factor = 0.65 - 0.15 * recovery_progress
        if label == "MI_LEFT_HAND" and n_channels > 4:
            signals[4, s0:s1] *= erd_factor  # contralateral C4
        elif label == "MI_RIGHT_HAND" and n_channels > 2:
            signals[2, s0:s1] *= erd_factor  # contralateral C3
        elif label == "GAIT_IMAGERY" and n_channels > 3:
            signals[3, s0:s1] *= erd_factor  # midline Cz

        onset += 6.0
        trial_idx += 1

    # Clip to safe physical range for 16-bit EDF encoding
    signals = np.clip(signals, -190.0, 190.0)
    return signals, annotations


def generate_synthetic_lakehouse(
    output_dir: str | Path,
    n_subjects: int = 6,
    sessions_per_subject: int = 4,
    duration_sec: float = 30.0,
    sampling_rate_hz: float = 250.0,
    seed: int = 42,
    include_multimodal: bool = False,
) -> SyntheticDatasetResult:
    """Create a realistic longitudinal BCI neurorehabilitation Lakehouse from scratch.

    Generates real EDF+ files and a clinical CSV spanning 6–9 months of longitudinal
    recovery (both WANR-style SCI and post-stroke cohorts), then ingests them through
    the standard Lakehouse ingestion pipeline.
    """
    rng = np.random.default_rng(seed)
    root = Path(output_dir)
    raw_dir = root / "_raw_sources"
    edf_dir = raw_dir / "edf"
    edf_dir.mkdir(parents=True, exist_ok=True)

    clinical_csv = raw_dir / "clinical_longitudinal.csv"
    base_enroll = date(2026, 1, 10)

    csv_fieldnames = [
        "subject_id",
        "cohort",
        "site_id",
        "sex",
        "birth_year",
        "etiology",
        "lesion_level_or_territory",
        "lesion_onset_date",
        "enrollment_date",
        "dominant_hand",
        "assessment_id",
        "assessment_date",
        "timepoint_label",
        "evaluator_id",
        "wisci_ii",
        "asia_grade",
        "asia_motor_uems",
        "asia_motor_lems",
        "asia_sensory_lt",
        "asia_sensory_pp",
        "fugl_meyer_ue",
        "fugl_meyer_le",
        "ashworth_spasticity_max",
        "medications",
        "therapist_notes",
    ]

    csv_rows: list[dict[str, object]] = []
    subject_specs: list[dict[str, object]] = []

    for s_idx in range(1, n_subjects + 1):
        subject_id = f"sub-{s_idx:03d}"
        is_sci = (s_idx % 2) == 1
        etiology = Etiology.SCI_TRAUMATIC if is_sci else Etiology.STROKE_ISCHEMIC
        cohort = "WANR-2026" if is_sci else "STROKE-BCI-2026"
        site_id = "BR-SP-AASDAP" if is_sci else "BR-ES-UFES"
        lesion = (
            f"T{4 + (s_idx % 6)}" if is_sci else ("Left MCA" if s_idx % 4 == 0 else "Right MCA")
        )
        enroll_date = base_enroll + timedelta(days=(s_idx - 1) * 7)
        onset_date = enroll_date - timedelta(days=int(rng.integers(180, 900)))
        sex = "F" if s_idx % 2 == 0 else "M"
        birth_year = int(rng.integers(1965, 1998))

        subject_specs.append(
            {
                "subject_id": subject_id,
                "is_sci": is_sci,
                "enroll_date": enroll_date,
                "cohort": cohort,
            }
        )

        # 3 longitudinal clinical milestones over ~6 months (T0, M3, M6)
        milestones = [("T0_baseline", 0, 0.0), ("M3_mid", 90, 0.5), ("M6_post", 180, 1.0)]
        for tp_label, delta_days, prog in milestones:
            assess_date = enroll_date + timedelta(days=delta_days)
            assess_id = f"asm-{subject_id}-{tp_label}"

            if is_sci:
                wisci = min(20, int(1 + round(prog * rng.integers(8, 15))))
                lems = min(50, int(6 + round(prog * rng.integers(14, 26))))
                uems = 50
                asia_grade = "A" if prog == 0.0 and s_idx == 1 else ("C" if prog >= 0.5 else "B")
                fm_ue, fm_le = "", ""
                meds = "Baclofen 10mg|Gabapentin 300mg"
            else:
                wisci, lems, uems, asia_grade = "", "", "", ""
                fm_ue = min(66, int(16 + round(prog * rng.integers(18, 32))))
                fm_le = min(34, int(14 + round(prog * rng.integers(8, 14))))
                meds = "Atorvastatin 20mg|Aspirin 100mg"

            csv_rows.append(
                {
                    "subject_id": subject_id,
                    "cohort": cohort,
                    "site_id": site_id,
                    "sex": sex,
                    "birth_year": birth_year,
                    "etiology": str(etiology),
                    "lesion_level_or_territory": lesion,
                    "lesion_onset_date": onset_date.isoformat(),
                    "enrollment_date": enroll_date.isoformat(),
                    "dominant_hand": "right",
                    "assessment_id": assess_id,
                    "assessment_date": assess_date.isoformat(),
                    "timepoint_label": tp_label,
                    "evaluator_id": f"pt-{(s_idx % 3) + 1:02d}",
                    "wisci_ii": wisci,
                    "asia_grade": asia_grade,
                    "asia_motor_uems": uems,
                    "asia_motor_lems": lems,
                    "asia_sensory_lt": int(56 + prog * 18) if is_sci else "",
                    "asia_sensory_pp": int(52 + prog * 16) if is_sci else "",
                    "fugl_meyer_ue": fm_ue,
                    "fugl_meyer_le": fm_le,
                    "ashworth_spasticity_max": 2.0 if prog < 0.5 else 1.5,
                    "medications": meds,
                    "therapist_notes": f"Longitudinal evaluation at {tp_label}.",
                }
            )

    with clinical_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    lakehouse = BCILakehouse(root)
    subjects, assessments = ingest_clinical_csv(lakehouse, clinical_csv)

    all_interventions: list[InterventionParams] = []
    extra_events: list[EventMarker] = []
    n_sessions = 0
    n_streams = 0
    n_edf_events = 0

    for spec in subject_specs:
        subject_id = str(spec["subject_id"])
        is_sci = bool(spec["is_sci"])
        enroll_date = spec["enroll_date"]
        assert isinstance(enroll_date, date)

        for ses_idx in range(1, sessions_per_subject + 1):
            progress = (ses_idx - 1) / max(1, sessions_per_subject - 1)
            session_day = enroll_date + timedelta(days=int(round(progress * 185)))
            session_dt = datetime.combine(session_day, time(14, 0, 0), tzinfo=UTC)
            session_id = f"ses-{subject_id}-{ses_idx:03d}"

            eeg_data, annotations = _simulate_eeg_recording(
                rng=rng,
                n_channels=len(DEFAULT_EEG_CHANNELS),
                duration_sec=duration_sec,
                sampling_rate_hz=sampling_rate_hz,
                recovery_progress=progress,
            )

            edf_signals = [
                edfio.EdfSignal(
                    data=eeg_data[ch_idx],
                    sampling_frequency=sampling_rate_hz,
                    label=ch_name,
                    physical_dimension="uV",
                    physical_range=(-200.0, 200.0),
                )
                for ch_idx, ch_name in enumerate(DEFAULT_EEG_CHANNELS)
            ]
            edf_obj = edfio.Edf(
                signals=edf_signals,
                recording=edfio.Recording(startdate=session_day, equipment_code="g.HIamp-64"),
                starttime=time(14, 0, 0),
                annotations=annotations,
            )
            edf_file = edf_dir / f"{subject_id}_{session_id}_eeg.edf"
            edf_obj.write(edf_file)

            phase = (
                "exoskeleton_gait_vr"
                if (is_sci and ses_idx > 1)
                else ("fes_vr_reaching" if not is_sci else "calibration_mi")
            )
            res = ingest_edf_recording(
                lakehouse=lakehouse,
                edf_path=edf_file,
                subject_id=subject_id,
                session_id=session_id,
                session_index=ses_idx,
                protocol_phase=phase,
                modality=SignalModality.EEG,
                session_datetime_utc=session_dt,
                hardware_device="g.HIamp-64",
                overwrite=True,
            )
            n_sessions += 1
            n_streams += 1
            n_edf_events += res.n_events_ingested

            # Optionally add synchronized 1000 Hz sEMG and 50 Hz VR_POSE streams
            if include_multimodal:
                semg_fs = 1000.0
                n_semg_samples = int(round(duration_sec * semg_fs))
                t_emg = np.arange(n_semg_samples, dtype=np.float64) / semg_fs
                # Beta-coupled carrier envelope for realistic EEG-sEMG coherence
                beta_env = 1.0 + 0.4 * np.sin(2 * np.pi * 20.0 * t_emg)
                semg_arr = (
                    rng.normal(0.0, 25.0, size=(4, n_semg_samples)) * beta_env
                ).astype(np.float32)
                semg_id = f"str-{subject_id}-{session_id}-semg"
                lakehouse.write_raw_signal(
                    stream=RecordingStream(
                        stream_id=semg_id,
                        subject_id=subject_id,
                        session_id=session_id,
                        modality=SignalModality.SEMG,
                        sampling_rate_hz=semg_fs,
                        n_channels=4,
                        n_samples=n_semg_samples,
                        duration_sec=duration_sec,
                        channel_names=["TA_L", "TA_R", "RF_L", "RF_R"],
                        channel_units=["uV", "uV", "uV", "uV"],
                        start_timestamp_utc=session_dt,
                        zarr_path=f"{subject_id}/{session_id}/{semg_id}",
                        hardware_device="Delsys-Trigno",
                        reference_scheme=SpatialReference.BIPOLAR,
                    ),
                    data=semg_arr,
                    overwrite=True,
                )
                n_streams += 1

                vr_fs = 50.0
                n_vr_samples = int(round(duration_sec * vr_fs))
                t_vr = np.arange(n_vr_samples, dtype=np.float64) / vr_fs
                vr_arr = np.vstack(
                    [
                        0.1 * np.sin(2 * np.pi * 0.5 * t_vr),
                        0.05 * np.cos(2 * np.pi * 0.5 * t_vr),
                        1.65 + 0.02 * np.sin(2 * np.pi * 1.0 * t_vr),
                        rng.normal(0.0, 0.01, size=(3, n_vr_samples)),
                    ]
                ).astype(np.float32)
                vr_id = f"str-{subject_id}-{session_id}-vr_pose"
                lakehouse.write_raw_signal(
                    stream=RecordingStream(
                        stream_id=vr_id,
                        subject_id=subject_id,
                        session_id=session_id,
                        modality=SignalModality.VR_POSE,
                        sampling_rate_hz=vr_fs,
                        n_channels=6,
                        n_samples=n_vr_samples,
                        duration_sec=duration_sec,
                        channel_names=["pos_x", "pos_y", "pos_z", "roll", "pitch", "yaw"],
                        channel_units=["m", "m", "m", "rad", "rad", "rad"],
                        start_timestamp_utc=session_dt,
                        zarr_path=f"{subject_id}/{session_id}/{vr_id}",
                        hardware_device="Meta-Quest-LSL",
                        reference_scheme=SpatialReference.RAW,
                    ),
                    data=vr_arr,
                    overwrite=True,
                )
                n_streams += 1

            # Add synchronized VR & FES / Exoskeleton intervention parameters
            all_interventions.append(
                InterventionParams(
                    intervention_id=f"int-{session_id}-vr",
                    subject_id=subject_id,
                    session_id=session_id,
                    intervention_type=InterventionType.VR_FEEDBACK,
                    start_offset_sec=0.0,
                    end_offset_sec=duration_sec,
                    vr_environment="wanr_tactile_walkway_v2" if is_sci else "upper_limb_reach_vr",
                )
            )
            all_interventions.append(
                InterventionParams(
                    intervention_id=f"int-{session_id}-act",
                    subject_id=subject_id,
                    session_id=session_id,
                    intervention_type=(
                        InterventionType.EXOSKELETON if is_sci else InterventionType.FES
                    ),
                    start_offset_sec=2.0,
                    end_offset_sec=duration_sec - 2.0,
                    target_muscle_or_region="Bilateral Lower Limb" if is_sci else "EDC Right",
                    frequency_hz=None if is_sci else 35.0,
                    pulse_width_us=None if is_sci else 300.0,
                    amplitude_ma=None if is_sci else float(12.0 + 4.0 * progress),
                    assistance_level_pct=float(85.0 - 35.0 * progress) if is_sci else None,
                )
            )

            # Add one FES/VR telemetry marker per session
            extra_events.append(
                EventMarker(
                    event_id=f"evt-{res.stream.stream_id}-vr-sync",
                    subject_id=subject_id,
                    session_id=session_id,
                    stream_id=res.stream.stream_id,
                    domain=EventDomain.VR,
                    label="VR_SCENE_ACTIVE",
                    onset_sec=1.0,
                    duration_sec=duration_sec - 2.0,
                    onset_sample=int(round(1.0 * sampling_rate_hz)),
                    value=round(0.6 + 0.3 * progress, 3),
                    payload={"fps": 90, "avatar_mode": "first_person"},
                )
            )

    lakehouse.upsert_interventions(all_interventions)
    lakehouse.upsert_events(extra_events)

    return SyntheticDatasetResult(
        lakehouse_dir=root,
        raw_sources_dir=raw_dir,
        clinical_csv_path=clinical_csv,
        n_subjects=len(subjects),
        n_assessments=len(assessments),
        n_sessions=n_sessions,
        n_streams=n_streams,
        n_events=n_edf_events + len(extra_events),
        n_interventions=len(all_interventions),
    )
