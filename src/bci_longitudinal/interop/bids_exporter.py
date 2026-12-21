"""BIDS-EEG exporter converting Lakehouse cohorts into OpenNeuro-ready BIDS trees."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import edfio
import numpy as np
import polars as pl

from bci_longitudinal.query.engine import ClinicalFilter, LakehouseQueryEngine
from bci_longitudinal.schema.models import SCHEMA_VERSION, SignalModality
from bci_longitudinal.storage.lakehouse import BCILakehouse


@dataclass(frozen=True)
class BIDSExportResult:
    """Summary returned after exporting a Lakehouse subset to BIDS-EEG format."""

    bids_root: Path
    n_subjects: int
    n_sessions: int
    n_eeg_files: int


def _bids_label(raw: str, prefix: str) -> str:
    """Sanitize an identifier to BIDS alphanumeric label rules (``[a-zA-Z0-9]+``)."""
    body = raw[len(prefix) :] if raw.startswith(prefix) else raw
    clean = re.sub(r"[^A-Za-z0-9]", "", body)
    return f"{prefix}{clean or '01'}"


def export_to_bids_eeg(
    lakehouse: BCILakehouse,
    bids_root: str | Path,
    dataset_name: str = "BCI Longitudinal Neurorehabilitation Dataset",
    clinical_filter: ClinicalFilter | None = None,
    derived_pipeline: str | None = None,
    task_label: str = "bci",
) -> BIDSExportResult:
    """Export matching EEG streams & clinical metadata to a BIDS-EEG 1.9.0 directory tree.

    Writes:
    - ``dataset_description.json``
    - ``participants.tsv``
    - ``sub-<label>/ses-<label>/eeg/*_eeg.edf``
    - ``sub-<label>/ses-<label>/eeg/*_eeg.json``
    - ``sub-<label>/ses-<label>/eeg/*_channels.tsv``
    - ``sub-<label>/ses-<label>/eeg/*_events.tsv``
    """
    out = Path(bids_root)
    out.mkdir(parents=True, exist_ok=True)

    # Filter strictly to EEG modality for BIDS-EEG export
    active_filter = clinical_filter
    if active_filter is None:
        active_filter = ClinicalFilter(modalities=[SignalModality.EEG])
    elif active_filter.modalities is None:
        active_filter = active_filter.model_copy(update={"modalities": [SignalModality.EEG]})

    engine = LakehouseQueryEngine(lakehouse)
    streams_df = engine.query_longitudinal_streams(
        clinical_filter=active_filter,
        derived_pipeline=derived_pipeline,
    )

    desc = {
        "Name": dataset_name,
        "BIDSVersion": "1.9.0",
        "DatasetType": "derivative" if derived_pipeline else "raw",
        "GeneratedBy": [
            {
                "Name": "bci-longitudinal",
                "Version": SCHEMA_VERSION,
                "CodeURL": "https://github.com/ailake-io/bci-longitudinal",
            }
        ],
    }
    (out / "dataset_description.json").write_text(
        json.dumps(desc, indent=2) + "\n", encoding="utf-8"
    )

    participants_rows: dict[str, dict[str, Any]] = {}
    exported_sessions: set[tuple[str, str]] = set()
    n_eeg_files = 0

    events_all = lakehouse.load_table("event_markers")

    for row in streams_df.to_dicts():
        sub_orig = str(row["subject_id"])
        ses_orig = str(row["session_id"])
        sub_bids = _bids_label(sub_orig, "sub-")
        ses_bids = _bids_label(ses_orig, "ses-")

        if sub_bids not in participants_rows:
            participants_rows[sub_bids] = {
                "participant_id": sub_bids,
                "source_subject_id": sub_orig,
                "cohort": row["cohort"],
                "site_id": row["site_id"],
                "sex": row["sex"],
                "etiology": row["etiology"],
                "lesion_level_or_territory": row.get("lesion_level_or_territory") or "n/a",
                "enrollment_date": str(row["enrollment_date"]),
            }

        eeg_dir = out / sub_bids / ses_bids / "eeg"
        eeg_dir.mkdir(parents=True, exist_ok=True)
        safe_task = re.sub(r"[^A-Za-z0-9]", "", task_label) or "bci"
        stem = f"{sub_bids}_{ses_bids}_task-{safe_task}"

        is_derived = bool(row["is_derived"])
        zarr_path = str(row["active_zarr_path"])
        fs = float(row["active_sampling_rate_hz"])
        ch_names: list[str] = list(row["channel_names"])
        ch_units: list[str] = (
            list(row["channel_units"])
            if "channel_units" in row and row["channel_units"]
            else ["uV"] * len(ch_names)
        )

        store = lakehouse.derived_store if is_derived else lakehouse.signals_store
        data = store.read_full(zarr_path)

        # Write standard EDF file via edfio
        edf_signals = []
        for idx, ch_name in enumerate(ch_names):
            ch_arr = np.asarray(data[idx], dtype=np.float64)
            c_min, c_max = float(np.min(ch_arr)), float(np.max(ch_arr))
            if np.isclose(c_min, c_max):
                c_min, c_max = c_min - 1.0, c_max + 1.0
            edf_signals.append(
                edfio.EdfSignal(
                    data=ch_arr,
                    sampling_frequency=fs,
                    label=ch_name[:16],
                    physical_dimension=ch_units[idx][:8],
                    physical_range=(c_min, c_max),
                )
            )
        start_dt = row["session_datetime_utc"]
        edf_obj = edfio.Edf(
            signals=edf_signals,
            patient=edfio.Patient(code=sub_bids, sex="X", birthdate=None, name="X"),
            recording=edfio.Recording(startdate=start_dt.date()),
            starttime=start_dt.time().replace(microsecond=0, tzinfo=None),
        )
        edf_obj.write(eeg_dir / f"{stem}_eeg.edf")

        # Write *_eeg.json sidecar
        sidecar = {
            "TaskName": safe_task,
            "SamplingFrequency": fs,
            "PowerLineFrequency": 60,
            "EEGChannelCount": len(ch_names),
            "RecordingDuration": round(float(data.shape[1] / fs), 4),
            "RecordingType": "continuous",
            "SourceStreamID": row["stream_id"],
            "ProtocolPhase": row["protocol_phase"],
            "ClinicalAssessment": {
                "assessment_id": row.get("assessment_id"),
                "wisci_ii": row.get("wisci_ii"),
                "asia_grade": row.get("asia_grade"),
                "asia_motor_lems": row.get("asia_motor_lems"),
                "fugl_meyer_ue": row.get("fugl_meyer_ue"),
                "fugl_meyer_le": row.get("fugl_meyer_le"),
                "nihss": row.get("nihss"),
                "barthel_mbi": row.get("barthel_mbi"),
                "mrs": row.get("mrs"),
            },
        }
        (eeg_dir / f"{stem}_eeg.json").write_text(
            json.dumps(sidecar, indent=2) + "\n", encoding="utf-8"
        )

        # Write *_channels.tsv
        with (eeg_dir / f"{stem}_channels.tsv").open("w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(
                cf,
                fieldnames=["name", "type", "units", "sampling_frequency"],
                delimiter="\t",
            )
            writer.writeheader()
            for ch_name, unit in zip(ch_names, ch_units, strict=False):
                writer.writerow(
                    {
                        "name": ch_name,
                        "type": "EEG",
                        "units": unit,
                        "sampling_frequency": fs,
                    }
                )

        # Write *_events.tsv
        st_events = events_all.filter(pl.col("stream_id") == row["stream_id"]).sort("onset_sec")
        with (eeg_dir / f"{stem}_events.tsv").open("w", newline="", encoding="utf-8") as ef:
            writer = csv.DictWriter(
                ef,
                fieldnames=["onset", "duration", "trial_type", "domain"],
                delimiter="\t",
            )
            writer.writeheader()
            for ev in st_events.to_dicts():
                writer.writerow(
                    {
                        "onset": round(float(ev["onset_sec"]), 6),
                        "duration": round(float(ev["duration_sec"]), 6),
                        "trial_type": ev["label"],
                        "domain": ev["domain"],
                    }
                )

        exported_sessions.add((sub_bids, ses_bids))
        n_eeg_files += 1

    # Write participants.tsv
    part_fields = [
        "participant_id",
        "source_subject_id",
        "cohort",
        "site_id",
        "sex",
        "etiology",
        "lesion_level_or_territory",
        "enrollment_date",
    ]
    with (out / "participants.tsv").open("w", newline="", encoding="utf-8") as pf:
        writer = csv.DictWriter(pf, fieldnames=part_fields, delimiter="\t")
        writer.writeheader()
        for sub_bids in sorted(participants_rows):
            writer.writerow(participants_rows[sub_bids])

    return BIDSExportResult(
        bids_root=out,
        n_subjects=len(participants_rows),
        n_sessions=len(exported_sessions),
        n_eeg_files=n_eeg_files,
    )
