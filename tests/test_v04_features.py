"""Tests for v0.4.0: Zarr LRU cache, int16 quantization, stroke scales, Liu2024, BIDS & snapshot."""

from __future__ import annotations

import json
from datetime import date, time
from pathlib import Path

import edfio
import numpy as np
import pytest
import torch
from pydantic import ValidationError
from typer.testing import CliRunner

from bci_longitudinal import (
    BCILakehouse,
    BiomarkerExtractor,
    ClinicalAssessment,
    ClinicalFilter,
    SignalZarrStore,
    SubjectStrictSplitter,
    create_dataloaders,
    create_dataset_snapshot,
    export_to_bids_eeg,
    generate_synthetic_lakehouse,
    ingest_liu2024_from_dir,
)
from bci_longitudinal.cli import app as cli_app


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def test_zarr_v3_lru_cache_and_int16_quantization(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    # 16 channels x 20s @ 250 Hz realistic noisy EEG
    data = rng.normal(0.0, 45.0, size=(16, 5000)).astype(np.float32)

    store_f32 = SignalZarrStore(tmp_path / "f32.zarr")
    store_i16 = SignalZarrStore(tmp_path / "i16.zarr")

    store_f32.write_signal(
        "sub-01/ses-01/eeg", data, sampling_rate_hz=250.0, storage_dtype="float32"
    )
    store_i16.write_signal(
        "sub-01/ses-01/eeg", data, sampling_rate_hz=250.0, storage_dtype="int16"
    )

    # int16 + Blosc2 must be significantly smaller than float32 on noisy signals
    bytes_f32 = _dir_bytes(tmp_path / "f32.zarr")
    bytes_i16 = _dir_bytes(tmp_path / "i16.zarr")
    assert bytes_i16 < bytes_f32 * 0.65

    # Transparent dequantization to float32 with sub-0.02 uV precision
    win_f32 = store_f32.read_window("sub-01/ses-01/eeg", start_sample=500, end_sample=1000)
    win_i16 = store_i16.read_window("sub-01/ses-01/eeg", start_sample=500, end_sample=1000)
    assert win_i16.dtype == np.float32
    assert float(np.max(np.abs(win_f32 - win_i16))) < 0.02

    # LRU handle cache populated on read and invalidated on overwrite
    assert "sub-01/ses-01/eeg" in store_i16._array_cache
    new_data = np.ones_like(data) * 12.5
    store_i16.write_signal(
        "sub-01/ses-01/eeg",
        new_data,
        sampling_rate_hz=250.0,
        overwrite=True,
        storage_dtype="int16",
    )
    assert "sub-01/ses-01/eeg" not in store_i16._array_cache
    reloaded = store_i16.read_window("sub-01/ses-01/eeg", start_sample=0, end_sample=100)
    assert float(np.max(np.abs(reloaded - 12.5))) < 1e-3


def test_acute_stroke_clinical_scales_validation() -> None:
    ca = ClinicalAssessment(
        assessment_id="asm-stroke-1",
        subject_id="sub-01",
        assessment_date=date(2026, 3, 1),
        nihss=11,
        barthel_mbi=50,
        mrs=4,
    )
    assert ca.nihss == 11 and ca.barthel_mbi == 50 and ca.mrs == 4

    with pytest.raises(ValidationError):
        ClinicalAssessment(
            assessment_id="asm-bad-nihss",
            subject_id="sub-01",
            assessment_date=date(2026, 3, 1),
            nihss=50,
        )
    with pytest.raises(ValidationError):
        ClinicalAssessment(
            assessment_id="asm-bad-mrs",
            subject_id="sub-01",
            assessment_date=date(2026, 3, 1),
            mrs=7,
        )


def test_liu2024_connector_and_preload_dataloader(tmp_path: Path) -> None:
    raw_dir = tmp_path / "liu_raw"
    raw_dir.mkdir(parents=True)

    # Create mini Liu2024 directory fixture with 4 patients, real TSV format, and EDF files
    (raw_dir / "participants.tsv").write_text(
        "Participant_ID\tGender\tAge\tDuration\tParalysisSide\tHandedness\tIsFirstTime\tStrokeLocation\tNIHSS\tMBI\tmRS\n"
        "sub-01\tmale\t45\t2\tright\tright\tyes\tLeft pons\t11\t50\t4\n"
        "sub-02\tfemale\t60\t3\tleft\tright\tyes\tRight pons\t3\t85\t1\n"
        "sub-03\tmale\t56\t5\tright\tright\tno\tLeft MCA\t8\t60\t3\n"
        "sub-04\tfemale\t52\t4\tleft\tright\tyes\tRight basal ganglia\t2\t95\t1\n",
        encoding="utf-8",
    )
    (raw_dir / "events.tsv").write_text(
        "onset\tduration\ttrial_type\tresponse_time\tvalue\tstim_file\n"
        "1\t2000\t1\tN/A\t1\tstim1.png\n"
        "2001\t4000\t1\tN/A\t2\tstim2.mp4\n"
        "6001\t2000\t1\tN/A\t3\tstim3.png\n"
        "8001\t2000\t2\tN/A\t1\tstim1.png\n"
        "10001\t4000\t2\tN/A\t2\tstim2.mp4\n"
        "14001\t2000\t2\tN/A\t3\tstim3.png\n",
        encoding="utf-8",
    )

    rng = np.random.default_rng(55)
    labels = ["FP1", "FP2", "C3", "Cz", "C4", "P3", "P4", "HEOL", "HEOR", ""]
    for sub in ["sub-01", "sub-02", "sub-03", "sub-04"]:
        eeg_dir = raw_dir / "edfs" / "edffile" / sub / "eeg"
        eeg_dir.mkdir(parents=True)
        sigs = [
            edfio.EdfSignal(
                rng.normal(0.0, 20.0, size=250 * 18),
                250.0,
                label=lbl,
                physical_dimension="uV",
            )
            for lbl in labels
        ]
        edfio.Edf(signals=sigs, starttime=time(10, 0, 0)).write(
            eeg_dir / f"{sub}_task-motor-imagery_eeg.edf"
        )

    res = ingest_liu2024_from_dir(
        raw_dir=raw_dir,
        output_dir=tmp_path / "liu_lake",
        storage_dtype="int16",
        include_eog=True,
    )
    assert len(res.subjects) == 4
    assert res.n_streams == 8  # 4 EEG + 4 EOG
    assert res.n_assessments == 4
    assert res.n_events == 16  # 4 events (2 MI + 2 REST) x 4 subjects

    lake = BCILakehouse(res.lakehouse_dir)
    # Filter by acute stroke NIHSS >= 5 (should select sub-01 and sub-03)
    loaders_lazy = create_dataloaders(
        lakehouse=lake,
        window_sec=2.0,
        event_labels=["MI_LEFT_HAND", "MI_RIGHT_HAND"],
        clinical_filter=ClinicalFilter(min_nihss=5, modalities=["EEG"]),
        splitter=SubjectStrictSplitter(train_ratio=0.5, val_ratio=0.0, test_ratio=0.5, seed=1),
        batch_size=4,
        shuffle_train=False,
        preload=False,
    )
    loaders_pre = create_dataloaders(
        lakehouse=lake,
        window_sec=2.0,
        event_labels=["MI_LEFT_HAND", "MI_RIGHT_HAND"],
        clinical_filter=ClinicalFilter(min_nihss=5, modalities=["EEG"]),
        splitter=SubjectStrictSplitter(train_ratio=0.5, val_ratio=0.0, test_ratio=0.5, seed=1),
        batch_size=4,
        shuffle_train=False,
        preload=True,
    )
    b_lazy = next(iter(loaders_lazy["train"]))
    b_pre = next(iter(loaders_pre["train"]))
    assert torch.allclose(b_lazy["signal"], b_pre["signal"])
    assert float(b_pre["nihss"][0]) >= 5.0

    # Biomarker correlation works directly with typed mRS/NIHSS/MBI columns
    extractor = BiomarkerExtractor(trial_window_sec=2.0)
    extractor.materialize_biomarkers(lake)
    joined, corrs = extractor.correlate_with_clinical_scales(lake)
    assert joined.height == 4
    assert any(c["clinical_scale"] in {"nihss", "barthel_mbi", "mrs"} for c in corrs)


def test_bids_eeg_exporter_snapshot_and_cli(tmp_path: Path) -> None:
    gen = generate_synthetic_lakehouse(
        output_dir=tmp_path / "src_lake",
        n_subjects=2,
        sessions_per_subject=2,
        duration_sec=10.0,
        sampling_rate_hz=250.0,
        seed=8,
    )
    lake = BCILakehouse(gen.lakehouse_dir)

    # 1. BIDS-EEG export
    bids_dir = tmp_path / "bids_out"
    exp = export_to_bids_eeg(lake, bids_root=bids_dir, task_label="motorimagery")
    assert exp.n_subjects == 2
    assert exp.n_sessions == 4
    assert exp.n_eeg_files == 4
    assert (bids_dir / "dataset_description.json").exists()
    assert (bids_dir / "participants.tsv").exists()

    edf_files = list(bids_dir.rglob("*_eeg.edf"))
    assert len(edf_files) == 4
    reloaded = edfio.read_edf(edf_files[0])
    assert len(reloaded.signals) == 8
    assert reloaded.signals[0].sampling_frequency == 250.0
    assert (edf_files[0].with_name(edf_files[0].name.replace("_eeg.edf", "_eeg.json"))).exists()
    assert (edf_files[0].with_name(edf_files[0].name.replace("_eeg.edf", "_channels.tsv"))).exists()
    assert (edf_files[0].with_name(edf_files[0].name.replace("_eeg.edf", "_events.tsv"))).exists()

    # 2. Deterministic Dataset Snapshot SHA-256
    snap1 = create_dataset_snapshot(lake, notes="Table 1 cohort")
    snap2 = create_dataset_snapshot(lake, notes="Same cohort")
    assert snap1.citation_sha256 == snap2.citation_sha256
    snap_filtered = create_dataset_snapshot(
        lake, clinical_filter=ClinicalFilter(cohorts=["WANR-2026"])
    )
    assert snap_filtered.citation_sha256 != snap1.citation_sha256
    assert snap_filtered.n_subjects == 1

    # 3. CLI commands `export-bids` and `snapshot`
    runner = CliRunner()
    r_bids = runner.invoke(
        cli_app,
        ["export-bids", str(gen.lakehouse_dir), "--output", str(tmp_path / "cli_bids")],
    )
    assert r_bids.exit_code == 0, r_bids.output
    assert json.loads(r_bids.output)["eeg_files"] == 4

    snap_file = tmp_path / "manifest.json"
    r_snap = runner.invoke(
        cli_app,
        ["snapshot", str(gen.lakehouse_dir), "--output", str(snap_file)],
    )
    assert r_snap.exit_code == 0, r_snap.output
    assert snap_file.exists()
    assert json.loads(r_snap.output)["citation_sha256"] == snap1.citation_sha256
