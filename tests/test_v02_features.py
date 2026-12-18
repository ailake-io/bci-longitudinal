"""Tests for v0.2.0 features: XDF (LSL), MNE bridge, Signal QC, LGPD de-id, and PhysioNet."""

from __future__ import annotations

import json
import urllib.error
from datetime import date, time
from pathlib import Path

import edfio
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from bci_longitudinal import (
    BCILakehouse,
    BiologicalSex,
    Etiology,
    PreprocessingConfig,
    QCThresholds,
    SignalQCEngine,
    SpatialReference,
    Subject,
    SubjectStrictSplitter,
    assert_no_subject_leakage,
    compute_subject_date_shift_days,
    create_dataloaders,
    deidentify_edf,
    fetch_physionet_eegmmi,
    generate_synthetic_lakehouse,
    ingest_xdf_recording,
    pseudonymize_subject_id,
    to_mne_epochs,
    to_mne_raw,
    write_synthetic_xdf,
)
from bci_longitudinal.api import create_app
from bci_longitudinal.cli import app as cli_app
from bci_longitudinal.ingestion.physionet import (
    map_physionet_annotation,
    normalize_physionet_channel_name,
)


def test_xdf_lsl_multimodal_ingestion(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    eeg = rng.normal(0.0, 15.0, size=(4, 2500)).astype(np.float32)  # 10s @ 250 Hz
    xdf_file = write_synthetic_xdf(
        output_path=tmp_path / "session_vr_fes.xdf",
        eeg_data=eeg,
        eeg_fs=250.0,
        channel_names=["C3", "Cz", "C4", "Pz"],
        markers=[
            (1.5, "VR_SCENE_START"),
            (3.0, "MI_LEFT_HAND"),
            (6.5, "FES_PULSE_ON"),
        ],
    )

    lake = BCILakehouse(tmp_path / "xdf_lake")
    lake.upsert_subjects(
        [
            Subject(
                subject_id="sub-xdf01",
                cohort="WANR-LSL",
                site_id="BR-SP-01",
                sex=BiologicalSex.M,
                etiology=Etiology.SCI_TRAUMATIC,
                enrollment_date=date(2026, 2, 1),
            )
        ]
    )

    res = ingest_xdf_recording(
        lakehouse=lake,
        xdf_path=xdf_file,
        subject_id="sub-xdf01",
        session_id="ses-xdf01",
    )

    assert len(res.streams) == 1
    assert res.streams[0].n_channels == 4
    assert res.streams[0].n_samples == 2500
    assert res.streams[0].channel_names == ["C3", "Cz", "C4", "Pz"]
    assert res.n_events_ingested == 3

    events_df = lake.load_table("event_markers")
    labels = set(events_df["label"].to_list())
    assert labels == {"VR_SCENE_START", "MI_LEFT_HAND", "FES_PULSE_ON"}
    domains = set(events_df["domain"].to_list())
    assert {"VR", "FES", "CLINICAL_CUE"}.issubset(domains)


def test_mne_bridge_raw_and_epochs(tmp_path: Path) -> None:
    gen = generate_synthetic_lakehouse(
        output_dir=tmp_path / "mne_lake",
        n_subjects=2,
        sessions_per_subject=1,
        duration_sec=20.0,
        sampling_rate_hz=250.0,
        seed=17,
    )
    lake = BCILakehouse(gen.lakehouse_dir)
    stream_id = lake.load_table("recording_streams")["stream_id"][0]

    raw = to_mne_raw(lake, stream_id=stream_id)
    assert raw.info["sfreq"] == 250.0
    assert len(raw.ch_names) == 8
    assert len(raw.annotations) > 0
    # Raw signals were stored in uV (~20 uV), so MNE Volts scale should be ~1e-5 V
    assert float(np.max(np.abs(raw.get_data()))) < 1e-2

    epochs = to_mne_epochs(
        lake,
        stream_id=stream_id,
        event_labels=["MI_LEFT_HAND", "MI_RIGHT_HAND", "GAIT_IMAGERY", "REST"],
        tmin=0.0,
        tmax=2.0,
    )
    assert len(epochs) >= 2
    assert epochs.get_data().shape[1] == 8

    # Also test derived lineage conversion
    lake.materialize_derived(
        stream_id,
        PreprocessingConfig(
            pipeline_name="mu_car",
            bandpass_low_hz=8.0,
            bandpass_high_hz=30.0,
            spatial_reference=SpatialReference.CAR,
        ),
    )
    raw_drv = to_mne_raw(lake, stream_id=stream_id, derived_pipeline="mu_car")
    assert raw_drv.info["sfreq"] == 250.0


def test_signal_qc_engine_and_dataloader_filtering(tmp_path: Path) -> None:
    gen = generate_synthetic_lakehouse(
        output_dir=tmp_path / "qc_lake",
        n_subjects=4,
        sessions_per_subject=1,
        duration_sec=16.0,
        sampling_rate_hz=250.0,
        seed=21,
    )
    lake = BCILakehouse(gen.lakehouse_dir)

    # Inject a flatline channel and a massive FES/motion artifact into the first stream
    streams_df = lake.load_table("recording_streams")
    target_row = streams_df.to_dicts()[0]
    raw_arr = lake.signals_store.read_full(target_row["zarr_path"])
    corrupted = raw_arr.copy()
    corrupted[0, :] = 0.0  # flatline channel Fp1
    corrupted[1, 0:500] = 900.0  # saturation spike on Fp2 in first 2 seconds
    corrupted[2, 0:500] = 950.0  # saturation spike on C3 in first 2 seconds
    corrupted[3, 0:500] = 920.0  # saturation spike on Cz in first 2 seconds (4/8 bad in window 0)
    lake.signals_store.write_signal(
        zarr_path=target_row["zarr_path"],
        data=corrupted,
        sampling_rate_hz=250.0,
        overwrite=True,
    )

    qc = SignalQCEngine(thresholds=QCThresholds(max_abs_amplitude_uv=400.0))
    rep = qc.evaluate_stream(lake, target_row["stream_id"])
    assert not rep.qc_passed
    assert "Fp1" in rep.bad_channels
    assert "Fp2" in rep.bad_channels

    # HTML export & FastAPI QC endpoint
    html_path = qc.export_report_html([rep], tmp_path / "qc_report.html")
    assert html_path.exists()
    assert "FAIL" in html_path.read_text(encoding="utf-8")

    client = TestClient(create_app(gen.lakehouse_dir))
    r_qc = client.get(f"/streams/{target_row['stream_id']}/qc")
    assert r_qc.status_code == 200
    assert r_qc.json()["qc_passed"] is False

    # DataLoader with qc_filter=True drops the corrupted window(s)
    unfiltered = create_dataloaders(
        lakehouse=lake,
        window_sec=2.0,
        stride_sec=2.0,
        splitter=SubjectStrictSplitter(train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, seed=1),
        batch_size=4,
        qc_filter=False,
    )
    filtered = create_dataloaders(
        lakehouse=lake,
        window_sec=2.0,
        stride_sec=2.0,
        splitter=SubjectStrictSplitter(train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, seed=1),
        batch_size=4,
        qc_filter=True,
        qc_thresholds=QCThresholds(max_abs_amplitude_uv=400.0),
    )
    total_unfiltered = sum(len(ld.dataset) for ld in unfiltered.values())  # type: ignore[arg-type]
    total_filtered = sum(len(ld.dataset) for ld in filtered.values())  # type: ignore[arg-type]
    assert total_filtered < total_unfiltered


def test_lgpd_hipaa_edf_deidentification(tmp_path: Path) -> None:
    rng = np.random.default_rng(33)
    samples = rng.normal(0.0, 20.0, size=(2, 1000))
    sigs = [
        edfio.EdfSignal(samples[0], 250.0, label="C3", physical_dimension="uV"),
        edfio.EdfSignal(samples[1], 250.0, label="C4", physical_dimension="uV"),
    ]
    pii_edf = edfio.Edf(
        signals=sigs,
        patient=edfio.Patient(
            code="CPF-12345678900",
            sex="M",
            birthdate=date(1985, 4, 20),
            name="Joao_Silva",
        ),
        recording=edfio.Recording(
            startdate=date(2026, 3, 15),
            hospital_administration_code="HOSP-SP-999",
            investigator_technician_code="Dr_House",
            equipment_code="g.HIamp",
        ),
        starttime=time(9, 30, 0),
        annotations=[edfio.EdfAnnotation(onset=1.0, duration=2.0, text="MI_LEFT_HAND")],
    )
    raw_path = tmp_path / "patient_pii.edf"
    clean_path = tmp_path / "patient_clean.edf"
    pii_edf.write(raw_path)

    salt = "super-secret-lab-salt-2026"
    pseudo = pseudonymize_subject_id("CPF-12345678900", salt=salt)
    assert pseudo.startswith("sub-")
    assert pseudo == pseudonymize_subject_id("CPF-12345678900", salt=salt)

    shift = compute_subject_date_shift_days(pseudo, salt=salt)
    assert -365 <= shift <= -30

    receipt = deidentify_edf(raw_path, clean_path, salt=salt)
    assert receipt.pseudonym == pseudo
    assert receipt.date_shift_days == shift
    assert receipt.original_startdate == date(2026, 3, 15)
    assert receipt.shifted_startdate is not None
    assert (receipt.shifted_startdate - receipt.original_startdate).days == shift

    reloaded = edfio.read_edf(clean_path)
    assert reloaded.patient.name == "X"
    assert reloaded.patient.code == pseudo
    with pytest.raises(edfio.AnonymizedDateError):
        _ = reloaded.patient.birthdate
    assert reloaded.recording.hospital_administration_code == "X"
    assert reloaded.recording.investigator_technician_code == "X"
    assert reloaded.recording.equipment_code == "g.HIamp"
    assert len(reloaded.annotations) == 1
    assert reloaded.annotations[0].text == "MI_LEFT_HAND"
    assert np.allclose(reloaded.signals[0].data, edfio.read_edf(raw_path).signals[0].data)


def test_physionet_channel_and_annotation_helpers() -> None:
    assert normalize_physionet_channel_name("Fc5.") == "FC5"
    assert normalize_physionet_channel_name("Cz..") == "Cz"
    assert normalize_physionet_channel_name("Fp1.") == "Fp1"
    assert map_physionet_annotation(4, "T0") == "REST"
    assert map_physionet_annotation(4, "T1") == "MI_LEFT_HAND"
    assert map_physionet_annotation(4, "T2") == "MI_RIGHT_HAND"
    assert map_physionet_annotation(6, "T2") == "MI_BOTH_FEET"


def test_physionet_real_human_eeg_end_to_end(tmp_path: Path) -> None:
    """Downloads 2 genuine 64-ch human EDF+ recordings from PhysioNet EEGMMI v1.0.0."""
    try:
        res = fetch_physionet_eegmmi(
            output_dir=tmp_path / "physionet_lake",
            subjects=[1, 2],
            runs=[4],
            simulate_longitudinal_clinical=True,
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        pytest.skip(f"PhysioNet unreachable in current network environment: {exc}")

    assert res.n_streams == 2
    assert res.n_events > 20
    assert res.n_assessments == 2

    lake = BCILakehouse(res.lakehouse_dir)
    streams_df = lake.load_table("recording_streams")
    assert streams_df["n_channels"].to_list() == [64, 64]
    assert streams_df["sampling_rate_hz"].to_list() == [160.0, 160.0]

    first_stream_id = streams_df["stream_id"][0]
    assert "C3" in streams_df["channel_names"][0]
    assert "Cz" in streams_df["channel_names"][0]

    # Verify MNE-Python bridge works cleanly on real 64-channel human PhysioNet EEG
    raw = to_mne_raw(lake, stream_id=first_stream_id)
    assert raw.info["sfreq"] == 160.0
    assert len(raw.ch_names) == 64

    epochs = to_mne_epochs(
        lake,
        stream_id=first_stream_id,
        event_labels=["MI_LEFT_HAND", "MI_RIGHT_HAND"],
        tmin=0.0,
        tmax=2.0,
    )
    assert len(epochs) >= 10
    assert epochs.get_data().shape[1] == 64

    # Verify Signal QC & subject-strict PyTorch DataLoader on real human EEG
    qc_reports = SignalQCEngine().evaluate_all_streams(lake)
    assert len(qc_reports) == 2

    loaders = create_dataloaders(
        lakehouse=lake,
        window_sec=2.0,
        event_labels=["MI_LEFT_HAND", "MI_RIGHT_HAND", "REST"],
        splitter=SubjectStrictSplitter(train_ratio=0.5, val_ratio=0.0, test_ratio=0.5, seed=42),
        batch_size=4,
        normalize="zscore",
        qc_filter=True,
    )
    train_batch = next(iter(loaders["train"]))
    test_batch = next(iter(loaders["test"]))
    assert isinstance(train_batch["signal"], torch.Tensor)
    assert train_batch["signal"].shape[1:] == (64, 320)
    assert_no_subject_leakage(
        {"train": set(train_batch["subject_id"]), "test": set(test_batch["subject_id"])}
    )


def test_v02_cli_commands(tmp_path: Path) -> None:
    runner = CliRunner()
    lake_dir = tmp_path / "cli_v02"

    # Create demo lake and test `bci-lake qc`
    r_demo = runner.invoke(
        cli_app,
        ["demo", "--output", str(lake_dir), "--subjects", "2", "--sessions-per-subject", "1"],
    )
    assert r_demo.exit_code == 0, r_demo.output

    html_out = tmp_path / "qc.html"
    r_qc = runner.invoke(cli_app, ["qc", str(lake_dir), "--html-out", str(html_out)])
    assert r_qc.exit_code == 0, r_qc.output
    qc_rows = json.loads(r_qc.output)
    assert len(qc_rows) == 2
    assert html_out.exists()

    # Test `bci-lake deidentify-edf`
    raw_edf = next((lake_dir / "_raw_sources" / "edf").glob("*.edf"))
    clean_edf = tmp_path / "clean.edf"
    r_deid = runner.invoke(
        cli_app,
        ["deidentify-edf", "--input", str(raw_edf), "--output", str(clean_edf), "--salt", "abc"],
    )
    assert r_deid.exit_code == 0, r_deid.output
    assert clean_edf.exists()

    # Test `bci-lake ingest-xdf`
    xdf_path = write_synthetic_xdf(
        tmp_path / "cli.xdf",
        eeg_data=np.zeros((4, 1000), dtype=np.float32),
    )
    r_xdf = runner.invoke(
        cli_app,
        [
            "ingest-xdf",
            "--lakehouse",
            str(lake_dir),
            "--xdf",
            str(xdf_path),
            "--subject-id",
            "sub-001",
            "--session-id",
            "ses-xdf99",
        ],
    )
    assert r_xdf.exit_code == 0, r_xdf.output
    assert json.loads(r_xdf.output)["events_ingested"] == 3
