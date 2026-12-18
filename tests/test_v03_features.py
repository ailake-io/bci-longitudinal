"""Tests for v0.3.0: Temporal Forward-Chaining, Biomarkers, Multimodal DataLoader & EEGNet."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from bci_longitudinal import (
    BCILakehouse,
    BiomarkerExtractor,
    ClinicalFilter,
    EEGNet,
    LakehouseQueryEngine,
    SignalModality,
    SubjectStrictSplitter,
    TemporalForwardSplitter,
    TemporalLeakageError,
    assert_no_subject_leakage,
    assert_no_temporal_leakage,
    compute_brain_symmetry_index,
    compute_corticomuscular_coherence,
    compute_relative_bandpowers,
    create_dataloaders,
    create_multimodal_dataloaders,
    generate_synthetic_lakehouse,
    run_eegnet_benchmark,
)
from bci_longitudinal.api import create_app
from bci_longitudinal.cli import app as cli_app


@pytest.fixture(scope="module")
def multimodal_lakehouse(tmp_path_factory: pytest.TempPathFactory) -> BCILakehouse:
    root = tmp_path_factory.mktemp("bci_v03_mm")
    generate_synthetic_lakehouse(
        output_dir=root,
        n_subjects=6,
        sessions_per_subject=4,
        duration_sec=24.0,
        sampling_rate_hz=250.0,
        seed=99,
        include_multimodal=True,
    )
    return BCILakehouse(root)


def test_temporal_forward_splitter_and_leakage_guard(multimodal_lakehouse: BCILakehouse) -> None:
    engine = LakehouseQueryEngine(multimodal_lakehouse)
    win_idx = engine.build_window_index(window_sec=2.0, stride_sec=2.0)

    splitter = TemporalForwardSplitter(train_ratio=0.5, val_ratio=0.25, test_ratio=0.25)
    splits = splitter.split(win_idx)
    assert_no_temporal_leakage(splits)

    # Every subject appears in train, val, and test with strictly increasing session_index
    for sid in ["sub-001", "sub-002"]:
        max_tr = int(splits["train"].filter(pl.col("subject_id") == sid)["session_index"].max())
        min_va = int(splits["val"].filter(pl.col("subject_id") == sid)["session_index"].min())
        min_te = int(splits["test"].filter(pl.col("subject_id") == sid)["session_index"].min())
        assert max_tr < min_va < min_te

    # Forward-chaining expanding-window CV folds (4 sessions -> 3 folds)
    folds = splitter.forward_chaining_splits(win_idx, min_train_sessions=1)
    assert len(folds) == 3
    for idx, fold in enumerate(folds, start=1):
        assert int(fold["train"]["session_index"].max()) == idx
        assert int(fold["test"]["session_index"].min()) == idx + 1
        assert_no_temporal_leakage(fold, ordered_partitions=("train", "test"))

    # DataLoader integration with TemporalForwardSplitter (EEG modality)
    loaders = create_dataloaders(
        lakehouse=multimodal_lakehouse,
        window_sec=2.0,
        stride_sec=2.0,
        clinical_filter=ClinicalFilter(modalities=[SignalModality.EEG]),
        splitter=splitter,
        batch_size=8,
    )
    batch = next(iter(loaders["train"]))
    assert batch["signal"].shape[1:] == (8, 500)
    assert "session_index" in batch

    # Deliberate temporal leakage (session 3 in train, session 2 in test) must raise error
    leaked = {
        "train": pl.DataFrame({"subject_id": ["sub-001"], "session_index": [3]}),
        "test": pl.DataFrame({"subject_id": ["sub-001"], "session_index": [2]}),
    }
    with pytest.raises(TemporalLeakageError):
        assert_no_temporal_leakage(leaked, ordered_partitions=("train", "test"))


def test_biomarker_math_and_feature_store(multimodal_lakehouse: BCILakehouse) -> None:
    fs = 250.0
    t = np.arange(int(fs * 6), dtype=np.float64) / fs

    # Pure 10 Hz sine -> relative alpha/mu power should dominate
    alpha_sig = np.vstack([np.sin(2 * np.pi * 10.0 * t)] * 2)
    bp = compute_relative_bandpowers(alpha_sig, fs)
    assert bp["alpha_mu"] > 0.85

    # Brain Symmetry Index: identical L/R -> BSI == 0; asymmetric L/R -> BSI > 0.5
    sym_sig = np.vstack([alpha_sig[0], alpha_sig[0]])
    bsi_sym, n_pairs = compute_brain_symmetry_index(sym_sig, fs, ["C3", "C4"])
    assert n_pairs == 1
    assert bsi_sym is not None and bsi_sym < 1e-4

    asym_sig = np.vstack([alpha_sig[0] * 10.0, alpha_sig[0] * 0.5])
    bsi_asym, _ = compute_brain_symmetry_index(asym_sig, fs, ["C3", "C4"])
    assert bsi_asym is not None and bsi_asym > 0.8

    # Corticomuscular coherence on phase-locked 20 Hz EEG + rectified 20 Hz modulated sEMG
    eeg_20 = np.sin(2 * np.pi * 20.0 * t)[np.newaxis, :]
    t_emg = np.arange(int(1000.0 * 6), dtype=np.float64) / 1000.0
    emg_20 = (np.sin(2 * np.pi * 10.0 * t_emg))[np.newaxis, :]  # |sin(10Hz)| has strong 20Hz
    cmc = compute_corticomuscular_coherence(eeg_20, 250.0, emg_20, 1000.0)
    assert cmc is not None and cmc > 0.5

    # Materialize biomarkers into Lakehouse Feature Store and correlate with clinical scales
    extractor = BiomarkerExtractor()
    records = extractor.materialize_biomarkers(multimodal_lakehouse)
    assert len(records) == 24
    assert all(r.bsi_1_30hz is not None for r in records)
    assert all(r.erd_mu_pct is not None for r in records)
    assert all(r.cmc_beta_max is not None for r in records)
    # Synthetic motor-imagery sessions attenuate alpha during MI trials -> negative ERD
    assert float(np.mean([r.erd_mu_pct for r in records if r.erd_mu_pct is not None])) < 0.0

    joined, corrs = extractor.correlate_with_clinical_scales(multimodal_lakehouse)
    assert joined.height == 24
    assert len(corrs) > 0

    # FastAPI /biomarkers endpoint
    client = TestClient(create_app(multimodal_lakehouse.root_dir))
    resp = client.get("/biomarkers", params={"include_correlations": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 24
    assert "clinical_correlations" in body


def test_multimodal_synchronized_dataloaders(multimodal_lakehouse: BCILakehouse) -> None:
    modalities = [SignalModality.EEG, SignalModality.SEMG, SignalModality.VR_POSE]

    # Cross-subject strict multimodal DataLoaders
    mm_loaders = create_multimodal_dataloaders(
        lakehouse=multimodal_lakehouse,
        modalities=modalities,
        window_sec=2.0,
        stride_sec=2.0,
        splitter=SubjectStrictSplitter(train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, seed=7),
        batch_size=8,
        normalize="zscore",
    )
    seen: dict[str, set[str]] = {}
    for split_name, loader in mm_loaders.items():
        batch = next(iter(loader))
        sigs = batch["signals"]
        assert sigs["EEG"].shape[1:] == (8, 500)
        assert sigs["sEMG"].shape[1:] == (4, 2000)
        assert sigs["VR_POSE"].shape[1:] == (6, 100)
        seen[split_name] = set(batch["subject_id"])
    assert_no_subject_leakage(seen)

    # Within-subject temporal forward multimodal DataLoaders
    mm_temp = create_multimodal_dataloaders(
        lakehouse=multimodal_lakehouse,
        modalities=modalities,
        window_sec=2.0,
        event_labels=["MI_LEFT_HAND", "MI_RIGHT_HAND", "REST"],
        splitter=TemporalForwardSplitter(train_ratio=0.5, val_ratio=0.25, test_ratio=0.25),
        batch_size=4,
    )
    t_batch = next(iter(mm_temp["test"]))
    assert t_batch["signals"]["EEG"].shape[1:] == (8, 500)
    assert t_batch["signals"]["sEMG"].shape[1:] == (4, 2000)


def test_eegnet_architecture_and_benchmarks(multimodal_lakehouse: BCILakehouse) -> None:
    net = EEGNet(n_channels=8, n_samples=500, n_classes=4)
    out = net(torch.randn(3, 8, 500))
    assert out.shape == (3, 4)

    res_sub = run_eegnet_benchmark(
        lakehouse=multimodal_lakehouse,
        split_mode="subject_strict",
        epochs=3,
        batch_size=8,
        seed=42,
    )
    assert res_sub.n_train_windows > 0
    assert res_sub.n_test_windows > 0
    assert 0.0 <= res_sub.test_accuracy <= 1.0
    assert 0.0 <= res_sub.test_macro_f1 <= 1.0

    res_temp = run_eegnet_benchmark(
        lakehouse=multimodal_lakehouse,
        split_mode="temporal_forward",
        epochs=3,
        batch_size=8,
        seed=42,
    )
    assert res_temp.split_mode == "temporal_forward"
    assert len(res_temp.per_session_test_accuracy) > 0


def test_v03_cli_commands(tmp_path: Path) -> None:
    runner = CliRunner()
    lake_dir = tmp_path / "cli_v03"

    r_demo = runner.invoke(
        cli_app,
        [
            "demo",
            "--output",
            str(lake_dir),
            "--subjects",
            "4",
            "--sessions-per-subject",
            "3",
            "--duration-sec",
            "18",
            "--multimodal",
        ],
    )
    assert r_demo.exit_code == 0, r_demo.output

    r_bio = runner.invoke(cli_app, ["biomarkers", str(lake_dir)])
    assert r_bio.exit_code == 0, r_bio.output
    bio_json = json.loads(r_bio.output)
    assert bio_json["n_materialized"] == 12

    r_bench = runner.invoke(
        cli_app,
        [
            "benchmark",
            str(lake_dir),
            "--split-mode",
            "temporal_forward",
            "--epochs",
            "2",
        ],
    )
    assert r_bench.exit_code == 0, r_bench.output
    bench_json = json.loads(r_bench.output)
    assert bench_json["split_mode"] == "temporal_forward"
    assert bench_json["n_test_windows"] > 0
