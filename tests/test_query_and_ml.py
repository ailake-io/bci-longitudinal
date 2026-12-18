"""Tests for DuckDB/Polars longitudinal queries, subject-strict splits, and PyTorch DataLoader."""

from __future__ import annotations

import polars as pl
import pytest
import torch

from bci_longitudinal import (
    BCILakehouse,
    ClinicalFilter,
    DataLeakageError,
    Etiology,
    LakehouseQueryEngine,
    PreprocessingConfig,
    SpatialReference,
    SubjectStrictSplitter,
    assert_no_subject_leakage,
    create_dataloaders,
    generate_synthetic_lakehouse,
)


@pytest.fixture(scope="module")
def demo_lakehouse(tmp_path_factory: pytest.TempPathFactory) -> BCILakehouse:
    root = tmp_path_factory.mktemp("bci_ml_lake")
    generate_synthetic_lakehouse(
        output_dir=root,
        n_subjects=6,
        sessions_per_subject=3,
        duration_sec=24.0,
        sampling_rate_hz=250.0,
        seed=123,
    )
    lake = BCILakehouse(root)
    lake.materialize_derived_all(
        PreprocessingConfig(
            pipeline_name="mu_beta_car",
            bandpass_low_hz=8.0,
            bandpass_high_hz=30.0,
            notch_hz=60.0,
            spatial_reference=SpatialReference.CAR,
        )
    )
    return lake


def test_longitudinal_clinical_join_and_filtering(demo_lakehouse: BCILakehouse) -> None:
    engine = LakehouseQueryEngine(demo_lakehouse)

    all_streams = engine.query_longitudinal_streams()
    assert all_streams.height == 18
    assert all_streams["assessment_id"].null_count() == 0

    sci_filtered = engine.query_longitudinal_streams(
        clinical_filter=ClinicalFilter(
            etiologies=[Etiology.SCI_TRAUMATIC],
            min_asia_motor_lems=10,
        )
    )
    assert sci_filtered.height > 0
    assert set(sci_filtered["etiology"].unique().to_list()) == {"SCI_TRAUMATIC"}
    assert int(sci_filtered["asia_motor_lems"].min()) >= 10

    stroke_filtered = engine.query_longitudinal_streams(
        clinical_filter=ClinicalFilter(
            etiologies=[Etiology.STROKE_ISCHEMIC],
            min_fugl_meyer_ue=20,
        )
    )
    assert stroke_filtered.height > 0
    assert int(stroke_filtered["fugl_meyer_ue"].min()) >= 20

    # Trajectory ordering check
    traj = engine.query_subject_trajectories(subject_id="sub-001")
    assert traj.height == 3
    assert traj["assessment_date"].is_sorted()


def test_subject_strict_splitter_prevents_leakage(demo_lakehouse: BCILakehouse) -> None:
    engine = LakehouseQueryEngine(demo_lakehouse)
    win_idx = engine.build_window_index(window_sec=2.0, stride_sec=2.0)

    splitter = SubjectStrictSplitter(
        train_ratio=0.5,
        val_ratio=0.25,
        test_ratio=0.25,
        seed=42,
        stratify_col="etiology",
    )
    splits = splitter.split(win_idx)
    assert_no_subject_leakage(splits)

    train_subs = set(splits["train"]["subject_id"].unique().to_list())
    val_subs = set(splits["val"]["subject_id"].unique().to_list())
    test_subs = set(splits["test"]["subject_id"].unique().to_list())
    assert train_subs and val_subs and test_subs
    assert train_subs.isdisjoint(val_subs)
    assert train_subs.isdisjoint(test_subs)
    assert val_subs.isdisjoint(test_subs)
    assert len(train_subs | val_subs | test_subs) == 6

    # Group K-Fold and LOSO checks
    kfolds = splitter.kfold_splits(win_idx, n_splits=3)
    assert len(kfolds) == 3
    for fold in kfolds:
        assert_no_subject_leakage(fold)

    loso = splitter.loso_splits(win_idx)
    assert len(loso) == 6
    for fold in loso:
        assert fold["test"]["subject_id"].n_unique() == 1
        assert_no_subject_leakage(fold)

    # Deliberate leakage must raise DataLeakageError
    leaked = {
        "train": pl.DataFrame({"subject_id": ["sub-001", "sub-002"]}),
        "test": pl.DataFrame({"subject_id": ["sub-002", "sub-003"]}),
    }
    with pytest.raises(DataLeakageError):
        assert_no_subject_leakage(leaked)


def test_pytorch_dataloaders_sliding_and_event_anchored(demo_lakehouse: BCILakehouse) -> None:
    # 1. Sliding windows over derived pipeline filtered by clinical scale
    loaders = create_dataloaders(
        lakehouse=demo_lakehouse,
        window_sec=2.0,
        stride_sec=2.0,
        derived_pipeline="mu_beta_car",
        splitter=SubjectStrictSplitter(train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, seed=9),
        batch_size=8,
        normalize="zscore",
    )

    seen_by_split: dict[str, set[str]] = {}
    for split_name, loader in loaders.items():
        subs: set[str] = set()
        for batch in loader:
            x = batch["signal"]
            assert isinstance(x, torch.Tensor)
            assert x.dtype == torch.float32
            assert x.ndim == 3
            assert x.shape[1:] == (8, 500)
            subs.update(batch["subject_id"])
        seen_by_split[split_name] = subs

    assert_no_subject_leakage(seen_by_split)

    # 2. Event-anchored motor-imagery epochs
    mi_loaders = create_dataloaders(
        lakehouse=demo_lakehouse,
        window_sec=2.5,
        event_labels=["MI_LEFT_HAND", "MI_RIGHT_HAND", "GAIT_IMAGERY", "REST"],
        splitter=SubjectStrictSplitter(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42),
        batch_size=4,
    )
    batch = next(iter(mi_loaders["train"]))
    assert batch["signal"].shape[1:] == (8, 625)
    expected_labels = {"MI_LEFT_HAND", "MI_RIGHT_HAND", "GAIT_IMAGERY", "REST"}
    assert all(lbl in expected_labels for lbl in batch["event_label"])
    assert (batch["label_idx"] >= 0).all()
