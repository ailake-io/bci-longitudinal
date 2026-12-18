"""Integration tests for EDF+ ingestion, Zarr v3 sharding, and Lineage Feature Store."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bci_longitudinal import (
    BCILakehouse,
    PreprocessingConfig,
    SignalModality,
    SpatialReference,
    generate_synthetic_lakehouse,
)


def test_synthetic_ingestion_zarr_v3_and_lineage(tmp_path: Path) -> None:
    res = generate_synthetic_lakehouse(
        output_dir=tmp_path / "lake",
        n_subjects=4,
        sessions_per_subject=3,
        duration_sec=20.0,
        sampling_rate_hz=250.0,
        seed=7,
    )

    assert res.n_subjects == 4
    assert res.n_assessments == 12
    assert res.n_sessions == 12
    assert res.n_streams == 12
    assert res.n_events > 0
    assert res.n_interventions == 24

    lake = BCILakehouse(res.lakehouse_dir)
    summary = lake.summary()
    assert summary["counts"]["subjects"] == 4
    assert summary["counts"]["recording_streams"] == 12
    assert "WANR-2026" in summary["cohorts"]
    assert "STROKE-BCI-2026" in summary["cohorts"]

    # Verify Zarr v3 array sharding, attributes, and partial window slicing
    first_stream = lake.load_table("recording_streams").to_dicts()[0]
    zarr_arr = lake.signals_store.open_array(first_stream["zarr_path"])
    assert zarr_arr.shape == (8, 5000)
    assert zarr_arr.shards is not None
    assert zarr_arr.attrs["bids"]["SamplingFrequency"] == 250.0

    win = lake.read_signal_window(first_stream["zarr_path"], start_sample=500, end_sample=1000)
    assert win.shape == (8, 500)
    assert win.dtype == np.float32

    # Materialize derived lineage (bandpass 8-30 Hz + notch 60 Hz + CAR + resample 125 Hz)
    cfg = PreprocessingConfig(
        pipeline_name="mu_beta_car_125",
        pipeline_version="1.0.0",
        bandpass_low_hz=8.0,
        bandpass_high_hz=30.0,
        notch_hz=60.0,
        target_sampling_rate_hz=125.0,
        spatial_reference=SpatialReference.CAR,
    )
    derived_list = lake.materialize_derived_all(cfg, modality=SignalModality.EEG)
    assert len(derived_list) == 12

    first_drv = derived_list[0]
    assert first_drv.sampling_rate_hz == 125.0
    assert first_drv.n_samples == 2500

    # CAR across channels should have near-zero mean across axis=0
    drv_data = lake.derived_store.read_full(first_drv.zarr_path)
    assert drv_data.shape == (8, 2500)
    assert float(np.abs(drv_data.mean(axis=0)).max()) < 1e-3

    # Idempotency: re-running materialize_derived reuses the same config_hash without duplicates
    drv_again = lake.materialize_derived(first_stream["stream_id"], cfg)
    assert drv_again.config_hash == first_drv.config_hash
    assert lake.load_table("derived_datasets").height == 12
