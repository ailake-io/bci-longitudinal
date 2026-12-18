"""Reproducible longitudinal BCI benchmark: Biomarkers + EEGNet (Subject-Strict & Forward-Chaining).

Usage:
    uv run python examples/benchmark_eegnet_longitudinal.py
"""

from __future__ import annotations

import json
from pathlib import Path

from bci_longitudinal import (
    BCILakehouse,
    BiomarkerExtractor,
    PreprocessingConfig,
    SignalModality,
    SpatialReference,
    TemporalForwardSplitter,
    create_multimodal_dataloaders,
    generate_synthetic_lakehouse,
    run_eegnet_benchmark,
)


def main() -> None:
    lake_dir = Path("./data/example_v03_lakehouse")
    print(f"1. Generating multimodal longitudinal Lakehouse at {lake_dir}...")
    generate_synthetic_lakehouse(
        output_dir=lake_dir,
        n_subjects=6,
        sessions_per_subject=4,
        duration_sec=24.0,
        sampling_rate_hz=250.0,
        seed=42,
        include_multimodal=True,
    )
    lake = BCILakehouse(lake_dir)

    print("2. Materializing versioned Mu/Beta CAR lineage in derived.zarr...")
    lake.materialize_derived_all(
        PreprocessingConfig(
            pipeline_name="mu_beta_car",
            bandpass_low_hz=8.0,
            bandpass_high_hz=30.0,
            notch_hz=60.0,
            spatial_reference=SpatialReference.CAR,
        )
    )

    print("3. Extracting longitudinal neurophysiological biomarkers (Bandpower, ERD, BSI, CMC)...")
    extractor = BiomarkerExtractor()
    bio_records = extractor.materialize_biomarkers(lake, derived_pipeline="mu_beta_car")
    _joined, correlations = extractor.correlate_with_clinical_scales(
        lake, derived_pipeline="mu_beta_car"
    )
    print(f"   Materialized {len(bio_records)} biomarker vectors.")
    print(
        "   Top biomarker <-> clinical scale correlations:",
        json.dumps(correlations[:4], indent=2),
    )

    print("4. Demonstrating synchronized multimodal DataLoader (EEG + sEMG + VR_POSE)...")
    mm_loaders = create_multimodal_dataloaders(
        lakehouse=lake,
        modalities=[SignalModality.EEG, SignalModality.SEMG, SignalModality.VR_POSE],
        window_sec=2.0,
        stride_sec=2.0,
        splitter=TemporalForwardSplitter(train_ratio=0.5, val_ratio=0.25, test_ratio=0.25),
        batch_size=8,
    )
    mm_batch = next(iter(mm_loaders["train"]))
    print(
        "   Multimodal batch shapes:",
        {k: tuple(v.shape) for k, v in mm_batch["signals"].items()},
    )

    print("5. Running reproducible EEGNet benchmark (Subject-Strict & Temporal Forward)...")
    res_cross = run_eegnet_benchmark(
        lakehouse=lake,
        derived_pipeline="mu_beta_car",
        split_mode="subject_strict",
        epochs=6,
    )
    res_temp = run_eegnet_benchmark(
        lakehouse=lake,
        derived_pipeline="mu_beta_car",
        split_mode="temporal_forward",
        epochs=6,
    )
    print("   Subject-Strict EEGNet:", res_cross.model_dump_json(indent=2))
    print("   Temporal-Forward EEGNet:", res_temp.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
