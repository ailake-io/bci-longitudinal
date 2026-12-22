---
title: 'bci-longitudinal: An Open Longitudinal Schema and Lightweight Lakehouse Engine for Clinical Brain-Computer Interface Neurorehabilitation'
tags:
  - Python
  - brain-computer interface
  - neurorehabilitation
  - electroencephalography
  - zarr
  - lakehouse
  - machine learning
authors:
  - name: Thiago Lange
    affiliation: 1
affiliations:
  - name: AILake Open-Source Initiative (ailake-io)
    index: 1
date: 21 December 2026
bibliography: paper.bib
---

# Summary

Clinical Brain-Computer Interface (BCI) neurorehabilitation protocols—such as long-term spinal cord injury walking rehabilitation [@nicolelis2026wanr] and post-stroke upper-limb recovery trials—collect high-frequency electrophysiology (EEG, sEMG), virtual reality (VR) and functional electrical stimulation (FES) telemetry, and serial neurological assessments over 5 to 9 months per patient. Existing neuroimaging standards such as EDF/BDF, BIDS-EEG [@pernet2019bids], and NWB [@rubel2022nwb] excel at archiving isolated recording sessions, yet leave researchers struggling with temporal fragmentation, high-latency window loading, inconsistent preprocessing lineage, and subject-level or temporal data leakage in machine learning (ML) pipelines.

`bci-longitudinal` is an open-source Python specification and lightweight four-layer Lakehouse engine built on **Zarr v3** (sharded Blosc2/Zstd arrays), **Apache Parquet**, **DuckDB/Polars**, **Pydantic v2**, and **PyTorch**. It unifies immutable raw signals, synchronized multimodal events/interventions, longitudinal clinical scales (WISCI-II, ASIA/ISNCSCI, Fugl-Meyer, NIHSS, Modified Barthel Index, and mRS), automated signal quality control, neurophysiological biomarker extraction, and leakage-free ML evaluation into a single reproducible toolkit.

# Statement of Need

Longitudinal BCI clinical studies present four coupled data engineering challenges rarely addressed simultaneously by existing tools:

1. **Temporal fragmentation between electrophysiology and clinical recovery:** Correlating dozens of multi-channel EEG/sEMG sessions per patient with periodic clinical scales requires dynamic temporal alignment (*ASOF* / nearest-assessment joins) rather than flat session files.
2. **Inefficient random window I/O:** Training neural or Riemannian decoders on short $N$-second windows across hundreds of monolithic EDF files creates severe I/O and memory bottlenecks.
3. **Silent data leakage in ML benchmarks:** Without first-class `subject_id` and chronological `session_index` governance, trial-level random splits leak subject identity or future neuroplasticity states into training folds, inflating reported decoding accuracy.
4. **Cross-laboratory reproducibility and privacy:** Clinical deployment requires auditable preprocessing lineage (bandpass, notch, spatial referencing), deterministic dataset citation snapshots, BIDS-EEG interoperability, and LGPD/HIPAA-compliant header de-identification with interval-preserving date shifting.

# Architecture and Key Capabilities

`bci-longitudinal` organizes longitudinal cohorts into four cleanly separated layers accessible locally or over cloud object storage (`s3://`, `gs://`, `memory://` via `fsspec`):

- **Layer 1 — Immutable Raw Signals (`signals.zarr`):** Multi-channel arrays `(n_channels, n_samples)` stored in Zarr v3 with `ShardingCodec` and `BloscCodec` (Zstd + bitshuffle), a thread-safe LRU array-handle cache, and optional CF/NetCDF-style per-channel affine `int16` quantization (`< 0.02 µV` max error).
- **Layer 2 — Synchronized Events & Interventions (`tables/event_markers.parquet`, `intervention_params.parquet`):** Ingests EDF/EDF+/BDF annotations and Lab Streaming Layer (`.xdf`) multimodal streams (EEG, sEMG, VR pose, FES/exoskeleton parameters).
- **Layer 3 — Relational Clinical Metadata (`tables/*.parquet` + DuckDB + PostgreSQL/SQLite sync):** Validated Pydantic v2 contracts (`schemas/schema.yaml`) with automatic backward-compatible schema evolution, DuckDB nearest-assessment joins, and idempotent SQL synchronization.
- **Layer 4 — Preprocessing Lineage & Biomarkers Feature Store (`derived.zarr`, `tables/biomarker_features.parquet`):** Deterministic `config_hash` lineage for filtering/referencing/resampling, automated Signal QC (`SignalQCEngine`), and neurophysiological biomarkers (`BiomarkerExtractor`: relative Welch bandpowers, motor-cortex ERD/ERS, revised Brain Symmetry Index [@vanputten2007bsi], and beta-band EEG–sEMG corticomuscular coherence).

For machine learning and clinical workflows, the package provides:

- **Leakage-free splitting & multimodal PyTorch DataLoaders:** `SubjectStrictSplitter` (stratified holdout, Group K-Fold, LOSO), `TemporalForwardSplitter` (chronological holdout and expanding-window forward-chaining), runtime leakage assertions (`DataLeakageError`, `TemporalLeakageError`), and `MultimodalWindowDataset` aligning heterogeneous sampling rates (e.g., 250 Hz EEG + 1000 Hz sEMG + 50 Hz VR).
- **Domain adaptation & BCI decoders:** Unsupervised per-session Euclidean Alignment [@he2020ea], One-vs-Rest CSP + Shrinkage LDA, vectorized Affine-Invariant Riemannian MDM and Tangent Space classifiers, and compact PyTorch EEGNet [@lawhern2018eegnet].
- **Interoperability, Privacy, and Clinical UI:** Native MNE-Python bridge (`to_mne_raw`, `to_mne_epochs`), OpenNeuro-ready BIDS-EEG 1.9.0 exporter, LGPD/HIPAA EDF de-identification with HMAC-SHA256 pseudonymization and deterministic date shifting, deterministic SHA-256 dataset snapshots, and a zero-dependency interactive Clinical Dashboard (`/dashboard`) served by FastAPI and Docker Compose.

# Empirical Validation on Real Human and Clinical Datasets

We benchmarked `bci-longitudinal` end-to-end on two open-access human EEG cohorts: **PhysioNet EEGMMI v1.0.0** [@schalk2004bci2000] (10 healthy subjects, 30 runs, 64 ch @ 160 Hz) and **Liu et al. (2024)** [@liu2024stroke] (50 acute stroke patients, 30 ch @ 500 Hz, 4,000 trials, with clinical NIHSS, MBI, and mRS scores):

- **Storage and I/O efficiency:** On the 50 acute stroke recordings (504.0 MB raw EDF), Zarr v3 affine `int16` storage compressed raw signals to **338.9 MB** (1.49× smaller than EDF), while cached Zarr v3 partial slicing read random 2 s windows in **2.68 ms/window** versus **66.67 ms/window** for raw EDF (**24.9× faster**). Multi-epoch CPU EEGNet training dropped from 871.6 s to **62.9 s** (**13.9× faster**) with `preload=True`.
- **Neurophysiological and clinical validity:** Compared to healthy controls, acute stroke patients exhibited elevated Brain Symmetry Index (`0.193 ± 0.162` vs. `0.116 ± 0.029`, +65.5%), delta slowing (`60.8%` vs. `52.4%`), and attenuated mu ERD (`+3.10%` vs. `-10.26%`). Across the 50 stroke patients, automatically extracted biomarkers correlated significantly with real clinical disability (`mRS`): beta ERD ($\rho = +0.321, p = 0.023$), relative delta ($\rho = +0.301, p = 0.034$), and relative beta ($\rho = -0.297, p = 0.036$).
- **Zero-leakage decoding:** Under strict unseen-subject testing on the 50 acute stroke patients (3-class MI Left / MI Right / Rest), unsupervised Euclidean Alignment raised `Riemannian TS` by **+7.9 pp** (`47.5%` → `55.4%`) and `EEGNet` by **+4.3 pp** (`62.3%` → **`66.5%`**, validation `70.1%`, macro-F1 `0.602`). On 64-channel PhysioNet, `CSP+LDA + EA` improved by **+13.9 pp** (`37.8%` → `51.7%`) cross-subject and **+7.3 pp** (`54.7%` → `62.0%`) under longitudinal temporal forward splitting.

# References
