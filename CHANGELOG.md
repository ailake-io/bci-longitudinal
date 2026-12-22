# Changelog

All notable changes to `bci-longitudinal` are documented in this file.

## [1.0.0] - 2026-12-21
### Added
- **Documentation Site (MkDocs Material + GitHub Pages):** `mkdocs.yml`, `docs/index.md`, and `.github/workflows/docs.yml` for automatic static docs deployment.
- **JOSS Scientific Software Paper Draft:** `paper/paper.md` and `paper/paper.bib` summarizing the 4-layer Lakehouse architecture and empirical validation across 60 real human/stroke subjects.
- **Production/Stable Release Metadata:** `CHANGELOG.md`, `Development Status :: 5 - Production/Stable`, and updated citation metadata (`CITATION.cff`).

## [0.6.0] - 2026-12-21
### Added
- **Unsupervised Euclidean Alignment (EA):** per-session covariance whitening (`apply_euclidean_alignment`, He & Wu 2020) with zero label leakage.
- **Classical & Riemannian BCI Decoders:** `CSPLDAClassifier`, `RiemannianMDMClassifier` (batched Karcher mean), and `RiemannianTSClassifier` in pure NumPy/SciPy.
- **Unified Benchmark Suite (`run_bci_benchmark`, `run_decoder_suite`, `bci-lake benchmark --decoder suite --ea`):** validated on 50 real acute stroke patients (`EEGNet + EA` 66.5% unseen-subject test acc / 70.1% val) and PhysioNet (`CSP+LDA + EA` +13.9 pp cross-subject).

## [0.5.0] - 2026-12-21
### Added
- **Cloud Object Storage (`fsspec` + Zarr v3 `FsspecStore`):** `BCILakehouse('s3://...')`, `gs://...`, `memory://...` with `storage_options`.
- **PostgreSQL & SQLite Sync (`bci-lake export-ddl`, `bci-lake sync-sql`):** 8-table relational DDL with foreign keys/indexes and idempotent upserts.
- **Interactive Clinical Dashboard (`/dashboard`, `/qc`):** zero-dependency clinical UI served by FastAPI showing cohort KPIs, clinical scale trajectories, live Zarr v3 EEG waveforms, QC badges, and biomarker correlations.
- **Multicenter Docker Stack:** `Dockerfile`, `docker-compose.yml` (API + MinIO + PostgreSQL 16), and `docs/deployment.md`.

## [0.4.0] - 2026-12-21
### Added
- **Zarr v3 LRU Handle Cache & Affine `int16` Quantization:** 24.9× faster random window slicing than raw EDF on 500 Hz clinical recordings, -52.9% disk footprint, and 10×–17× faster multi-epoch PyTorch training (`preload=True`).
- **Acute Stroke Clinical Scales (`nihss`, `barthel_mbi`, `mrs`)** with automatic Parquet schema evolution.
- **Official Liu et al. (2024) Acute Stroke Connector (`bci-lake fetch-liu2024`)** + PhysioNet exponential-backoff retry.
- **BIDS-EEG 1.9.0 Exporter (`bci-lake export-bids`)** and **Deterministic SHA-256 Dataset Snapshots (`bci-lake snapshot`)**.
- **Real-World Benchmarks (`docs/benchmarks.md`)** across PhysioNet EEGMMI and 50 real acute stroke patients.

## [0.3.0] - 2026-12-18
### Added
- **Longitudinal Temporal Splitting (`TemporalForwardSplitter`):** chronological holdout and expanding-window forward-chaining with `assert_no_temporal_leakage`.
- **Neurophysiological Biomarkers Feature Store (`BiomarkerExtractor`):** Welch bandpowers, motor-cortex ERD/ERS, Brain Symmetry Index (BSI), Corticomuscular Coherence (CMC), and clinical scale correlations.
- **Synchronized Multimodal PyTorch DataLoader (`MultimodalWindowDataset`):** EEG + sEMG + VR pose.
- **PyTorch EEGNet & Benchmark Runner (`EEGNet`, `run_eegnet_benchmark`, `bci-lake benchmark`).**

## [0.2.0] - 2026-12-18
### Added
- **PhysioNet EEGMMI v1.0.0 Fetcher (`bci-lake fetch-physionet`)**.
- **XDF / Lab Streaming Layer Ingestor (`bci-lake ingest-xdf`)**.
- **Native MNE-Python Bridge (`to_mne_raw`, `to_mne_epochs`)**.
- **Automated Signal Quality Control Engine (`SignalQCEngine`, `bci-lake qc`, `qc_filter=True`)**.
- **LGPD / HIPAA EDF+ De-identification (`deidentify_edf`, `bci-lake deidentify-edf`)**.

## [0.1.0] - 2026-12-18
### Added
- Initial 4-layer BCI Longitudinal Lakehouse MVP: Pydantic v2 contracts + `schemas/schema.yaml`, Zarr v3 sharded Blosc2 store, Parquet + DuckDB/Polars query engine, EDF/BDF + clinical CSV ingestion, preprocessing lineage (`derived.zarr`), `SubjectStrictSplitter`, PyTorch `LongitudinalWindowDataset`, FastAPI service, and `bci-lake` CLI.
