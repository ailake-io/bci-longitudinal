# BCI Longitudinal Schema & Lakehouse Engine (`v1.0.0`)

Especificação aberta de **schema longitudinal** e motor **Lakehouse leve** (`Zarr v3 + Parquet + DuckDB/Polars + PyTorch + MNE + FastAPI`) projetado especificamente para estudos clínicos longitudinais de neurorreabilitação baseada em Interface Cérebro-Máquina (BCI).

---

## Principais Capacidades

| Pilar | Recursos Implementados |
| :--- | :--- |
| **Armazenamento de Sinais (Zarr v3)** | Sharding + compressão Blosc2 (Zstd/bitshuffle), cache LRU de handles (**24,9× mais rápido que EDF** em 500 Hz), quantização afim `int16` (-52,9% em disco com erro `< 0,02 µV`) e suporte a nuvem (`s3://`, `gs://`, `memory://` via `fsspec`). |
| **Schema Clínico Longitudinal** | Contratos Pydantic v2 + `schemas/schema.yaml` cobrindo 8 entidades e escalas clínicas reais: **WISCI-II**, **ASIA/ISNCSCI** (`AIS`, `UEMS`, `LEMS`), **Fugl-Meyer UE/LE**, **NIHSS**, **Barthel MBI**, **mRS** e **Modified Ashworth**. |
| **Interoperabilidade & Privacidade** | Ingestão **EDF/EDF+/BDF**, **XDF (Lab Streaming Layer)**, conectores oficiais **PhysioNet EEGMMI** e **Liu2024 Acute Stroke**, bridge **MNE-Python** (`to_mne_raw`, `to_mne_epochs`), exportador **BIDS-EEG 1.9.0** e de-identificação **LGPD/HIPAA** com *date-shifting* determinístico. |
| **QC & Biomarcadores Neurofisiológicos** | Motor automático de QC (`SignalQCEngine`) + Feature Store de biomarcadores (`BiomarkerExtractor`: bandpowers Welch, **ERD/ERS mu/beta**, **Brain Symmetry Index — BSI** e **Coerência Corticomuscular — CMC**) com correlações clínicas automáticas. |
| **ML Anti-Vazamento & Decodificadores** | `SubjectStrictSplitter`, `TemporalForwardSplitter` (*forward-chaining*), DataLoader multimodal sincronizado (EEG+sEMG+VR), **Euclidean Alignment (EA)**, **CSP+LDA**, **Riemannian MDM/Tangent Space** e **PyTorch EEGNet**. |
| **Interface Clínica & Multicêntrico** | Dashboard Clínico Web (`/dashboard`) servido pela FastAPI, sync relacional **PostgreSQL / SQLite**, snapshots SHA-256 citáveis e stack **Docker Compose** (API + MinIO + PostgreSQL 16). |

---

## Início Rápido

```bash
pip install "bci-longitudinal[all] @ git+https://github.com/ailake-io/bci-longitudinal.git@v1.0.0"

# Baixar 50 pacientes reais de AVC agudo (Liu et al., 2024) e subir o Dashboard Clínico
bci-lake fetch-liu2024 --output ./data/stroke_lake --storage-dtype int16
bci-lake biomarkers ./data/stroke_lake
bci-lake serve ./data/stroke_lake --port 8000
# Acesse http://localhost:8000/dashboard
```

Explore a documentação completa:
- [Arquitetura em 4 Camadas](architecture.md)
- [Especificação do Schema](schema_specification.md)
- [Layout Zarr v3 + Parquet](data_layout.md)
- [Benchmarks Reais (PhysioNet + 50 Pacientes de AVC)](benchmarks.md)
- [Deployment Nuvem, PostgreSQL & Docker](deployment.md)
