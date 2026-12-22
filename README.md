# BCI Longitudinal Schema & Lakehouse Engine

[![Release v1.0.0](https://img.shields.io/badge/release-v1.0.0-brightgreen.svg)](https://github.com/ailake-io/bci-longitudinal/releases)
[![CI](https://github.com/ailake-io/bci-longitudinal/actions/workflows/ci.yml/badge.svg)](https://github.com/ailake-io/bci-longitudinal/actions/workflows/ci.yml)
[![Python 3.11-3.13](https://img.shields.io/badge/python-3.11--3.13-blue.svg)](#instalação)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-indigo.svg)](https://ailake-io.github.io/bci-longitudinal/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

Especificação aberta de **schema longitudinal** e motor **Lakehouse leve** (Zarr v3 + Parquet + DuckDB/Polars + PyTorch) para estudos clínicos longitudinais de neurorreabilitação baseada em Interface Cérebro-Máquina (BCI), inspirados em protocolos como o **WANR** (Nicolelis et al., 2026) e ensaios clínicos de AVC (Bastos-Filho; Castellano).

---

## Por que este projeto existe?

Formatos como EDF/BDF, BIDS e NWB foram desenhados para sessões isoladas. Em ensaios clínicos longitudinais de **5 a 9 meses**, pesquisadores precisam:

1. **Correlacionar sinais brutos de alta frequência** (EEG/sEMG) com logs de **VR**, parâmetros de **FES/robótica** e **escalas clínicas seriadas** (WISCI-II, ASIA/LEMS, Fugl-Meyer).
2. **Consultar janelas de $N$ segundos** sob demanda sem estourar memória RAM.
3. **Treinar modelos de Machine Learning sem vazamento de dados (*data leakage*)** entre treino, validação e teste — garantindo disjunção estrita por `subject_id`.
4. **Rastrear linhagem de pré-processamento** (bandpass, notch, reamostragem, referência espacial CAR) de forma determinística e reprodutível entre laboratórios.

---

## Arquitetura em 4 Camadas

1. **Camada de Sinais Brutos (Imutável):** Zarr v3 com *sharding* + compressão Blosc2 (Zstd) e metadados compatíveis com BIDS/NWB.
2. **Camada de Eventos e Telemetria:** Parquet (`event_markers`, `intervention_params`) com marcadores de VR, parâmetros de FES e estados de atuadores sincronizados.
3. **Camada Clínica Relacional:** Parquet + DuckDB (`subjects`, `clinical_assessments`, `sessions`, `recording_streams`), com *ASOF JOIN* longitudinal entre sessões e escalas clínicas.
4. **Camada de Linhagem (*Feature Store*):** `derived.zarr` + `derived_datasets.parquet` com hash determinístico (`config_hash`) de filtros e referência espacial.

Documentação técnica detalhada:
- [`docs/architecture.md`](docs/architecture.md) — Arquitetura das 4 camadas, alinhamento temporal e garantias anti-vazamento.
- [`docs/schema_specification.md`](docs/schema_specification.md) — Diagrama ER, escalas clínicas (WISCI-II, ASIA, LEMS, Fugl-Meyer) e mapeamento BIDS/NWB.
- [`docs/data_layout.md`](docs/data_layout.md) — Layout em disco/S3, estratégia de sharding Zarr v3 e atributos `zarr.json`.
- [`docs/benchmarks.md`](docs/benchmarks.md) — Benchmarks reais em PhysioNet EEGMMI (64 ch) e Liu et al. 2024 (50 pacientes reais de AVC agudo + NIHSS/MBI/mRS).
- [`docs/deployment.md`](docs/deployment.md) — Dashboard Clínico (`/dashboard`), S3/MinIO (`fsspec`), sync PostgreSQL/SQLite e Docker Compose.
- [`paper/paper.md`](paper/paper.md) — Rascunho do artigo científico de software (formato JOSS) + [`CHANGELOG.md`](CHANGELOG.md).
- [`schemas/schema.yaml`](schemas/schema.yaml) — Especificação canônica das entidades.

---

## Instalação

### Via GitHub (pip ou uv)

```bash
pip install "bci-longitudinal[ml,api] @ git+https://github.com/ailake-io/bci-longitudinal.git"
```

### Desenvolvimento local (`uv` + Python 3.11–3.13)

```bash
git clone https://github.com/ailake-io/bci-longitudinal.git
cd bci-longitudinal
uv sync --python 3.12
```

---

## Início Rápido (CLI)

### 1. Testar com dados reais humanos (PhysioNet EEGMMI 64 ch ou Liu2024 50 pacientes de AVC)

Não tem dados clínicos próprios? Baixe e ingira dados reais em 1 comando:

```bash
# 64 canais humanos (PhysioNet EEGMMI v1.0.0)
uv run bci-lake fetch-physionet --output ./data/physionet_lakehouse --subjects 1,2,3 --runs 4,8,12

# 50 pacientes reais de AVC agudo + NIHSS, MBI e mRS (Liu et al., 2024, Scientific Data)
uv run bci-lake fetch-liu2024 --output ./data/liu2024_lake --storage-dtype int16

# Auditoria de QC, snapshot citável SHA-256 e exportação BIDS-EEG 1.9.0
uv run bci-lake qc ./data/liu2024_lake --html-out ./data/qc_report.html
uv run bci-lake snapshot ./data/liu2024_lake --output ./data/snapshot.json
uv run bci-lake export-bids ./data/liu2024_lake --output ./data/liu2024_bids
```

### 2. Ou gerar um Lakehouse longitudinal sintético (EDF + CSV clínico + VR/FES)

```bash
uv run bci-lake demo --output ./data/demo_lakehouse --subjects 6 --sessions-per-subject 4
```

### 3. Ingerir arquivos reais EDF/BDF ou XDF (Lab Streaming Layer / LSL) + Anonimização LGPD/HIPAA

```bash
# Remover PII e aplicar date-shifting determinístico antes da ingestão
uv run bci-lake deidentify-edf --input ./raw/paciente.edf --output ./clean/sub_anon.edf --salt "lab-secret"

# Ingerir EDF/BDF + CSV clínico
uv run bci-lake ingest-edf \
  --lakehouse ./data/meu_lakehouse \
  --edf ./clean/sub_anon.edf \
  --clinical-csv ./caminho/clinico.csv \
  --subject-id sub-001 \
  --session-id ses-001

# Ingerir gravação multimodal XDF (LSL: EEG + sEMG + marcadores VR/FES)
uv run bci-lake ingest-xdf \
  --lakehouse ./data/meu_lakehouse \
  --xdf ./caminho/sessao_vr.xdf \
  --subject-id sub-001 \
  --session-id ses-002
```

### 4. Biomarcadores Neurofisiológicos (ERD/ERS, BSI, CMC), Benchmark EEGNet e API REST

```bash
# Gerar coorte multimodal (EEG 250 Hz + sEMG 1000 Hz + VR_POSE 50 Hz)
uv run bci-lake demo --output ./data/demo_mm --multimodal

# Extrair Feature Store de biomarcadores e correlacionar com escalas clínicas
uv run bci-lake biomarkers ./data/demo_mm

# Rodar benchmark PyTorch EEGNet (subject_strict ou temporal_forward)
uv run bci-lake benchmark ./data/demo_mm --split-mode temporal_forward --epochs 6

# Inspecionar resumo, consultar escalas clínicas e subir API REST
uv run bci-lake summary ./data/demo_mm
uv run bci-lake query ./data/demo_mm --min-lems 15 --etiology SCI_TRAUMATIC
uv run bci-lake serve ./data/demo_mm --port 8000
```

Veja também o script completo executável em [`examples/benchmark_eegnet_longitudinal.py`](examples/benchmark_eegnet_longitudinal.py).

---

## Exemplo em Python: Consulta + Feature Store + PyTorch DataLoader Anti-Vazamento

```python
from bci_longitudinal import (
    BCILakehouse,
    ClinicalFilter,
    PreprocessingConfig,
    SpatialReference,
    SubjectStrictSplitter,
    create_dataloaders,
)

lake = BCILakehouse("./data/demo_lakehouse")

# 1. Materializar sinal derivado com linhagem determinística (Bandpass 8-30 Hz + CAR)
derived_records = lake.materialize_derived_all(
    PreprocessingConfig(
        pipeline_name="mu_beta_car",
        pipeline_version="1.0.0",
        bandpass_low_hz=8.0,
        bandpass_high_hz=30.0,
        notch_hz=60.0,
        spatial_reference=SpatialReference.CAR,
    )
)

# 2. Filtrar janelas por escala clínica e criar DataLoaders PyTorch com split estrito por subject_id
loaders = create_dataloaders(
    lakehouse=lake,
    window_sec=2.0,
    stride_sec=1.0,
    clinical_filter=ClinicalFilter(min_asia_motor_lems=10, max_wisci_ii=15),
    derived_pipeline="mu_beta_car",
    splitter=SubjectStrictSplitter(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42),
    batch_size=16,
)

for batch in loaders["train"]:
    x = batch["signal"]        # Tensor (B, C, T)
    subj = batch["subject_id"] # Garantido disjunto de val e test
    lems = batch["asia_motor_lems"]
    break
```

---

## Estrutura do Projeto

```text
├── 1_schema_e_banco_longitudinal_de_reabilita_o_bci.md  # Documento conceitual original
├── schemas/
│   └── schema.yaml                    # Especificação canônica do schema
├── docs/
│   ├── architecture.md                # Arquitetura das 4 camadas
│   ├── schema_specification.md        # ER, escalas clínicas e BIDS/NWB
│   └── data_layout.md                 # Zarr v3 sharding + Parquet layout
├── src/bci_longitudinal/
│   ├── schema/models.py               # Contratos Pydantic v2 + JSON Schema
│   ├── storage/                       # Zarr v3 store + Parquet/Lakehouse manager
│   ├── ingestion/                     # Ingestor EDF/BDF + CSV clínico + gerador sintético
│   ├── lineage/                       # Pré-processamento versionado (Bandpass/Notch/Resample/CAR)
│   ├── query/                         # Motor DuckDB + Polars Lazy com ASOF JOIN clínico
│   ├── ml/                            # SubjectStrictSplitter + PyTorch Dataset/DataLoader
│   ├── api/                           # Serviço FastAPI opcional
│   └── cli.py                         # CLI Typer (`bci-lake`)
└── tests/                             # Suíte de testes unitários e de integração
```

---

## Testes e Qualidade

```bash
uv run pytest
uv run ruff check src tests
```
