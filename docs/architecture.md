# Arquitetura — Lakehouse Longitudinal de Reabilitação BCI

## 1. Problema Científico

Protocolos longitudinais de neurorreabilitação baseada em Interface Cérebro-Máquina (BCI) — como o *Walk Again Neurorehabilitation* (**WANR**, Nicolelis et al., 2026) para lesão medular e ensaios clínicos de AVC crônico/subagudo (Bastos-Filho; Castellano) — produzem dados multimodais heterogêneos ao longo de **5 a 9 meses por paciente**.

Formatos clássicos da neurociência (EDF/BDF, BIDS, NWB) resolvem muito bem o arquivamento de **sessões isoladas**, mas impõem atrito severo em cenários longitudinais de Machine Learning clínico:

1. **Fragmentação temporal:** correlacionar EEG de alta frequência (250–1000 Hz) de 60+ sessões com a trajetória de escalas clínicas seriadas (WISCI-II, ASIA/LEMS, Fugl-Meyer) exige scripts ad-hoc lentos e frágeis.
2. **Leitura ineficiente de janelas:** ler janelas de $N$ segundos aleatórias a partir de centenas de arquivos EDF monolíticos causa sobrecarga de I/O e memória RAM.
3. **Vazamento de dados (*data leakage*) em ML:** sem um índice relacional rigoroso centrado em `subject_id`, splits aleatórios por época ou sessão misturam janelas do mesmo paciente entre treino e teste, inflando artificialmente a acurácia de decodificadores.
4. **Reprodutibilidade entre laboratórios:** filtros passa-banda, notch, reamostragem e referência espacial (CAR, Laplaciano) frequentemente não possuem rastreamento de linhagem imutável vinculado ao sinal bruto.

---

## 2. Arquitetura em 4 Camadas (*Lightweight Lakehouse*)

```mermaid
flowchart TB
    subgraph Ingest["Ingestão & Validação (Pydantic v2)"]
        EDF["EDF / BDF (EEG, sEMG)"]
        CSV["CSV / JSON Clínico & Telemetria"]
        VAL["Validação de Contratos<br/>schemas/schema.yaml + Pydantic v2"]
        EDF --> VAL
        CSV --> VAL
    end

    subgraph Lakehouse["BCI Longitudinal Lakehouse (Local ou S3/MinIO)"]
        L1["Camada 1: Sinais Brutos Imutáveis<br/>Zarr v3 (Sharding + Blosc2/Zstd)<br/>shape: (channels, samples)"]
        L2["Camada 2: Eventos & Telemetria<br/>Parquet: event_markers, intervention_params<br/>VR cues, FES params, robótica"]
        L3["Camada 3: Clínica Relacional<br/>Parquet + DuckDB (PostgreSQL-ready)<br/>subjects, clinical_assessments, sessions, streams"]
        L4["Camada 4: Linhagem & Feature Store<br/>derived.zarr + derived_datasets.parquet<br/>hash determinístico de pré-processamento"]
    end

    subgraph QueryML["Consulta & Machine Learning Sem Vazamento"]
        ENGINE["Query Engine (DuckDB + Polars Lazy)"]
        SPLIT["Subject-Strict Splitter<br/>(disjunção garantida por subject_id)"]
        DL["PyTorch Dataset / DataLoader<br/>janelas de N segundos filtradas por escala clínica"]
        API["FastAPI REST (Opcional)<br/>Notebooks & Dashboards"]
    end

    VAL --> L1
    VAL --> L2
    VAL --> L3
    L1 --> L4
    L1 --> DL
    L4 --> DL
    L2 --> ENGINE
    L3 --> ENGINE
    L4 --> ENGINE
    ENGINE --> SPLIT
    SPLIT --> DL
    ENGINE --> API
```

### Detalhamento das Camadas

| Camada | Armazenamento | Imutabilidade | Papel |
| :--- | :--- | :--- | :--- |
| **1. Sinais Brutos** | Zarr v3 (`ShardingCodec` + `BloscCodec`) | **Imutável** (com SHA-256 da origem) | Blocos contínuos `(n_channels, n_samples)` otimizados para *partial slicing* de janelas de $N$ segundos sem carregar a sessão inteira em RAM. |
| **2. Eventos e Telemetria** | Apache Parquet | Append-only | Marcadores temporais alinhados em segundos (`onset_sec`, `duration_sec`) a partir de `RecordingStream.start_timestamp_utc`, cobrindo VR, FES, exoesqueleto e artefatos. |
| **3. Clínica Relacional** | Parquet + DuckDB (portável para PostgreSQL) | Versionada | Entidades `Subject`, `ClinicalAssessment`, `Session` e índice `RecordingStream`. Permite *ASOF JOIN* temporal entre sessões e avaliações clínicas. |
| **4. Linhagem (Feature Store)** | `derived.zarr` + `derived_datasets.parquet` | Determinística por `config_hash` | Armazena sinais pré-processados (bandpass, notch, CAR, reamostragem) vinculados ao `parent_stream_id`, evitando recomputação e garantindo reprodutibilidade. |

---

## 3. Alinhamento Longitudinal: Sessão ↔ Escala Clínica

Em estudos de 5–9 meses, escalas clínicas (WISCI-II, ASIA/LEMS, Fugl-Meyer) são coletadas periodicamente (ex.: T0, M1, M3, M6, M9), enquanto sessões de BCI ocorrem 2–3x por semana.

O Lakehouse resolve o vínculo de duas formas complementares:
1. **Vínculo explícito:** `Session.nearest_assessment_id` quando registrado no prontuário eletrônico.
2. **Vínculo temporal dinâmico (*ASOF / Backward-Nearest Join*) via DuckDB:** quando o pesquisador consulta janelas com filtros clínicos (ex.: `fugl_meyer_ue <= 35` ou `wisci_ii >= 6`), o motor associa automaticamente a avaliação clínica mais recente (ou mais próxima dentro de uma janela máxima de dias, ex.: `±30 dias`) para o mesmo `subject_id`.

---

## 4. Garantia Anti-Vazamento (*Subject-Strict ML Splits*)

O `SubjectStrictSplitter` e o `LongitudinalWindowDataset`:
- Particionam exclusivamente no conjunto único de `subject_id` (suportando estratificação por `etiology`, `cohort` ou `site_id`, além de *Group K-Fold* e *Leave-One-Subject-Out*).
- Validam em tempo de execução (`assert_no_subject_leakage`) que a interseção de `subject_id` entre `train`, `val` e `test` é estritamente vazia (`∅`).
- Geram janelas de $N$ segundos sob demanda diretamente via *slicing* de Zarr v3, com suporte opcional a recorte ancorado em `EventMarker` (ex.: épocas de imagética motora) ou janelas deslizantes contínuas.

---

## 5. Caminho de Escala (Laboratório Local → Multicêntrico)

- **Local (MVP atual):** Diretório local com Zarr v3 + Parquet + DuckDB em memória/arquivo. Zero infraestrutura externa necessária.
- **Nuvem / Multicêntrico:**
  - `signals.zarr` e `derived.zarr` em **S3 / MinIO / GCS** (Zarr v3 + sharding reduz chamadas `GET` em ordens de grandeza).
  - Metadados relacionais sincronizados com **PostgreSQL** usando os mesmos contratos Pydantic v2.
  - Versionamento de datasets e pipelines com **DVC** ou **LakeFS**.
