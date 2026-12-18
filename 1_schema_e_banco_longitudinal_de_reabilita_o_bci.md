# 01. Schema e Banco de Dados Longitudinal de Reabilitação BCI

## Contexto e Problema Científico
Inspirado nos protocolos longitudinais de neurorreabilitação como o **WANR** (Nicolelis et al., 2026) e nos estudos clínicos de AVC (Bastos-Filho; Castellano), o maior gargalo de dados em BCI clínica hoje é a **fragmentação temporal**. Formatos tradicionais como EDF, BIDS e NWB foram desenhados para arquivamento de sessões isoladas. Na prática clínica, acompanhar neuroplasticidade ao longo de 5 a 9 meses exige correlacionar sinais brutos de EEG de alta frequência com logs de realidade virtual (VR), atuação robótica/FES, exames de imagem estrutural e escalas clínicas seriadas (WISCI, ASIA, LEMS, Fugl-Meyer) — sem vazamento de dados entre sujeitos nos splits de Machine Learning.

## Visão do Projeto (MVP)
Construir uma especificação aberta de **schema longitudinal** aliada a um motor de consulta (*Lakehouse* leve) que separe:
1. **Camada de Sinais Brutos (imutável):** blocos contínuos de EEG/sEMG em formato colunar/multidimensional otimizado para nuvem e leitura parcial.
2. **Camada de Eventos e Telemetria:** sincronização de marcadores de VR, parâmetros de estimulação elétrica funcional (FES) e estados de atuadores.
3. **Camada Clínica Relacional:** evolução longitudinal do paciente (datas, sessões, escalas clínicas, lesão, medicamentos e anotações de fisioterapeutas).
4. **Camada de Linhagem (Feature Store):** versionamento de filtros passa-banda, reamostragem e referência espacial para garantir reprodutibilidade entre laboratórios.

## Melhores Stacks Recomendadas
* **Armazenamento de Sinais:** **Zarr v3** (com *sharding* e compressão Blosc2) para acesso rápido a janelas temporais em disco ou S3/MinIO, mantendo metadados compatíveis com **BIDS** / **NWB**.
* **Engine de Consulta / ETL:** **Polars** (em Python/Rust) para consultas *lazy* de janelas e filtros sem estourar memória RAM, integrado ao **DuckDB** para cruzar tabelas clínicas (Parquet) com índices de sinais.
* **Metadados Clínicos e Relacionais:** **PostgreSQL** (em produção) ou **DuckDB/SQLite** (para uso local em laboratórios acadêmicos).
* **Validação de Schema e API:** **Pydantic v2** (contratos de dados e validação de entrada) + **FastAPI** (caso queira expor consultas para notebooks ou dashboards).
* **Versionamento de Pipelines:** **DVC** ou **LakeFS** para rastrear transformações de pré-processamento sobre os dados brutos.

## Primeiros Passos para Desenvolvimento
1. Definir o modelo de entidades mínimas em `schema.yaml` / Pydantic: `Subject`, `ClinicalAssessment`, `Session`, `RecordingStream`, `InterventionParams` (FES/tDCS/VR) e `DerivedDataset`.
2. Criar um conversor de ingestão simples que receba arquivos públicos de EEG em EDF/BDF (ex.: PhysioNet) + um CSV clínico simulado e grave em **Zarr v3 + Parquet**.
3. Implementar um `DataLoader` para PyTorch capaz de buscar janelas de $N$ segundos filtrando por escala clínica e garantindo *split* estrito por `subject_id`.