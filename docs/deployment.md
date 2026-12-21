# Deployment Multicêntrico, Nuvem (S3/MinIO), PostgreSQL e Dashboard Clínico

O `bci-longitudinal` funciona tanto em **modo local zero-config** quanto em **arquitetura multicêntrica** com Object Storage (S3/MinIO/GCS), PostgreSQL e Dashboard Clínico Web integrado.

---

## 1. Dashboard Clínico Interativo (`/dashboard`)

Ao subir o servidor com `bci-lake serve`, o painel clínico fica disponível automaticamente em **`http://localhost:8000/dashboard`**:

```bash
uv run bci-lake demo --output ./data/demo_lakehouse --multimodal
uv run bci-lake biomarkers ./data/demo_lakehouse
uv run bci-lake serve ./data/demo_lakehouse --port 8000
```

Recursos disponíveis no navegador:
- KPIs da coorte (sujeitos, sessões, streams Zarr v3, horas gravadas, biomarcadores).
- Seletor de paciente + gráfico interativo de trajetória clínica (`WISCI-II`, `LEMS`, `Fugl-Meyer UE`, `NIHSS`, `Barthel MBI`, `mRS`).
- Visualizador de janelas EEG fatiadas sob demanda do Zarr v3 (`/streams/{id}/window`) + diagnóstico automático de QC (`/streams/{id}/qc`).
- Tabela de correlações neurofisiológicas ↔ escalas clínicas (`/biomarkers?include_correlations=true`).

---

## 2. Armazenamento em Nuvem (S3 / MinIO / GCS via `fsspec`)

Instale os conectores de nuvem opcionais:

```bash
pip install "bci-longitudinal[cloud]"
```

Abra qualquer Lakehouse remoto com a mesma API Python:

```python
from bci_longitudinal import BCILakehouse

# MinIO local ou S3 compatível
lake = BCILakehouse(
    "s3://bci-lakehouse/wanr-2026",
    storage_options={
        "key": "bciadmin",
        "secret": "bcipassword123",
        "client_kwargs": {"endpoint_url": "http://localhost:9000"},
    },
)
```

Os *shards* Zarr v3 são lidos parcialmente via HTTP range requests (`FsspecStore`), evitando baixar gravações completas da nuvem.

---

## 3. Sincronização Relacional para PostgreSQL / SQLite

Exportar o DDL completo (8 tabelas com chaves estrangeiras e índices longitudinais):

```bash
uv run bci-lake export-ddl --dialect postgres --output ./schema_postgres.sql
```

Sincronizar os metadados Parquet do Lakehouse de forma idempotente (`ON CONFLICT DO UPDATE`):

```bash
# SQLite local (zero dependências extras)
uv run bci-lake sync-sql ./data/demo_lakehouse --uri sqlite:///./data/clinical.db

# PostgreSQL multicêntrico (requer pip install "bci-longitudinal[postgres]")
uv run bci-lake sync-sql ./data/demo_lakehouse --uri postgresql://bci:bcipassword123@localhost:5432/bci_clinical
```

---

## 4. Stack Completa via Docker Compose

Suba **API + Dashboard Clínico + MinIO (S3) + PostgreSQL 16** em um comando:

```bash
docker compose up --build
```

- **Dashboard Clínico:** `http://localhost:8000/dashboard`
- **Swagger / OpenAPI:** `http://localhost:8000/docs`
- **MinIO Console (S3):** `http://localhost:9001`
- **PostgreSQL 16:** `localhost:5432` (`bci_clinical`)
