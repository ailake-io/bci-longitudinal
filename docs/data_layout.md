# Layout de Armazenamento do Lakehouse (Zarr v3 + Parquet)

O Lakehouse foi projetado para operar com **zero infraestrutura externa** em disco local de laboratório e migrar de forma transparente para **S3 / MinIO / GCS** via `fsspec` / Zarr v3.

---

## 1. Estrutura de Diretórios

```text
<lakehouse_root>/
├── lakehouse_manifest.json              # Versão do schema, timestamp e metadados do repositório
├── tables/                              # Camadas 2, 3 e 4 (Apache Parquet)
│   ├── subjects.parquet                 # Subject
│   ├── clinical_assessments.parquet     # ClinicalAssessment
│   ├── sessions.parquet                 # Session
│   ├── recording_streams.parquet        # RecordingStream (índice de sinais brutos)
│   ├── intervention_params.parquet      # InterventionParams (FES, tDCS, VR, exoesqueleto)
│   ├── event_markers.parquet            # EventMarker (VR cues, triggers, artefatos)
│   └── derived_datasets.parquet         # DerivedDataset (linhagem / Feature Store)
├── signals.zarr/                        # Camada 1: Sinais brutos imutáveis (Zarr v3)
│   └── sub-001/
│       └── ses-001/
│           └── str-sub001-ses001-eeg/   # Zarr v3 Array shape=(C, T), dtype=float32
│               ├── zarr.json            # Metadados Zarr v3 + atributos BIDS/NWB
│               └── c/...                # Shards comprimidos com Blosc2 (Zstd)
└── derived.zarr/                        # Camada 4: Sinais/features derivados (Zarr v3)
    └── <pipeline_name>/
        └── <config_hash[:12]>/
            └── <derived_id>/            # Zarr v3 Array shape=(C, T'), dtype=float32
```

---

## 2. Estratégia de *Chunking* e *Sharding* no Zarr v3

A leitura típica em treinamento de decodificadores BCI consiste em extrair **todos os canais** durante uma **janela curta** ($N \in [1, 10]$ segundos):

```python
window = zarr_array[:, start_sample:end_sample]
```

Para maximizar *throughput* e minimizar número de arquivos/objetos em S3:

- **Formato do array:** `(n_channels, n_samples)` em `float32` (unidades físicas em `µV` para EEG/sEMG).
- **Inner chunk (bloco de leitura):** `(n_channels, chunk_samples)` onde `chunk_samples = int(sampling_rate_hz * 4)` (ex.: 4 segundos por chunk interno). Assim, uma janela de 2–4s lê apenas 1 ou 2 chunks internos completos de todos os canais.
- **Outer shard (arquivo físico em disco/S3):** `(n_channels, shard_samples)` onde `shard_samples = chunk_samples * 16` (~64 segundos por shard). Isso reduz em 16x a quantidade de arquivos em disco e chamadas HTTP em nuvem, mantendo *byte-range reads* rápidos pelo índice interno do `ShardingCodec`.
- **Compressão:** `BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")` — excelente taxa de compressão e descompressão em velocidade de memória para séries temporais `float32`.

---

## 3. Metadados BIDS/NWB no Array Zarr (`zarr.json`)

Cada array em `signals.zarr` armazena atributos autodescritivos para que o bloco Zarr seja compreensível mesmo isolado das tabelas Parquet:

```json
{
  "schema_version": "0.1.0",
  "stream_id": "str-sub001-ses001-eeg",
  "subject_id": "sub-001",
  "session_id": "ses-001",
  "modality": "EEG",
  "sampling_rate_hz": 250.0,
  "channel_names": ["Fp1", "Fp2", "C3", "Cz", "C4", "P3", "Pz", "P4"],
  "channel_units": ["uV", "uV", "uV", "uV", "uV", "uV", "uV", "uV"],
  "start_timestamp_utc": "2026-01-15T14:00:00+00:00",
  "source_sha256": "...",
  "bids": {
    "SamplingFrequency": 250.0,
    "EEGReference": "RAW",
    "PowerLineFrequency": 60
  }
}
```
