# Benchmarks Reais — PhysioNet EEGMMI & Liu et al. (2024) AVC Agudo

Este documento registra os resultados empíricos do **`bci-longitudinal`** avaliados sobre **dois bancos públicos reais de EEG humano** (sem uso de dados sintéticos):

1. **PhysioNet EEGMMI v1.0.0** (`eegmmidb`, Schalk et al., 2004) — **10 sujeitos saudáveis** × 3 runs de imagética motora (`4, 8, 12`) = **30 gravações**, 64 canais EEG @ 160 Hz, 900 eventos reais (`MI_LEFT_HAND`, `MI_RIGHT_HAND`, `REST`).
2. **Liu et al. (2024, *Nature Scientific Data*, DOI `10.6084/m9.figshare.21679035`)** — **50 pacientes reais de AVC agudo** (Hospital Xuanwu), 30 canais EEG @ 500 Hz (320 s/paciente), **4.000 eventos reais** + escalas clínicas reais (**NIHSS**, **MBI**, **mRS**, território da lesão e lado da paralisia).

---

## 1. Evolução de Engenharia (`v0.3.0` → `v0.4.0`)

Na `v0.4.0`, introduzimos **cache LRU thread-safe de handles `zarr.Array`**, **quantização afim `int16` (CF/NetCDF)** opcional no `SignalZarrStore` e **`preload=True`** opcional no `LongitudinalWindowDataset`:

| Métrica | EDF Bruto | `v0.3.0` (`float32`, sem cache) | **`v0.4.0` (`int16` + LRU + `preload`)** | Ganho (`v0.4.0` vs `v0.3.0`) |
| :--- | :---: | :---: | :---: | :---: |
| **Liu2024 (50 AVC) — Ingestão total** | — | 31,41 s | **6,12 s** | **5,1× mais rápido** |
| **Liu2024 — `signals.zarr` (500 Hz)** | 503,96 MB | 719,15 MB (0,70×) | **338,90 MB (1,49× menor que EDF)** | **-52,9% em disco** |
| **Liu2024 — `derived.zarr` (`mu_beta_car` 160 Hz)** | — | 285,72 MB (102,1 s) | **131,02 MB (21,26 s)** | **-54,1% disco / 4,8× tempo** |
| **Liu2024 — Leitura aleatória (100 janelas 2 s)** | 66,67 ms/janela | 19,64 ms/janela (3,39× vs EDF) | **2,68 ms/janela (24,9× vs EDF)** | **7,3× mais rápido** |
| **PhysioNet — Leitura aleatória (100 janelas 2 s)** | 6,89 ms/janela | 5,56 ms/janela (1,24× vs EDF) | **2,47 ms/janela (2,78× vs EDF)** | **2,25× mais rápido** |
| **PhysioNet — EEGNet 3-classes (15 épocas CPU)** | — | 201,34 s | **19,97 s** | **10,1× mais rápido** |
| **Liu2024 — EEGNet binário (15 épocas CPU)** | — | 439,26 s | **25,60 s** | **17,2× mais rápido** |
| **Liu2024 — EEGNet 3-classes (15 épocas CPU)** | — | 871,58 s (14,5 min) | **62,85 s (~1 min)** | **13,9× mais rápido** |

- **Fidelidade da quantização `int16`:** todas as correlações clínicas (`rel_delta`, `rel_beta`, `rel_alpha_mu`) ficaram **idênticas até a 4ª casa decimal** em comparação ao `float32`, com erro máximo < 0,02 µV.
- **DuckDB + Polars:** join longitudinal + indexação de **4.000 janelas** em 50 pacientes levou **< 0,8 s** usando apenas **35 KB** de metadados Parquet.

---

## 2. Controle de Qualidade Automático (`SignalQCEngine`)

| Coorte | Aprovação Bruto (`raw`) | Aprovação Após `mu_beta_car` (8–30 Hz + Notch + CAR) |
| :--- | :---: | :---: |
| **PhysioNet EEGMMI (64 ch lab)** | 63,3% (QC score `0,724`) | **100,0%** (QC score **`0,980`**) |
| **Liu2024 AVC Agudo (30 ch beira-leito)** | 84,0% (QC score `0,845`) | **98,0%** (QC score **`0,967`**) |

---

## 3. Biomarcadores Neurofisiológicos & Correlações Clínicas Reais (`BiomarkerExtractor`)

### Saudáveis (PhysioNet) vs. AVC Agudo (Liu2024)

| Biomarcador (1–45 Hz) | Saudáveis (PhysioNet, $n=30$) | AVC Agudo (Liu2024, $n=50$) | Achado Neurofisiológico |
| :--- | :---: | :---: | :--- |
| **`rel_delta`** | 52,4% | **60,8%** | +8,4 pp de lentificação delta pós-AVC agudo |
| **`rel_alpha_mu`** | 12,8% | 9,5% | Redução do ritmo mu/alfa |
| **`rel_beta`** | 14,2% | 11,8% | Atenuação da banda sensoriomotora beta |
| **`erd_mu_pct` vs. REST** | **-10,26%** | +3,10% | ERD mu fisiológico em saudáveis; atenuação no AVC agudo |
| **`bsi_1_30hz` (Brain Symmetry Index)** | **0,116 ± 0,029** | **0,193 ± 0,162** | **+65,5% mais assimetria inter-hemisférica** no AVC |

### Correlações estatisticamente significativas ($p < 0{,}05$) com a escala clínica real `mRS` ($n=50$ pacientes de AVC)

| Biomarcador | Escala Clínica | Spearman $\rho$ | $p$-valor (Spearman) | Pearson $r$ | $p$-valor (Pearson) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`erd_beta_pct`** | `mRS` | **`+0,3212`** | **`0,0229`** | `+0,1689` | `0,2410` |
| **`rel_delta`** | `mRS` | **`+0,3013`** | **`0,0335`** | `+0,2840` | `0,0456` |
| **`rel_beta`** | `mRS` | **`-0,2969`** | **`0,0363`** | `-0,2790` | `0,0497` |
| **`rel_alpha_mu`** | `mRS` | `-0,2739` | `0,0542` | `-0,2695` | `0,0584` |

---

## 4. Decodificação PyTorch EEGNet Anti-Vazamento (15 épocas, `mu_beta_car`)

| Experimento | Split | Janelas (Train/Val/Test) | Val Acc | Test Acc | Test Macro-F1 | Tempo (`v0.4.0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PhysioNet — 2 classes (MI Esq vs Dir)** | `subject_strict` | 270 / 90 / 90 | 57,8% | 50,0% | 0,482 | 13,1 s |
| **PhysioNet — 2 classes (MI Esq vs Dir)** | `temporal_forward` | 150 / 150 / 150 | 51,3% | **58,7%** | **0,581** | ~12 s |
| **PhysioNet — 3 classes (Esq/Dir/REST)** | `subject_strict` | 540 / 180 / 180 | 52,2% | 52,8% | 0,403 | 20,0 s |
| **Liu2024 AVC — 2 classes (Esq vs Dir)** | `subject_strict` | 1200 / 400 / 400 | 56,5% | 49,0% | 0,490 | 25,6 s |
| **Liu2024 AVC — 3 classes (Esq/Dir/REST)** | `subject_strict` | 2400 / 800 / 800 | **67,8%** | **61,1%** | **0,549** | **62,9 s** |

---

## 5. Comparativo de Decodificadores & Euclidean Alignment (`v0.6.0`)

Avaliação dos **7 pipelines de decodificação** (`CSP+LDA`, `Riemannian MDM`, `Riemannian Tangent Space`, `EEGNet` com e sem **Euclidean Alignment** não supervisionado por sessão — He & Wu, 2020) sob splits estritamente sem vazamento:

### A. 50 Pacientes Reais de AVC Agudo (Liu2024 — 3 classes `subject_strict`, 10 pacientes inéditos no teste)

| Decodificador | Euclidean Alignment (EA) | Val Acc | Test Acc | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| `csp_lda` | Não | 49,6% | 49,5% | 0,252 |
| `csp_lda` | **Sim** | 51,0% | 49,6% | 0,338 *(+0,086)* |
| `riemann_mdm` | **Sim** | 50,3% | 49,6% | 0,426 |
| `riemann_ts` | Não | 49,9% | 47,5% | 0,427 |
| `riemann_ts` | **Sim** | 55,3% | **55,4%** *(+7,9 pp)* | 0,494 *(+0,067)* |
| `eegnet` | Não | 67,6% | 62,3% | 0,559 |
| **`eegnet` + EA** | **Sim** | **70,1%** | **66,5%** *(+4,3 pp)* | **0,602** *(+0,042)* |

### B. PhysioNet EEGMMI (10 sujeitos, 64 ch — `temporal_forward` 2 classes & `subject_strict` 3 classes)

| Decodificador | EA | PhysioNet 2-classes (`temporal_forward`) Test Acc / F1 | PhysioNet 3-classes (`subject_strict`) Test Acc / F1 |
| :--- | :---: | :---: | :---: |
| `csp_lda` | Não | 54,7% / 0,545 | 37,8% / 0,333 |
| **`csp_lda` + EA** | **Sim** | **62,0%** / 0,616 *(+7,3 pp)* | **51,7%** / **0,456** *(+13,9 pp)* |
| `riemann_mdm` | **Sim** | 60,0% / 0,599 | 48,3% / 0,396 |
| **`riemann_ts` + EA** | **Sim** | **62,0%** / **0,620** | 47,8% / 0,392 |
| `eegnet` | Não | 54,7% / 0,539 | **52,8%** / 0,403 |
| `eegnet` + EA | **Sim** | 56,0% / 0,558 | 41,1% / 0,318 |

> **Conclusão científica:** O **Euclidean Alignment (EA)** elevou consistentemente decodificadores baseados em covariância (`CSP+LDA` **+13,9 pp** no PhysioNet 3 classes; `Riemannian TS` **+7,9 pp** no AVC) e levou o **`EEGNet + EA`** a **`66,5%` de acurácia (`70,1%` validação, `0,602` macro-F1)** em 10 pacientes reais de AVC agudo totalmente inéditos.

---

## Como Reproduzir

```bash
# 1. Baixar e ingerir os 50 pacientes reais de AVC (Liu et al., 2024) em Zarr v3 int16
uv run bci-lake fetch-liu2024 --output ./data/liu2024_lake --storage-dtype int16

# 2. Materializar linhagem mu/beta CAR @ 160 Hz, extrair biomarcadores e rodar EEGNet
uv run bci-lake derive ./data/liu2024_lake --pipeline mu_beta_car --low 8 --high 30 --notch 50 --target-fs 160 --ref CAR
uv run bci-lake biomarkers ./data/liu2024_lake
uv run bci-lake benchmark ./data/liu2024_lake --derived-pipeline mu_beta_car --labels MI_LEFT_HAND,MI_RIGHT_HAND,REST --epochs 15

# 3. Congelar snapshot citável (SHA-256) e exportar BIDS-EEG 1.9.0
uv run bci-lake snapshot ./data/liu2024_lake --derived-pipeline mu_beta_car --output ./data/snapshot.json
uv run bci-lake export-bids ./data/liu2024_lake --output ./data/liu2024_bids
```
