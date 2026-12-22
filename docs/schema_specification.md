# Especificação do Schema Longitudinal (`v0.1.0`)

A especificação canônica em formato legível por máquina reside em [`schemas/schema.yaml`](https://github.com/ailake-io/bci-longitudinal/blob/main/schemas/schema.yaml) e é implementada com validação estrita em [`src/bci_longitudinal/schema/models.py`](https://github.com/ailake-io/bci-longitudinal/blob/main/src/bci_longitudinal/schema/models.py) usando **Pydantic v2**.

---

## 1. Diagrama Entidade-Relacionamento

```mermaid
erDiagram
    Subject ||--o{ ClinicalAssessment : "has serial evaluations"
    Subject ||--o{ Session : "undergoes longitudinal sessions"
    ClinicalAssessment |o--o{ Session : "nearest clinical anchor"
    Session ||--o{ RecordingStream : "records immutable signals"
    Session ||--o{ InterventionParams : "applies FES/VR/robotics"
    RecordingStream ||--o{ EventMarker : "time-aligned cues/telemetry"
    RecordingStream ||--o{ DerivedDataset : "generates versioned lineage"

    Subject {
        string subject_id PK
        string cohort
        string site_id
        enum sex
        enum etiology
        string lesion_level_or_territory
        date enrollment_date
    }

    ClinicalAssessment {
        string assessment_id PK
        string subject_id FK
        date assessment_date
        int days_since_enrollment
        int wisci_ii "0-20"
        enum asia_grade "A-E"
        int asia_motor_uems "0-50"
        int asia_motor_lems "0-50"
        int fugl_meyer_ue "0-66"
        int fugl_meyer_le "0-34"
    }

    Session {
        string session_id PK
        string subject_id FK
        int session_index
        datetime session_datetime_utc
        string protocol_phase
        string nearest_assessment_id FK
    }

    RecordingStream {
        string stream_id PK
        string subject_id FK
        string session_id FK
        enum modality
        float sampling_rate_hz
        int n_channels
        int n_samples
        string zarr_path
        string source_sha256
    }

    InterventionParams {
        string intervention_id PK
        string subject_id FK
        string session_id FK
        enum intervention_type
        float frequency_hz
        float pulse_width_us
        float amplitude_ma
        string vr_environment
    }

    EventMarker {
        string event_id PK
        string stream_id FK
        string session_id FK
        string subject_id FK
        enum domain
        string label
        float onset_sec
        float duration_sec
    }

    DerivedDataset {
        string derived_id PK
        string parent_stream_id FK
        string pipeline_name
        string pipeline_version
        float bandpass_low_hz
        float bandpass_high_hz
        float target_sampling_rate_hz
        enum spatial_reference
        string config_hash
        string zarr_path
    }
```

---

## 2. Escalas Clínicas Suportadas (Validação de Domínio)

Todas as escalas possuem validação de intervalo clínico na camada Pydantic v2:

| Escala | Campo | Faixa Válida | Contexto Clínico |
| :--- | :--- | :--- | :--- |
| **WISCI-II** | `wisci_ii` | `0 – 20` (int) | *Walking Index for Spinal Cord Injury II* (deambulação com/sem órtese e assistência). |
| **AIS (ASIA)** | `asia_grade` | `A, B, C, D, E` | *ASIA Impairment Scale* (classificação neurológica de lesão medular). |
| **UEMS** | `asia_motor_uems` | `0 – 50` (int) | *Upper Extremity Motor Score* (ISNCSCI). |
| **LEMS** | `asia_motor_lems` | `0 – 50` (int) | *Lower Extremity Motor Score* (ISNCSCI — marcador-chave em protocolos WANR). |
| **Light Touch** | `asia_sensory_lt` | `0 – 112` (int) | Pontuação sensitiva tátil (ISNCSCI). |
| **Pin Prick** | `asia_sensory_pp` | `0 – 112` (int) | Pontuação sensitiva dolorosa (ISNCSCI). |
| **Fugl-Meyer UE** | `fugl_meyer_ue` | `0 – 66` (int) | Avaliação motora de membro superior pós-AVC. |
| **Fugl-Meyer LE** | `fugl_meyer_le` | `0 – 34` (int) | Avaliação motora de membro inferior pós-AVC. |
| **Modified Ashworth** | `ashworth_spasticity_max` | `0.0 – 4.0` (float) | Espasticidade máxima avaliada (`0, 1, 1.5, 2, 3, 4`). |

---

## 3. Compatibilidade BIDS e NWB

O schema mantém mapeamento direto para exportação e interoperabilidade:

| Entidade Lakehouse | Equivalente BIDS-EEG | Equivalente NWB |
| :--- | :--- | :--- |
| `Subject` | `participants.tsv` (`participant_id`) | `Subject` (`subject_id`, `sex`, `species`) |
| `Session` | `sub-<id>/ses-<label>/` | `NWBFile` (`session_id`, `session_start_time`) |
| `RecordingStream` | `*_eeg.json` + `*_channels.tsv` | `ElectricalSeries` (`rate`, `electrodes`, `starting_time`) |
| `EventMarker` | `*_events.tsv` | `TimeIntervals` (`trials` / `epochs`) |
| `DerivedDataset` | `derivatives/<pipeline>/` | `ProcessingModule` |

---

## 4. Regras de Integridade

1. **Identificadores determinísticos:** `subject_id` segue padrão BIDS (`^sub-[A-Za-z0-9_-]+$`); `session_id` segue `^ses-[A-Za-z0-9_-]+$`.
2. **Consistência de canais:** `len(channel_names) == n_channels` e `len(channel_units) == n_channels`.
3. **Consistência temporal:** `end_offset_sec >= start_offset_sec` em `InterventionParams`; `bandpass_high_hz > bandpass_low_hz` em `DerivedDataset`.
4. **Imutabilidade de linhagem:** `DerivedDataset.config_hash` é calculado via SHA-256 canônico sobre `(parent_stream_id, pipeline_name, pipeline_version, bandpass, notch, target_sampling_rate_hz, spatial_reference, extra_steps)`.
