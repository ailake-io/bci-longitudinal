"""Canonical Pydantic v2 schema contracts for longitudinal BCI neurorehabilitation."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "0.1.0"

_VALID_ASHWORTH_VALUES = {0.0, 1.0, 1.5, 2.0, 3.0, 4.0}


class BiologicalSex(StrEnum):
    F = "F"
    M = "M"
    O = "O"  # noqa: E741
    U = "U"


class Etiology(StrEnum):
    SCI_TRAUMATIC = "SCI_TRAUMATIC"
    SCI_NON_TRAUMATIC = "SCI_NON_TRAUMATIC"
    STROKE_ISCHEMIC = "STROKE_ISCHEMIC"
    STROKE_HEMORRHAGIC = "STROKE_HEMORRHAGIC"
    TBI = "TBI"
    OTHER = "OTHER"


class AISGrade(StrEnum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"
    E = "E"


class SignalModality(StrEnum):
    EEG = "EEG"
    SEMG = "sEMG"
    EOG = "EOG"
    ECG = "ECG"
    IMU = "IMU"
    FORCE = "FORCE"
    EXOSKELETON_KINEMATICS = "EXOSKELETON_KINEMATICS"
    VR_POSE = "VR_POSE"


class InterventionType(StrEnum):
    FES = "FES"
    TDCS = "TDCS"
    TMS = "TMS"
    VR_FEEDBACK = "VR_FEEDBACK"
    EXOSKELETON = "EXOSKELETON"
    ROBOTIC_ORTHOSIS = "ROBOTIC_ORTHOSIS"
    TACTILE_FEEDBACK = "TACTILE_FEEDBACK"
    MOTOR_IMAGERY = "MOTOR_IMAGERY"


class SpatialReference(StrEnum):
    RAW = "RAW"
    CAR = "CAR"
    LAPLACIAN = "LAPLACIAN"
    BIPOLAR = "BIPOLAR"
    LINKED_MASTOID = "LINKED_MASTOID"
    REST = "REST"
    CZ = "CZ"


class SplitPartition(StrEnum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class EventDomain(StrEnum):
    VR = "VR"
    FES = "FES"
    ROBOTICS = "ROBOTICS"
    CLINICAL_CUE = "CLINICAL_CUE"
    ARTIFACT = "ARTIFACT"
    SYSTEM = "SYSTEM"


class _ContractModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class Subject(_ContractModel):
    """Longitudinal patient profile with stable baseline metadata (BIDS participants.tsv)."""

    subject_id: str = Field(..., pattern=r"^sub-[A-Za-z0-9_-]+$")
    cohort: str = Field(..., min_length=1)
    site_id: str = Field(..., min_length=1)
    sex: BiologicalSex
    birth_year: int | None = Field(default=None, ge=1900, le=2026)
    etiology: Etiology
    lesion_level_or_territory: str | None = None
    lesion_onset_date: date | None = None
    enrollment_date: date
    dominant_hand: Literal["left", "right", "ambidextrous"] | None = None
    baseline_notes: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_dates(self) -> Subject:
        if self.lesion_onset_date and self.lesion_onset_date > self.enrollment_date:
            raise ValueError("lesion_onset_date cannot be after enrollment_date")
        return self


class ClinicalAssessment(_ContractModel):
    """Serial clinical scale evaluation captured across longitudinal rehabilitation months."""

    assessment_id: str = Field(..., min_length=1)
    subject_id: str = Field(..., pattern=r"^sub-[A-Za-z0-9_-]+$")
    assessment_date: date
    days_since_enrollment: int | None = Field(default=None, ge=0)
    timepoint_label: str | None = None
    evaluator_id: str | None = None

    # Spinal Cord Injury (WANR / ISNCSCI) scales
    wisci_ii: int | None = Field(default=None, ge=0, le=20)
    asia_grade: AISGrade | None = None
    asia_motor_uems: int | None = Field(default=None, ge=0, le=50)
    asia_motor_lems: int | None = Field(default=None, ge=0, le=50)
    asia_sensory_lt: int | None = Field(default=None, ge=0, le=112)
    asia_sensory_pp: int | None = Field(default=None, ge=0, le=112)

    # Stroke motor recovery & acute clinical scales
    fugl_meyer_ue: int | None = Field(default=None, ge=0, le=66)
    fugl_meyer_le: int | None = Field(default=None, ge=0, le=34)
    nihss: int | None = Field(default=None, ge=0, le=42)
    barthel_mbi: int | None = Field(default=None, ge=0, le=100)
    mrs: int | None = Field(default=None, ge=0, le=6)

    # General spasticity / notes / imaging
    ashworth_spasticity_max: float | None = Field(default=None, ge=0.0, le=4.0)
    medications: list[str] = Field(default_factory=list)
    therapist_notes: str | None = None
    structural_imaging_ref: str | None = None

    @field_validator("ashworth_spasticity_max")
    @classmethod
    def _validate_ashworth(cls, value: float | None) -> float | None:
        if value is not None and value not in _VALID_ASHWORTH_VALUES:
            raise ValueError(
                f"ashworth_spasticity_max must be one of {sorted(_VALID_ASHWORTH_VALUES)}"
            )
        return value


class Session(_ContractModel):
    """Single longitudinal clinical BCI training or evaluation visit (BIDS sub-/ses-)."""

    session_id: str = Field(..., pattern=r"^ses-[A-Za-z0-9_-]+$")
    subject_id: str = Field(..., pattern=r"^sub-[A-Za-z0-9_-]+$")
    session_index: int = Field(..., ge=1)
    session_datetime_utc: datetime
    protocol_phase: str = Field(..., min_length=1)
    nearest_assessment_id: str | None = None
    duration_sec: float | None = Field(default=None, gt=0)
    operator_id: str | None = None
    impedance_ok: bool | None = None
    clinical_notes: str | None = None

    @field_validator("session_datetime_utc")
    @classmethod
    def _ensure_tz_utc(cls, dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)


class RecordingStream(_ContractModel):
    """Immutable index entry pointing to a Zarr v3 multidimensional electrophysiology array."""

    stream_id: str = Field(..., min_length=1)
    subject_id: str = Field(..., pattern=r"^sub-[A-Za-z0-9_-]+$")
    session_id: str = Field(..., pattern=r"^ses-[A-Za-z0-9_-]+$")
    modality: SignalModality
    sampling_rate_hz: float = Field(..., gt=0)
    n_channels: int = Field(..., ge=1)
    n_samples: int = Field(..., ge=1)
    duration_sec: float = Field(..., gt=0)
    channel_names: list[str] = Field(..., min_length=1)
    channel_units: list[str] = Field(..., min_length=1)
    start_timestamp_utc: datetime
    zarr_path: str = Field(..., min_length=1)
    source_file: str | None = None
    source_sha256: str | None = None
    hardware_device: str | None = None
    reference_scheme: SpatialReference = SpatialReference.RAW
    bids_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("start_timestamp_utc")
    @classmethod
    def _ensure_tz_utc(cls, dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)

    @model_validator(mode="after")
    def _validate_channel_dimensions(self) -> RecordingStream:
        if len(self.channel_names) != self.n_channels:
            raise ValueError(
                f"len(channel_names)={len(self.channel_names)} != n_channels={self.n_channels}"
            )
        if len(self.channel_units) != self.n_channels:
            raise ValueError(
                f"len(channel_units)={len(self.channel_units)} != n_channels={self.n_channels}"
            )
        return self


class InterventionParams(_ContractModel):
    """Closed-loop stimulation, VR feedback, or robotic actuation parameters."""

    intervention_id: str = Field(..., min_length=1)
    subject_id: str = Field(..., pattern=r"^sub-[A-Za-z0-9_-]+$")
    session_id: str = Field(..., pattern=r"^ses-[A-Za-z0-9_-]+$")
    intervention_type: InterventionType
    start_offset_sec: float = Field(..., ge=0.0)
    end_offset_sec: float | None = Field(default=None, ge=0.0)
    target_muscle_or_region: str | None = None
    frequency_hz: float | None = Field(default=None, ge=0.0)
    pulse_width_us: float | None = Field(default=None, ge=0.0)
    amplitude_ma: float | None = Field(default=None, ge=0.0)
    vr_environment: str | None = None
    assistance_level_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    extra_params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_offsets(self) -> InterventionParams:
        if self.end_offset_sec is not None and self.end_offset_sec < self.start_offset_sec:
            raise ValueError("end_offset_sec cannot be less than start_offset_sec")
        return self


class EventMarker(_ContractModel):
    """Time-synchronized trial cue, VR transition, FES trigger, or artifact span."""

    event_id: str = Field(..., min_length=1)
    subject_id: str = Field(..., pattern=r"^sub-[A-Za-z0-9_-]+$")
    session_id: str = Field(..., pattern=r"^ses-[A-Za-z0-9_-]+$")
    stream_id: str = Field(..., min_length=1)
    domain: EventDomain
    label: str = Field(..., min_length=1)
    onset_sec: float = Field(..., ge=0.0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    onset_sample: int | None = Field(default=None, ge=0)
    value: float | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class PreprocessingConfig(_ContractModel):
    """Declarative preprocessing specification used to derive versioned datasets."""

    pipeline_name: str = Field(..., min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    pipeline_version: str = Field(default="1.0.0", min_length=1)
    bandpass_low_hz: float | None = Field(default=None, ge=0.0)
    bandpass_high_hz: float | None = Field(default=None, gt=0.0)
    filter_order: int = Field(default=4, ge=1, le=12)
    notch_hz: float | None = Field(default=None, gt=0.0)
    notch_q: float = Field(default=30.0, gt=0.0)
    target_sampling_rate_hz: float | None = Field(default=None, gt=0.0)
    spatial_reference: SpatialReference = SpatialReference.RAW
    extra_steps: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_bandpass(self) -> PreprocessingConfig:
        if (
            self.bandpass_low_hz is not None
            and self.bandpass_high_hz is not None
            and self.bandpass_high_hz <= self.bandpass_low_hz
        ):
            raise ValueError("bandpass_high_hz must be strictly greater than bandpass_low_hz")
        return self

    def compute_config_hash(self, parent_stream_id: str) -> str:
        """Compute deterministic SHA-256 lineage hash for a stream + preprocessing config."""
        canonical_payload = {
            "parent_stream_id": parent_stream_id,
            "pipeline_name": self.pipeline_name,
            "pipeline_version": self.pipeline_version,
            "bandpass_low_hz": self.bandpass_low_hz,
            "bandpass_high_hz": self.bandpass_high_hz,
            "filter_order": self.filter_order,
            "notch_hz": self.notch_hz,
            "notch_q": self.notch_q,
            "target_sampling_rate_hz": self.target_sampling_rate_hz,
            "spatial_reference": str(self.spatial_reference),
            "extra_steps": self.extra_steps,
        }
        serialized = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class DerivedDataset(_ContractModel):
    """Lineage record for a preprocessed signal array in the Feature Store (derived.zarr)."""

    derived_id: str = Field(..., min_length=1)
    parent_stream_id: str = Field(..., min_length=1)
    subject_id: str = Field(..., pattern=r"^sub-[A-Za-z0-9_-]+$")
    session_id: str = Field(..., pattern=r"^ses-[A-Za-z0-9_-]+$")
    pipeline_name: str = Field(..., min_length=1)
    pipeline_version: str = Field(..., min_length=1)
    bandpass_low_hz: float | None = Field(default=None, ge=0.0)
    bandpass_high_hz: float | None = Field(default=None, gt=0.0)
    notch_hz: float | None = Field(default=None, gt=0.0)
    target_sampling_rate_hz: float | None = Field(default=None, gt=0.0)
    n_channels: int = Field(..., ge=1)
    n_samples: int = Field(..., ge=1)
    sampling_rate_hz: float = Field(..., gt=0)
    spatial_reference: SpatialReference = SpatialReference.RAW
    zarr_path: str = Field(..., min_length=1)
    config_hash: str = Field(..., min_length=16)
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    extra_steps: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("created_at_utc")
    @classmethod
    def _ensure_tz_utc(cls, dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)

    @model_validator(mode="after")
    def _validate_bandpass(self) -> DerivedDataset:
        if (
            self.bandpass_low_hz is not None
            and self.bandpass_high_hz is not None
            and self.bandpass_high_hz <= self.bandpass_low_hz
        ):
            raise ValueError("bandpass_high_hz must be strictly greater than bandpass_low_hz")
        return self


class BiomarkerRecord(_ContractModel):
    """Versioned neurophysiological biomarker vector stored in the Feature Store."""

    biomarker_id: str = Field(..., min_length=1)
    stream_id: str = Field(..., min_length=1)
    subject_id: str = Field(..., pattern=r"^sub-[A-Za-z0-9_-]+$")
    session_id: str = Field(..., pattern=r"^ses-[A-Za-z0-9_-]+$")
    derived_pipeline: str | None = None
    feature_version: str = Field(default="1.0.0", min_length=1)
    rel_delta: float | None = Field(default=None, ge=0.0, le=1.0)
    rel_theta: float | None = Field(default=None, ge=0.0, le=1.0)
    rel_alpha_mu: float | None = Field(default=None, ge=0.0, le=1.0)
    rel_beta: float | None = Field(default=None, ge=0.0, le=1.0)
    rel_gamma: float | None = Field(default=None, ge=0.0, le=1.0)
    erd_mu_pct: float | None = None
    erd_beta_pct: float | None = None
    bsi_1_30hz: float | None = Field(default=None, ge=0.0, le=1.0)
    cmc_beta_max: float | None = Field(default=None, ge=0.0, le=1.0)
    computed_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    extra_metrics: dict[str, Any] = Field(default_factory=dict)

    @field_validator("computed_at_utc")
    @classmethod
    def _ensure_tz_utc(cls, dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)


def export_json_schemas() -> dict[str, dict[str, Any]]:
    """Export JSON Schema (draft 2020-12) definitions for all core entities."""
    models: list[type[BaseModel]] = [
        Subject,
        ClinicalAssessment,
        Session,
        RecordingStream,
        InterventionParams,
        EventMarker,
        PreprocessingConfig,
        DerivedDataset,
        BiomarkerRecord,
    ]
    return {model.__name__: model.model_json_schema() for model in models}
