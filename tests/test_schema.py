"""Unit tests for Pydantic v2 schema contracts and canonical schema.yaml parity."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from bci_longitudinal.schema import (
    AISGrade,
    BiologicalSex,
    ClinicalAssessment,
    Etiology,
    InterventionParams,
    InterventionType,
    PreprocessingConfig,
    RecordingStream,
    SignalModality,
    SpatialReference,
    Subject,
    export_json_schemas,
)


def test_subject_valid_and_date_validation() -> None:
    sub = Subject(
        subject_id="sub-wanr01",
        cohort="WANR-2026",
        site_id="BR-SP-01",
        sex=BiologicalSex.M,
        birth_year=1988,
        etiology=Etiology.SCI_TRAUMATIC,
        lesion_level_or_territory="T4",
        lesion_onset_date=date(2023, 5, 1),
        enrollment_date=date(2026, 1, 15),
    )
    assert sub.subject_id == "sub-wanr01"

    # Lesion onset after enrollment must fail
    with pytest.raises(ValidationError):
        Subject(
            subject_id="sub-bad01",
            cohort="WANR-2026",
            site_id="BR-SP-01",
            sex=BiologicalSex.F,
            etiology=Etiology.SCI_TRAUMATIC,
            lesion_onset_date=date(2026, 6, 1),
            enrollment_date=date(2026, 1, 15),
        )

    # Non-BIDS subject_id pattern must fail
    with pytest.raises(ValidationError):
        Subject(
            subject_id="patient_001",
            cohort="WANR-2026",
            site_id="BR-SP-01",
            sex=BiologicalSex.F,
            etiology=Etiology.STROKE_ISCHEMIC,
            enrollment_date=date(2026, 1, 15),
        )


def test_clinical_assessment_scale_bounds() -> None:
    ca = ClinicalAssessment(
        assessment_id="asm-001",
        subject_id="sub-001",
        assessment_date=date(2026, 2, 1),
        wisci_ii=12,
        asia_grade=AISGrade.C,
        asia_motor_lems=24,
        fugl_meyer_ue=42,
        fugl_meyer_le=28,
        ashworth_spasticity_max=1.5,
    )
    assert ca.wisci_ii == 12

    # Out-of-range WISCI-II (>20)
    with pytest.raises(ValidationError):
        ClinicalAssessment(
            assessment_id="asm-bad-1",
            subject_id="sub-001",
            assessment_date=date(2026, 2, 1),
            wisci_ii=25,
        )

    # Out-of-range Fugl-Meyer UE (>66)
    with pytest.raises(ValidationError):
        ClinicalAssessment(
            assessment_id="asm-bad-2",
            subject_id="sub-001",
            assessment_date=date(2026, 2, 1),
            fugl_meyer_ue=70,
        )

    # Invalid Modified Ashworth value (2.5 is not on the scale)
    with pytest.raises(ValidationError):
        ClinicalAssessment(
            assessment_id="asm-bad-3",
            subject_id="sub-001",
            assessment_date=date(2026, 2, 1),
            ashworth_spasticity_max=2.5,
        )


def test_recording_stream_channel_dimension_validation() -> None:
    with pytest.raises(ValidationError):
        RecordingStream(
            stream_id="str-1",
            subject_id="sub-001",
            session_id="ses-001",
            modality=SignalModality.EEG,
            sampling_rate_hz=250.0,
            n_channels=3,
            n_samples=1000,
            duration_sec=4.0,
            channel_names=["C3", "Cz"],  # mismatch
            channel_units=["uV", "uV", "uV"],
            start_timestamp_utc=datetime(2026, 1, 1, 12, 0, tzinfo=UTC),
            zarr_path="sub-001/ses-001/str-1",
        )


def test_intervention_and_preprocessing_constraints() -> None:
    with pytest.raises(ValidationError):
        InterventionParams(
            intervention_id="int-1",
            subject_id="sub-001",
            session_id="ses-001",
            intervention_type=InterventionType.FES,
            start_offset_sec=10.0,
            end_offset_sec=5.0,
        )

    with pytest.raises(ValidationError):
        PreprocessingConfig(
            pipeline_name="bad_bp",
            bandpass_low_hz=30.0,
            bandpass_high_hz=8.0,
        )

    cfg1 = PreprocessingConfig(
        pipeline_name="mu_beta",
        bandpass_low_hz=8.0,
        bandpass_high_hz=30.0,
        spatial_reference=SpatialReference.CAR,
    )
    cfg2 = PreprocessingConfig(
        pipeline_name="mu_beta",
        bandpass_low_hz=8.0,
        bandpass_high_hz=30.0,
        spatial_reference=SpatialReference.CAR,
    )
    assert cfg1.compute_config_hash("str-1") == cfg2.compute_config_hash("str-1")
    assert cfg1.compute_config_hash("str-1") != cfg1.compute_config_hash("str-2")


def test_yaml_schema_parity_with_pydantic_export() -> None:
    yaml_path = Path(__file__).resolve().parents[1] / "schemas" / "schema.yaml"
    spec = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    yaml_entities = set(spec["entities"].keys())
    exported = set(export_json_schemas().keys())
    assert yaml_entities.issubset(exported)
