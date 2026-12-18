"""BCI Longitudinal Schema & Lightweight Lakehouse Engine."""

from bci_longitudinal.ingestion import (
    IngestionResult,
    SyntheticDatasetResult,
    generate_synthetic_lakehouse,
    ingest_clinical_csv,
    ingest_edf_recording,
)
from bci_longitudinal.ml import (
    DataLeakageError,
    LongitudinalWindowDataset,
    SubjectStrictSplitter,
    assert_no_subject_leakage,
    create_dataloaders,
)
from bci_longitudinal.query import ClinicalFilter, LakehouseQueryEngine
from bci_longitudinal.schema import (
    SCHEMA_VERSION,
    AISGrade,
    BiologicalSex,
    ClinicalAssessment,
    DerivedDataset,
    Etiology,
    EventDomain,
    EventMarker,
    InterventionParams,
    InterventionType,
    PreprocessingConfig,
    RecordingStream,
    Session,
    SignalModality,
    SpatialReference,
    SplitPartition,
    Subject,
    export_json_schemas,
)
from bci_longitudinal.storage import BCILakehouse, SignalZarrStore

__version__ = SCHEMA_VERSION

__all__ = [
    "SCHEMA_VERSION",
    "AISGrade",
    "BCILakehouse",
    "BiologicalSex",
    "ClinicalAssessment",
    "ClinicalFilter",
    "DataLeakageError",
    "DerivedDataset",
    "Etiology",
    "EventDomain",
    "EventMarker",
    "IngestionResult",
    "InterventionParams",
    "InterventionType",
    "LakehouseQueryEngine",
    "LongitudinalWindowDataset",
    "PreprocessingConfig",
    "RecordingStream",
    "Session",
    "SignalModality",
    "SignalZarrStore",
    "SpatialReference",
    "SplitPartition",
    "Subject",
    "SubjectStrictSplitter",
    "SyntheticDatasetResult",
    "assert_no_subject_leakage",
    "create_dataloaders",
    "export_json_schemas",
    "generate_synthetic_lakehouse",
    "ingest_clinical_csv",
    "ingest_edf_recording",
]
