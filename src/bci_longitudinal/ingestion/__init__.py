"""Ingestion pipelines for EDF/BDF electrophysiology, clinical CSVs, and synthetic cohorts."""

from bci_longitudinal.ingestion.edf_ingestor import (
    IngestionResult,
    ingest_clinical_csv,
    ingest_edf_recording,
)
from bci_longitudinal.ingestion.synthetic import (
    SyntheticDatasetResult,
    generate_synthetic_lakehouse,
)

__all__ = [
    "IngestionResult",
    "SyntheticDatasetResult",
    "generate_synthetic_lakehouse",
    "ingest_clinical_csv",
    "ingest_edf_recording",
]
