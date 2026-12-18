"""Ingestion pipelines for EDF/BDF, XDF (LSL), PhysioNet EEGMMI, clinical CSVs, and demos."""

from bci_longitudinal.ingestion.edf_ingestor import (
    IngestionResult,
    ingest_clinical_csv,
    ingest_edf_recording,
)
from bci_longitudinal.ingestion.physionet import (
    PhysioNetFetchResult,
    download_physionet_edf,
    fetch_physionet_eegmmi,
    map_physionet_annotation,
    normalize_physionet_channel_name,
)
from bci_longitudinal.ingestion.synthetic import (
    SyntheticDatasetResult,
    generate_synthetic_lakehouse,
)
from bci_longitudinal.ingestion.xdf_ingestor import (
    XDFIngestionResult,
    ingest_xdf_recording,
    write_synthetic_xdf,
)

__all__ = [
    "IngestionResult",
    "PhysioNetFetchResult",
    "SyntheticDatasetResult",
    "XDFIngestionResult",
    "download_physionet_edf",
    "fetch_physionet_eegmmi",
    "generate_synthetic_lakehouse",
    "ingest_clinical_csv",
    "ingest_edf_recording",
    "ingest_xdf_recording",
    "map_physionet_annotation",
    "normalize_physionet_channel_name",
    "write_synthetic_xdf",
]
