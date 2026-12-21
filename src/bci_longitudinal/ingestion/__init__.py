"""Ingestion pipelines for EDF/BDF, XDF (LSL), PhysioNet, Liu2024 Stroke, CSVs, and demos."""

from bci_longitudinal.ingestion.edf_ingestor import (
    IngestionResult,
    ingest_clinical_csv,
    ingest_edf_recording,
)
from bci_longitudinal.ingestion.liu2024 import (
    Liu2024FetchResult,
    fetch_liu2024_stroke,
    ingest_liu2024_from_dir,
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
    "Liu2024FetchResult",
    "PhysioNetFetchResult",
    "SyntheticDatasetResult",
    "XDFIngestionResult",
    "download_physionet_edf",
    "fetch_liu2024_stroke",
    "fetch_physionet_eegmmi",
    "generate_synthetic_lakehouse",
    "ingest_clinical_csv",
    "ingest_edf_recording",
    "ingest_liu2024_from_dir",
    "ingest_xdf_recording",
    "map_physionet_annotation",
    "normalize_physionet_channel_name",
    "write_synthetic_xdf",
]
