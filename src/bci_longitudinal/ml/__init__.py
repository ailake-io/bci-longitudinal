"""Leakage-free ML splitters, multimodal DataLoaders, and EEGNet benchmarks."""

from bci_longitudinal.ml.benchmark import BenchmarkResult, run_eegnet_benchmark
from bci_longitudinal.ml.dataloader import LongitudinalWindowDataset, create_dataloaders
from bci_longitudinal.ml.models import EEGNet
from bci_longitudinal.ml.multimodal import (
    MultimodalWindowDataset,
    build_multimodal_window_index,
    create_multimodal_dataloaders,
)
from bci_longitudinal.ml.splits import (
    DataLeakageError,
    SubjectStrictSplitter,
    TemporalForwardSplitter,
    TemporalLeakageError,
    assert_no_subject_leakage,
    assert_no_temporal_leakage,
)

__all__ = [
    "BenchmarkResult",
    "DataLeakageError",
    "EEGNet",
    "LongitudinalWindowDataset",
    "MultimodalWindowDataset",
    "SubjectStrictSplitter",
    "TemporalForwardSplitter",
    "TemporalLeakageError",
    "assert_no_subject_leakage",
    "assert_no_temporal_leakage",
    "build_multimodal_window_index",
    "create_dataloaders",
    "create_multimodal_dataloaders",
    "run_eegnet_benchmark",
]
