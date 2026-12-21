"""Leakage-free ML splitters, domain alignment, classical/Riemannian & EEGNet decoders."""

from bci_longitudinal.ml.alignment import (
    apply_euclidean_alignment,
    compute_trial_covariances,
)
from bci_longitudinal.ml.benchmark import (
    BenchmarkResult,
    DecoderName,
    run_bci_benchmark,
    run_decoder_suite,
    run_eegnet_benchmark,
)
from bci_longitudinal.ml.dataloader import LongitudinalWindowDataset, create_dataloaders
from bci_longitudinal.ml.decoders import (
    CSPLDAClassifier,
    RiemannianMDMClassifier,
    RiemannianTSClassifier,
    riemannian_distance,
    riemannian_mean,
    tangent_space_project,
)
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
    "CSPLDAClassifier",
    "DataLeakageError",
    "DecoderName",
    "EEGNet",
    "LongitudinalWindowDataset",
    "MultimodalWindowDataset",
    "RiemannianMDMClassifier",
    "RiemannianTSClassifier",
    "SubjectStrictSplitter",
    "TemporalForwardSplitter",
    "TemporalLeakageError",
    "apply_euclidean_alignment",
    "assert_no_subject_leakage",
    "assert_no_temporal_leakage",
    "build_multimodal_window_index",
    "compute_trial_covariances",
    "create_dataloaders",
    "create_multimodal_dataloaders",
    "riemannian_distance",
    "riemannian_mean",
    "run_bci_benchmark",
    "run_decoder_suite",
    "run_eegnet_benchmark",
    "tangent_space_project",
]
