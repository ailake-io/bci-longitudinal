"""Leakage-free subject-strict ML splits and PyTorch DataLoader for BCI windows."""

from bci_longitudinal.ml.dataloader import LongitudinalWindowDataset, create_dataloaders
from bci_longitudinal.ml.splits import (
    DataLeakageError,
    SubjectStrictSplitter,
    assert_no_subject_leakage,
)

__all__ = [
    "DataLeakageError",
    "LongitudinalWindowDataset",
    "SubjectStrictSplitter",
    "assert_no_subject_leakage",
    "create_dataloaders",
]
