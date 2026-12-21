"""Reproducible PyTorch EEGNet longitudinal benchmark runner."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel
from torch import nn

from bci_longitudinal.ml.dataloader import create_dataloaders
from bci_longitudinal.ml.models import EEGNet
from bci_longitudinal.ml.splits import SubjectStrictSplitter, TemporalForwardSplitter
from bci_longitudinal.query.engine import ClinicalFilter
from bci_longitudinal.schema.models import SignalModality
from bci_longitudinal.storage.lakehouse import BCILakehouse


class BenchmarkResult(BaseModel):
    """Structured evaluation report from an EEGNet longitudinal BCI benchmark."""

    split_mode: Literal["subject_strict", "temporal_forward"]
    derived_pipeline: str | None
    event_labels: list[str]
    n_channels: int
    n_window_samples: int
    epochs: int
    n_train_windows: int
    n_val_windows: int
    n_test_windows: int
    train_accuracy: float
    val_accuracy: float | None
    test_accuracy: float
    test_macro_f1: float
    per_session_test_accuracy: dict[str, float]


def _macro_f1(y_true: list[int], y_pred: list[int], n_classes: int) -> float:
    if not y_true:
        return 0.0
    t_arr = np.array(y_true, dtype=np.int64)
    p_arr = np.array(y_pred, dtype=np.int64)
    f1s: list[float] = []
    for cls in range(n_classes):
        tp = int(np.sum((t_arr == cls) & (p_arr == cls)))
        fp = int(np.sum((t_arr != cls) & (p_arr == cls)))
        fn = int(np.sum((t_arr == cls) & (p_arr != cls)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def run_eegnet_benchmark(
    lakehouse: BCILakehouse,
    event_labels: Sequence[str] = ("MI_LEFT_HAND", "MI_RIGHT_HAND", "GAIT_IMAGERY", "REST"),
    window_sec: float = 2.0,
    split_mode: Literal["subject_strict", "temporal_forward"] = "subject_strict",
    clinical_filter: ClinicalFilter | None = None,
    derived_pipeline: str | None = None,
    qc_filter: bool = False,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 42,
    preload: bool = True,
) -> BenchmarkResult:
    """Train and evaluate EEGNet directly over a BCILakehouse with zero-leakage guarantees."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    splitter: SubjectStrictSplitter | TemporalForwardSplitter
    if split_mode == "temporal_forward":
        splitter = TemporalForwardSplitter(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)
    else:
        splitter = SubjectStrictSplitter(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=seed)

    resolved_filter = clinical_filter
    if resolved_filter is None:
        resolved_filter = ClinicalFilter(modalities=[SignalModality.EEG])
    elif resolved_filter.modalities is None:
        resolved_filter = resolved_filter.model_copy(
            update={"modalities": [SignalModality.EEG]}
        )

    loaders = create_dataloaders(
        lakehouse=lakehouse,
        window_sec=window_sec,
        clinical_filter=resolved_filter,
        derived_pipeline=derived_pipeline,
        event_labels=list(event_labels),
        splitter=splitter,
        batch_size=batch_size,
        normalize="zscore",
        qc_filter=qc_filter,
        preload=preload,
    )

    train_ds = loaders["train"].dataset
    val_ds = loaders["val"].dataset
    test_ds = loaders["test"].dataset
    n_train = len(train_ds)  # type: ignore[arg-type]
    n_val = len(val_ds)  # type: ignore[arg-type]
    n_test = len(test_ds)  # type: ignore[arg-type]

    if n_train == 0 or n_test == 0:
        raise ValueError(
            f"Insufficient labelled windows for benchmark (train={n_train}, test={n_test}). "
            f"Check event_labels={list(event_labels)} and clinical_filter."
        )

    sample_item = train_ds[0]
    n_channels, n_samples = int(sample_item["signal"].shape[0]), int(sample_item["signal"].shape[1])
    active_labels = sorted(train_ds.label_encoder.keys())  # type: ignore[attr-defined]
    n_classes = max(2, len(active_labels))

    model = EEGNet(
        n_channels=n_channels,
        n_samples=n_samples,
        n_classes=n_classes,
        kernel_length=max(8, min(64, n_samples // 4)),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for _epoch in range(epochs):
        model.train()
        for batch in loaders["train"]:
            x = batch["signal"]
            y = batch["label_idx"].long()
            valid = y >= 0
            if not valid.any():
                continue
            optimizer.zero_grad()
            logits = model(x[valid])
            loss = criterion(logits, y[valid])
            loss.backward()
            optimizer.step()

    def _evaluate(loader: torch.utils.data.DataLoader) -> tuple[float, float, dict[str, float]]:
        model.eval()
        y_true: list[int] = []
        y_pred: list[int] = []
        ses_hits: dict[str, list[int]] = {}
        with torch.no_grad():
            for batch in loader:
                x = batch["signal"]
                y = batch["label_idx"].long()
                preds = model(x).argmax(dim=1)
                triples = zip(y.tolist(), preds.tolist(), batch["session_id"], strict=True)
                for yt, yp, ses in triples:
                    if yt < 0:
                        continue
                    y_true.append(yt)
                    y_pred.append(yp)
                    ses_hits.setdefault(str(ses), []).append(1 if yt == yp else 0)
        acc = (
            float(np.mean([a == b for a, b in zip(y_true, y_pred, strict=True)]))
            if y_true
            else 0.0
        )
        f1 = _macro_f1(y_true, y_pred, n_classes=n_classes)
        per_ses = {ses: round(float(np.mean(hits)), 4) for ses, hits in sorted(ses_hits.items())}
        return round(acc, 4), round(f1, 4), per_ses

    train_acc, _, _ = _evaluate(loaders["train"])
    val_acc: float | None = None
    if n_val > 0:
        val_acc, _, _ = _evaluate(loaders["val"])
    test_acc, test_f1, per_ses_acc = _evaluate(loaders["test"])

    return BenchmarkResult(
        split_mode=split_mode,
        derived_pipeline=derived_pipeline,
        event_labels=active_labels,
        n_channels=n_channels,
        n_window_samples=n_samples,
        epochs=epochs,
        n_train_windows=n_train,
        n_val_windows=n_val,
        n_test_windows=n_test,
        train_accuracy=train_acc,
        val_accuracy=val_acc,
        test_accuracy=test_acc,
        test_macro_f1=test_f1,
        per_session_test_accuracy=per_ses_acc,
    )
