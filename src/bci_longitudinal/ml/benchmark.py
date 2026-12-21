"""Reproducible longitudinal BCI benchmark runner (EEGNet, CSP+LDA, Riemannian MDM & TS + EA)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from bci_longitudinal.ml.alignment import apply_euclidean_alignment
from bci_longitudinal.ml.dataloader import LongitudinalWindowDataset
from bci_longitudinal.ml.decoders import (
    CSPLDAClassifier,
    RiemannianMDMClassifier,
    RiemannianTSClassifier,
)
from bci_longitudinal.ml.models import EEGNet
from bci_longitudinal.ml.splits import (
    SubjectStrictSplitter,
    TemporalForwardSplitter,
    assert_no_subject_leakage,
    assert_no_temporal_leakage,
)
from bci_longitudinal.qc.engine import QCThresholds, SignalQCEngine
from bci_longitudinal.query.engine import ClinicalFilter, LakehouseQueryEngine
from bci_longitudinal.schema.models import SignalModality
from bci_longitudinal.storage.lakehouse import BCILakehouse

DecoderName = Literal["eegnet", "csp_lda", "riemann_mdm", "riemann_ts"]


class BenchmarkResult(BaseModel):
    """Structured evaluation report from a zero-leakage longitudinal BCI benchmark."""

    decoder: DecoderName = "eegnet"
    euclidean_alignment: bool = False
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


def _score_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    session_ids: Sequence[str],
    n_classes: int,
) -> tuple[float, float, dict[str, float]]:
    if len(y_true) == 0:
        return 0.0, 0.0, {}
    yt_list = [int(v) for v in y_true]
    yp_list = [int(v) for v in y_pred]
    ses_hits: dict[str, list[int]] = {}
    for yt, yp, ses in zip(yt_list, yp_list, session_ids, strict=True):
        ses_hits.setdefault(str(ses), []).append(1 if yt == yp else 0)
    acc = float(np.mean([a == b for a, b in zip(yt_list, yp_list, strict=True)]))
    f1 = _macro_f1(yt_list, yp_list, n_classes=n_classes)
    per_ses = {ses: round(float(np.mean(hits)), 4) for ses, hits in sorted(ses_hits.items())}
    return round(acc, 4), round(f1, 4), per_ses


def _load_split_arrays(
    lakehouse: BCILakehouse,
    split_df: Any,
    label_encoder: dict[str, int],
    normalize_zscore: bool,
    euclidean_alignment: bool,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if split_df.is_empty():
        return np.empty((0, 0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64), []

    ds = LongitudinalWindowDataset(
        lakehouse=lakehouse,
        window_index=split_df,
        normalize="none",
        label_encoder=label_encoder,
        preload=False,
    )
    signals: list[np.ndarray] = []
    labels: list[int] = []
    sessions: list[str] = []
    for i in range(len(ds)):
        item = ds[i]
        if item["label_idx"] < 0:
            continue
        signals.append(item["signal"].numpy())
        labels.append(int(item["label_idx"]))
        sessions.append(str(item["session_id"]))

    if not signals:
        return np.empty((0, 0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64), []

    x_arr = np.stack(signals, axis=0).astype(np.float32)
    y_arr = np.asarray(labels, dtype=np.int64)

    if euclidean_alignment:
        x_arr = apply_euclidean_alignment(x_arr, group_ids=sessions)

    if normalize_zscore:
        mean = x_arr.mean(axis=2, keepdims=True)
        std = x_arr.std(axis=2, keepdims=True)
        x_arr = (x_arr - mean) / np.where(std < 1e-6, 1.0, std)

    return x_arr, y_arr, sessions


def run_bci_benchmark(
    lakehouse: BCILakehouse,
    decoder: DecoderName = "eegnet",
    euclidean_alignment: bool = False,
    event_labels: Sequence[str] = ("MI_LEFT_HAND", "MI_RIGHT_HAND", "GAIT_IMAGERY", "REST"),
    window_sec: float = 2.0,
    split_mode: Literal["subject_strict", "temporal_forward"] = "subject_strict",
    clinical_filter: ClinicalFilter | None = None,
    derived_pipeline: str | None = None,
    qc_filter: bool = False,
    qc_thresholds: QCThresholds | None = None,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 42,
) -> BenchmarkResult:
    """Train and evaluate a BCI decoder (EEGNet, CSP+LDA, Riemannian MDM/TS) with zero leakage.

    When ``euclidean_alignment=True``, applies unsupervised per-session Euclidean Alignment
    (He & Wu, 2020) independently within each partition to mitigate cross-subject and
    longitudinal covariate shift without any label leakage.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    resolved_filter = clinical_filter
    if resolved_filter is None:
        resolved_filter = ClinicalFilter(modalities=[SignalModality.EEG])
    elif resolved_filter.modalities is None:
        resolved_filter = resolved_filter.model_copy(
            update={"modalities": [SignalModality.EEG]}
        )

    engine = LakehouseQueryEngine(lakehouse)
    window_index = engine.build_window_index(
        window_sec=window_sec,
        clinical_filter=resolved_filter,
        derived_pipeline=derived_pipeline,
        event_labels=list(event_labels),
    )

    if qc_filter and not window_index.is_empty():
        window_index = SignalQCEngine(thresholds=qc_thresholds).filter_window_index(
            lakehouse=lakehouse,
            window_index=window_index,
            drop_failed=True,
        )

    splitter: SubjectStrictSplitter | TemporalForwardSplitter
    if split_mode == "temporal_forward":
        splitter = TemporalForwardSplitter(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)
    else:
        splitter = SubjectStrictSplitter(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=seed)

    split_frames = splitter.split(window_index)
    if isinstance(splitter, TemporalForwardSplitter):
        assert_no_temporal_leakage(split_frames, order_col=splitter.order_col)
    else:
        assert_no_subject_leakage(split_frames)

    active_labels = sorted(
        {str(lbl) for lbl in window_index["event_label"].drop_nulls().unique().to_list()}
    )
    shared_encoder = {lbl: idx for idx, lbl in enumerate(active_labels)}
    n_classes = max(2, len(active_labels))

    # Z-score per channel/trial benefits EEGNet; covariance-based decoders preserve spatial variance
    use_zscore = decoder == "eegnet"
    x_tr, y_tr, ses_tr = _load_split_arrays(
        lakehouse, split_frames["train"], shared_encoder, use_zscore, euclidean_alignment
    )
    x_va, y_va, ses_va = _load_split_arrays(
        lakehouse, split_frames["val"], shared_encoder, use_zscore, euclidean_alignment
    )
    x_te, y_te, ses_te = _load_split_arrays(
        lakehouse, split_frames["test"], shared_encoder, use_zscore, euclidean_alignment
    )

    if len(y_tr) == 0 or len(y_te) == 0:
        raise ValueError(
            f"Insufficient labelled windows for benchmark (train={len(y_tr)}, test={len(y_te)}). "
            f"Check event_labels={list(event_labels)} and clinical_filter."
        )

    n_channels, n_samples = int(x_tr.shape[1]), int(x_tr.shape[2])

    if decoder == "eegnet":
        model = EEGNet(
            n_channels=n_channels,
            n_samples=n_samples,
            n_classes=n_classes,
            kernel_length=max(8, min(64, n_samples // 4)),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        tr_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
            batch_size=batch_size,
            shuffle=True,
        )
        for _ in range(epochs):
            model.train()
            for bx, by in tr_loader:
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()

        def _predict_nn(arr: np.ndarray) -> np.ndarray:
            if len(arr) == 0:
                return np.empty((0,), dtype=np.int64)
            model.eval()
            preds: list[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(arr), max(batch_size, 64)):
                    logits = model(torch.from_numpy(arr[start : start + max(batch_size, 64)]))
                    preds.append(logits.argmax(dim=1).numpy())
            return np.concatenate(preds, axis=0)

        p_tr = _predict_nn(x_tr)
        p_va = _predict_nn(x_va)
        p_te = _predict_nn(x_te)
        effective_epochs = epochs
    else:
        clf: CSPLDAClassifier | RiemannianMDMClassifier | RiemannianTSClassifier
        if decoder == "csp_lda":
            clf = CSPLDAClassifier()
        elif decoder == "riemann_mdm":
            clf = RiemannianMDMClassifier()
        elif decoder == "riemann_ts":
            clf = RiemannianTSClassifier()
        else:
            raise ValueError(f"Unknown decoder: '{decoder}'")

        clf.fit(x_tr, y_tr)
        p_tr = clf.predict(x_tr)
        p_va = clf.predict(x_va) if len(y_va) > 0 else np.empty((0,), dtype=np.int64)
        p_te = clf.predict(x_te)
        effective_epochs = 1

    train_acc, _, _ = _score_predictions(y_tr, p_tr, ses_tr, n_classes)
    val_acc: float | None = None
    if len(y_va) > 0:
        val_acc, _, _ = _score_predictions(y_va, p_va, ses_va, n_classes)
    test_acc, test_f1, per_ses_acc = _score_predictions(y_te, p_te, ses_te, n_classes)

    return BenchmarkResult(
        decoder=decoder,
        euclidean_alignment=euclidean_alignment,
        split_mode=split_mode,
        derived_pipeline=derived_pipeline,
        event_labels=active_labels,
        n_channels=n_channels,
        n_window_samples=n_samples,
        epochs=effective_epochs,
        n_train_windows=len(y_tr),
        n_val_windows=len(y_va),
        n_test_windows=len(y_te),
        train_accuracy=train_acc,
        val_accuracy=val_acc,
        test_accuracy=test_acc,
        test_macro_f1=test_f1,
        per_session_test_accuracy=per_ses_acc,
    )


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
    euclidean_alignment: bool = False,
) -> BenchmarkResult:
    """Backwards-compatible wrapper running EEGNet via ``run_bci_benchmark``."""
    _ = preload
    return run_bci_benchmark(
        lakehouse=lakehouse,
        decoder="eegnet",
        euclidean_alignment=euclidean_alignment,
        event_labels=event_labels,
        window_sec=window_sec,
        split_mode=split_mode,
        clinical_filter=clinical_filter,
        derived_pipeline=derived_pipeline,
        qc_filter=qc_filter,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
    )


def run_decoder_suite(
    lakehouse: BCILakehouse,
    event_labels: Sequence[str] = ("MI_LEFT_HAND", "MI_RIGHT_HAND", "REST"),
    window_sec: float = 2.0,
    split_mode: Literal["subject_strict", "temporal_forward"] = "subject_strict",
    clinical_filter: ClinicalFilter | None = None,
    derived_pipeline: str | None = None,
    epochs: int = 12,
    batch_size: int = 32,
    seed: int = 42,
) -> list[BenchmarkResult]:
    """Compare CSP+LDA, Riemannian MDM/TS, and EEGNet with and without Euclidean Alignment."""
    configs: list[tuple[DecoderName, bool]] = [
        ("csp_lda", False),
        ("csp_lda", True),
        ("riemann_mdm", True),
        ("riemann_ts", False),
        ("riemann_ts", True),
        ("eegnet", False),
        ("eegnet", True),
    ]
    return [
        run_bci_benchmark(
            lakehouse=lakehouse,
            decoder=dec,
            euclidean_alignment=use_ea,
            event_labels=event_labels,
            window_sec=window_sec,
            split_mode=split_mode,
            clinical_filter=clinical_filter,
            derived_pipeline=derived_pipeline,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        )
        for dec, use_ea in configs
    ]
