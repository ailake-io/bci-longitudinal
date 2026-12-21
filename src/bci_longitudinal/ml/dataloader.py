"""PyTorch Dataset and DataLoader reading Zarr v3 windows with strict subject splits."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset

from bci_longitudinal.ml.splits import (
    SubjectStrictSplitter,
    TemporalForwardSplitter,
    assert_no_subject_leakage,
    assert_no_temporal_leakage,
)
from bci_longitudinal.qc.engine import QCThresholds, SignalQCEngine
from bci_longitudinal.query.engine import ClinicalFilter, LakehouseQueryEngine
from bci_longitudinal.storage.lakehouse import BCILakehouse


class LongitudinalWindowDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset that lazily slices N-second windows from Zarr v3.

    Each item returns:
    - ``signal``: ``torch.Tensor`` of shape ``(n_channels, n_window_samples)`` (float32)
    - ``subject_id``, ``session_id``, ``stream_id``, ``window_id``: metadata strings
    - ``start_sec``, ``end_sec``: float offsets within the stream
    - ``event_label``: event label string (or ``""`` for sliding windows)
    - ``label_idx``: integer class ID (or ``-1`` when unlabelled)
    - Clinical scale targets (float32, ``nan`` if absent):
      ``wisci_ii``, ``asia_motor_lems``, ``fugl_meyer_ue``, ``fugl_meyer_le``
    """

    def __init__(
        self,
        lakehouse: BCILakehouse,
        window_index: pl.DataFrame,
        channel_indices: list[int] | None = None,
        normalize: Literal["none", "zscore"] = "none",
        label_encoder: dict[str, int] | None = None,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        preload: bool = False,
    ) -> None:
        self.lakehouse = lakehouse
        self.window_index = window_index
        self.channel_indices = channel_indices
        self.normalize = normalize
        self.transform = transform
        self.preload = preload

        self._rows: list[dict[str, Any]] = window_index.to_dicts()
        self._preloaded_signals: list[torch.Tensor] | None = None

        if label_encoder is not None:
            self.label_encoder = dict(label_encoder)
        else:
            unique_labels = sorted(
                {str(r["event_label"]) for r in self._rows if r.get("event_label") is not None}
            )
            self.label_encoder = {lbl: idx for idx, lbl in enumerate(unique_labels)}

        if self.preload and self._rows:
            self._preloaded_signals = [self._load_signal_tensor(row) for row in self._rows]

    def _load_signal_tensor(self, row: dict[str, Any]) -> torch.Tensor:
        arr = self.lakehouse.read_signal_window(
            zarr_path=row["zarr_path"],
            start_sample=int(row["start_sample"]),
            end_sample=int(row["end_sample"]),
            derived=bool(row["is_derived"]),
            channel_indices=self.channel_indices,
        )
        if self.normalize == "zscore":
            mean = arr.mean(axis=1, keepdims=True)
            std = arr.std(axis=1, keepdims=True)
            arr = (arr - mean) / np.where(std < 1e-6, 1.0, std)
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))

    @property
    def subject_ids(self) -> set[str]:
        return {str(r["subject_id"]) for r in self._rows}

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self._rows[idx]
        if self._preloaded_signals is not None:
            tensor = self._preloaded_signals[idx]
        else:
            tensor = self._load_signal_tensor(row)

        if self.transform is not None:
            tensor = self.transform(tensor)

        event_label = str(row["event_label"]) if row.get("event_label") is not None else ""
        label_idx = self.label_encoder.get(event_label, -1) if event_label else -1

        return {
            "signal": tensor,
            "window_id": str(row["window_id"]),
            "subject_id": str(row["subject_id"]),
            "session_id": str(row["session_id"]),
            "session_index": int(row.get("session_index", 1)),
            "stream_id": str(row["stream_id"]),
            "start_sec": float(row["start_sec"]),
            "end_sec": float(row["end_sec"]),
            "event_label": event_label,
            "label_idx": int(label_idx),
            "wisci_ii": _opt_float(row.get("wisci_ii")),
            "asia_motor_lems": _opt_float(row.get("asia_motor_lems")),
            "fugl_meyer_ue": _opt_float(row.get("fugl_meyer_ue")),
            "fugl_meyer_le": _opt_float(row.get("fugl_meyer_le")),
            "nihss": _opt_float(row.get("nihss")),
            "barthel_mbi": _opt_float(row.get("barthel_mbi")),
            "mrs": _opt_float(row.get("mrs")),
        }


def _opt_float(value: Any) -> float:
    return float("nan") if value is None else float(value)


def create_dataloaders(
    lakehouse: BCILakehouse,
    window_sec: float,
    stride_sec: float | None = None,
    clinical_filter: ClinicalFilter | None = None,
    derived_pipeline: str | None = None,
    event_labels: list[str] | None = None,
    event_offset_sec: float = 0.0,
    splitter: SubjectStrictSplitter | TemporalForwardSplitter | None = None,
    batch_size: int = 16,
    num_workers: int = 0,
    channel_indices: list[int] | None = None,
    normalize: Literal["none", "zscore"] = "none",
    shuffle_train: bool = True,
    qc_filter: bool = False,
    qc_thresholds: QCThresholds | None = None,
    preload: bool = False,
) -> dict[str, DataLoader[dict[str, Any]]]:
    """Query windows by clinical criteria and return leakage-free PyTorch DataLoaders.

    Supports both cross-subject splitting (``SubjectStrictSplitter``, zero subject overlap)
    and within-subject longitudinal splitting (``TemporalForwardSplitter``, zero future
    session leakage). When ``qc_filter=True``, drops windows failing automated Signal QC.
    """
    engine = LakehouseQueryEngine(lakehouse)
    window_index = engine.build_window_index(
        window_sec=window_sec,
        stride_sec=stride_sec,
        clinical_filter=clinical_filter,
        derived_pipeline=derived_pipeline,
        event_labels=event_labels,
        event_offset_sec=event_offset_sec,
    )

    if qc_filter and not window_index.is_empty():
        qc_engine = SignalQCEngine(thresholds=qc_thresholds)
        window_index = qc_engine.filter_window_index(
            lakehouse=lakehouse,
            window_index=window_index,
            drop_failed=True,
        )

    active_splitter = splitter or SubjectStrictSplitter()
    split_frames = active_splitter.split(window_index)
    if isinstance(active_splitter, TemporalForwardSplitter):
        assert_no_temporal_leakage(split_frames, order_col=active_splitter.order_col)
    else:
        assert_no_subject_leakage(split_frames)

    # Share a single consistent label encoder across train/val/test
    all_labels = sorted(
        {
            str(lbl)
            for lbl in window_index["event_label"].drop_nulls().unique().to_list()
        }
    )
    shared_encoder = {lbl: i for i, lbl in enumerate(all_labels)}

    loaders: dict[str, DataLoader[dict[str, Any]]] = {}
    for split_name, df in split_frames.items():
        ds = LongitudinalWindowDataset(
            lakehouse=lakehouse,
            window_index=df,
            channel_indices=channel_indices,
            normalize=normalize,
            label_encoder=shared_encoder,
            preload=preload,
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(shuffle_train and split_name == "train" and len(ds) > 0),
            num_workers=num_workers,
        )
    return loaders
