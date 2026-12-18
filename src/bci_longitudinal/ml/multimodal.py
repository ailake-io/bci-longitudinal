"""Time-synchronized multimodal PyTorch Dataset & DataLoader (EEG + sEMG + VR/Kinematics)."""

from __future__ import annotations

import json
from collections.abc import Sequence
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
from bci_longitudinal.query.engine import ClinicalFilter, LakehouseQueryEngine
from bci_longitudinal.schema.models import SignalModality
from bci_longitudinal.storage.lakehouse import BCILakehouse


def build_multimodal_window_index(
    lakehouse: BCILakehouse,
    modalities: Sequence[SignalModality | str],
    window_sec: float,
    stride_sec: float | None = None,
    clinical_filter: ClinicalFilter | None = None,
    event_labels: list[str] | None = None,
    event_offset_sec: float = 0.0,
) -> pl.DataFrame:
    """Build a time-aligned window index spanning multiple concurrent modalities per session.

    Handles heterogeneous sampling rates (e.g. EEG @ 250 Hz, sEMG @ 1000 Hz, VR_POSE @ 50 Hz)
    and computes exact overlapping temporal bounds across all requested modalities in a session.
    """
    if len(modalities) < 1:
        raise ValueError("At least one modality must be requested")
    if window_sec <= 0:
        raise ValueError("window_sec must be strictly positive")
    effective_stride = stride_sec if stride_sec is not None else window_sec
    if effective_stride <= 0:
        raise ValueError("stride_sec must be strictly positive")

    mod_list = [str(m) for m in modalities]
    engine = LakehouseQueryEngine(lakehouse)
    all_streams = engine.query_longitudinal_streams(clinical_filter=clinical_filter)

    schema = {
        "window_id": pl.String,
        "subject_id": pl.String,
        "session_id": pl.String,
        "session_index": pl.Int32,
        "session_datetime_utc": pl.Datetime("us", "UTC"),
        "cohort": pl.String,
        "etiology": pl.String,
        "start_sec": pl.Float64,
        "end_sec": pl.Float64,
        "event_label": pl.String,
        "wisci_ii": pl.Int32,
        "asia_motor_lems": pl.Int32,
        "fugl_meyer_ue": pl.Int32,
        "fugl_meyer_le": pl.Int32,
        "modality_slices_json": pl.String,
    }
    if all_streams.is_empty():
        return pl.DataFrame(schema=schema)

    filtered = all_streams.filter(pl.col("modality").is_in(mod_list))
    if filtered.is_empty():
        return pl.DataFrame(schema=schema)

    # Group streams by session_id keeping sessions that have ALL requested modalities
    by_session: dict[str, dict[str, dict[str, Any]]] = {}
    for row in filtered.to_dicts():
        sid = str(row["session_id"])
        mod = str(row["modality"])
        by_session.setdefault(sid, {}).setdefault(mod, row)

    events_by_session: dict[str, list[dict[str, Any]]] = {}
    if event_labels is not None:
        ev_df = (
            lakehouse.scan_table("event_markers")
            .filter(pl.col("label").is_in(event_labels))
            .collect()
        )
        for ev in ev_df.to_dicts():
            events_by_session.setdefault(str(ev["session_id"]), []).append(ev)

    rows: list[dict[str, Any]] = []
    primary_mod = mod_list[0]

    for session_id, mod_map in sorted(by_session.items()):
        if not all(m in mod_map for m in mod_list):
            continue

        anchor = mod_map[primary_mod]
        anchor_t0 = anchor["start_timestamp_utc"]

        # Compute valid overlapping duration [overlap_start, overlap_end] relative to anchor_t0
        rel_starts: dict[str, float] = {}
        rel_ends: dict[str, float] = {}
        for m in mod_list:
            st = mod_map[m]
            offset_sec = float((st["start_timestamp_utc"] - anchor_t0).total_seconds())
            dur = float(st["n_samples"]) / float(st["sampling_rate_hz"])
            rel_starts[m] = offset_sec
            rel_ends[m] = offset_sec + dur

        overlap_start = max(rel_starts.values())
        overlap_end = min(rel_ends.values())
        if overlap_end - overlap_start < window_sec:
            continue

        candidate_windows: list[tuple[float, str | None]] = []
        if event_labels is not None:
            for ev in events_by_session.get(session_id, []):
                t_start = float(ev["onset_sec"]) + event_offset_sec
                if t_start >= overlap_start and (t_start + window_sec) <= overlap_end:
                    candidate_windows.append((t_start, str(ev["label"])))
        else:
            t_cur = overlap_start
            while t_cur + window_sec <= overlap_end + 1e-9:
                candidate_windows.append((t_cur, None))
                t_cur += effective_stride

        for w_idx, (t_start, ev_label) in enumerate(candidate_windows):
            slices: dict[str, dict[str, Any]] = {}
            valid_all = True
            for m in mod_list:
                st = mod_map[m]
                fs = float(st["sampling_rate_hz"])
                win_n = int(round(window_sec * fs))
                local_start_sec = t_start - rel_starts[m]
                s0 = int(round(local_start_sec * fs))
                s1 = s0 + win_n
                if s0 < 0 or s1 > int(st["n_samples"]) or win_n <= 0:
                    valid_all = False
                    break
                slices[m] = {
                    "stream_id": st["stream_id"],
                    "zarr_path": st["zarr_path"],
                    "sampling_rate_hz": fs,
                    "start_sample": s0,
                    "end_sample": s1,
                }
            if not valid_all:
                continue

            rows.append(
                {
                    "window_id": f"mm-{session_id}-{w_idx:05d}",
                    "subject_id": anchor["subject_id"],
                    "session_id": session_id,
                    "session_index": int(anchor["session_index"]),
                    "session_datetime_utc": anchor["session_datetime_utc"],
                    "cohort": anchor["cohort"],
                    "etiology": anchor["etiology"],
                    "start_sec": float(t_start),
                    "end_sec": float(t_start + window_sec),
                    "event_label": ev_label,
                    "wisci_ii": anchor["wisci_ii"],
                    "asia_motor_lems": anchor["asia_motor_lems"],
                    "fugl_meyer_ue": anchor["fugl_meyer_ue"],
                    "fugl_meyer_le": anchor["fugl_meyer_le"],
                    "modality_slices_json": json.dumps(slices, sort_keys=True),
                }
            )

    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema)


class MultimodalWindowDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset returning synchronized multi-rate modality tensors per window.

    Each item contains ``signals: dict[str, torch.Tensor]`` where each modality has its own
    native sampling-rate shape ``(C_m, T_m)``, e.g. ``EEG: (8, 500)``, ``sEMG: (4, 2000)``,
    ``VR_POSE: (6, 100)``.
    """

    def __init__(
        self,
        lakehouse: BCILakehouse,
        window_index: pl.DataFrame,
        normalize: Literal["none", "zscore"] = "none",
        label_encoder: dict[str, int] | None = None,
    ) -> None:
        self.lakehouse = lakehouse
        self.window_index = window_index
        self.normalize = normalize
        self._rows = window_index.to_dicts()
        if label_encoder is not None:
            self.label_encoder = dict(label_encoder)
        else:
            unique_labels = sorted(
                {str(r["event_label"]) for r in self._rows if r.get("event_label") is not None}
            )
            self.label_encoder = {lbl: idx for idx, lbl in enumerate(unique_labels)}

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self._rows[idx]
        slices: dict[str, dict[str, Any]] = json.loads(row["modality_slices_json"])
        signals: dict[str, torch.Tensor] = {}

        for mod, spec in slices.items():
            arr = self.lakehouse.read_signal_window(
                zarr_path=spec["zarr_path"],
                start_sample=int(spec["start_sample"]),
                end_sample=int(spec["end_sample"]),
                derived=False,
            )
            if self.normalize == "zscore":
                mean = arr.mean(axis=1, keepdims=True)
                std = arr.std(axis=1, keepdims=True)
                arr = (arr - mean) / np.where(std < 1e-6, 1.0, std)
            signals[mod] = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))

        ev_label = str(row["event_label"]) if row.get("event_label") is not None else ""
        label_idx = self.label_encoder.get(ev_label, -1) if ev_label else -1

        return {
            "signals": signals,
            "window_id": str(row["window_id"]),
            "subject_id": str(row["subject_id"]),
            "session_id": str(row["session_id"]),
            "session_index": int(row["session_index"]),
            "start_sec": float(row["start_sec"]),
            "end_sec": float(row["end_sec"]),
            "event_label": ev_label,
            "label_idx": int(label_idx),
            "wisci_ii": float("nan") if row["wisci_ii"] is None else float(row["wisci_ii"]),
            "asia_motor_lems": (
                float("nan") if row["asia_motor_lems"] is None else float(row["asia_motor_lems"])
            ),
            "fugl_meyer_ue": (
                float("nan") if row["fugl_meyer_ue"] is None else float(row["fugl_meyer_ue"])
            ),
            "fugl_meyer_le": (
                float("nan") if row["fugl_meyer_le"] is None else float(row["fugl_meyer_le"])
            ),
        }


def create_multimodal_dataloaders(
    lakehouse: BCILakehouse,
    modalities: Sequence[SignalModality | str],
    window_sec: float,
    stride_sec: float | None = None,
    clinical_filter: ClinicalFilter | None = None,
    event_labels: list[str] | None = None,
    event_offset_sec: float = 0.0,
    splitter: SubjectStrictSplitter | TemporalForwardSplitter | None = None,
    batch_size: int = 16,
    num_workers: int = 0,
    normalize: Literal["none", "zscore"] = "none",
    shuffle_train: bool = True,
) -> dict[str, DataLoader[dict[str, Any]]]:
    """Create leakage-free PyTorch DataLoaders yielding synchronized multimodal tensors."""
    win_idx = build_multimodal_window_index(
        lakehouse=lakehouse,
        modalities=modalities,
        window_sec=window_sec,
        stride_sec=stride_sec,
        clinical_filter=clinical_filter,
        event_labels=event_labels,
        event_offset_sec=event_offset_sec,
    )

    active_splitter = splitter or SubjectStrictSplitter()
    split_frames = active_splitter.split(win_idx)
    if isinstance(active_splitter, TemporalForwardSplitter):
        assert_no_temporal_leakage(split_frames, order_col=active_splitter.order_col)
    else:
        assert_no_subject_leakage(split_frames)

    all_labels = sorted(
        {str(lbl) for lbl in win_idx["event_label"].drop_nulls().unique().to_list()}
    )
    shared_encoder = {lbl: i for i, lbl in enumerate(all_labels)}

    loaders: dict[str, DataLoader[dict[str, Any]]] = {}
    for split_name, df in split_frames.items():
        ds = MultimodalWindowDataset(
            lakehouse=lakehouse,
            window_index=df,
            normalize=normalize,
            label_encoder=shared_encoder,
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(shuffle_train and split_name == "train" and len(ds) > 0),
            num_workers=num_workers,
        )
    return loaders
