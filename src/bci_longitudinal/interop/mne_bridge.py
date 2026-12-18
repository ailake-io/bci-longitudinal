"""Native MNE-Python bridge converting Zarr v3 Lakehouse streams to RawArray and Epochs."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from bci_longitudinal.storage.lakehouse import BCILakehouse

if TYPE_CHECKING:
    import mne


def _infer_mne_ch_type(modality: str, ch_name: str) -> str:
    upper = ch_name.upper()
    if "EOG" in upper:
        return "eog"
    if "ECG" in upper or "EKG" in upper:
        return "ecg"
    if "EMG" in upper or modality == "sEMG":
        return "emg"
    if modality == "EEG":
        return "eeg"
    return "misc"


def _unit_scale_to_volts(unit: str, ch_type: str) -> float:
    if ch_type not in {"eeg", "eog", "ecg", "emg"}:
        return 1.0
    u = unit.strip().lower()
    if u in {"uv", "µv", "μv", "microvolt", "microvolts"}:
        return 1e-6
    if u in {"mv", "millivolt", "millivolts"}:
        return 1e-3
    return 1.0


def to_mne_raw(
    lakehouse: BCILakehouse,
    stream_id: str,
    derived_pipeline: str | None = None,
    include_annotations: bool = True,
    set_montage: bool = True,
    montage_name: str = "colin27_1005",
) -> mne.io.RawArray:
    """Convert a Lakehouse ``RecordingStream`` (or derived lineage) into an ``mne.io.RawArray``.

    Automatically scales physical units (e.g. ``uV`` → Volts as required by MNE), attaches
    synchronized ``EventMarker`` rows as ``mne.Annotations``, and optionally applies a
    standard 10-05 EEG montage.
    """
    try:
        import mne
    except ImportError as exc:
        raise ImportError(
            "MNE-Python is required for to_mne_raw. "
            "Install with: pip install 'bci-longitudinal[mne]'"
        ) from exc

    streams = lakehouse.load_table("recording_streams").filter(pl.col("stream_id") == stream_id)
    if streams.is_empty():
        raise KeyError(f"RecordingStream '{stream_id}' not found in Lakehouse")
    st_row = streams.to_dicts()[0]

    modality = str(st_row["modality"])
    channel_names: list[str] = list(st_row["channel_names"])
    channel_units: list[str] = list(st_row["channel_units"])

    if derived_pipeline is not None:
        drv = lakehouse.load_table("derived_datasets").filter(
            (pl.col("parent_stream_id") == stream_id)
            & (pl.col("pipeline_name") == derived_pipeline)
        )
        if drv.is_empty():
            raise KeyError(
                f"Derived pipeline '{derived_pipeline}' not found for stream '{stream_id}'"
            )
        d_row = drv.sort("created_at_utc", descending=True).to_dicts()[0]
        data = lakehouse.derived_store.read_full(d_row["zarr_path"]).astype(np.float64)
        fs = float(d_row["sampling_rate_hz"])
    else:
        data = lakehouse.signals_store.read_full(st_row["zarr_path"]).astype(np.float64)
        fs = float(st_row["sampling_rate_hz"])

    ch_types = [_infer_mne_ch_type(modality, ch) for ch in channel_names]
    scales = np.array(
        [
            _unit_scale_to_volts(unit, ch_type)
            for unit, ch_type in zip(channel_units, ch_types, strict=True)
        ],
        dtype=np.float64,
    )
    scaled_data = data * scales[:, np.newaxis]

    info = mne.create_info(ch_names=channel_names, sfreq=fs, ch_types=ch_types)
    if st_row.get("start_timestamp_utc") is not None:
        meas_dt = st_row["start_timestamp_utc"]
        if isinstance(meas_dt, datetime):
            meas_dt = (
                meas_dt.replace(tzinfo=UTC)
                if meas_dt.tzinfo is None
                else meas_dt.astimezone(UTC)
            )
            info.set_meas_date(meas_dt)

    raw = mne.io.RawArray(scaled_data, info, verbose="ERROR")

    if set_montage and "eeg" in ch_types:
        try:
            montage = mne.channels.make_standard_montage(montage_name)
        except ValueError:
            montage = mne.channels.make_standard_montage("standard_1005")
        raw.set_montage(montage, match_case=False, on_missing="ignore", verbose="ERROR")

    if include_annotations:
        ev_df = lakehouse.load_table("event_markers").filter(pl.col("stream_id") == stream_id)
        if not ev_df.is_empty():
            annotations = mne.Annotations(
                onset=ev_df["onset_sec"].to_list(),
                duration=ev_df["duration_sec"].to_list(),
                description=ev_df["label"].to_list(),
            )
            raw.set_annotations(annotations, verbose="ERROR")

    return raw


def to_mne_epochs(
    lakehouse: BCILakehouse,
    stream_id: str,
    event_labels: Sequence[str] | None = None,
    tmin: float = 0.0,
    tmax: float = 2.0,
    baseline: tuple[float | None, float | None] | None = None,
    derived_pipeline: str | None = None,
) -> mne.Epochs:
    """Create ``mne.Epochs`` directly from a Lakehouse stream and its ``EventMarker`` rows."""
    try:
        import mne
    except ImportError as exc:
        raise ImportError(
            "MNE-Python is required for to_mne_epochs. "
            "Install with: pip install 'bci-longitudinal[mne]'"
        ) from exc

    raw = to_mne_raw(
        lakehouse=lakehouse,
        stream_id=stream_id,
        derived_pipeline=derived_pipeline,
        include_annotations=True,
    )

    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    if event_labels is not None:
        wanted = set(event_labels)
        event_id = {k: v for k, v in event_id.items() if k in wanted}
        if not event_id:
            raise ValueError(
                f"None of requested event_labels {sorted(wanted)} found in stream '{stream_id}'"
            )

    return mne.Epochs(
        raw,
        events=events,
        event_id=event_id,
        tmin=tmin,
        tmax=tmax,
        baseline=baseline,
        preload=True,
        verbose="ERROR",
    )
