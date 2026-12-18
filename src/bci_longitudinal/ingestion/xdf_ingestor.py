"""Lab Streaming Layer (XDF v1.0) multimodal ingestor for synchronized EEG/sEMG + VR/FES."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from bci_longitudinal.ingestion.edf_ingestor import _infer_event_domain
from bci_longitudinal.schema.models import (
    EventMarker,
    RecordingStream,
    Session,
    SignalModality,
    SpatialReference,
)
from bci_longitudinal.storage.lakehouse import BCILakehouse


@dataclass(frozen=True)
class XDFIngestionResult:
    """Summary returned after ingesting a multimodal XDF recording."""

    session: Session
    streams: list[RecordingStream]
    n_events_ingested: int


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _infer_modality(stream_type: str, stream_name: str) -> SignalModality:
    combined = f"{stream_type} {stream_name}".upper()
    if "SEMG" in combined or "EMG" in combined:
        return SignalModality.SEMG
    if "EOG" in combined:
        return SignalModality.EOG
    if "ECG" in combined or "EKG" in combined:
        return SignalModality.ECG
    if "IMU" in combined or "ACCEL" in combined or "GYRO" in combined:
        return SignalModality.IMU
    if "EXO" in combined or "KINEMAT" in combined or "JOINT" in combined:
        return SignalModality.EXOSKELETON_KINEMATICS
    if "VR" in combined or "POSE" in combined or "HMD" in combined:
        return SignalModality.VR_POSE
    if "FORCE" in combined or "TORQUE" in combined:
        return SignalModality.FORCE
    return SignalModality.EEG


def _extract_xdf_channels(info: dict[str, Any], n_channels: int) -> tuple[list[str], list[str]]:
    names: list[str] = []
    units: list[str] = []
    desc = info.get("desc")
    if isinstance(desc, list) and desc and isinstance(desc[0], dict):
        channels_block = desc[0].get("channels")
        if (
            isinstance(channels_block, list)
            and channels_block
            and isinstance(channels_block[0], dict)
        ):
            ch_list = channels_block[0].get("channel", [])
            for idx, ch in enumerate(ch_list):
                if isinstance(ch, dict):
                    lbl = ch.get("label", [f"CH{idx + 1}"])
                    unit = ch.get("unit", ["uV"])
                    names.append(str(lbl[0] if isinstance(lbl, list) and lbl else f"CH{idx + 1}"))
                    units.append(str(unit[0] if isinstance(unit, list) and unit else "uV"))
    if len(names) != n_channels:
        names = [f"CH{i + 1}" for i in range(n_channels)]
    if len(units) != n_channels:
        units = ["uV"] * n_channels
    return names, units


def _is_marker_stream(stream: dict[str, Any]) -> bool:
    info = stream.get("info", {})
    s_type = str((info.get("type") or [""])[0]).upper()
    s_format = str((info.get("channel_format") or [""])[0]).lower()
    nominal_srate = float((info.get("nominal_srate") or [0.0])[0] or 0.0)
    if s_format == "string" or "MARKER" in s_type or "EVENT" in s_type:
        return True
    ts = stream.get("time_series")
    if nominal_srate == 0.0 and isinstance(ts, list) and ts and isinstance(ts[0], list):
        return isinstance(ts[0][0], str)
    return False


def ingest_xdf_recording(
    lakehouse: BCILakehouse,
    xdf_path: str | Path,
    subject_id: str,
    session_id: str,
    session_index: int = 1,
    protocol_phase: str = "multimodal_lsl_bci",
    session_datetime_utc: datetime | None = None,
    nearest_assessment_id: str | None = None,
    synchronize_clocks: bool = True,
    overwrite: bool = False,
) -> XDFIngestionResult:
    """Ingest a multimodal LSL ``.xdf`` recording into Zarr v3 signals + Parquet markers.

    Continuous numeric streams (EEG, sEMG, IMU, VR pose, exoskeleton kinematics) are
    written to ``signals.zarr`` as separate ``RecordingStream`` entries; irregular string
    marker streams (VR cues, FES triggers, trial labels) are aligned onto the primary
    stream's clock and saved as ``EventMarker`` rows.
    """
    try:
        import pyxdf
    except ImportError as exc:
        raise ImportError(
            "pyxdf is required for XDF ingestion. Install with: pip install 'bci-longitudinal[xdf]'"
        ) from exc

    path = Path(xdf_path)
    if not path.exists():
        raise FileNotFoundError(f"XDF file not found: {path}")

    xdf_streams, _header = pyxdf.load_xdf(str(path), synchronize_clocks=synchronize_clocks)
    if not xdf_streams:
        raise ValueError(f"No streams found in XDF file: {path}")

    continuous_raw: list[dict[str, Any]] = []
    marker_raw: list[dict[str, Any]] = []
    for st in xdf_streams:
        ts_data = st.get("time_series")
        if ts_data is None or len(ts_data) == 0:
            continue
        if _is_marker_stream(st):
            marker_raw.append(st)
        else:
            continuous_raw.append(st)

    if not continuous_raw:
        raise ValueError(f"No continuous numeric streams found in XDF file: {path}")

    start_dt = session_datetime_utc or datetime.now(UTC)
    if start_dt.tzinfo is None:
        start_dt = start_dt.replace(tzinfo=UTC)
    else:
        start_dt = start_dt.astimezone(UTC)

    file_sha256 = _sha256_file(path)
    ingested_streams: list[RecordingStream] = []
    primary_t0: float | None = None
    primary_stream: RecordingStream | None = None
    max_duration_sec = 0.0

    for idx, st in enumerate(continuous_raw):
        info = st["info"]
        stream_name = str((info.get("name") or [f"stream_{idx}"])[0])
        stream_type = str((info.get("type") or ["EEG"])[0])
        modality = _infer_modality(stream_type, stream_name)

        data_2d = np.asarray(st["time_series"], dtype=np.float32)
        if data_2d.ndim == 1:
            data_2d = data_2d[:, np.newaxis]
        # XDF stores (n_samples, n_channels); Lakehouse stores (n_channels, n_samples)
        signals = np.ascontiguousarray(data_2d.T, dtype=np.float32)
        n_channels, n_samples = signals.shape

        timestamps = np.asarray(st["time_stamps"], dtype=np.float64)
        nominal_fs = float((info.get("nominal_srate") or [0.0])[0] or 0.0)
        eff_fs = float(info.get("effective_srate") or 0.0)
        if nominal_fs > 0:
            fs = nominal_fs
        elif eff_fs > 0:
            fs = eff_fs
        elif len(timestamps) > 1:
            dt = float(np.median(np.diff(timestamps)))
            fs = 1.0 / dt if dt > 0 else 1.0
        else:
            fs = 1.0

        duration_sec = float(n_samples / fs)
        max_duration_sec = max(max_duration_sec, duration_sec)
        channel_names, channel_units = _extract_xdf_channels(info, n_channels)

        safe_mod = str(modality).lower()
        stream_id = f"str-{subject_id}-{session_id}-{safe_mod}"
        if any(existing.stream_id == stream_id for existing in ingested_streams):
            stream_id = f"{stream_id}-{idx}"
        zarr_path = f"{subject_id}/{session_id}/{stream_id}"

        rec_stream = RecordingStream(
            stream_id=stream_id,
            subject_id=subject_id,
            session_id=session_id,
            modality=modality,
            sampling_rate_hz=fs,
            n_channels=n_channels,
            n_samples=n_samples,
            duration_sec=duration_sec,
            channel_names=channel_names,
            channel_units=channel_units,
            start_timestamp_utc=start_dt,
            zarr_path=zarr_path,
            source_file=path.name,
            source_sha256=file_sha256,
            hardware_device=stream_name,
            reference_scheme=SpatialReference.RAW,
            bids_metadata={
                "SourceFormat": "XDF",
                "LSLStreamName": stream_name,
                "LSLStreamType": stream_type,
            },
        )
        lakehouse.write_raw_signal(stream=rec_stream, data=signals, overwrite=overwrite)
        ingested_streams.append(rec_stream)

        t0 = float(timestamps[0]) if len(timestamps) > 0 else 0.0
        if primary_stream is None or (
            modality == SignalModality.EEG and primary_stream.modality != SignalModality.EEG
        ):
            primary_stream = rec_stream
            primary_t0 = t0

    session = Session(
        session_id=session_id,
        subject_id=subject_id,
        session_index=session_index,
        session_datetime_utc=start_dt,
        protocol_phase=protocol_phase,
        nearest_assessment_id=nearest_assessment_id,
        duration_sec=max_duration_sec,
        impedance_ok=True,
    )
    lakehouse.upsert_sessions([session])

    # Align marker streams onto primary continuous stream clock
    events: list[EventMarker] = []
    assert primary_stream is not None
    ref_t0 = primary_t0 if primary_t0 is not None else 0.0
    ev_counter = 0

    for m_st in marker_raw:
        m_name = str((m_st["info"].get("name") or ["Markers"])[0])
        m_series = m_st["time_series"]
        m_stamps = np.asarray(m_st["time_stamps"], dtype=np.float64)
        for sample_val, ts in zip(m_series, m_stamps, strict=False):
            raw_text = sample_val[0] if isinstance(sample_val, list) and sample_val else sample_val
            label = str(raw_text).strip()
            if not label:
                continue
            onset_sec = max(0.0, float(ts - ref_t0))
            events.append(
                EventMarker(
                    event_id=f"evt-{primary_stream.stream_id}-xdf-{ev_counter:04d}",
                    subject_id=subject_id,
                    session_id=session_id,
                    stream_id=primary_stream.stream_id,
                    domain=_infer_event_domain(label),
                    label=label,
                    onset_sec=onset_sec,
                    duration_sec=0.0,
                    onset_sample=int(round(onset_sec * primary_stream.sampling_rate_hz)),
                    payload={"lsl_marker_stream": m_name, "lsl_timestamp": float(ts)},
                )
            )
            ev_counter += 1

    if events:
        lakehouse.upsert_events(events)

    return XDFIngestionResult(
        session=session,
        streams=ingested_streams,
        n_events_ingested=len(events),
    )


# ---------------------------------------------------------------------------
# Pure-Python XDF v1.0 binary writer helper (for tests and multimodal demos)
# ---------------------------------------------------------------------------
def _encode_varlen_int(value: int) -> bytes:
    if value < 256:
        return b"\x01" + struct.pack("<B", value)
    if value < 2**32:
        return b"\x04" + struct.pack("<I", value)
    return b"\x08" + struct.pack("<Q", value)


def _make_xdf_chunk(tag: int, body: bytes) -> bytes:
    payload = struct.pack("<H", tag) + body
    return _encode_varlen_int(len(payload)) + payload


def write_synthetic_xdf(
    output_path: str | Path,
    eeg_data: np.ndarray,
    eeg_fs: float = 250.0,
    channel_names: Sequence[str] = ("C3", "Cz", "C4", "Pz"),
    markers: Sequence[tuple[float, str]] = (
        (2.0, "VR_TRIAL_START"),
        (3.0, "MI_LEFT_HAND"),
        (6.0, "FES_TRIGGER_ON"),
    ),
    start_lsl_time: float = 1000.0,
) -> Path:
    """Write a standards-compliant binary XDF v1.0 file with EEG + LSL Marker streams."""
    arr = np.asarray(eeg_data, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D EEG array (n_channels, n_samples), got {arr.shape}")
    n_channels, n_samples = arr.shape
    if len(channel_names) != n_channels:
        raise ValueError("channel_names length must match eeg_data.shape[0]")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    chunks: list[bytes] = [b"XDF:"]
    chunks.append(_make_xdf_chunk(1, b'<?xml version="1.0"?><info><version>1.0</version></info>'))

    # Stream 1: Continuous EEG (float32)
    ch_xml = "".join(
        f"<channel><label>{name}</label><unit>uV</unit><type>EEG</type></channel>"
        for name in channel_names
    )
    eeg_header = (
        f'<?xml version="1.0"?><info>'
        f"<name>LSL-EEG-Amp</name><type>EEG</type>"
        f"<channel_count>{n_channels}</channel_count>"
        f"<nominal_srate>{eeg_fs}</nominal_srate>"
        f"<channel_format>float32</channel_format>"
        f"<desc><channels>{ch_xml}</channels></desc>"
        f"</info>"
    ).encode()
    chunks.append(_make_xdf_chunk(2, struct.pack("<I", 1) + eeg_header))

    # Stream 2: Irregular VR/FES String Markers
    marker_header = (
        b'<?xml version="1.0"?><info>'
        b"<name>VR-FES-Markers</name><type>Markers</type>"
        b"<channel_count>1</channel_count>"
        b"<nominal_srate>0</nominal_srate>"
        b"<channel_format>string</channel_format>"
        b"</info>"
    )
    chunks.append(_make_xdf_chunk(2, struct.pack("<I", 2) + marker_header))

    # Samples chunk for Stream 1 (EEG)
    eeg_body = bytearray(struct.pack("<I", 1))
    eeg_body.extend(_encode_varlen_int(n_samples))
    for i in range(n_samples):
        ts = start_lsl_time + (i / eeg_fs)
        eeg_body.append(8)  # 8-byte double timestamp present
        eeg_body.extend(struct.pack("<d", ts))
        eeg_body.extend(arr[:, i].tobytes())
    chunks.append(_make_xdf_chunk(3, bytes(eeg_body)))

    # Samples chunk for Stream 2 (Markers)
    if markers:
        m_body = bytearray(struct.pack("<I", 2))
        m_body.extend(_encode_varlen_int(len(markers)))
        for onset_sec, text in markers:
            ts = start_lsl_time + float(onset_sec)
            encoded = text.encode("utf-8")
            m_body.append(8)
            m_body.extend(struct.pack("<d", ts))
            m_body.extend(_encode_varlen_int(len(encoded)))
            m_body.extend(encoded)
        chunks.append(_make_xdf_chunk(3, bytes(m_body)))

    # Stream footers
    eeg_end = start_lsl_time + ((n_samples - 1) / eeg_fs)
    eeg_footer = (
        f'<?xml version="1.0"?><info>'
        f"<first_timestamp>{start_lsl_time}</first_timestamp>"
        f"<last_timestamp>{eeg_end}</last_timestamp>"
        f"<sample_count>{n_samples}</sample_count>"
        f"</info>"
    ).encode()
    chunks.append(_make_xdf_chunk(6, struct.pack("<I", 1) + eeg_footer))

    m_first = start_lsl_time + float(markers[0][0]) if markers else start_lsl_time
    m_last = start_lsl_time + float(markers[-1][0]) if markers else start_lsl_time
    m_footer = (
        f'<?xml version="1.0"?><info>'
        f"<first_timestamp>{m_first}</first_timestamp>"
        f"<last_timestamp>{m_last}</last_timestamp>"
        f"<sample_count>{len(markers)}</sample_count>"
        f"</info>"
    ).encode()
    chunks.append(_make_xdf_chunk(6, struct.pack("<I", 2) + m_footer))

    out.write_bytes(b"".join(chunks))
    return out
