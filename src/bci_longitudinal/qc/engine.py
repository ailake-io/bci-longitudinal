"""Automated Signal Quality Control (QC) Engine for EEG/sEMG streams and ML windows."""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from scipy import signal

from bci_longitudinal.storage.lakehouse import BCILakehouse


class QCThresholds(BaseModel):
    """Configurable physiological thresholds for automated electrophysiology QC."""

    model_config = ConfigDict(extra="forbid")

    min_channel_std_uv: float = Field(default=0.25, ge=0.0)
    max_abs_amplitude_uv: float = Field(default=500.0, gt=0.0)
    max_line_noise_ratio: float = Field(default=0.50, gt=0.0, le=1.0)
    power_line_hz: float = Field(default=60.0, gt=0.0)
    robust_z_threshold: float = Field(default=6.0, gt=0.0)
    max_bad_channel_fraction: float = Field(default=0.25, ge=0.0, le=1.0)


class ChannelQC(BaseModel):
    """Per-channel quality diagnostics for a stream."""

    channel_name: str
    std_uv: float
    max_abs_uv: float
    line_noise_ratio: float
    robust_z_std: float
    is_flatline: bool
    is_saturated: bool
    is_noisy_line: bool
    is_outlier_variance: bool
    has_non_finite: bool
    passed: bool
    flags: list[str]


class StreamQCReport(BaseModel):
    """Stream-level Quality Control report summarizing all channels."""

    stream_id: str
    subject_id: str
    session_id: str
    modality: str
    derived_pipeline: str | None = None
    sampling_rate_hz: float
    n_channels: int
    n_samples: int
    bad_channels: list[str]
    bad_channel_fraction: float
    qc_score: float
    qc_passed: bool
    channel_metrics: list[ChannelQC]


class WindowQCResult(BaseModel):
    """Fast window-level QC decision used to filter ML training batches."""

    qc_passed: bool
    qc_score: float
    bad_channel_count: int
    flags: list[str]


class SignalQCEngine:
    """Computes channel-level and window-level signal quality metrics from Zarr v3 arrays."""

    def __init__(self, thresholds: QCThresholds | None = None) -> None:
        self.thresholds = thresholds or QCThresholds()

    def _compute_line_noise_ratios(self, data: np.ndarray, fs: float) -> np.ndarray:
        """Estimate ratio of power-line band PSD (f0 ± 2 Hz) to total broadband PSD."""
        n_channels, n_samples = data.shape
        line_hz = self.thresholds.power_line_hz
        if fs <= 2.0 * (line_hz + 2.0) or n_samples < 32:
            return np.zeros(n_channels, dtype=np.float64)

        nperseg = min(n_samples, max(64, int(round(fs * 2.0))))
        freqs, psd = signal.welch(data, fs=fs, nperseg=nperseg, axis=1)
        total_power = np.trapezoid(psd, freqs, axis=1)
        line_mask = (freqs >= (line_hz - 2.0)) & (freqs <= (line_hz + 2.0))
        if not np.any(line_mask):
            return np.zeros(n_channels, dtype=np.float64)
        line_power = np.trapezoid(psd[:, line_mask], freqs[line_mask], axis=1)
        out = np.zeros_like(total_power, dtype=np.float64)
        np.divide(line_power, total_power, out=out, where=total_power > 1e-12)
        return out

    def evaluate_array(
        self,
        data: np.ndarray,
        sampling_rate_hz: float,
        channel_names: list[str],
        stream_id: str,
        subject_id: str,
        session_id: str,
        modality: str = "EEG",
        derived_pipeline: str | None = None,
    ) -> StreamQCReport:
        """Evaluate a 2D ``(n_channels, n_samples)`` signal block against QCThresholds."""
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {arr.shape}")

        n_channels, n_samples = arr.shape
        non_finite_mask = ~np.all(np.isfinite(arr), axis=1)
        safe_arr = np.where(np.isfinite(arr), arr, 0.0)

        stds = np.std(safe_arr, axis=1)
        max_abs = np.max(np.abs(safe_arr), axis=1)
        line_ratios = self._compute_line_noise_ratios(safe_arr, sampling_rate_hz)

        # Robust MAD z-score across channels to spot broken/high-impedance electrodes
        med_std = float(np.median(stds))
        mad_std = float(np.median(np.abs(stds - med_std)))
        robust_scale = 1.4826 * mad_std
        if robust_scale > 1e-9 and n_channels >= 4:
            robust_zs = np.abs(stds - med_std) / robust_scale
        else:
            robust_zs = np.zeros(n_channels, dtype=np.float64)

        t = self.thresholds
        metrics: list[ChannelQC] = []
        bad_channels: list[str] = []

        for ch_idx in range(n_channels):
            ch_name = channel_names[ch_idx] if ch_idx < len(channel_names) else f"CH{ch_idx + 1}"
            has_nf = bool(non_finite_mask[ch_idx])
            is_flat = bool(stds[ch_idx] < t.min_channel_std_uv)
            is_sat = bool(max_abs[ch_idx] > t.max_abs_amplitude_uv)
            is_line = bool(line_ratios[ch_idx] > t.max_line_noise_ratio)
            is_out = bool(robust_zs[ch_idx] > t.robust_z_threshold)

            flags: list[str] = []
            if has_nf:
                flags.append("NON_FINITE")
            if is_flat:
                flags.append("FLATLINE")
            if is_sat:
                flags.append("SATURATION_OR_ARTIFACT")
            if is_line:
                flags.append("HIGH_LINE_NOISE")
            if is_out:
                flags.append("VARIANCE_OUTLIER")

            passed = len(flags) == 0
            if not passed:
                bad_channels.append(ch_name)

            metrics.append(
                ChannelQC(
                    channel_name=ch_name,
                    std_uv=round(float(stds[ch_idx]), 4),
                    max_abs_uv=round(float(max_abs[ch_idx]), 4),
                    line_noise_ratio=round(float(line_ratios[ch_idx]), 4),
                    robust_z_std=round(float(robust_zs[ch_idx]), 4),
                    is_flatline=is_flat,
                    is_saturated=is_sat,
                    is_noisy_line=is_line,
                    is_outlier_variance=is_out,
                    has_non_finite=has_nf,
                    passed=passed,
                    flags=flags,
                )
            )

        bad_frac = len(bad_channels) / max(1, n_channels)
        qc_score = round(max(0.0, 1.0 - bad_frac), 4)
        qc_passed = bad_frac <= t.max_bad_channel_fraction

        return StreamQCReport(
            stream_id=stream_id,
            subject_id=subject_id,
            session_id=session_id,
            modality=modality,
            derived_pipeline=derived_pipeline,
            sampling_rate_hz=sampling_rate_hz,
            n_channels=n_channels,
            n_samples=n_samples,
            bad_channels=bad_channels,
            bad_channel_fraction=round(bad_frac, 4),
            qc_score=qc_score,
            qc_passed=qc_passed,
            channel_metrics=metrics,
        )

    def evaluate_stream(
        self,
        lakehouse: BCILakehouse,
        stream_id: str,
        derived_pipeline: str | None = None,
    ) -> StreamQCReport:
        """Evaluate a persisted raw or derived Lakehouse stream."""
        streams = lakehouse.load_table("recording_streams").filter(
            pl.col("stream_id") == stream_id
        )
        if streams.is_empty():
            raise KeyError(f"RecordingStream '{stream_id}' not found")
        row = streams.to_dicts()[0]

        if derived_pipeline is not None:
            drv = lakehouse.load_table("derived_datasets").filter(
                (pl.col("parent_stream_id") == stream_id)
                & (pl.col("pipeline_name") == derived_pipeline)
            )
            if drv.is_empty():
                raise KeyError(
                    f"Derived pipeline '{derived_pipeline}' not found for '{stream_id}'"
                )
            d_row = drv.sort("created_at_utc", descending=True).to_dicts()[0]
            data = lakehouse.derived_store.read_full(d_row["zarr_path"])
            fs = float(d_row["sampling_rate_hz"])
        else:
            data = lakehouse.signals_store.read_full(row["zarr_path"])
            fs = float(row["sampling_rate_hz"])

        return self.evaluate_array(
            data=data,
            sampling_rate_hz=fs,
            channel_names=list(row["channel_names"]),
            stream_id=stream_id,
            subject_id=str(row["subject_id"]),
            session_id=str(row["session_id"]),
            modality=str(row["modality"]),
            derived_pipeline=derived_pipeline,
        )

    def evaluate_all_streams(
        self,
        lakehouse: BCILakehouse,
        derived_pipeline: str | None = None,
    ) -> list[StreamQCReport]:
        """Run QC across every RecordingStream in the Lakehouse."""
        streams_df = lakehouse.load_table("recording_streams")
        reports: list[StreamQCReport] = []
        for stream_id in streams_df["stream_id"].to_list():
            reports.append(
                self.evaluate_stream(
                    lakehouse=lakehouse,
                    stream_id=stream_id,
                    derived_pipeline=derived_pipeline,
                )
            )
        return reports

    def evaluate_window_array(self, window: np.ndarray) -> WindowQCResult:
        """Fast per-window quality gate checking non-finite values, flatlines, and spikes."""
        arr = np.asarray(window, dtype=np.float64)
        n_channels = arr.shape[0]
        t = self.thresholds

        non_finite = ~np.all(np.isfinite(arr), axis=1)
        safe = np.where(np.isfinite(arr), arr, 0.0)
        stds = np.std(safe, axis=1)
        max_abs = np.max(np.abs(safe), axis=1)

        flat_mask = stds < t.min_channel_std_uv
        sat_mask = max_abs > t.max_abs_amplitude_uv
        bad_mask = non_finite | flat_mask | sat_mask

        flags: list[str] = []
        if np.any(non_finite):
            flags.append("NON_FINITE")
        if np.any(flat_mask):
            flags.append("FLATLINE")
        if np.any(sat_mask):
            flags.append("SATURATION_OR_ARTIFACT")

        bad_count = int(np.sum(bad_mask))
        bad_frac = bad_count / max(1, n_channels)
        passed = (not np.any(non_finite)) and (bad_frac <= t.max_bad_channel_fraction)
        score = round(max(0.0, 1.0 - bad_frac), 4)

        return WindowQCResult(
            qc_passed=passed,
            qc_score=score,
            bad_channel_count=bad_count,
            flags=flags,
        )

    def filter_window_index(
        self,
        lakehouse: BCILakehouse,
        window_index: pl.DataFrame,
        drop_failed: bool = True,
    ) -> pl.DataFrame:
        """Annotate a window index with ``qc_passed``/``qc_score`` and optionally drop bad rows."""
        if window_index.is_empty():
            return window_index.with_columns(
                pl.lit(True).alias("qc_passed"),
                pl.lit(1.0).alias("qc_score"),
            )

        passed_col: list[bool] = []
        score_col: list[float] = []
        for row in window_index.to_dicts():
            win = lakehouse.read_signal_window(
                zarr_path=row["zarr_path"],
                start_sample=int(row["start_sample"]),
                end_sample=int(row["end_sample"]),
                derived=bool(row["is_derived"]),
            )
            res = self.evaluate_window_array(win)
            passed_col.append(res.qc_passed)
            score_col.append(res.qc_score)

        annotated = window_index.with_columns(
            pl.Series("qc_passed", passed_col, dtype=pl.Boolean),
            pl.Series("qc_score", score_col, dtype=pl.Float64),
        )
        if drop_failed:
            return annotated.filter(pl.col("qc_passed"))
        return annotated

    @staticmethod
    def export_report_html(reports: list[StreamQCReport], output_path: str | Path) -> Path:
        """Render a standalone HTML Quality Control summary table for clinicians/researchers."""
        rows_html: list[str] = []
        for rep in reports:
            badge = (
                "<span style='color:#0a7d33;font-weight:bold'>PASS</span>"
                if rep.qc_passed
                else "<span style='color:#c62828;font-weight:bold'>FAIL</span>"
            )
            bad_str = html.escape(", ".join(rep.bad_channels) if rep.bad_channels else "None")
            rows_html.append(
                "<tr>"
                f"<td>{html.escape(rep.subject_id)}</td>"
                f"<td>{html.escape(rep.session_id)}</td>"
                f"<td>{html.escape(rep.stream_id)}</td>"
                f"<td>{html.escape(rep.modality)}</td>"
                f"<td>{rep.sampling_rate_hz:.1f} Hz</td>"
                f"<td>{rep.n_channels}</td>"
                f"<td>{rep.qc_score:.2f}</td>"
                f"<td>{badge}</td>"
                f"<td>{bad_str}</td>"
                "</tr>"
            )

        doc = (
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<title>BCI Longitudinal Signal QC Report</title>"
            "<style>body{font-family:system-ui,sans-serif;margin:2rem;}"
            "table{border-collapse:collapse;width:100%;}"
            "th,td{border:1px solid #ddd;padding:8px;text-align:left;}"
            "th{background:#f4f6f8;}</style></head><body>"
            "<h1>BCI Longitudinal Signal Quality Control Report</h1>"
            f"<p>Total streams audited: <strong>{len(reports)}</strong> | "
            f"Passed: <strong>{sum(1 for r in reports if r.qc_passed)}</strong></p>"
            "<table><thead><tr>"
            "<th>Subject</th><th>Session</th><th>Stream</th><th>Modality</th>"
            "<th>Fs</th><th>Channels</th><th>QC Score</th><th>Status</th><th>Bad Channels</th>"
            "</tr></thead><tbody>"
            + "".join(rows_html)
            + "</tbody></table></body></html>"
        )
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(doc, encoding="utf-8")
        return out
