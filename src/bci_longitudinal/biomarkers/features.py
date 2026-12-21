"""Neurophysiological biomarkers Feature Store for longitudinal BCI neurorehabilitation."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import numpy as np
import polars as pl
from scipy import signal, stats

from bci_longitudinal.query.engine import LakehouseQueryEngine
from bci_longitudinal.schema.models import BiomarkerRecord, SignalModality
from bci_longitudinal.storage.lakehouse import BCILakehouse

CANONICAL_BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha_mu": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

# Standard homologous Left/Right 10-10 electrode pairs for Brain Symmetry Index (BSI)
HOMOLOGOUS_LR_PAIRS: list[tuple[str, str]] = [
    ("fp1", "fp2"),
    ("af3", "af4"),
    ("f3", "f4"),
    ("f7", "f8"),
    ("fc1", "fc2"),
    ("fc3", "fc4"),
    ("fc5", "fc6"),
    ("c1", "c2"),
    ("c3", "c4"),
    ("c5", "c6"),
    ("cp1", "cp2"),
    ("cp3", "cp4"),
    ("cp5", "cp6"),
    ("p3", "p4"),
    ("p7", "p8"),
    ("po3", "po4"),
    ("o1", "o2"),
]

MOTOR_CORTEX_CHANNELS = {"c3", "cz", "c4", "c1", "c2", "fc3", "fc4", "cp3", "cp4"}
DEFAULT_TASK_LABELS = (
    "MI_LEFT_HAND",
    "MI_RIGHT_HAND",
    "GAIT_IMAGERY",
    "MI_BOTH_FISTS",
    "MI_BOTH_FEET",
)


def _welch_psd(data: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(data, dtype=np.float64)
    n_samples = arr.shape[1]
    nperseg = min(n_samples, max(64, int(round(fs * 2.0))))
    return signal.welch(arr, fs=fs, nperseg=nperseg, axis=1)


def _band_power(freqs: np.ndarray, psd: np.ndarray, f_low: float, f_high: float) -> np.ndarray:
    mask = (freqs >= f_low) & (freqs <= f_high)
    if not np.any(mask):
        return np.zeros(psd.shape[0], dtype=np.float64)
    return np.trapezoid(psd[:, mask], freqs[mask], axis=1)


def compute_relative_bandpowers(
    data: np.ndarray,
    sampling_rate_hz: float,
) -> dict[str, float]:
    """Compute mean relative Welch PSD bandpowers (1–45 Hz) across all channels."""
    freqs, psd = _welch_psd(data, sampling_rate_hz)
    total = _band_power(freqs, psd, 1.0, min(45.0, sampling_rate_hz / 2.0 - 0.5))
    valid = total > 1e-12
    results: dict[str, float] = {}

    for name, (low, high) in CANONICAL_BANDS.items():
        if high >= sampling_rate_hz / 2.0:
            results[name] = 0.0
            continue
        bp = _band_power(freqs, psd, low, high)
        rel = np.zeros_like(bp)
        np.divide(bp, total, out=rel, where=valid)
        val = float(np.mean(rel)) if np.any(valid) else 0.0
        results[name] = round(float(np.clip(val, 0.0, 1.0)), 6)
    return results


def compute_brain_symmetry_index(
    data: np.ndarray,
    sampling_rate_hz: float,
    channel_names: Sequence[str],
    f_low: float = 1.0,
    f_high: float = 30.0,
) -> tuple[float | None, int]:
    """Compute revised Brain Symmetry Index (BSI; van Putten, 2007) across homologous L/R pairs.

    Returns ``(bsi_value, n_pairs_used)``, where ``0.0`` denotes perfect inter-hemispheric
    spectral symmetry and ``1.0`` denotes maximal asymmetry (key post-stroke biomarker).
    """
    idx_by_name = {name.strip().lower(): i for i, name in enumerate(channel_names)}
    matched_pairs: list[tuple[int, int]] = []
    for left, right in HOMOLOGOUS_LR_PAIRS:
        if left in idx_by_name and right in idx_by_name:
            matched_pairs.append((idx_by_name[left], idx_by_name[right]))

    if not matched_pairs:
        return None, 0

    freqs, psd = _welch_psd(data, sampling_rate_hz)
    mask = (freqs >= f_low) & (freqs <= min(f_high, sampling_rate_hz / 2.0 - 0.5))
    if not np.any(mask):
        return None, 0

    psd_band = psd[:, mask]
    # Average PSD across left and right homologous channels per frequency bin
    left_psd = np.mean([psd_band[li] for li, _ in matched_pairs], axis=0)
    right_psd = np.mean([psd_band[ri] for _, ri in matched_pairs], axis=0)
    denom = left_psd + right_psd
    active = denom > 1e-12
    if not np.any(active):
        return 0.0, len(matched_pairs)
    asym = np.abs(right_psd[active] - left_psd[active]) / denom[active]
    bsi = float(np.clip(np.mean(asym), 0.0, 1.0))
    return round(bsi, 6), len(matched_pairs)


def compute_corticomuscular_coherence(
    eeg_data: np.ndarray,
    eeg_fs: float,
    semg_data: np.ndarray,
    semg_fs: float,
    f_low: float = 15.0,
    f_high: float = 30.0,
) -> float | None:
    """Compute peak beta-band (15–30 Hz) Corticomuscular Coherence (EEG ↔ sEMG)."""
    eeg = np.asarray(eeg_data, dtype=np.float64)
    emg = np.asarray(semg_data, dtype=np.float64)

    target_fs = min(eeg_fs, semg_fs)
    if not np.isclose(eeg_fs, target_fs, rtol=1e-5):
        ratio = Fraction(target_fs / eeg_fs).limit_denominator(500)
        eeg = signal.resample_poly(eeg, up=ratio.numerator, down=ratio.denominator, axis=1)
    if not np.isclose(semg_fs, target_fs, rtol=1e-5):
        ratio = Fraction(target_fs / semg_fs).limit_denominator(500)
        emg = signal.resample_poly(emg, up=ratio.numerator, down=ratio.denominator, axis=1)

    # Full-wave rectification of sEMG is standard before EEG-sEMG coherence
    emg_rect = np.abs(emg - np.mean(emg, axis=1, keepdims=True))
    n_samples = min(eeg.shape[1], emg_rect.shape[1])
    if n_samples < 64 or target_fs <= 2.0 * f_high:
        return None

    eeg_trim = eeg[:, :n_samples]
    emg_trim = emg_rect[:, :n_samples]
    nperseg = min(n_samples, max(64, int(round(target_fs * 1.0))))

    max_coh = 0.0
    for e_ch in range(eeg_trim.shape[0]):
        for m_ch in range(emg_trim.shape[0]):
            freqs, coh = signal.coherence(
                eeg_trim[e_ch],
                emg_trim[m_ch],
                fs=target_fs,
                nperseg=nperseg,
            )
            band_mask = (freqs >= f_low) & (freqs <= f_high)
            if np.any(band_mask):
                peak = float(np.nanmax(coh[band_mask]))
                if peak > max_coh:
                    max_coh = peak

    return round(float(np.clip(max_coh, 0.0, 1.0)), 6)


class BiomarkerExtractor:
    """Extracts and persists longitudinal neurophysiological biomarkers into Parquet."""

    def __init__(
        self,
        feature_version: str = "1.0.0",
        task_labels: Sequence[str] = DEFAULT_TASK_LABELS,
        rest_label: str = "REST",
        trial_window_sec: float = 2.0,
    ) -> None:
        self.feature_version = feature_version
        self.task_labels = tuple(task_labels)
        self.rest_label = rest_label
        self.trial_window_sec = trial_window_sec

    def _compute_erd_ers(
        self,
        data: np.ndarray,
        fs: float,
        channel_names: Sequence[str],
        events_df: pl.DataFrame,
    ) -> tuple[float | None, float | None, int, int]:
        if events_df.is_empty():
            return None, None, 0, 0

        motor_idx = [
            i for i, ch in enumerate(channel_names) if ch.strip().lower() in MOTOR_CORTEX_CHANNELS
        ]
        sel_data = data[motor_idx, :] if motor_idx else data
        win_samples = int(round(self.trial_window_sec * fs))
        total_samples = sel_data.shape[1]

        task_mu: list[float] = []
        task_beta: list[float] = []
        rest_mu: list[float] = []
        rest_beta: list[float] = []

        for ev in events_df.to_dicts():
            label = str(ev["label"])
            if label not in self.task_labels and label != self.rest_label:
                continue
            s0 = int(round(float(ev["onset_sec"]) * fs))
            s1 = s0 + win_samples
            if s0 < 0 or s1 > total_samples or (s1 - s0) < 32:
                continue
            seg = sel_data[:, s0:s1]
            freqs, psd = _welch_psd(seg, fs)
            p_mu = float(np.mean(_band_power(freqs, psd, 8.0, 13.0)))
            p_beta = float(np.mean(_band_power(freqs, psd, 13.0, 30.0)))
            if label == self.rest_label:
                rest_mu.append(p_mu)
                rest_beta.append(p_beta)
            else:
                task_mu.append(p_mu)
                task_beta.append(p_beta)

        if not task_mu or not rest_mu:
            return None, None, len(task_mu), len(rest_mu)

        base_mu = float(np.mean(rest_mu))
        base_beta = float(np.mean(rest_beta))
        erd_mu = (
            round(((float(np.mean(task_mu)) - base_mu) / base_mu) * 100.0, 4)
            if base_mu > 1e-12
            else None
        )
        erd_beta = (
            round(((float(np.mean(task_beta)) - base_beta) / base_beta) * 100.0, 4)
            if base_beta > 1e-12
            else None
        )
        return erd_mu, erd_beta, len(task_mu), len(rest_mu)

    def extract_stream_biomarkers(
        self,
        lakehouse: BCILakehouse,
        stream_id: str,
        derived_pipeline: str | None = None,
    ) -> BiomarkerRecord:
        """Compute canonical neurophysiological biomarkers for one EEG RecordingStream."""
        streams_df = lakehouse.load_table("recording_streams")
        match = streams_df.filter(pl.col("stream_id") == stream_id)
        if match.is_empty():
            raise KeyError(f"RecordingStream '{stream_id}' not found")
        row = match.to_dicts()[0]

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

        channel_names = list(row["channel_names"])
        bandpowers = compute_relative_bandpowers(data, fs)
        bsi_val, n_pairs = compute_brain_symmetry_index(data, fs, channel_names)

        events_df = lakehouse.load_table("event_markers").filter(
            pl.col("stream_id") == stream_id
        )
        erd_mu, erd_beta, n_task, n_rest = self._compute_erd_ers(
            data, fs, channel_names, events_df
        )

        # Optional Corticomuscular Coherence if a concurrent sEMG stream exists in the session
        cmc_val: float | None = None
        semg_rows = streams_df.filter(
            (pl.col("session_id") == row["session_id"])
            & (pl.col("modality") == str(SignalModality.SEMG))
        )
        if not semg_rows.is_empty():
            semg_row = semg_rows.to_dicts()[0]
            semg_data = lakehouse.signals_store.read_full(semg_row["zarr_path"])
            motor_idx = [
                i
                for i, ch in enumerate(channel_names)
                if ch.strip().lower() in MOTOR_CORTEX_CHANNELS
            ]
            eeg_for_cmc = data[motor_idx, :] if motor_idx else data[: min(4, data.shape[0]), :]
            cmc_val = compute_corticomuscular_coherence(
                eeg_data=eeg_for_cmc,
                eeg_fs=fs,
                semg_data=semg_data,
                semg_fs=float(semg_row["sampling_rate_hz"]),
            )

        pipe_tag = derived_pipeline or "raw"
        biomarker_id = f"bio-{stream_id}-{pipe_tag}-v{self.feature_version}"

        return BiomarkerRecord(
            biomarker_id=biomarker_id,
            stream_id=stream_id,
            subject_id=str(row["subject_id"]),
            session_id=str(row["session_id"]),
            derived_pipeline=derived_pipeline,
            feature_version=self.feature_version,
            rel_delta=bandpowers["delta"],
            rel_theta=bandpowers["theta"],
            rel_alpha_mu=bandpowers["alpha_mu"],
            rel_beta=bandpowers["beta"],
            rel_gamma=bandpowers["gamma"],
            erd_mu_pct=erd_mu,
            erd_beta_pct=erd_beta,
            bsi_1_30hz=bsi_val,
            cmc_beta_max=cmc_val,
            extra_metrics={
                "n_homologous_pairs": n_pairs,
                "n_task_trials": n_task,
                "n_rest_trials": n_rest,
            },
        )

    def materialize_biomarkers(
        self,
        lakehouse: BCILakehouse,
        derived_pipeline: str | None = None,
        modality: SignalModality = SignalModality.EEG,
    ) -> list[BiomarkerRecord]:
        """Extract and persist biomarkers for all matching streams in the Lakehouse."""
        streams_df = lakehouse.load_table("recording_streams").filter(
            pl.col("modality") == str(modality)
        )
        records = [
            self.extract_stream_biomarkers(
                lakehouse=lakehouse,
                stream_id=sid,
                derived_pipeline=derived_pipeline,
            )
            for sid in streams_df["stream_id"].to_list()
        ]
        if records:
            lakehouse.upsert_biomarkers(records)
        return records

    @staticmethod
    def correlate_with_clinical_scales(
        lakehouse: BCILakehouse,
        derived_pipeline: str | None = None,
    ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
        """Join persisted biomarkers with nearest clinical assessments and compute correlations."""
        engine = LakehouseQueryEngine(lakehouse)
        long_df = engine.query_longitudinal_streams()
        bio_df = lakehouse.load_table("biomarker_features")
        if derived_pipeline is not None:
            bio_df = bio_df.filter(pl.col("derived_pipeline") == derived_pipeline)
        else:
            bio_df = bio_df.filter(pl.col("derived_pipeline").is_null())

        if long_df.is_empty() or bio_df.is_empty():
            return pl.DataFrame(), []

        joined = bio_df.join(
            long_df.select(
                [
                    "stream_id",
                    "session_index",
                    "cohort",
                    "etiology",
                    "timepoint_label",
                    "wisci_ii",
                    "asia_grade",
                    "asia_motor_lems",
                    "fugl_meyer_ue",
                    "fugl_meyer_le",
                    "nihss",
                    "barthel_mbi",
                    "mrs",
                ]
            ),
            on="stream_id",
            how="inner",
        )

        biomarker_cols = [
            "rel_delta",
            "rel_alpha_mu",
            "rel_beta",
            "erd_mu_pct",
            "erd_beta_pct",
            "bsi_1_30hz",
            "cmc_beta_max",
        ]
        scale_cols = [
            "wisci_ii",
            "asia_motor_lems",
            "fugl_meyer_ue",
            "fugl_meyer_le",
            "nihss",
            "barthel_mbi",
            "mrs",
        ]

        correlations: list[dict[str, Any]] = []
        for b_col in biomarker_cols:
            for s_col in scale_cols:
                pair_df = joined.select([b_col, s_col]).drop_nulls()
                if pair_df.height < 3:
                    continue
                x = pair_df[b_col].to_numpy().astype(np.float64)
                y = pair_df[s_col].to_numpy().astype(np.float64)
                if np.std(x) < 1e-12 or np.std(y) < 1e-12:
                    continue
                rho, p_spear = stats.spearmanr(x, y)
                r_val, p_pear = stats.pearsonr(x, y)
                correlations.append(
                    {
                        "biomarker": b_col,
                        "clinical_scale": s_col,
                        "n": int(pair_df.height),
                        "spearman_rho": round(float(rho), 4),
                        "spearman_p": round(float(p_spear), 4),
                        "pearson_r": round(float(r_val), 4),
                        "pearson_p": round(float(p_pear), 4),
                    }
                )
        return joined, correlations
