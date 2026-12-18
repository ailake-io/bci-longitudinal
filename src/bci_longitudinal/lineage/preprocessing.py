"""Deterministic electrophysiology preprocessing transforms for the Lineage layer."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import signal

from bci_longitudinal.schema.models import PreprocessingConfig, SpatialReference


def apply_preprocessing(
    data: np.ndarray,
    sampling_rate_hz: float,
    config: PreprocessingConfig,
    channel_names: list[str] | None = None,
) -> tuple[np.ndarray, float]:
    """Apply deterministic spatial reference, notch, bandpass, and resampling steps.

    Parameters
    ----------
    data:
        Raw 2D signal array of shape ``(n_channels, n_samples)``.
    sampling_rate_hz:
        Original sampling frequency in Hz.
    config:
        Declarative ``PreprocessingConfig`` governing the transform.
    channel_names:
        Optional channel names (used when referencing to a specific electrode such as Cz).

    Returns
    -------
    tuple[np.ndarray, float]
        ``(transformed_signal_float32, effective_sampling_rate_hz)``.
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D signal (n_channels, n_samples), got shape {arr.shape}")

    fs = float(sampling_rate_hz)

    # 1. Spatial referencing
    if config.spatial_reference == SpatialReference.CAR:
        if arr.shape[0] > 1:
            arr = arr - np.mean(arr, axis=0, keepdims=True)
    elif config.spatial_reference == SpatialReference.CZ and channel_names:
        lower_names = [c.lower() for c in channel_names]
        if "cz" in lower_names:
            cz_idx = lower_names.index("cz")
            arr = arr - arr[cz_idx : cz_idx + 1, :]
    elif config.spatial_reference == SpatialReference.LAPLACIAN and arr.shape[0] > 2:
        # Simplified 1D/neighbor average fallback when 3D montage coordinates aren't supplied
        mean_all = np.mean(arr, axis=0, keepdims=True)
        arr = arr - mean_all

    # 2. Power-line notch filter
    nyquist = fs / 2.0
    if config.notch_hz is not None and 0 < config.notch_hz < nyquist:
        b_notch, a_notch = signal.iirnotch(w0=config.notch_hz, Q=config.notch_q, fs=fs)
        if arr.shape[1] > 3 * max(len(a_notch), len(b_notch)):
            arr = signal.filtfilt(b_notch, a_notch, arr, axis=1)

    # 3. Bandpass / Highpass / Lowpass zero-phase Butterworth filter
    low = config.bandpass_low_hz
    high = config.bandpass_high_hz
    if low is not None and high is not None:
        if high >= nyquist:
            raise ValueError(
                f"bandpass_high_hz ({high} Hz) must be below Nyquist ({nyquist} Hz)"
            )
        sos = signal.butter(
            config.filter_order,
            [low, high],
            btype="bandpass",
            fs=fs,
            output="sos",
        )
        arr = signal.sosfiltfilt(sos, arr, axis=1)
    elif low is not None and low > 0:
        if low >= nyquist:
            raise ValueError(f"bandpass_low_hz ({low} Hz) must be below Nyquist ({nyquist} Hz)")
        sos = signal.butter(config.filter_order, low, btype="highpass", fs=fs, output="sos")
        arr = signal.sosfiltfilt(sos, arr, axis=1)
    elif high is not None:
        if high >= nyquist:
            raise ValueError(f"bandpass_high_hz ({high} Hz) must be below Nyquist ({nyquist} Hz)")
        sos = signal.butter(config.filter_order, high, btype="lowpass", fs=fs, output="sos")
        arr = signal.sosfiltfilt(sos, arr, axis=1)

    # 4. Polyphase resampling if target_sampling_rate_hz is requested
    if (
        config.target_sampling_rate_hz is not None
        and not np.isclose(config.target_sampling_rate_hz, fs, rtol=1e-6)
    ):
        ratio = Fraction(config.target_sampling_rate_hz / fs).limit_denominator(1000)
        arr = signal.resample_poly(arr, up=ratio.numerator, down=ratio.denominator, axis=1)
        fs = float(config.target_sampling_rate_hz)

    return arr.astype(np.float32), fs
