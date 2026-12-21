"""Unsupervised Euclidean Alignment (EA; He & Wu, 2020) for cross-subject BCI transfer."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _inv_sqrtm_spd(mat: np.ndarray, reg: float = 1e-6) -> np.ndarray:
    """Compute symmetric inverse square root ``M^(-1/2)`` for an SPD covariance matrix."""
    sym = 0.5 * (mat + mat.T)
    trace_scale = float(np.trace(sym)) / max(1, sym.shape[0])
    reg_mat = sym + (reg * max(trace_scale, 1e-8)) * np.eye(sym.shape[0], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(reg_mat)
    eigvals = np.maximum(eigvals, 1e-10)
    inv_sqrt = 1.0 / np.sqrt(eigvals)
    return (eigvecs * inv_sqrt[np.newaxis, :]) @ eigvecs.T


def compute_trial_covariances(
    trials: np.ndarray,
    reg: float = 1e-5,
) -> np.ndarray:
    """Compute regularized spatial covariance matrices ``(N, C, C)`` for trials ``(N, C, T)``."""
    arr = np.asarray(trials, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D trials (N, C, T), got shape {arr.shape}")
    n_trials, n_ch, n_samp = arr.shape
    if n_samp < 2:
        raise ValueError("Trials must have at least 2 time samples")

    centered = arr - np.mean(arr, axis=2, keepdims=True)
    covs = np.einsum("nct,ndt->ncd", centered, centered) / float(n_samp - 1)

    eye = np.eye(n_ch, dtype=np.float64)
    for i in range(n_trials):
        tr = float(np.trace(covs[i])) / max(1, n_ch)
        covs[i] = 0.5 * (covs[i] + covs[i].T) + (reg * max(tr, 1e-8)) * eye
    return covs


def apply_euclidean_alignment(
    trials: np.ndarray,
    group_ids: Sequence[str] | None = None,
    reg: float = 1e-5,
) -> np.ndarray:
    """Apply unsupervised Euclidean Alignment (He & Wu, 2020) per subject/session group.

    For each group ``g`` (e.g. ``subject_id`` or ``session_id``), computes the mean
    spatial covariance ``R_bar = mean_i(X_i X_i^T / (T-1))`` using ONLY unlabeled trials
    from that group, then whitens every trial via ``X_aligned = R_bar^(-1/2) @ X``.

    Because alignment uses zero class labels and operates strictly within each group,
    it introduces zero data leakage across ``SubjectStrictSplitter`` or
    ``TemporalForwardSplitter`` partitions.
    """
    arr = np.asarray(trials, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D trials (N, C, T), got shape {arr.shape}")
    n_trials = arr.shape[0]
    if n_trials == 0:
        return arr.astype(np.float32)

    if group_ids is None:
        groups: dict[str, list[int]] = {"__all__": list(range(n_trials))}
    else:
        if len(group_ids) != n_trials:
            raise ValueError(
                f"len(group_ids)={len(group_ids)} must match n_trials={n_trials}"
            )
        groups = {}
        for idx, gid in enumerate(group_ids):
            groups.setdefault(str(gid), []).append(idx)

    aligned = np.empty_like(arr, dtype=np.float64)
    for indices in groups.values():
        sub_trials = arr[indices]
        covs = compute_trial_covariances(sub_trials, reg=reg)
        r_bar = np.mean(covs, axis=0)
        whitener = _inv_sqrtm_spd(r_bar, reg=reg)
        aligned[indices] = np.einsum("cd,ndt->nct", whitener, sub_trials)

    return aligned.astype(np.float32)
