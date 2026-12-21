"""Classical & Riemannian BCI decoders (CSP+LDA, Riemannian MDM, Riemannian Tangent Space)."""

from __future__ import annotations

import numpy as np
from scipy import linalg

from bci_longitudinal.ml.alignment import compute_trial_covariances


def _spd_logm(mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 1e-10)
    return (eigvecs * np.log(eigvals)[np.newaxis, :]) @ eigvecs.T


def _spd_expm(mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, -40.0, 40.0)
    return (eigvecs * np.exp(eigvals)[np.newaxis, :]) @ eigvecs.T


def _spd_powm(mat: np.ndarray, power: float) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 1e-10)
    return (eigvecs * (eigvals**power)[np.newaxis, :]) @ eigvecs.T


def riemannian_mean(covs: np.ndarray, max_iter: int = 20, tol: float = 1e-5) -> np.ndarray:
    """Compute Affine-Invariant Riemannian (Karcher) mean on the SPD manifold (batched)."""
    arr = np.asarray(covs, dtype=np.float64)
    mean = np.mean(arr, axis=0)
    mean = 0.5 * (mean + mean.T)
    for _ in range(max_iter):
        m_inv_sqrt = _spd_powm(mean, -0.5)
        m_sqrt = _spd_powm(mean, 0.5)
        whitened = np.einsum("ij,njk,kl->nil", m_inv_sqrt, arr, m_inv_sqrt)
        whitened = 0.5 * (whitened + np.swapaxes(whitened, -1, -2))
        eigvals, eigvecs = np.linalg.eigh(whitened)
        log_vals = np.log(np.maximum(eigvals, 1e-10))
        log_mats = np.einsum("nik,nk,njk->nij", eigvecs, log_vals, eigvecs)
        tangent_mean = np.mean(log_mats, axis=0)
        norm = float(np.linalg.norm(tangent_mean, ord="fro"))
        mean = m_sqrt @ _spd_expm(tangent_mean) @ m_sqrt
        mean = 0.5 * (mean + mean.T)
        if norm < tol:
            break
    return mean


def riemannian_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Affine-invariant Riemannian geodesic distance ``||log(A^(-1/2) B A^(-1/2))||_F``."""
    a_inv_sqrt = _spd_powm(a, -0.5)
    inner = a_inv_sqrt @ b @ a_inv_sqrt
    eigvals = np.linalg.eigvalsh(0.5 * (inner + inner.T))
    eigvals = np.maximum(eigvals, 1e-10)
    return float(np.sqrt(np.sum(np.log(eigvals) ** 2)))


def tangent_space_project(covs: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Map SPD covariance matrices ``(N, C, C)`` to upper-triangular tangent vectors ``(N, D)``."""
    ref_inv_sqrt = _spd_powm(reference, -0.5)
    n_ch = reference.shape[0]
    tri_idx = np.triu_indices(n_ch)
    weights = np.where(tri_idx[0] == tri_idx[1], 1.0, np.sqrt(2.0))

    feats = np.empty((len(covs), len(tri_idx[0])), dtype=np.float64)
    for i, cov in enumerate(covs):
        w_cov = ref_inv_sqrt @ cov @ ref_inv_sqrt
        log_w = _spd_logm(w_cov)
        feats[i] = log_w[tri_idx] * weights
    return feats


class _ShrinkageLDA:
    """Lightweight multi-class regularized Linear Discriminant Analysis (pure NumPy)."""

    def __init__(self, shrinkage: float = 0.1) -> None:
        self.shrinkage = shrinkage
        self.classes_: np.ndarray = np.array([], dtype=np.int64)
        self.weights_: np.ndarray = np.array([])
        self.biases_: np.ndarray = np.array([])

    def fit(self, x: np.ndarray, y: np.ndarray) -> _ShrinkageLDA:
        x_f = np.asarray(x, dtype=np.float64)
        y_i = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y_i)
        n_samples, n_feat = x_f.shape

        means = np.zeros((len(self.classes_), n_feat), dtype=np.float64)
        priors = np.zeros(len(self.classes_), dtype=np.float64)
        sw = np.zeros((n_feat, n_feat), dtype=np.float64)

        for idx, cls in enumerate(self.classes_):
            xc = x_f[y_i == cls]
            priors[idx] = len(xc) / float(n_samples)
            means[idx] = np.mean(xc, axis=0)
            diff = xc - means[idx]
            sw += diff.T @ diff

        cov = sw / max(1.0, float(n_samples - len(self.classes_)))
        mu_diag = float(np.trace(cov)) / max(1, n_feat)
        cov_reg = (1.0 - self.shrinkage) * cov + self.shrinkage * max(mu_diag, 1e-6) * np.eye(
            n_feat, dtype=np.float64
        )
        cov_inv = np.linalg.pinv(cov_reg)

        self.weights_ = means @ cov_inv  # (K, D)
        self.biases_ = -0.5 * np.sum(self.weights_ * means, axis=1) + np.log(
            np.maximum(priors, 1e-12)
        )
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_f = np.asarray(x, dtype=np.float64)
        scores = x_f @ self.weights_.T + self.biases_[np.newaxis, :]
        return self.classes_[np.argmax(scores, axis=1)]


class CSPLDAClassifier:
    """One-vs-Rest Common Spatial Patterns (CSP) + regularized Shrinkage LDA decoder."""

    def __init__(
        self,
        n_components: int = 4,
        cov_reg: float = 1e-4,
        lda_shrinkage: float = 0.15,
    ) -> None:
        self.n_components = n_components
        self.cov_reg = cov_reg
        self.lda_shrinkage = lda_shrinkage
        self.filters_: list[np.ndarray] = []
        self.lda_ = _ShrinkageLDA(shrinkage=lda_shrinkage)

    def _fit_ovr_csp(self, covs: np.ndarray, y: np.ndarray) -> None:
        classes = np.unique(y)
        n_ch = covs.shape[1]
        k_each = max(1, min(self.n_components // 2, n_ch // 2))
        self.filters_ = []

        # Binary case needs a single CSP filter bank; multi-class uses One-vs-Rest
        target_classes = [classes[0]] if len(classes) == 2 else list(classes)
        for cls in target_classes:
            cov_pos = np.mean(covs[y == cls], axis=0)
            cov_neg = np.mean(covs[y != cls], axis=0)
            cov_sum = cov_pos + cov_neg
            eigvals, eigvecs = linalg.eigh(cov_pos, cov_sum)
            order = np.argsort(eigvals)
            pick = np.concatenate([order[:k_each], order[-k_each:]])
            self.filters_.append(eigvecs[:, pick].T)  # (2*k_each, C)

    def _extract_csp_features(self, trials: np.ndarray) -> np.ndarray:
        feats_list: list[np.ndarray] = []
        for w_mat in self.filters_:
            proj = np.einsum("fc,nct->nft", w_mat, trials)
            var = np.var(proj, axis=2) + 1e-10
            norm_var = var / np.sum(var, axis=1, keepdims=True)
            feats_list.append(np.log(norm_var))
        return np.concatenate(feats_list, axis=1)

    def fit(self, trials: np.ndarray, y: np.ndarray) -> CSPLDAClassifier:
        arr = np.asarray(trials, dtype=np.float64)
        y_i = np.asarray(y, dtype=np.int64)
        covs = compute_trial_covariances(arr, reg=self.cov_reg)
        self._fit_ovr_csp(covs, y_i)
        feats = self._extract_csp_features(arr)
        self.lda_.fit(feats, y_i)
        return self

    def predict(self, trials: np.ndarray) -> np.ndarray:
        arr = np.asarray(trials, dtype=np.float64)
        feats = self._extract_csp_features(arr)
        return self.lda_.predict(feats)


class RiemannianMDMClassifier:
    """Minimum Distance to Riemannian Mean (MDM) decoder on the SPD covariance manifold."""

    def __init__(self, cov_reg: float = 1e-4, max_iter: int = 20) -> None:
        self.cov_reg = cov_reg
        self.max_iter = max_iter
        self.class_means_: dict[int, np.ndarray] = {}

    def fit(self, trials: np.ndarray, y: np.ndarray) -> RiemannianMDMClassifier:
        covs = compute_trial_covariances(trials, reg=self.cov_reg)
        y_i = np.asarray(y, dtype=np.int64)
        self.class_means_ = {}
        for cls in np.unique(y_i):
            self.class_means_[int(cls)] = riemannian_mean(
                covs[y_i == cls], max_iter=self.max_iter
            )
        return self

    def predict(self, trials: np.ndarray) -> np.ndarray:
        covs = compute_trial_covariances(trials, reg=self.cov_reg)
        classes = sorted(self.class_means_.keys())
        preds = np.empty(len(covs), dtype=np.int64)
        for i, cov in enumerate(covs):
            dists = [riemannian_distance(cov, self.class_means_[c]) for c in classes]
            preds[i] = classes[int(np.argmin(dists))]
        return preds


class RiemannianTSClassifier:
    """Riemannian Tangent Space projection + regularized Shrinkage LDA (gold-standard BCI)."""

    def __init__(
        self,
        cov_reg: float = 1e-4,
        lda_shrinkage: float = 0.2,
        max_iter: int = 20,
    ) -> None:
        self.cov_reg = cov_reg
        self.lda_shrinkage = lda_shrinkage
        self.max_iter = max_iter
        self.reference_: np.ndarray | None = None
        self.lda_ = _ShrinkageLDA(shrinkage=lda_shrinkage)

    def fit(self, trials: np.ndarray, y: np.ndarray) -> RiemannianTSClassifier:
        covs = compute_trial_covariances(trials, reg=self.cov_reg)
        y_i = np.asarray(y, dtype=np.int64)
        self.reference_ = riemannian_mean(covs, max_iter=self.max_iter)
        feats = tangent_space_project(covs, self.reference_)
        self.lda_.fit(feats, y_i)
        return self

    def predict(self, trials: np.ndarray) -> np.ndarray:
        if self.reference_ is None:
            raise RuntimeError("RiemannianTSClassifier must be fitted before calling predict()")
        covs = compute_trial_covariances(trials, reg=self.cov_reg)
        feats = tangent_space_project(covs, self.reference_)
        return self.lda_.predict(feats)
