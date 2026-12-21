"""Tests for v0.6.0: Euclidean Alignment (EA), CSP+LDA, Riemannian MDM & Tangent Space."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from bci_longitudinal import (
    BCILakehouse,
    CSPLDAClassifier,
    RiemannianMDMClassifier,
    RiemannianTSClassifier,
    apply_euclidean_alignment,
    compute_trial_covariances,
    generate_synthetic_lakehouse,
    riemannian_distance,
    riemannian_mean,
    run_bci_benchmark,
    run_decoder_suite,
)
from bci_longitudinal.cli import app as cli_app


def test_euclidean_alignment_whitens_per_subject_covariance() -> None:
    rng = np.random.default_rng(12)
    # Create 2 subjects with completely different channel covariance scales & mixing
    mix_a = np.array(
        [
            [2.0, 0.5, 0.0, 0.0],
            [0.5, 1.5, 0.2, 0.0],
            [0.0, 0.2, 3.0, 0.1],
            [0.0, 0.0, 0.1, 1.0],
        ]
    )
    mix_b = np.array(
        [
            [0.4, 0.0, 0.3, 0.0],
            [0.0, 4.0, 0.0, 0.5],
            [0.3, 0.0, 0.8, 0.0],
            [0.0, 0.5, 0.0, 2.5],
        ]
    )

    raw_a = np.einsum("cd,ndt->nct", mix_a, rng.normal(0, 1, size=(20, 4, 300)))
    raw_b = np.einsum("cd,ndt->nct", mix_b, rng.normal(0, 1, size=(20, 4, 300)))
    trials = np.concatenate([raw_a, raw_b], axis=0)
    groups = ["sub-A"] * 20 + ["sub-B"] * 20

    aligned = apply_euclidean_alignment(trials, group_ids=groups)
    cov_a = np.mean(compute_trial_covariances(aligned[:20]), axis=0)
    cov_b = np.mean(compute_trial_covariances(aligned[20:]), axis=0)

    assert float(np.max(np.abs(cov_a - np.eye(4)))) < 1e-2
    assert float(np.max(np.abs(cov_b - np.eye(4)))) < 1e-2


def test_csp_lda_and_riemannian_decoders_on_spatial_erd() -> None:
    rng = np.random.default_rng(42)
    n_per_class = 40
    n_ch, n_t = 6, 250

    # Class 0: C3 (ch 1) attenuated; Class 1: C4 (ch 3) attenuated; Class 2: baseline
    def _make_class(scales: list[float]) -> np.ndarray:
        x = rng.normal(0.0, 1.0, size=(n_per_class, n_ch, n_t))
        return x * np.array(scales)[np.newaxis, :, np.newaxis]

    x0 = _make_class([1.0, 0.35, 1.0, 1.3, 1.0, 1.0])
    x1 = _make_class([1.0, 1.3, 1.0, 0.35, 1.0, 1.0])
    x2 = _make_class([1.0, 1.1, 1.0, 1.1, 1.0, 1.0])

    x_all = np.concatenate([x0, x1, x2], axis=0)
    y_all = np.array([0] * n_per_class + [1] * n_per_class + [2] * n_per_class)

    perm = rng.permutation(len(y_all))
    x_tr, y_tr = x_all[perm[:84]], y_all[perm[:84]]
    x_te, y_te = x_all[perm[84:]], y_all[perm[84:]]

    # Verify Riemannian geometry axioms
    covs = compute_trial_covariances(x_tr[:10])
    m = riemannian_mean(covs)
    assert riemannian_distance(m, m) < 1e-6
    assert abs(riemannian_distance(covs[0], covs[1]) - riemannian_distance(covs[1], covs[0])) < 1e-6

    decoders = (
        CSPLDAClassifier(n_components=4),
        RiemannianMDMClassifier(),
        RiemannianTSClassifier(),
    )
    for clf in decoders:
        clf.fit(x_tr, y_tr)
        preds = clf.predict(x_te)
        acc = float(np.mean(preds == y_te))
        assert acc >= 0.90, f"{type(clf).__name__} achieved only {acc:.2f}"


def test_decoder_suite_and_v06_cli(tmp_path: Path) -> None:
    gen = generate_synthetic_lakehouse(
        output_dir=tmp_path / "dec_lake",
        n_subjects=6,
        sessions_per_subject=3,
        duration_sec=24.0,
        sampling_rate_hz=250.0,
        seed=7,
    )
    lake = BCILakehouse(gen.lakehouse_dir)

    res_ts = run_bci_benchmark(
        lakehouse=lake,
        decoder="riemann_ts",
        euclidean_alignment=True,
        event_labels=["MI_LEFT_HAND", "MI_RIGHT_HAND", "REST"],
        split_mode="subject_strict",
    )
    assert res_ts.decoder == "riemann_ts"
    assert res_ts.euclidean_alignment is True
    assert 0.0 <= res_ts.test_accuracy <= 1.0

    suite = run_decoder_suite(
        lakehouse=lake,
        event_labels=["MI_LEFT_HAND", "MI_RIGHT_HAND", "REST"],
        split_mode="temporal_forward",
        epochs=2,
    )
    assert len(suite) == 7
    assert {r.decoder for r in suite} == {"csp_lda", "riemann_mdm", "riemann_ts", "eegnet"}

    runner = CliRunner()
    r_cli = runner.invoke(
        cli_app,
        [
            "benchmark",
            str(gen.lakehouse_dir),
            "--decoder",
            "csp_lda",
            "--ea",
            "--labels",
            "MI_LEFT_HAND,MI_RIGHT_HAND,REST",
        ],
    )
    assert r_cli.exit_code == 0, r_cli.output
    body = json.loads(r_cli.output)
    assert body["decoder"] == "csp_lda"
    assert body["euclidean_alignment"] is True
