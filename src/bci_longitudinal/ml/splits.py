"""Strict subject-level dataset splitting with runtime anti-leakage verification."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl


class DataLeakageError(RuntimeError):
    """Raised when one or more subject_ids appear in multiple ML partitions."""


class TemporalLeakageError(DataLeakageError):
    """Raised when future sessions leak into training/earlier longitudinal partitions."""


def assert_no_subject_leakage(
    splits: Mapping[str, pl.DataFrame | Iterable[str]],
    subject_col: str = "subject_id",
) -> None:
    """Verify strict disjointness of ``subject_id`` across all partitions."""
    seen: dict[str, str] = {}
    overlaps: list[str] = []

    for split_name, data in splits.items():
        if isinstance(data, pl.DataFrame):
            subjects = set(data[subject_col].unique().to_list()) if data.height else set()
        else:
            subjects = set(data)

        for sid in sorted(subjects):
            if sid in seen:
                overlaps.append(f"{sid} in both '{seen[sid]}' and '{split_name}'")
            else:
                seen[sid] = split_name

    if overlaps:
        raise DataLeakageError(
            "Subject-level data leakage detected across ML splits: " + "; ".join(overlaps)
        )


@dataclass(frozen=True)
class SubjectStrictSplitter:
    """Partition window indices strictly by ``subject_id`` to prevent ML data leakage.

    Supports deterministic train/val/test ratios, optional group stratification
    (e.g. by ``etiology`` or ``cohort``), Group K-Fold, and Leave-One-Subject-Out.
    """

    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    stratify_col: str | None = None

    def __post_init__(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must sum to 1.0, got {total:.4f}"
            )
        if self.train_ratio <= 0 or self.val_ratio < 0 or self.test_ratio < 0:
            raise ValueError("Split ratios must be non-negative and train_ratio > 0")

    def split_subject_ids(
        self,
        window_index: pl.DataFrame,
        subject_col: str = "subject_id",
    ) -> dict[str, list[str]]:
        """Assign each unique ``subject_id`` to exactly one of ``train``, ``val``, ``test``."""
        if window_index.is_empty():
            return {"train": [], "val": [], "test": []}

        rng = np.random.default_rng(self.seed)
        train_ids: list[str] = []
        val_ids: list[str] = []
        test_ids: list[str] = []

        if self.stratify_col and self.stratify_col in window_index.columns:
            groups_df = (
                window_index.select([subject_col, self.stratify_col])
                .unique(subset=[subject_col], keep="first")
                .sort(subject_col)
            )
            buckets: dict[str, list[str]] = {}
            for row in groups_df.to_dicts():
                key = str(row[self.stratify_col])
                buckets.setdefault(key, []).append(str(row[subject_col]))
            grouped_subjects = [buckets[k] for k in sorted(buckets)]
        else:
            all_subjects = sorted(window_index[subject_col].unique().to_list())
            grouped_subjects = [all_subjects]

        for group in grouped_subjects:
            shuffled = list(group)
            rng.shuffle(shuffled)
            n = len(shuffled)

            if n == 1:
                train_ids.extend(shuffled)
                continue

            n_test = int(round(n * self.test_ratio)) if self.test_ratio > 0 else 0
            n_val = int(round(n * self.val_ratio)) if self.val_ratio > 0 else 0

            # Guarantee non-empty train and, when feasible (n >= 3), non-empty val/test
            if self.test_ratio > 0 and n_test == 0 and n >= 2:
                n_test = 1
            if self.val_ratio > 0 and n_val == 0 and n >= 3:
                n_val = 1

            while n_train := (n - n_val - n_test):
                if n_train >= 1:
                    break
                if n_val > 0:
                    n_val -= 1
                elif n_test > 0:
                    n_test -= 1
                else:
                    break

            n_train = max(1, n - n_val - n_test)
            train_ids.extend(shuffled[:n_train])
            val_ids.extend(shuffled[n_train : n_train + n_val])
            test_ids.extend(shuffled[n_train + n_val :])

        result = {
            "train": sorted(train_ids),
            "val": sorted(val_ids),
            "test": sorted(test_ids),
        }
        assert_no_subject_leakage(result)
        return result

    def split(
        self,
        window_index: pl.DataFrame,
        subject_col: str = "subject_id",
    ) -> dict[str, pl.DataFrame]:
        """Split a window index DataFrame into disjoint ``train``, ``val``, ``test`` frames."""
        id_map = self.split_subject_ids(window_index, subject_col=subject_col)
        splits = {
            part: window_index.filter(pl.col(subject_col).is_in(ids))
            for part, ids in id_map.items()
        }
        assert_no_subject_leakage(splits, subject_col=subject_col)
        return splits

    def kfold_splits(
        self,
        window_index: pl.DataFrame,
        n_splits: int = 5,
        subject_col: str = "subject_id",
    ) -> list[dict[str, pl.DataFrame]]:
        """Generate subject-disjoint Group K-Fold splits."""
        unique_subjects = sorted(window_index[subject_col].unique().to_list())
        if n_splits < 2 or n_splits > len(unique_subjects):
            raise ValueError(
                f"n_splits={n_splits} invalid for {len(unique_subjects)} unique subjects"
            )

        rng = np.random.default_rng(self.seed)
        shuffled = list(unique_subjects)
        rng.shuffle(shuffled)
        folds: list[list[str]] = [[] for _ in range(n_splits)]
        for idx, sid in enumerate(shuffled):
            folds[idx % n_splits].append(sid)

        results: list[dict[str, pl.DataFrame]] = []
        for fold_idx in range(n_splits):
            test_ids = folds[fold_idx]
            train_ids = [sid for i, f in enumerate(folds) if i != fold_idx for sid in f]
            fold_split = {
                "train": window_index.filter(pl.col(subject_col).is_in(train_ids)),
                "test": window_index.filter(pl.col(subject_col).is_in(test_ids)),
            }
            assert_no_subject_leakage(fold_split, subject_col=subject_col)
            results.append(fold_split)
        return results

    def loso_splits(
        self,
        window_index: pl.DataFrame,
        subject_col: str = "subject_id",
    ) -> list[dict[str, pl.DataFrame]]:
        """Generate Leave-One-Subject-Out (LOSO) cross-validation splits."""
        unique_subjects = sorted(window_index[subject_col].unique().to_list())
        if len(unique_subjects) < 2:
            raise ValueError("LOSO requires at least 2 unique subjects")
        return self.kfold_splits(
            window_index,
            n_splits=len(unique_subjects),
            subject_col=subject_col,
        )


def assert_no_temporal_leakage(
    splits: Mapping[str, pl.DataFrame],
    subject_col: str = "subject_id",
    order_col: str = "session_index",
    ordered_partitions: tuple[str, ...] = ("train", "val", "test"),
) -> None:
    """Verify strict chronological ordering per subject across longitudinal partitions.

    For every ``subject_id`` present in any pair of partitions ``(earlier, later)``,
    asserts that ``max(earlier[order_col]) < min(later[order_col])``.
    """
    active_parts = [p for p in ordered_partitions if p in splits and splits[p].height > 0]
    violations: list[str] = []

    for i in range(len(active_parts)):
        for j in range(i + 1, len(active_parts)):
            p_early, p_late = active_parts[i], active_parts[j]
            df_early, df_late = splits[p_early], splits[p_late]

            early_max = df_early.group_by(subject_col).agg(
                pl.col(order_col).max().alias("_max_early")
            )
            late_min = df_late.group_by(subject_col).agg(
                pl.col(order_col).min().alias("_min_late")
            )
            joined = early_max.join(late_min, on=subject_col, how="inner")
            bad = joined.filter(pl.col("_max_early") >= pl.col("_min_late"))
            for row in bad.to_dicts():
                violations.append(
                    f"{row[subject_col]}: max({p_early}.{order_col})={row['_max_early']} >= "
                    f"min({p_late}.{order_col})={row['_min_late']}"
                )

    if violations:
        raise TemporalLeakageError(
            "Temporal causality leakage detected across longitudinal splits: "
            + "; ".join(violations)
        )


@dataclass(frozen=True)
class TemporalForwardSplitter:
    """Within-subject longitudinal temporal splitter preventing future-session leakage.

    Designed for 5–9 month neurorehabilitation non-stationarity evaluation:
    trains on early sessions (e.g., M0–M3) and tests on future sessions (e.g., M4–M6)
    for each patient while guaranteeing strict chronological causality.
    """

    train_ratio: float = 0.6
    val_ratio: float = 0.2
    test_ratio: float = 0.2
    order_col: str = "session_index"

    def __post_init__(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must sum to 1.0, got {total:.4f}"
            )
        if self.train_ratio <= 0 or self.val_ratio < 0 or self.test_ratio < 0:
            raise ValueError("Split ratios must be non-negative and train_ratio > 0")

    def split(
        self,
        window_index: pl.DataFrame,
        subject_col: str = "subject_id",
        session_col: str = "session_id",
    ) -> dict[str, pl.DataFrame]:
        """Split each subject's sessions chronologically into ``train``, ``val``, ``test``."""
        if window_index.is_empty():
            return {"train": window_index, "val": window_index, "test": window_index}

        if self.order_col not in window_index.columns:
            raise ValueError(
                f"Column '{self.order_col}' is required in window_index for temporal splitting"
            )

        train_sessions: list[str] = []
        val_sessions: list[str] = []
        test_sessions: list[str] = []

        subj_sessions = (
            window_index.select([subject_col, session_col, self.order_col])
            .unique(subset=[subject_col, session_col], keep="first")
            .sort([subject_col, self.order_col])
        )

        grouped: dict[str, list[str]] = {}
        for row in subj_sessions.to_dicts():
            grouped.setdefault(str(row[subject_col]), []).append(str(row[session_col]))

        for _sid, ordered_sessions in grouped.items():
            n = len(ordered_sessions)
            if n == 1:
                train_sessions.extend(ordered_sessions)
                continue

            n_test = int(round(n * self.test_ratio)) if self.test_ratio > 0 else 0
            n_val = int(round(n * self.val_ratio)) if self.val_ratio > 0 else 0

            if self.test_ratio > 0 and n_test == 0 and n >= 2:
                n_test = 1
            if self.val_ratio > 0 and n_val == 0 and n >= 3:
                n_val = 1

            while (n - n_val - n_test) < 1:
                if n_val > 0:
                    n_val -= 1
                elif n_test > 0:
                    n_test -= 1
                else:
                    break

            n_train = max(1, n - n_val - n_test)
            train_sessions.extend(ordered_sessions[:n_train])
            val_sessions.extend(ordered_sessions[n_train : n_train + n_val])
            test_sessions.extend(ordered_sessions[n_train + n_val :])

        splits = {
            "train": window_index.filter(pl.col(session_col).is_in(train_sessions)),
            "val": window_index.filter(pl.col(session_col).is_in(val_sessions)),
            "test": window_index.filter(pl.col(session_col).is_in(test_sessions)),
        }
        assert_no_temporal_leakage(splits, subject_col=subject_col, order_col=self.order_col)
        return splits

    def forward_chaining_splits(
        self,
        window_index: pl.DataFrame,
        min_train_sessions: int = 1,
        subject_col: str = "subject_id",
    ) -> list[dict[str, pl.DataFrame]]:
        """Generate expanding-window temporal CV folds across longitudinal session indices.

        Fold ``k`` trains on ``order_col <= t_k`` and tests on ``order_col == t_{k+1}``,
        strictly preventing future sessions from entering training.
        """
        if window_index.is_empty():
            return []
        if min_train_sessions < 1:
            raise ValueError("min_train_sessions must be >= 1")

        unique_steps = sorted(window_index[self.order_col].unique().to_list())
        if len(unique_steps) <= min_train_sessions:
            raise ValueError(
                f"Need more than {min_train_sessions} distinct '{self.order_col}' steps, "
                f"found {len(unique_steps)}"
            )

        folds: list[dict[str, pl.DataFrame]] = []
        for cutoff_idx in range(min_train_sessions, len(unique_steps)):
            train_cutoff = unique_steps[cutoff_idx - 1]
            test_step = unique_steps[cutoff_idx]
            fold = {
                "train": window_index.filter(pl.col(self.order_col) <= train_cutoff),
                "test": window_index.filter(pl.col(self.order_col) == test_step),
            }
            assert_no_temporal_leakage(
                fold,
                subject_col=subject_col,
                order_col=self.order_col,
                ordered_partitions=("train", "test"),
            )
            folds.append(fold)
        return folds
