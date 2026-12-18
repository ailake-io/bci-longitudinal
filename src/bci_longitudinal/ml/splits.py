"""Strict subject-level dataset splitting with runtime anti-leakage verification."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl


class DataLeakageError(RuntimeError):
    """Raised when one or more subject_ids appear in multiple ML partitions."""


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
