"""Deterministic, leak-free 5-fold CV split generation, verification, and manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from comment_category_prediction.config import (
    TARGET_COLUMN,
    TEXT_COLUMN,
    VALID_LABELS,
    CVConfig,
    ForensicsPaths,
)
from comment_category_prediction.text_utils import (
    build_canonical_comment_keys,
    compute_file_sha256,
)


def verify_cv_invariants(
    folds_df: pd.DataFrame,
    train_df: pd.DataFrame,
    *,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Assert complete coverage, disjoint folds, zero group/duplicate leakage, and balance."""
    n_rows = len(train_df)
    if len(folds_df) != n_rows:
        raise AssertionError(f"Fold row count {len(folds_df)} != train row count {n_rows}.")

    expected_cols = {
        "row_id",
        "label",
        "fold",
        "post_id",
        "canonical_comment_hash",
        "norm_comment_hash",
        "exact_comment_hash",
    }
    if not expected_cols.issubset(set(folds_df.columns)):
        raise AssertionError(f"Missing required columns in folds_df: {expected_cols - set(folds_df.columns)}")

    if folds_df.isna().any().any():
        raise AssertionError("folds_df contains null values.")

    if folds_df["row_id"].duplicated().any():
        raise AssertionError("Duplicate row_id entries in folds_df.")

    expected_ids = np.arange(n_rows, dtype=np.int64)
    if not np.array_equal(np.sort(folds_df["row_id"].to_numpy()), expected_ids):
        raise AssertionError("row_id values do not exactly cover 0..N-1.")

    observed_folds = set(int(f) for f in folds_df["fold"].unique())
    expected_folds = set(range(n_splits))
    if observed_folds != expected_folds:
        raise AssertionError(f"Expected folds {expected_folds}, got {observed_folds}.")

    # Verify labels match source DataFrame order
    ordered = folds_df.sort_values("row_id").reset_index(drop=True)
    if not np.array_equal(ordered["label"].to_numpy(), train_df[TARGET_COLUMN].to_numpy()):
        raise AssertionError("Label alignment mismatch between folds_df and train_df.")

    # Verify zero cross-fold leakage across exact, normalized, and canonical groups
    leakage_counts: dict[str, int] = {}
    for key_col in ("exact_comment_hash", "norm_comment_hash", "canonical_comment_hash"):
        folds_per_group = ordered.groupby(key_col)["fold"].nunique()
        leaked = int((folds_per_group > 1).sum())
        leakage_counts[key_col] = leaked
        if leaked > 0:
            raise AssertionError(f"Detected {leaked} {key_col} groups split across multiple folds!")

    # Per-fold class counts & stratification balance
    global_counts = ordered["label"].value_counts().sort_index()
    per_fold_class_counts: dict[str, dict[str, int]] = {}
    per_fold_totals: dict[str, int] = {}
    max_class_share_diff_pp = 0.0

    for fold_idx in range(n_splits):
        sub = ordered[ordered["fold"] == fold_idx]
        per_fold_totals[str(fold_idx)] = len(sub)
        vc = sub["label"].value_counts()
        fold_dict: dict[str, int] = {}
        for lbl in VALID_LABELS:
            cnt = int(vc.get(lbl, 0))
            fold_dict[str(lbl)] = cnt
            expected_cnt = float(global_counts.get(lbl, 0)) / float(n_splits)
            if expected_cnt > 0:
                rel_dev_pct = abs(cnt - expected_cnt) / expected_cnt * 100.0
                max_class_share_diff_pp = max(max_class_share_diff_pp, rel_dev_pct)
        per_fold_class_counts[str(fold_idx)] = fold_dict

    # Verify max relative class-count deviation across folds stays tightly balanced (< 5%)
    if max_class_share_diff_pp > 5.0:
        raise AssertionError(
            f"Stratification imbalance exceeds 5% relative tolerance: {max_class_share_diff_pp:.2f}%"
        )

    # Check post_id distribution across folds (informative diagnostic)
    top5_pids = train_df["post_id"].value_counts().head(5).index.tolist()
    global_pid_shares = train_df["post_id"].value_counts(normalize=True)
    max_top5_pid_fold_diff_pp = 0.0
    for fold_idx in range(n_splits):
        fold_pid_shares = ordered.loc[ordered["fold"] == fold_idx, "post_id"].value_counts(
            normalize=True
        )
        for pid in top5_pids:
            diff_pp = abs(float(fold_pid_shares.get(pid, 0.0)) - float(global_pid_shares[pid])) * 100.0
            max_top5_pid_fold_diff_pp = max(max_top5_pid_fold_diff_pp, diff_pp)

    return {
        "n_rows": n_rows,
        "n_splits": n_splits,
        "unique_canonical_groups": int(ordered["canonical_comment_hash"].nunique()),
        "unique_norm_groups": int(ordered["norm_comment_hash"].nunique()),
        "unique_exact_groups": int(ordered["exact_comment_hash"].nunique()),
        "cross_fold_leakage_counts": leakage_counts,
        "per_fold_totals": per_fold_totals,
        "per_fold_class_counts": per_fold_class_counts,
        "max_relative_class_count_deviation_pct": round(float(max_class_share_diff_pp), 4),
        "max_top5_post_id_share_diff_pp": round(float(max_top5_pid_fold_diff_pp), 4),
    }


def build_cv_splits(
    train_df: pd.DataFrame,
    config: CVConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build deterministic StratifiedGroupKFold assignments grouped on canonical comment hash."""
    cfg = config or CVConfig()
    keys_df = build_canonical_comment_keys(
        train_df[TEXT_COLUMN],
        denoise_long_singletons=cfg.denoise_long_singletons,
        min_corpus_size_for_denoise=cfg.min_corpus_size_for_denoise,
    )

    splitter = StratifiedGroupKFold(
        n_splits=cfg.n_splits,
        shuffle=True,
        random_state=cfg.random_state,
    )

    fold_assignments = np.full(len(train_df), -1, dtype=np.int64)
    y = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    groups = keys_df["canonical_hash"].to_numpy()
    dummy_x = np.zeros(len(train_df), dtype=np.int8)

    for fold_idx, (_, val_idx) in enumerate(splitter.split(dummy_x, y, groups=groups)):
        fold_assignments[val_idx] = fold_idx

    folds_df = pd.DataFrame(
        {
            "row_id": np.arange(len(train_df), dtype=np.int64),
            "label": y,
            "fold": fold_assignments,
            "post_id": train_df["post_id"].to_numpy(dtype=np.int64),
            "canonical_comment_hash": keys_df["canonical_hash"].to_numpy(),
            "norm_comment_hash": keys_df["norm_hash"].to_numpy(),
            "exact_comment_hash": keys_df["exact_hash"].to_numpy(),
        }
    )

    verification = verify_cv_invariants(folds_df, train_df, n_splits=cfg.n_splits)
    return folds_df, verification


def save_cv_artifacts(
    folds_df: pd.DataFrame,
    verification: dict[str, Any],
    paths: ForensicsPaths,
    config: CVConfig | None = None,
) -> dict[str, Any]:
    """Persist fold assignments to Parquet and write the git-tracked CV manifest."""
    cfg = config or CVConfig()
    paths.processed_dir.mkdir(parents=True, exist_ok=True)
    paths.configs_dir.mkdir(parents=True, exist_ok=True)

    folds_df.to_parquet(paths.folds_path, index=False)

    manifest: dict[str, Any] = {
        "contract_version": "1.0.0",
        "strategy": cfg.strategy,
        "n_splits": cfg.n_splits,
        "random_state": cfg.random_state,
        "group_key": cfg.group_key,
        "stratify_target": cfg.stratify_target,
        "denoise_long_singletons": cfg.denoise_long_singletons,
        "post_id_policy": (
            "Retain post_id as an in-distribution site feature across folds (100% of test rows "
            "share train post_ids and top-2 post_ids span >55% of data); compute any target-derived "
            "encodings strictly out-of-fold inside each CV training split."
        ),
        "primary_metric": "macro_f1",
        "folds_artifact_relpath": str(Path("data/processed") / paths.folds_path.name),
        "verification": verification,
        "checksums_sha256": {
            "train_csv": compute_file_sha256(paths.train_path),
            "test_csv": compute_file_sha256(paths.test_path),
            "sample_csv": compute_file_sha256(paths.sample_path),
            "train_folds_parquet": compute_file_sha256(paths.folds_path),
        },
    }

    with paths.manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")

    return manifest
