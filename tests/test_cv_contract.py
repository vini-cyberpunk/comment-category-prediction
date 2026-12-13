"""Unit and contract tests for locked 5-fold CV invariants and determinism."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from comment_category_prediction.config import CVConfig, ForensicsPaths, Stage1Paths
from comment_category_prediction.cv import build_cv_splits, verify_cv_invariants
from comment_category_prediction.text_utils import compute_file_sha256


def _make_synthetic_cv_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    # 200 rows across 4 imbalanced classes + explicit exact and normalized duplicate groups
    labels = ([0] * 110) + ([2] * 60) + ([1] * 20) + ([3] * 10)
    rng.shuffle(labels)
    for i, lbl in enumerate(labels):
        if i in (0, 1, 2):
            comment = "Repeated exact comment across rows"
            lbl = 0
        elif i in (3, 4):
            comment = "Normalized Duplicate!" if i == 3 else "normalized duplicate"
            lbl = 2
        elif i == 5:
            comment = ":-)"
        elif i == 6:
            comment = "!!!"
        else:
            comment = f"Distinct synthetic comment index {i} for cv validation"
        rows.append(
            {
                "post_id": int(rng.choice([72, 39, 120, 31])),
                "comment": comment,
                "label": int(lbl),
            }
        )
    return pd.DataFrame(rows)


def test_build_cv_splits_invariants_and_determinism() -> None:
    df = _make_synthetic_cv_df()
    cfg = CVConfig(n_splits=5, random_state=42)

    folds_a, ver_a = build_cv_splits(df, cfg)
    folds_b, ver_b = build_cv_splits(df, cfg)

    assert folds_a.equals(folds_b)
    assert ver_a == ver_b
    assert ver_a["n_rows"] == len(df)
    assert ver_a["cross_fold_leakage_counts"] == {
        "exact_comment_hash": 0,
        "norm_comment_hash": 0,
        "canonical_comment_hash": 0,
    }
    assert sum(ver_a["per_fold_totals"].values()) == len(df)

    # Verify exact & normalized duplicates landed in the exact same fold
    assert folds_a.loc[0, "fold"] == folds_a.loc[1, "fold"] == folds_a.loc[2, "fold"]
    assert folds_a.loc[3, "fold"] == folds_a.loc[4, "fold"]


def test_verify_cv_invariants_catches_leakage_and_corruption() -> None:
    df = _make_synthetic_cv_df()
    folds_df, _ = build_cv_splits(df, CVConfig(n_splits=5, random_state=42))

    # Deliberately leak row 1 of the exact duplicate group into a different fold
    leaked = folds_df.copy()
    leaked.loc[1, "fold"] = (int(leaked.loc[0, "fold"]) + 1) % 5
    with pytest.raises(AssertionError, match="split across multiple folds"):
        verify_cv_invariants(leaked, df, n_splits=5)

    # Deliberately drop a row
    with pytest.raises(AssertionError, match="!= train row count"):
        verify_cv_invariants(folds_df.iloc[:-1].copy(), df, n_splits=5)

    # Deliberately corrupt label alignment
    bad_lbl = folds_df.copy()
    bad_lbl.loc[10, "label"] = (int(bad_lbl.loc[10, "label"]) + 1) % 4
    with pytest.raises(AssertionError, match="Label alignment mismatch"):
        verify_cv_invariants(bad_lbl, df, n_splits=5)


def test_locked_stage1_manifest_and_parquet_contract() -> None:
    """Verify persisted Stage 1 artifacts match locked checksums and invariants if present."""
    assert Stage1Paths is ForensicsPaths
    root = Path(__file__).resolve().parents[1]
    paths = ForensicsPaths.from_root(root)
    if not paths.folds_path.exists() or not paths.manifest_path.exists():
        pytest.skip("Stage 1 processed artifacts not generated in this environment.")

    with paths.manifest_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    folds_df = pd.read_parquet(paths.folds_path)
    assert len(folds_df) == manifest["verification"]["n_rows"] == 198000
    assert compute_file_sha256(paths.folds_path) == manifest["checksums_sha256"]["train_folds_parquet"]
    assert manifest["verification"]["cross_fold_leakage_counts"] == {
        "exact_comment_hash": 0,
        "norm_comment_hash": 0,
        "canonical_comment_hash": 0,
    }
    for fold_idx in range(manifest["n_splits"]):
        assert folds_df["fold"].eq(fold_idx).sum() == manifest["verification"]["per_fold_totals"][str(fold_idx)]
