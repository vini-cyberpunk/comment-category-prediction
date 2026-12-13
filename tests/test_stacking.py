"""Fast unit tests for Level-2 classical stacking and submission CSV validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from comment_category_prediction.config import (
    SAMPLE_COLUMNS,
    VALID_LABELS,
    ClassicalPaths,
    CVConfig,
    ForensicsPaths,
)
from comment_category_prediction.cv import build_cv_splits, save_cv_artifacts
from comment_category_prediction.features import extract_base_features
from comment_category_prediction.metrics import validate_probability_matrix
from comment_category_prediction.stacking import (
    build_stacking_meta_features,
    discover_available_models,
    resolve_stack_models,
    run_classical_stacking,
)


def _make_synthetic_repo(tmp_path: Path, n_train: int = 120, n_test: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)

    def _make_frame(n: int, *, with_label: bool) -> pd.DataFrame:
        comments = [
            f"Sample text {i}: "
            + (
                "awful hateful attack.. qxzp " if i % 4 == 2
                else ("targeted slur harassment " if i % 4 == 1
                      else ("violent kill threat!! " if i % 4 == 3
                            else "reasonable civic discussion. "))
            )
            + f"tok{i % 9}"
            for i in range(n)
        ]
        if1 = [4 if i % 4 == 1 else (0 if i % 2 == 0 else 6) for i in range(n)]
        if2 = [10 if i % 4 in (1, 2, 3) else 4 for i in range(n)]
        df_dict: dict[str, object] = {
            "created_date": [f"2024-04-{(i % 25) + 1:02d} 12:00:00+00:00" for i in range(n)],
            "post_id": [72 if i % 3 == 0 else (39 if i % 3 == 1 else 120) for i in range(n)],
            "emoticon_1": rng.integers(0, 3, size=n),
            "emoticon_2": rng.integers(0, 2, size=n),
            "emoticon_3": rng.integers(0, 2, size=n),
            "upvote": rng.integers(0, 10, size=n),
            "downvote": rng.integers(0, 5, size=n),
            "if_1": if1,
            "if_2": if2,
            "race": [np.nan if v == 0 else "black" for v in if1],
            "religion": [np.nan if v == 0 else "none" for v in if1],
            "gender": [np.nan if v == 0 else "female" for v in if1],
            "disability": [i % 10 == 1 for i in range(n)],
            "comment": comments,
        }
        if with_label:
            df_dict["label"] = [i % 4 for i in range(n)]
        return pd.DataFrame(df_dict)

    train_df = _make_frame(n_train, with_label=True)
    test_df = _make_frame(n_test, with_label=False)
    sample_df = pd.DataFrame({"ID": np.arange(1, n_test + 1, dtype=np.int64), "label": 0})

    f_paths = ForensicsPaths.from_root(tmp_path)
    f_paths.raw_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(f_paths.train_path, index=False)
    test_df.to_csv(f_paths.test_path, index=False)
    sample_df.to_csv(f_paths.sample_path, index=False)

    cfg = CVConfig(n_splits=5, random_state=42)
    folds_df, verification = build_cv_splits(train_df, cfg)
    save_cv_artifacts(folds_df, verification, f_paths, cfg)
    return train_df, test_df


def _make_synthetic_probs(
    y: np.ndarray,
    n_test: int,
    *,
    signal_strength: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tr_logits = rng.normal(0.0, 0.5, size=(len(y), 4))
    for i, lbl in enumerate(y):
        tr_logits[i, int(lbl)] += signal_strength
    tr_exp = np.exp(tr_logits - tr_logits.max(axis=1, keepdims=True))
    oof_p = tr_exp / tr_exp.sum(axis=1, keepdims=True)

    te_logits = rng.normal(0.0, 0.7, size=(n_test, 4))
    te_exp = np.exp(te_logits - te_logits.max(axis=1, keepdims=True))
    te_p = te_exp / te_exp.sum(axis=1, keepdims=True)
    return oof_p, te_p


def test_meta_feature_builder_and_discovery(tmp_path: Path) -> None:
    train_df, test_df = _make_synthetic_repo(tmp_path, n_train=60, n_test=16)
    base_tr = extract_base_features(train_df)
    y = train_df["label"].to_numpy(dtype=np.int64)

    p1, _ = _make_synthetic_probs(y, len(test_df), signal_strength=1.4, seed=1)
    p2, _ = _make_synthetic_probs(y, len(test_df), signal_strength=1.8, seed=2)

    meta_mat, names = build_stacking_meta_features(
        {"sparse_linear": p1, "lightgbm": p2},
        base_tr,
    )
    assert meta_mat.shape == (len(train_df), 2 * 4 + 5 + 6)
    assert np.isfinite(meta_mat).all()
    for expected in (
        "sparse_linear_logodds_c0",
        "lightgbm_logodds_c3",
        "stack_js_divergence",
        "stack_pairwise_argmax_disagreement",
        "if2_eq_10",
        "has_perturbation",
    ):
        assert expected in names

    c_paths = ClassicalPaths.from_root(tmp_path)
    c_paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    for key, arr_pair in {
        "xgboost": (p1, p1[: len(test_df)]),
        "sparse_linear": (p2, p2[: len(test_df)]),
        "classical_stack": (p1, p1[: len(test_df)]),
    }.items():
        np.save(c_paths.artifacts_dir / f"{key}_oof.npy", arr_pair[0])
        np.save(c_paths.artifacts_dir / f"{key}_test.npy", arr_pair[1])

    assert discover_available_models(c_paths.artifacts_dir) == ["sparse_linear", "xgboost"]
    with pytest.raises(ValueError, match="classical_stack"):
        resolve_stack_models(c_paths.artifacts_dir, "sparse_linear,classical_stack")
    with pytest.raises(FileNotFoundError, match="Missing"):
        resolve_stack_models(c_paths.artifacts_dir, "sparse_linear,nbsvm")


def test_end_to_end_stacking_and_submission_validation(tmp_path: Path) -> None:
    train_df, test_df = _make_synthetic_repo(tmp_path, n_train=120, n_test=30)
    y = train_df["label"].to_numpy(dtype=np.int64)
    c_paths = ClassicalPaths.from_root(tmp_path)
    c_paths.artifacts_dir.mkdir(parents=True, exist_ok=True)

    models = ("sparse_linear", "nbsvm", "lightgbm", "xgboost", "catboost_text")
    for idx, m in enumerate(models):
        oof_p, te_p = _make_synthetic_probs(
            y,
            len(test_df),
            signal_strength=1.4 + 0.15 * idx,
            seed=100 + idx,
        )
        np.save(c_paths.artifacts_dir / f"{m}_oof.npy", oof_p)
        np.save(c_paths.artifacts_dir / f"{m}_test.npy", te_p)

    sub_rel = Path("submissions/classical_stack.csv")
    summary = run_classical_stacking(
        tmp_path,
        models="auto",
        export_submission=sub_rel,
        seed=42,
    )

    assert c_paths.stack_oof_path.exists()
    assert c_paths.stack_test_path.exists()
    assert c_paths.stack_summary_path.exists()

    stack_oof = np.load(c_paths.stack_oof_path)
    stack_test = np.load(c_paths.stack_test_path)
    validate_probability_matrix(stack_oof)
    validate_probability_matrix(stack_test)
    assert stack_oof.shape == (len(train_df), 4)
    assert stack_test.shape == (len(test_df), 4)

    assert summary["models_included"] == list(models)
    assert "pairwise_oof_prob_correlation" in summary
    assert "pairwise_oof_argmax_agreement" in summary
    assert set(summary["level1_metrics"].keys()) == set(models)
    assert "nested_tuned" in summary["stacked"]

    sub_path = tmp_path / sub_rel
    assert sub_path.exists()
    sub_df = pd.read_csv(sub_path)
    assert tuple(sub_df.columns) == SAMPLE_COLUMNS
    assert len(sub_df) == len(test_df)
    assert not sub_df.isna().any().any()
    assert pd.api.types.is_integer_dtype(sub_df["label"])
    assert set(int(x) for x in sub_df["label"].unique()).issubset(set(VALID_LABELS))
    assert (sub_df["ID"].to_numpy() == np.arange(1, len(test_df) + 1)).all()

    with c_paths.stack_summary_path.open("r", encoding="utf-8") as fh:
        disk_summary = json.load(fh)
    assert disk_summary["submission"]["rows"] == len(test_df)
    total_count = sum(v["count"] for v in disk_summary["submission"]["class_distribution"].values())
    assert total_count == len(test_df)

    # Re-running auto-discovery must never ingest previously generated classical_stack arrays
    summary2 = run_classical_stacking(tmp_path, models="auto", seed=42)
    assert summary2["models_included"] == list(models)

    # Explicit comma-separated --models subset works cleanly
    summary3 = run_classical_stacking(
        tmp_path,
        models="catboost_text,sparse_linear,xgboost",
        seed=42,
    )
    assert summary3["models_included"] == ["catboost_text", "sparse_linear", "xgboost"]
