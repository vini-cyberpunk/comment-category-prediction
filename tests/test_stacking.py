"""Fast unit tests for Level-2 classical stacking and submission CSV validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from comment_category_prediction.config import (
    SAMPLE_COLUMNS,
    VALID_LABELS,
    ClassicalPaths,
    CVConfig,
    DLPaths,
    ForensicsPaths,
)
from comment_category_prediction.cv import build_cv_splits, save_cv_artifacts
from comment_category_prediction.features import extract_base_features
from comment_category_prediction.metrics import validate_probability_matrix
from comment_category_prediction.stacking import (
    _row_centered_logodds,
    _temp_blend_loss_and_grad,
    build_stacking_meta_features,
    discover_available_models,
    fit_oof_temp_scaled_blend,
    resolve_stack_models,
    run_classical_stacking,
    run_multimodal_stacking,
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


def test_temp_blend_gradient_and_fold_calibration() -> None:
    rng = np.random.default_rng(7)
    n_rows = 40
    y = np.arange(n_rows, dtype=np.int64) % 4
    p1, te1 = _make_synthetic_probs(y, 12, signal_strength=1.5, seed=11)
    p2, te2 = _make_synthetic_probs(y, 12, signal_strength=2.1, seed=12)

    z_tr = np.stack([_row_centered_logodds(p1), _row_centered_logodds(p2)], axis=0)
    row_idx = np.arange(n_rows, dtype=np.int64)
    theta0 = np.array([1.15, 0.85, 0.4, -0.3], dtype=np.float64) + rng.normal(0.0, 0.01, size=4)

    grad_err = check_grad(
        lambda th: _temp_blend_loss_and_grad(th, z_tr, y, row_idx)[0],
        lambda th: _temp_blend_loss_and_grad(th, z_tr, y, row_idx)[1],
        theta0,
    )
    assert grad_err < 1e-5

    folds = np.arange(n_rows, dtype=np.int64) % 5
    oof_tb, test_tb, fold_meta = fit_oof_temp_scaled_blend(
        {"m1": p1, "m2": p2},
        {"m1": te1, "m2": te2},
        y,
        folds,
        temp_bounds=(0.5, 2.5),
    )
    assert oof_tb.shape == (n_rows, 4)
    assert test_tb.shape == (12, 4)
    validate_probability_matrix(oof_tb, n_classes=4)
    validate_probability_matrix(test_tb, n_classes=4)
    for f_info in fold_meta.values():
        for temp in f_info["temperatures"].values():
            assert 0.5 <= float(temp) <= 2.5
        weights = list(f_info["weights"].values())
        assert abs(sum(weights) - 1.0) < 1e-4


def test_multimodal_stacking_end_to_end_and_fallback(tmp_path: Path) -> None:
    train_df, test_df = _make_synthetic_repo(tmp_path, n_train=80, n_test=20)
    y = train_df["label"].to_numpy(dtype=np.int64)

    base_tr = extract_base_features(train_df)
    meta_f32, _ = build_stacking_meta_features(
        {"ultrabert_150m_mm": _make_synthetic_probs(y, 20, signal_strength=2.0, seed=1)[0]},
        base_tr,
        dtype=np.float32,
    )
    assert meta_f32.dtype == np.float32

    c_paths = ClassicalPaths.from_root(tmp_path)
    dl_paths = DLPaths.from_root(tmp_path)
    c_paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    dl_paths.artifacts_dir.mkdir(parents=True, exist_ok=True)

    dl_specs = {"ultrabert_150m_mm": 2.4, "deberta_v3_base_mm": 2.1}
    classical_l1 = {"sparse_linear": 1.3, "xgboost": 1.8}

    for idx, (name, sig) in enumerate(dl_specs.items()):
        oof_p, te_p = _make_synthetic_probs(y, len(test_df), signal_strength=sig, seed=100 + idx)
        np.save(dl_paths.artifacts_dir / f"{name}_oof.npy", oof_p)
        np.save(dl_paths.artifacts_dir / f"{name}_test.npy", te_p)

    for idx, (name, sig) in enumerate(classical_l1.items()):
        oof_p, te_p = _make_synthetic_probs(y, len(test_df), signal_strength=sig, seed=200 + idx)
        np.save(c_paths.artifacts_dir / f"{name}_oof.npy", oof_p)
        np.save(c_paths.artifacts_dir / f"{name}_test.npy", te_p)

    # Save synthetic classical_stack arrays to verify temp_blend consumes [DL + classical_stack]
    cs_oof, cs_te = _make_synthetic_probs(y, len(test_df), signal_strength=2.0, seed=250)
    np.save(c_paths.stack_oof_path, cs_oof)
    np.save(c_paths.stack_test_path, cs_te)
    assert c_paths.stack_oof_path.exists()

    sub_rel = Path("submissions/grand_stack.csv")
    summary = run_multimodal_stacking(
        tmp_path,
        dl_models="auto",
        classical_models="auto",
        alpha_grid=(1.0, 10.0),
        export_submission=sub_rel,
        seed=42,
    )
    assert dl_paths.grand_oof_path.exists()
    assert dl_paths.grand_test_path.exists()
    assert dl_paths.grand_summary_path.exists()
    assert (tmp_path / sub_rel).exists()

    grand_oof = np.load(dl_paths.grand_oof_path)
    grand_test = np.load(dl_paths.grand_test_path)
    assert grand_oof.shape == (len(train_df), 4)
    assert grand_test.shape == (len(test_df), 4)
    validate_probability_matrix(grand_oof, n_classes=4)
    validate_probability_matrix(grand_test, n_classes=4)

    assert summary["dl_models_included"] == ["ultrabert_150m_mm", "deberta_v3_base_mm"]
    assert summary["classical_level1_models_included"] == ["sparse_linear", "xgboost"]
    assert summary["temp_blend_models_included"] == [
        "ultrabert_150m_mm",
        "deberta_v3_base_mm",
        "classical_stack",
    ]
    assert summary["logreg_all_models_included"] == [
        "ultrabert_150m_mm",
        "deberta_v3_base_mm",
        "sparse_linear",
        "xgboost",
    ]
    assert summary["oracle_upper_bound"]["n_models"] == 4
    assert summary["hybrid_weights"] == {"logreg_all": 0.65, "temp_blend": 0.35}
    assert summary["submission"]["rows"] == len(test_df)
    assert summary["submission"]["used_consensus_multipliers"] is False

    # Re-running must never self-ingest grand_ensemble arrays
    summary2 = run_multimodal_stacking(
        tmp_path,
        dl_models="auto",
        classical_models="auto",
        alpha_grid=(1.0,),
        seed=42,
    )
    assert summary2["dl_models_included"] == ["ultrabert_150m_mm", "deberta_v3_base_mm"]

    # Removing classical_stack falls back cleanly to DL + classical Level-1 models in temp_blend
    c_paths.stack_oof_path.unlink()
    c_paths.stack_test_path.unlink()
    summary_fb = run_multimodal_stacking(
        tmp_path,
        dl_models="auto",
        classical_models="auto",
        alpha_grid=(1.0,),
        seed=42,
    )
    assert summary_fb["temp_blend_models_included"] == [
        "ultrabert_150m_mm",
        "deberta_v3_base_mm",
        "sparse_linear",
        "xgboost",
    ]
