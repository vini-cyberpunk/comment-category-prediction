"""Fast unit tests for classical feature parity, portability, isolation, and calibration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from comment_category_prediction.classical_cli import (
    _parse_folds_arg,
    _parse_models_arg,
    _save_fold_checkpoint,
    assemble_completed_model,
)
from comment_category_prediction.classical_models import (
    benchmark_single_comment_latency,
    build_gbdt_interaction_features,
    build_gbdt_text_features_fold,
    train_catboost_fold,
    train_lightgbm_fold,
    train_nbsvm_fold,
    train_sparse_linear_fold,
    train_xgboost_fold,
)
from comment_category_prediction.compat import (
    fit_lgbm_early_stopping,
    make_calibrated_classifier,
    make_logistic_regression,
)
from comment_category_prediction.config import ClassicalPaths
from comment_category_prediction.features import (
    BASE_CATEGORICAL_COLUMNS,
    BASE_NUMERIC_COLUMNS,
    SmoothedOOFTargetEncoder,
    extract_base_features,
)
from comment_category_prediction.metrics import (
    evaluate_multiclass,
    nested_oof_multiplier_tuning,
    validate_probability_matrix,
)


def _make_synthetic_dataset(n: int = 80, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    comments = [
        f"Comment {i}: "
        + (
            "you are awful.. qxzk " if i % 4 == 2
            else ("hate group attack against race " if i % 4 == 1
                  else ("kill threat violent attack!! " if i % 4 == 3
                        else "pleasant constructive civic point. "))
        )
        + f"extra token {i % 7}"
        for i in range(n)
    ]
    if1_vals = [4 if i % 4 == 1 else (0 if i % 2 == 0 else 6) for i in range(n)]
    if2_vals = [10 if i % 4 in (1, 2, 3) else 4 for i in range(n)]
    races = [np.nan if v == 0 else ("black" if i % 4 == 1 else "none") for i, v in enumerate(if1_vals)]
    rels = [np.nan if v == 0 else ("muslim" if i % 8 == 1 else "none") for i, v in enumerate(if1_vals)]
    gens = [np.nan if v == 0 else ("female" if i % 6 == 1 else "none") for i, v in enumerate(if1_vals)]

    df = pd.DataFrame(
        {
            "created_date": [f"2024-03-{(i % 25) + 1:02d} 10:15:00+00:00" for i in range(n)],
            "post_id": [72 if i % 3 == 0 else (39 if i % 3 == 1 else 120) for i in range(n)],
            "emoticon_1": rng.integers(0, 3, size=n),
            "emoticon_2": rng.integers(0, 2, size=n),
            "emoticon_3": rng.integers(0, 2, size=n),
            "upvote": rng.integers(0, 10, size=n),
            "downvote": rng.integers(0, 5, size=n),
            "if_1": if1_vals,
            "if_2": if2_vals,
            "race": races,
            "religion": rels,
            "gender": gens,
            "disability": [i % 10 == 1 for i in range(n)],
            "comment": comments,
            "label": [i % 4 for i in range(n)],
        }
    )
    folds = np.array([i % 5 for i in range(n)], dtype=np.int64)
    groups = np.array([f"grp_{i}" for i in range(n)])
    return df, folds, groups


def test_extract_base_features_parity_and_bug_fixes() -> None:
    df, _, _ = _make_synthetic_dataset(12)
    df.loc[0, "comment"] = "First sentence! Second sentence? Third.. xzqp"
    df.loc[1, "if_2"] = 9
    df.loc[2, "if_2"] = 510

    batch = extract_base_features(df)
    for col in (*BASE_NUMERIC_COLUMNS, *BASE_CATEGORICAL_COLUMNS, "comment_raw"):
        assert col in batch.columns

    # Exact parity between batch feature extraction and single-row serving inference
    for i in range(len(df)):
        single = extract_base_features(df.iloc[[i]])
        for col in BASE_NUMERIC_COLUMNS:
            assert float(single.loc[df.index[i], col]) == pytest.approx(
                float(batch.loc[df.index[i], col]), abs=1e-12
            )
        for col in (*BASE_CATEGORICAL_COLUMNS, "comment_raw"):
            assert single.loc[df.index[i], col] == batch.loc[df.index[i], col]

    # Verify sentence_count_log1p matches sentence_count (not avg_sentence_len)
    assert batch.loc[0, "sentence_count"] == 3.0
    assert batch.loc[0, "sentence_count_log1p"] == pytest.approx(np.log1p(3.0))
    assert batch.loc[0, "double_dot_count"] == 1.0
    assert batch.loc[0, "vowelless_2_6_count"] == 1.0
    assert batch.loc[1, "if2_eq_9"] == 1.0
    assert batch.loc[2, "if2_ge_500"] == 1.0
    assert batch.loc[0, "race"] == "<MISSING>"


def test_fold_safe_target_encoder_and_text_isolation() -> None:
    df, folds, groups = _make_synthetic_dataset(60, seed=11)
    test_df, _, _ = _make_synthetic_dataset(15, seed=99)

    base_all = extract_base_features(df)
    base_test = extract_base_features(test_df)

    tr_mask = folds != 0
    va_mask = folds == 0

    b_tr = base_all.loc[tr_mask].copy()
    b_va_a = base_all.loc[va_mask].copy()
    y_tr = df.loc[tr_mask, "label"].to_numpy(dtype=np.int64)
    g_tr = groups[tr_mask]

    te_a = SmoothedOOFTargetEncoder(smoothing_m=10.0, random_state=42)
    te_tr_a = te_a.fit_transform(b_tr, y_tr, g_tr)
    te_test_a = te_a.transform(base_test)

    txt_a = build_gbdt_text_features_fold(
        b_tr["comment_raw"], b_va_a["comment_raw"], base_test["comment_raw"], y_tr, g_tr, seed=42
    )
    _, te_prob_a, _, _ = train_sparse_linear_fold(
        b_tr, b_va_a, base_test, y_tr, g_tr, include_char_ngrams=True, seed=42
    )

    b_va_mut = b_va_a.copy()
    b_va_mut["comment_raw"] = "COMPLETELY MUTATED VALIDATION TEXT xyz"
    b_va_mut["post_id_cat"] = "999999"

    te_b = SmoothedOOFTargetEncoder(smoothing_m=10.0, random_state=42)
    te_tr_b = te_b.fit_transform(b_tr, y_tr, g_tr)
    te_test_b = te_b.transform(base_test)

    txt_b = build_gbdt_text_features_fold(
        b_tr["comment_raw"], b_va_mut["comment_raw"], base_test["comment_raw"], y_tr, g_tr, seed=42
    )
    _, te_prob_b, _, _ = train_sparse_linear_fold(
        b_tr, b_va_mut, base_test, y_tr, g_tr, include_char_ngrams=True, seed=42
    )

    assert te_tr_a.equals(te_tr_b)
    assert te_test_a.equals(te_test_b)
    assert txt_a.train_feats.equals(txt_b.train_feats)
    assert txt_a.test_feats.equals(txt_b.test_feats)
    assert np.allclose(te_prob_a, te_prob_b, atol=1e-12)

    for expected_col in (
        "inner_lr_c0",
        "inner_lr_logodds_c2",
        "inner_svc_margin_c3",
        "inner_cnb_word_c1",
        "inner_cnb_char_c2",
        "centroid_cos_c0",
        "svd_0",
    ):
        assert expected_col in txt_a.train_feats.columns
    assert np.isfinite(txt_a.train_feats.to_numpy()).all()
    assert np.isfinite(txt_a.val_feats.to_numpy()).all()
    assert np.isfinite(txt_a.test_feats.to_numpy()).all()

    centroid_cols = [f"centroid_cos_c{c}" for c in range(4)]
    c_vals = txt_a.train_feats[centroid_cols].to_numpy()
    assert (c_vals >= -1e-6).all() and (c_vals <= 1.0 + 1e-6).all()

    inter_tr = build_gbdt_interaction_features(b_tr, txt_a.train_feats)
    for col in (
        "if2_eq_10_x_inner_lr_c0",
        "if2_eq_10_x_inner_lr_c2",
        "if2_eq_10_x_word_len_log1p",
        "inner_lr_entropy",
        "inner_lr_top1_top2_margin",
    ):
        assert col in inter_tr.columns
    assert np.isfinite(inter_tr.to_numpy()).all()


def test_nested_oof_multiplier_leak_freedom_and_simplex() -> None:
    rng = np.random.default_rng(7)
    n = 300
    y = np.array(([0] * 170) + ([2] * 90) + ([1] * 25) + ([3] * 15), dtype=np.int64)
    rng.shuffle(y)
    folds = np.array([i % 5 for i in range(n)], dtype=np.int64)

    logits = rng.normal(0.0, 0.4, size=(n, 4))
    for i, lbl in enumerate(y):
        logits[i, lbl] += 1.8
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp_l / exp_l.sum(axis=1, keepdims=True)

    res_orig = nested_oof_multiplier_tuning(y, probs, folds, test_probs=probs[:20], seed=42)
    validate_probability_matrix(res_orig["tuned_oof_probs"])
    validate_probability_matrix(res_orig["tuned_test_probs"])

    y_mut = y.copy()
    y_mut[folds == 4] = 0
    res_mut = nested_oof_multiplier_tuning(y_mut, probs, folds, seed=42)
    assert res_orig["fold_multipliers"]["4"] == res_mut["fold_multipliers"]["4"]


def test_probability_simplex_validation_errors() -> None:
    y = np.array([0, 1, 2, 3], dtype=np.int64)
    good = np.eye(4, dtype=np.float64) * 0.7 + 0.075
    metrics = evaluate_multiclass(y, good)
    assert metrics["macro_f1"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="NaN or Inf"):
        bad = good.copy()
        bad[0, 0] = np.nan
        validate_probability_matrix(bad)

    with pytest.raises(ValueError, match=r"sum to 1\.0"):
        bad_sum = good * 1.5
        validate_probability_matrix(bad_sum)

    with pytest.raises(ValueError, match="negative"):
        bad_neg = good.copy()
        bad_neg[0, 0] = -0.2
        bad_neg[0, 1] += 0.2
        validate_probability_matrix(bad_neg)


def test_compat_portability_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    lr = make_logistic_regression(alpha=0.5, max_iter=50, tol=1e-3, solver="lbfgs", random_state=42)
    assert lr.alpha == 0.5

    # Simulate older sklearn LogisticRegression signature with C instead of alpha
    captured_lr: dict[str, Any] = {}

    class _LegacyLR:
        def __init__(
            self,
            *,
            C: float = 1.0,  # noqa: N803
            max_iter: int = 100,
            tol: float = 1e-4,
            solver: str = "lbfgs",
            class_weight: Any = None,
            random_state: Any = None,
        ) -> None:
            captured_lr["C"] = C
            captured_lr["max_iter"] = max_iter

    monkeypatch.setattr("comment_category_prediction.compat.LogisticRegression", _LegacyLR)
    make_logistic_regression(alpha=0.5, max_iter=120)
    assert captured_lr["C"] == pytest.approx(2.0)
    assert captured_lr["max_iter"] == 120

    # Simulate older LightGBM .fit signature with eval_set instead of eval_X/eval_y
    captured_lgbm: dict[str, Any] = {}

    class _LegacyLGBM:
        def fit(
            self,
            X: Any,  # noqa: N803
            y: Any,
            eval_set: Any = None,
            callbacks: Any = None,
        ) -> _LegacyLGBM:
            captured_lgbm["eval_set"] = eval_set
            captured_lgbm["callbacks"] = callbacks
            return self

    dummy_model: Any = _LegacyLGBM()
    fit_lgbm_early_stopping(dummy_model, "xtr", "ytr", "xva", "yva", early_stopping_rounds=15)
    assert captured_lgbm["eval_set"] == [("xva", "yva")]
    assert len(captured_lgbm["callbacks"]) == 1

    # Simulate older CalibratedClassifierCV with base_estimator instead of estimator
    captured_cal: dict[str, Any] = {}

    class _LegacyCal:
        def __init__(
            self,
            base_estimator: Any = None,
            *,
            method: str = "sigmoid",
            cv: Any = None,
            n_jobs: Any = None,
        ) -> None:
            captured_cal["base_estimator"] = base_estimator
            captured_cal["method"] = method
            captured_cal["cv"] = cv

    monkeypatch.setattr("comment_category_prediction.compat.CalibratedClassifierCV", _LegacyCal)
    make_calibrated_classifier("dummy_svc", method="sigmoid", cv=3)
    assert captured_cal["base_estimator"] == "dummy_svc"
    assert captured_cal["method"] == "sigmoid"
    assert captured_cal["cv"] == 3


def test_classical_trainers_and_latency_on_tiny_synthetic_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    train_df, folds, groups = _make_synthetic_dataset(80, seed=123)
    test_df, _, _ = _make_synthetic_dataset(20, seed=321)
    test_df = test_df.drop(columns=["label"])

    tr_mask = folds != 0
    va_mask = folds == 0
    y_tr = train_df.loc[tr_mask, "label"].to_numpy(dtype=np.int64)
    y_va = train_df.loc[va_mask, "label"].to_numpy(dtype=np.int64)
    g_tr = groups[tr_mask]

    base_tr_all = extract_base_features(train_df)
    base_te_all = extract_base_features(test_df)
    b_tr = base_tr_all.loc[tr_mask]
    b_va = base_tr_all.loc[va_mask]

    vp_lin, tp_lin, bundle, lin_meta = train_sparse_linear_fold(b_tr, b_va, base_te_all, y_tr, g_tr)
    validate_probability_matrix(vp_lin)
    validate_probability_matrix(tp_lin)
    assert lin_meta["word_ngram_range"] == [1, 3]
    assert lin_meta["char_ngram_range"] == [3, 5]
    latency = benchmark_single_comment_latency(bundle, test_df, n_warmup=2, n_trials=5)
    assert latency["p50_ms"] > 0.0
    assert latency["p95_ms"] >= latency["p50_ms"]

    vp_nb, tp_nb, nb_meta = train_nbsvm_fold(b_tr, b_va, base_te_all, y_tr, g_tr)
    validate_probability_matrix(vp_nb)
    validate_probability_matrix(tp_nb)
    assert nb_meta["n_features"] > 0

    txt_feats = build_gbdt_text_features_fold(
        b_tr["comment_raw"], b_va["comment_raw"], base_te_all["comment_raw"], y_tr, g_tr
    )
    vp_lgb, tp_lgb, imps_lgb, _ = train_lightgbm_fold(
        b_tr, b_va, base_te_all, y_tr, y_va, g_tr, txt_feats, n_estimators=20, early_stopping_rounds=5
    )
    validate_probability_matrix(vp_lgb)
    validate_probability_matrix(tp_lgb)
    assert len(imps_lgb) > 0

    vp_xgb, tp_xgb, imps_xgb, xgb_meta = train_xgboost_fold(
        b_tr, b_va, base_te_all, y_tr, y_va, g_tr, txt_feats, n_estimators=20, early_stopping_rounds=5
    )
    validate_probability_matrix(vp_xgb)
    validate_probability_matrix(tp_xgb)
    assert len(imps_xgb) > 0
    assert xgb_meta["n_features"] == len(imps_xgb)

    vp_cb, tp_cb, imps_cb, cb_meta = train_catboost_fold(
        b_tr, b_va, base_te_all, y_tr, y_va, g_tr, txt_feats, iterations=15, early_stopping_rounds=5
    )
    validate_probability_matrix(vp_cb)
    validate_probability_matrix(tp_cb)
    assert len(imps_cb) > 0

    vp_cbt, tp_cbt, imps_cbt, cbt_meta = train_catboost_fold(
        b_tr,
        b_va,
        base_te_all,
        y_tr,
        y_va,
        g_tr,
        text_feats=None,
        use_native_text=True,
        iterations=15,
        early_stopping_rounds=5,
    )
    validate_probability_matrix(vp_cbt)
    validate_probability_matrix(tp_cbt)
    assert len(imps_cbt) > 0
    assert cbt_meta["use_native_text"] is True
    assert cbt_meta["n_features"] < cb_meta["n_features"]
    assert not (tmp_path / "catboost_info").exists()


def test_classical_cli_parsers_and_resumable_assembly(tmp_path: Path) -> None:
    assert _parse_models_arg("all") == [
        "linear_word",
        "linear",
        "nbsvm",
        "lgbm",
        "xgb",
        "catboost",
        "catboost_text",
    ]
    assert _parse_models_arg("xgb,nbsvm,catboost_text") == ["nbsvm", "xgb", "catboost_text"]
    assert _parse_models_arg("catboost,linear") == ["linear", "catboost"]
    assert _parse_folds_arg("2,0,4", n_splits=5) == [0, 2, 4]
    with pytest.raises(ValueError, match="Unknown model"):
        _parse_models_arg("invalid_model")
    with pytest.raises(ValueError, match="Invalid fold"):
        _parse_folds_arg("5", n_splits=5)

    paths = ClassicalPaths.from_root(tmp_path)
    n_train, n_test, n_splits = 25, 10, 5
    y = np.array([i % 4 for i in range(n_train)], dtype=np.int64)
    folds = np.array([i % n_splits for i in range(n_train)], dtype=np.int64)
    perturbed = np.array([i % 3 == 0 for i in range(n_train)], dtype=bool)

    ckpt0 = paths.checkpoints_dir / "sparse_linear" / "fold_0.npz"
    p_val = np.full((5, 4), 0.25, dtype=np.float64)
    p_te = np.full((n_test, 4), 0.25, dtype=np.float64)
    _save_fold_checkpoint(ckpt0, np.flatnonzero(folds == 0), p_val, p_te, {"fold": 0})
    assert assemble_completed_model(paths, "sparse_linear", y, folds, n_splits, n_test, perturbed) is None

    for k in range(1, n_splits):
        ckpt_k = paths.checkpoints_dir / "sparse_linear" / f"fold_{k}.npz"
        idx_k = np.flatnonzero(folds == k)
        probs_k = np.full((len(idx_k), 4), 0.1, dtype=np.float64)
        for row_i, lbl in enumerate(y[idx_k]):
            probs_k[row_i, lbl] = 0.7
        _save_fold_checkpoint(ckpt_k, idx_k, probs_k, p_te, {"fold": k})

    res = assemble_completed_model(paths, "sparse_linear", y, folds, n_splits, n_test, perturbed)
    assert res is not None
    assert (paths.artifacts_dir / "sparse_linear_oof.npy").exists()
    assert (paths.artifacts_dir / "sparse_linear_test.npy").exists()
    assert res["raw_argmax"]["macro_f1"] >= 0.0
    assert "clean" in res["perturbation_slices"]
    assert "perturbed" in res["perturbation_slices"]
