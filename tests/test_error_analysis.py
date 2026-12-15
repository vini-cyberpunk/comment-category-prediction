"""Fast unit tests for model-agnostic error analysis engine and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from comment_category_prediction.config import ClassicalPaths, CVConfig, ForensicsPaths
from comment_category_prediction.cv import build_cv_splits, save_cv_artifacts
from comment_category_prediction.error_analysis import (
    compute_calibration_metrics,
    compute_confusion_pair_attribution,
    compute_cross_family_disagreement,
    compute_identity_fairness_audit,
    compute_identity_subgroup_diagnostics,
    compute_length_perturbation_and_calibration_slices,
    compute_regime_diagnostics,
    run_error_analysis,
)
from comment_category_prediction.error_analysis_cli import (
    _resolve_model_specs,
    run_error_analysis_pipeline,
)
from comment_category_prediction.features import extract_base_features


def _make_synthetic_error_data(n: int = 100) -> tuple[pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    labels = np.array(
        ([0] * (n // 2)) + ([2] * (n // 4)) + ([1] * (3 * n // 20)) + ([3] * (n // 10)),
        dtype=np.int64,
    )
    rng.shuffle(labels)

    if1_vals = [4 if lbl == 1 else (0 if i % 2 == 0 else 6) for i, lbl in enumerate(labels)]
    if2_vals = [
        550 if i == 0 else (9 if i == 1 else (4 if lbl == 0 and i % 3 == 0 else 10))
        for i, lbl in enumerate(labels)
    ]
    races = [
        np.nan if v == 0 else ("black" if i % 3 == 0 else ("white" if i % 3 == 1 else "none"))
        for i, v in enumerate(if1_vals)
    ]
    rels = [np.nan if v == 0 else ("muslim" if i % 4 == 0 else "none") for i, v in enumerate(if1_vals)]
    gens = [np.nan if v == 0 else ("female" if i % 2 == 0 else "none") for i, v in enumerate(if1_vals)]

    comments = []
    for i in range(n):
        if i % 4 == 0:
            comments.append(f"short text {i}.. xzqp")
        elif i % 4 == 1:
            comments.append(" ".join(["word"] * 22) + f" token {i}")
        elif i % 4 == 2:
            comments.append(" ".join(["sentence"] * 50) + f",, {i}")
        else:
            comments.append(" ".join(["paragraph"] * 110) + f" end {i}")

    df = pd.DataFrame(
        {
            "created_date": [f"2024-03-{(i % 25) + 1:02d} 10:15:00+00:00" for i in range(n)],
            "post_id": [72 if i % 2 == 0 else 39 for i in range(n)],
            "emoticon_1": [0] * n,
            "emoticon_2": [0] * n,
            "emoticon_3": [0] * n,
            "upvote": rng.integers(0, 5, size=n),
            "downvote": rng.integers(0, 3, size=n),
            "if_1": if1_vals,
            "if_2": if2_vals,
            "race": races,
            "religion": rels,
            "gender": gens,
            "disability": [i % 9 == 0 for i in range(n)],
            "comment": comments,
            "label": labels,
        }
    )
    folds = np.array([i % 5 for i in range(n)], dtype=np.int64)

    def _make_probs(err_mod: int, err_rem: int) -> np.ndarray:
        probs = np.full((n, 4), 0.03, dtype=np.float64)
        for i, lbl in enumerate(labels):
            if i % err_mod == err_rem:
                wrong = (lbl + 1) % 4
                probs[i, wrong] = 0.88
                probs[i, lbl] = 0.06
            else:
                probs[i, lbl] = 0.91
        probs /= probs.sum(axis=1, keepdims=True)
        return probs

    model_probs = {
        "sparse_linear": _make_probs(5, 0),
        "lightgbm": _make_probs(6, 1),
        "catboost": _make_probs(7, 2),
    }
    return df, folds, model_probs


def test_confusion_pair_attribution_and_counterfactual_gain() -> None:
    df, _, model_probs = _make_synthetic_error_data(100)
    y = df["label"].to_numpy(dtype=np.int64)
    probs = model_probs["lightgbm"]
    preds = probs.argmax(axis=1).astype(np.int64)

    attr = compute_confusion_pair_attribution(y, probs, preds, df, max_exemplars=3)
    assert attr["total_rows"] == 100
    assert attr["total_errors"] == int((y != preds).sum())
    assert len(attr["top_pairs_by_count"]) > 0
    top_pair = attr["top_pairs_by_count"][0]
    assert top_pair["estimated_macro_f1_gain"] > 0.0
    assert len(top_pair["exemplars"]) <= 3
    for ex in top_pair["exemplars"]:
        assert len(ex["comment_snippet"]) <= 220
        assert ex["true_label"] != ex["pred_label"]


def test_regime_identity_length_perturbation_and_calibration_slices() -> None:
    df, _, model_probs = _make_synthetic_error_data(100)
    y = df["label"].to_numpy(dtype=np.int64)
    probs = model_probs["sparse_linear"]
    preds = probs.argmax(axis=1).astype(np.int64)
    base_df = extract_base_features(df)

    reg = compute_regime_diagnostics(y, probs, preds, base_df)
    assert "eq10" in reg["if_2_regimes"]
    assert "ge500" in reg["if_2_regimes"]
    assert reg["if_1_regimes"]["if_1_eq_0"]["n_rows"] + reg["if_1_regimes"]["if_1_gt_0"]["n_rows"] == 100

    sub = compute_identity_subgroup_diagnostics(y, probs, preds, base_df, df)
    assert set(sub.keys()) == {"race", "religion", "gender", "disability"}
    assert "<MISSING>" in sub["race"]
    assert "1" in sub["race"]["<MISSING>"]["toxicity_classes"]
    assert "fpr" in sub["race"]["<MISSING>"]["toxicity_classes"]["1"]

    lpc = compute_length_perturbation_and_calibration_slices(y, probs, preds, base_df)
    assert set(lpc["word_length_buckets"].keys()) == {"lt_15", "15_to_39", "40_to_99", "ge_100"}
    assert "clean" in lpc["perturbation_slices"]
    assert "any_perturbed" in lpc["perturbation_slices"]
    cal = lpc["calibration"]
    assert 0.0 <= cal["ece_10_bins"] <= 1.0
    assert cal["high_confidence_ge_085"]["n_rows"] == 100
    assert cal["high_confidence_ge_085"]["error_rate_pct"] > 0.0

    # Verify ECE is exact on uniform-confidence predictions (0.97 confidence vs 1.00 accuracy -> 0.03)
    y_cal = np.array([0, 1, 2, 3], dtype=np.int64)
    p_cal = np.eye(4, dtype=np.float64) * 0.96 + 0.01
    perfect = compute_calibration_metrics(y_cal, p_cal)
    assert perfect["ece_10_bins"] == pytest.approx(0.03, abs=1e-6)
    assert perfect["high_confidence_ge_085"]["error_rate_pct"] == 0.0


def test_cross_family_disagreement_and_oracle() -> None:
    df, folds, model_probs = _make_synthetic_error_data(100)
    y = df["label"].to_numpy(dtype=np.int64)
    model_preds = {k: v.argmax(axis=1).astype(np.int64) for k, v in model_probs.items()}

    dis = compute_cross_family_disagreement(
        y,
        model_probs,
        model_preds,
        primary_model="lightgbm",
        train_df=df,
        max_exemplars=3,
    )
    assert len(dis["pairwise"]) == 3
    oracle = dis["oracle_upper_bound"]
    assert oracle["macro_f1"] >= oracle["best_single_macro_f1"]
    assert oracle["oracle_gain_over_best_single_f1"] >= 0.0
    comp = dis["family_complementarity"]
    assert comp["sparse_linear_right_all_gbdt_wrong"]["count"] > 0
    assert comp["all_gbdt_right_sparse_linear_wrong"]["count"] > 0

    full = run_error_analysis(df, folds, model_probs, decision_mode="raw", max_exemplars=2)
    assert full["primary_model"] in model_probs
    assert "cross_family_disagreement" in full


def test_error_analysis_cli_end_to_end(tmp_path: Path) -> None:
    df, _, model_probs = _make_synthetic_error_data(100)
    test_df = df.iloc[:20].drop(columns=["label"]).copy()
    sample_df = pd.DataFrame({"ID": np.arange(1, len(test_df) + 1), "label": 0})

    f_paths = ForensicsPaths.from_root(tmp_path)
    c_paths = ClassicalPaths.from_root(tmp_path)
    f_paths.raw_dir.mkdir(parents=True)
    df.to_csv(f_paths.train_path, index=False)
    test_df.to_csv(f_paths.test_path, index=False)
    sample_df.to_csv(f_paths.sample_path, index=False)

    folds_df, verification = build_cv_splits(df, CVConfig(n_splits=5, random_state=42))
    save_cv_artifacts(folds_df, verification, f_paths, CVConfig(n_splits=5, random_state=42))

    c_paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    for name, probs in model_probs.items():
        np.save(c_paths.artifacts_dir / f"{name}_oof.npy", probs)

    specs = _resolve_model_specs(None, c_paths.artifacts_dir)
    assert set(specs.keys()) == {"sparse_linear", "lightgbm", "catboost"}

    report = run_error_analysis_pipeline(
        tmp_path,
        decision_mode="nested",
        max_exemplars=2,
    )
    assert c_paths.error_analysis_path.exists()
    with c_paths.error_analysis_path.open("r", encoding="utf-8") as fh:
        disk_report = json.load(fh)
    assert disk_report["primary_model"] == report["primary_model"]
    assert "cross_family_disagreement" in disk_report

    # Also test explicit model=path specification (simulating future DL/ensemble models)
    custom_out = tmp_path / "artifacts" / "ensemble" / "ea.json"
    explicit_spec = f"transformer={c_paths.artifacts_dir / 'lightgbm_oof.npy'}"
    single_report = run_error_analysis_pipeline(
        tmp_path,
        models_arg=explicit_spec,
        decision_mode="raw",
        output_path=custom_out,
    )
    assert custom_out.exists()
    assert single_report["primary_model"] == "transformer"
    assert "cross_family_disagreement" not in single_report
    assert "identity_fairness_audit" in single_report


def test_identity_fairness_audit_fpr_fnr_and_threshold() -> None:
    df, folds, model_probs = _make_synthetic_error_data(n=500)
    # Inject a rare subgroup (< 50 rows) to verify deterministic min_subgroup_rows filtering
    df = df.copy()
    df.loc[:4, "religion"] = "rare_creed"

    base_df = extract_base_features(df)
    probs = model_probs["lightgbm"]
    preds = probs.argmax(axis=1).astype(np.int64)
    y_true = df["label"].to_numpy(dtype=np.int64)

    audit = compute_identity_fairness_audit(
        y_true,
        probs,
        preds,
        base_df,
        df,
        min_subgroup_rows=50,
    )
    assert set(audit.keys()) == {"race", "religion", "gender", "disability", "identity_presence"}
    assert "rare_creed" not in audit["religion"]
    for attr_dict in audit.values():
        for stats in attr_dict.values():
            assert stats["n_rows"] >= 50
            assert set(stats.keys()) >= {
                "n_rows",
                "macro_f1",
                "accuracy",
                "log_loss",
                "error_rate_pct",
                "fpr_class_1",
                "fnr_class_1",
            }
            assert 0.0 <= stats["fpr_class_1"] <= 1.0
            assert 0.0 <= stats["fnr_class_1"] <= 1.0

    # Verify disability True/False both appear when n >= 50
    assert set(audit["disability"].keys()) == {"True", "False"}
    # Verify exact FPR and FNR calculation on the "False" disability slice
    mask_false = ~df["disability"].to_numpy(dtype=bool)
    y_sub = y_true[mask_false]
    p_sub = preds[mask_false]
    expected_fpr_c1 = float(((y_sub != 1) & (p_sub == 1)).sum() / (y_sub != 1).sum())
    expected_fnr_c1 = float(((y_sub == 1) & (p_sub != 1)).sum() / (y_sub == 1).sum())
    assert audit["disability"]["False"]["fpr_class_1"] == pytest.approx(expected_fpr_c1, abs=1e-5)
    assert audit["disability"]["False"]["fnr_class_1"] == pytest.approx(expected_fnr_c1, abs=1e-5)

    # Verify identity_presence covers both any_identity_tag and no_identity_tag
    assert set(audit["identity_presence"].keys()) == {"any_identity_tag", "no_identity_tag"}
    n_any = int((base_df["any_identity_tag"].to_numpy(dtype=np.float64) > 0.5).sum())
    assert audit["identity_presence"]["any_identity_tag"]["n_rows"] == n_any
    assert audit["identity_presence"]["no_identity_tag"]["n_rows"] == len(df) - n_any

    # Verify run_error_analysis includes identity_fairness_audit
    full_report = run_error_analysis(
        df,
        folds,
        model_probs,
        decision_mode="raw",
        max_exemplars=2,
    )
    assert "identity_fairness_audit" in full_report
    assert "identity_presence" in full_report["identity_fairness_audit"]
