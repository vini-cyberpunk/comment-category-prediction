"""Model-agnostic error analysis, calibration, subgroup, and cross-family disagreement engine."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import log_loss

from comment_category_prediction.config import (
    BOOLEAN_COLUMNS,
    CATEGORICAL_COLUMNS,
    TEXT_COLUMN,
    VALID_LABELS,
)
from comment_category_prediction.features import extract_base_features
from comment_category_prediction.metrics import (
    evaluate_multiclass,
    nested_oof_multiplier_tuning,
    validate_probability_matrix,
)

_IF2_REGIME_ORDER: tuple[str, ...] = (
    "le3",
    "eq4",
    "5_8",
    "eq9",
    "eq10",
    "11_19",
    "20_49",
    "50_499",
    "ge500",
)


def _confusion_matrix_4x4(
    y_true: NDArray[np.int64],
    y_pred: NDArray[np.int64],
) -> NDArray[np.int64]:
    n_classes = len(VALID_LABELS)
    return np.bincount(
        y_true * n_classes + y_pred,
        minlength=n_classes * n_classes,
    ).reshape(n_classes, n_classes)


def _per_class_stats_from_cm(cm: NDArray[np.int64]) -> dict[str, dict[str, Any]]:
    total = int(cm.sum())
    stats: dict[str, dict[str, Any]] = {}
    for c in VALID_LABELS:
        tp = int(cm[c, c])
        support = int(cm[c, :].sum())
        predicted = int(cm[:, c].sum())
        fp = predicted - tp
        fn = support - tp
        tn = total - tp - fp - fn
        prec = float(tp / predicted) if predicted > 0 else 0.0
        rec = float(tp / support) if support > 0 else 0.0
        denom = 2 * tp + fp + fn
        f1 = float((2 * tp) / denom) if denom > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        stats[str(c)] = {
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "fpr": round(fpr, 6),
            "support": support,
            "predicted": predicted,
        }
    return stats


def _macro_f1_from_cm(cm: NDArray[np.int64], *, present_only: bool = False) -> float:
    per_cls = _per_class_stats_from_cm(cm)
    if present_only:
        vals = [
            v["f1"]
            for v in per_cls.values()
            if int(v["support"]) > 0 or int(v["predicted"]) > 0
        ]
        return float(np.mean(vals)) if vals else 0.0
    return float(np.mean([v["f1"] for v in per_cls.values()]))


def _evaluate_slice(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
    preds: NDArray[np.int64],
    *,
    total_rows: int,
) -> dict[str, Any]:
    n_rows = len(y_true)
    if n_rows == 0:
        return {"n_rows": 0, "share_pct": 0.0}

    cm = _confusion_matrix_4x4(y_true, preds)
    per_class = _per_class_stats_from_cm(cm)
    acc = float((y_true == preds).mean())

    clipped = np.clip(probs, 1e-15, 1.0 - 1e-15)
    clipped /= clipped.sum(axis=1, keepdims=True)
    ll = float(log_loss(y_true, clipped, labels=list(VALID_LABELS)))

    return {
        "n_rows": n_rows,
        "share_pct": round(float(n_rows / max(total_rows, 1) * 100.0), 4),
        "accuracy": round(acc, 6),
        "error_rate_pct": round((1.0 - acc) * 100.0, 4),
        "macro_f1": round(_macro_f1_from_cm(cm, present_only=True), 6),
        "four_class_macro_f1": round(_macro_f1_from_cm(cm, present_only=False), 6),
        "log_loss": round(ll, 6),
        "per_class": per_class,
    }


def compute_confusion_pair_attribution(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
    preds: NDArray[np.int64],
    train_df: pd.DataFrame,
    *,
    max_exemplars: int = 5,
    top_k_pairs: int = 12,
) -> dict[str, Any]:
    """Rank misclassified (true -> pred) pairs by count and counterfactual Macro-F1 impact."""
    cm = _confusion_matrix_4x4(y_true, preds)
    base_f1 = _macro_f1_from_cm(cm, present_only=False)
    total_errors = int((y_true != preds).sum())

    texts = train_df[TEXT_COLUMN].fillna("").astype(str).tolist()
    post_ids = train_df["post_id"].to_numpy(dtype=np.int64)
    if1_vals = train_df["if_1"].to_numpy(dtype=np.int64)
    if2_vals = train_df["if_2"].to_numpy(dtype=np.int64)

    pairs: list[dict[str, Any]] = []
    for t_lbl in VALID_LABELS:
        for p_lbl in VALID_LABELS:
            if t_lbl == p_lbl:
                continue
            cnt = int(cm[t_lbl, p_lbl])
            if cnt == 0:
                continue

            cm_fixed = cm.copy()
            cm_fixed[t_lbl, p_lbl] = 0
            cm_fixed[t_lbl, t_lbl] += cnt
            f1_gain = _macro_f1_from_cm(cm_fixed, present_only=False) - base_f1

            mask = (y_true == t_lbl) & (preds == p_lbl)
            err_indices = np.flatnonzero(mask)
            # Sort by highest wrong-class probability (most confident errors), deterministic tie-break
            order = np.lexsort((err_indices, -probs[err_indices, p_lbl]))
            chosen = err_indices[order[:max_exemplars]]
            exemplars = [
                {
                    "row_id": int(idx),
                    "post_id": int(post_ids[idx]),
                    "if_1": int(if1_vals[idx]),
                    "if_2": int(if2_vals[idx]),
                    "true_label": int(t_lbl),
                    "pred_label": int(p_lbl),
                    "true_prob": round(float(probs[idx, t_lbl]), 4),
                    "pred_prob": round(float(probs[idx, p_lbl]), 4),
                    "comment_snippet": texts[idx][:220],
                }
                for idx in chosen
            ]

            pairs.append(
                {
                    "pair": f"{t_lbl}->{p_lbl}",
                    "true_label": int(t_lbl),
                    "pred_label": int(p_lbl),
                    "count": cnt,
                    "share_of_errors_pct": round(float(cnt / max(total_errors, 1) * 100.0), 4),
                    "estimated_macro_f1_gain": round(float(f1_gain), 6),
                    "exemplars": exemplars,
                }
            )

    pairs_by_count = sorted(pairs, key=lambda d: (-int(d["count"]), -float(d["estimated_macro_f1_gain"])))
    pairs_by_f1_gain = sorted(pairs, key=lambda d: (-float(d["estimated_macro_f1_gain"]), -int(d["count"])))

    return {
        "total_rows": len(y_true),
        "total_errors": total_errors,
        "overall_error_rate_pct": round(float(total_errors / max(len(y_true), 1) * 100.0), 4),
        "base_four_class_macro_f1": round(base_f1, 6),
        "confusion_matrix": cm.tolist(),
        "top_pairs_by_count": pairs_by_count[:top_k_pairs],
        "top_pairs_by_macro_f1_impact": [
            {k: v for k, v in p.items() if k != "exemplars"} for p in pairs_by_f1_gain[:top_k_pairs]
        ],
    }


def compute_regime_diagnostics(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
    preds: NDArray[np.int64],
    base_df: pd.DataFrame,
) -> dict[str, Any]:
    """Slice model errors across if_2 annotation regimes and if_1 == 0 vs if_1 > 0."""
    n_total = len(y_true)
    if2_cats = base_df["if2_regime_cat"].astype(str).to_numpy()
    if2_slices: dict[str, Any] = {}
    for regime in _IF2_REGIME_ORDER:
        mask = if2_cats == regime
        if mask.any():
            if2_slices[regime] = _evaluate_slice(
                y_true[mask],
                probs[mask],
                preds[mask],
                total_rows=n_total,
            )

    if1_eq_0_mask = base_df["if1_eq_0"].to_numpy(dtype=np.float64) == 1.0
    if1_slices = {
        "if_1_eq_0": _evaluate_slice(
            y_true[if1_eq_0_mask],
            probs[if1_eq_0_mask],
            preds[if1_eq_0_mask],
            total_rows=n_total,
        ),
        "if_1_gt_0": _evaluate_slice(
            y_true[~if1_eq_0_mask],
            probs[~if1_eq_0_mask],
            preds[~if1_eq_0_mask],
            total_rows=n_total,
        ),
    }

    return {
        "if_2_regimes": if2_slices,
        "if_1_regimes": if1_slices,
    }


def _build_identity_attr_series(
    base_df: pd.DataFrame,
    train_df: pd.DataFrame,
) -> dict[str, pd.Series]:
    attr_series: dict[str, pd.Series] = {
        col: base_df[col].astype(str) for col in CATEGORICAL_COLUMNS
    }
    for bcol in BOOLEAN_COLUMNS:
        attr_series[bcol] = train_df[bcol].astype(bool).astype(str)
    return attr_series


def _fairness_metrics_for_mask(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
    preds: NDArray[np.int64],
    mask: NDArray[np.bool_],
    *,
    total_rows: int,
) -> dict[str, Any]:
    y_sub = y_true[mask]
    p_sub = preds[mask]
    sl = _evaluate_slice(y_sub, probs[mask], p_sub, total_rows=total_rows)
    c1 = sl["per_class"]["1"]
    c1_support = int(c1["support"])
    c1_fn = int(((y_sub == 1) & (p_sub != 1)).sum())
    fnr_class_1 = round(float(c1_fn / c1_support), 6) if c1_support > 0 else 0.0
    return {
        "n_rows": sl["n_rows"],
        "share_pct": sl["share_pct"],
        "macro_f1": sl["macro_f1"],
        "four_class_macro_f1": sl["four_class_macro_f1"],
        "accuracy": sl["accuracy"],
        "log_loss": sl["log_loss"],
        "error_rate_pct": sl["error_rate_pct"],
        "fpr_class_1": c1["fpr"],
        "fnr_class_1": fnr_class_1,
        "class_1_support": c1_support,
        "class_1_predicted": int(c1["predicted"]),
        "class_1_f1": c1["f1"],
    }


def compute_identity_subgroup_diagnostics(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
    preds: NDArray[np.int64],
    base_df: pd.DataFrame,
    train_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate subgroup Macro F1, precision/recall, and FPR across identity attributes."""
    n_total = len(y_true)
    report: dict[str, dict[str, Any]] = {}
    attr_series = _build_identity_attr_series(base_df, train_df)

    for attr, series in attr_series.items():
        vals = series.to_numpy()
        counts = pd.Series(vals).value_counts()
        sub_dict: dict[str, Any] = {}
        for subgroup in counts.index.tolist():
            mask = vals == subgroup
            sl = _evaluate_slice(
                y_true[mask],
                probs[mask],
                preds[mask],
                total_rows=n_total,
            )
            per_cls = sl["per_class"]
            sub_dict[str(subgroup)] = {
                "n_rows": sl["n_rows"],
                "share_pct": sl["share_pct"],
                "macro_f1": sl["macro_f1"],
                "four_class_macro_f1": sl["four_class_macro_f1"],
                "accuracy": sl["accuracy"],
                "log_loss": sl["log_loss"],
                "toxicity_classes": {c: per_cls[c] for c in ("1", "2", "3")},
            }
        report[attr] = sub_dict

    return report


def compute_identity_fairness_audit(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
    preds: NDArray[np.int64],
    base_df: pd.DataFrame,
    train_df: pd.DataFrame,
    *,
    min_subgroup_rows: int = 50,
) -> dict[str, Any]:
    """Audit subgroup fairness and Class-1 FPR/FNR disparities across identity attributes."""
    if min_subgroup_rows < 1:
        raise ValueError(f"min_subgroup_rows must be >= 1, got {min_subgroup_rows}")

    n_total = len(y_true)
    report: dict[str, dict[str, Any]] = {}
    attr_series = _build_identity_attr_series(base_df, train_df)

    for attr, series in attr_series.items():
        vals = series.to_numpy()
        counts = pd.Series(vals).value_counts()
        sub_dict: dict[str, Any] = {}
        ordered = sorted(
            (
                (str(name), int(cnt))
                for name, cnt in counts.items()
                if int(cnt) >= min_subgroup_rows
            ),
            key=lambda kv: (-kv[1], kv[0]),
        )
        for subgroup, _cnt in ordered:
            mask = vals == subgroup
            sub_dict[subgroup] = _fairness_metrics_for_mask(
                y_true,
                probs,
                preds,
                mask,
                total_rows=n_total,
            )
        report[attr] = sub_dict

    has_any_id = base_df["any_identity_tag"].to_numpy(dtype=np.float64) > 0.5
    presence_dict: dict[str, Any] = {}
    for label, mask in (
        ("any_identity_tag", has_any_id),
        ("no_identity_tag", ~has_any_id),
    ):
        if int(mask.sum()) >= min_subgroup_rows:
            presence_dict[label] = _fairness_metrics_for_mask(
                y_true,
                probs,
                preds,
                mask,
                total_rows=n_total,
            )
    report["identity_presence"] = presence_dict
    return report


def compute_calibration_metrics(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
    *,
    n_ece_bins: int = 10,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and confidence-bin error rates."""
    conf = probs.max(axis=1)
    top_pred = probs.argmax(axis=1).astype(np.int64)
    correct = (top_pred == y_true).astype(np.float64)
    n_total = len(y_true)

    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_ece_bins + 1)
    for idx in range(n_ece_bins):
        lo = edges[idx]
        hi = edges[idx + 1]
        mask = (conf >= lo) & (conf <= hi) if idx == n_ece_bins - 1 else (conf >= lo) & (conf < hi)
        if mask.any():
            acc_b = float(correct[mask].mean())
            conf_b = float(conf[mask].mean())
            ece += (float(mask.sum()) / max(float(n_total), 1.0)) * abs(acc_b - conf_b)

    named_bins = [
        ("[0.00, 0.50)", 0.0, 0.50),
        ("[0.50, 0.70)", 0.50, 0.70),
        ("[0.70, 0.85)", 0.70, 0.85),
        ("[0.85, 0.95)", 0.85, 0.95),
        ("[0.95, 1.00]", 0.95, 1.000001),
    ]
    bin_rows: list[dict[str, Any]] = []
    for label, lo, hi in named_bins:
        mask = (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bin_rows.append({"bin": label, "n_rows": 0, "share_pct": 0.0})
            continue
        emp_acc = float(correct[mask].mean())
        mean_conf = float(conf[mask].mean())
        bin_rows.append(
            {
                "bin": label,
                "n_rows": cnt,
                "share_pct": round(float(cnt / max(n_total, 1) * 100.0), 4),
                "mean_confidence": round(mean_conf, 6),
                "empirical_accuracy": round(emp_acc, 6),
                "error_rate_pct": round((1.0 - emp_acc) * 100.0, 4),
                "calibration_gap": round(mean_conf - emp_acc, 6),
            }
        )

    hi_mask = conf >= 0.85
    hi_cnt = int(hi_mask.sum())
    hi_acc = float(correct[hi_mask].mean()) if hi_cnt > 0 else 0.0

    return {
        "ece_10_bins": round(float(ece), 6),
        "high_confidence_ge_085": {
            "n_rows": hi_cnt,
            "share_pct": round(float(hi_cnt / max(n_total, 1) * 100.0), 4),
            "empirical_accuracy": round(hi_acc, 6),
            "error_rate_pct": round((1.0 - hi_acc) * 100.0, 4) if hi_cnt > 0 else 0.0,
        },
        "confidence_bins": bin_rows,
    }


def compute_length_perturbation_and_calibration_slices(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
    preds: NDArray[np.int64],
    base_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute word-length bucket errors, perturbation slices, and calibration diagnostics."""
    n_total = len(y_true)
    word_len = base_df["word_len"].to_numpy(dtype=np.float64)

    length_defs = [
        ("lt_15", word_len < 15),
        ("15_to_39", (word_len >= 15) & (word_len <= 39)),
        ("40_to_99", (word_len >= 40) & (word_len <= 99)),
        ("ge_100", word_len >= 100),
    ]
    length_slices = {
        name: _evaluate_slice(y_true[mask], probs[mask], preds[mask], total_rows=n_total)
        for name, mask in length_defs
        if mask.any()
    }

    ddot = base_df["double_dot_count"].to_numpy(dtype=np.float64) > 0
    dcomma = base_df["double_comma_count"].to_numpy(dtype=np.float64) > 0
    vowelless = base_df["vowelless_2_6_count"].to_numpy(dtype=np.float64) > 0
    any_pert = ddot | dcomma | vowelless
    clean = ~any_pert

    pert_defs = [
        ("clean", clean),
        ("any_perturbed", any_pert),
        ("double_dot", ddot),
        ("double_comma", dcomma),
        ("vowelless_2_6", vowelless),
    ]
    pert_slices = {
        name: _evaluate_slice(y_true[mask], probs[mask], preds[mask], total_rows=n_total)
        for name, mask in pert_defs
        if mask.any()
    }

    calibration = compute_calibration_metrics(y_true, probs)
    return {
        "word_length_buckets": length_slices,
        "perturbation_slices": pert_slices,
        "calibration": calibration,
    }


def _safe_pearson(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    std_a = float(np.std(a))
    std_b = float(np.std(b))
    if std_a < 1e-12 or std_b < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def compute_cross_family_disagreement(
    y_true: NDArray[np.int64],
    model_probs: dict[str, NDArray[np.float64]],
    model_preds: dict[str, NDArray[np.int64]],
    *,
    primary_model: str,
    train_df: pd.DataFrame,
    max_exemplars: int = 5,
) -> dict[str, Any]:
    """Compare cross-family prediction disagreement, complementary wins, and oracle upper bound."""
    names = list(model_probs.keys())
    if len(names) < 2:
        return {"compared_models": names, "note": "Need >= 2 models for disagreement analysis."}

    n_total = len(y_true)
    pairwise: list[dict[str, Any]] = []
    for name_a, name_b in itertools.combinations(names, 2):
        pa = model_probs[name_a]
        pb = model_probs[name_b]
        pred_a = model_preds[name_a]
        pred_b = model_preds[name_b]

        disagree_pct = float((pred_a != pred_b).mean() * 100.0)
        wrong_a = pred_a != y_true
        wrong_b = pred_b != y_true
        either_wrong = int((wrong_a | wrong_b).sum())
        both_wrong = int((wrong_a & wrong_b).sum())
        err_jaccard = float(both_wrong / either_wrong) if either_wrong > 0 else 0.0

        cls_corrs = {
            str(c): round(_safe_pearson(pa[:, c], pb[:, c]), 6)
            for c in VALID_LABELS
        }
        mean_corr = float(np.mean(list(cls_corrs.values())))

        pairwise.append(
            {
                "pair": f"{name_a}__vs__{name_b}",
                "model_a": name_a,
                "model_b": name_b,
                "disagreement_rate_pct": round(disagree_pct, 4),
                "error_overlap_jaccard": round(err_jaccard, 6),
                "mean_prob_pearson_r": round(mean_corr, 6),
                "per_class_prob_pearson_r": cls_corrs,
                "a_right_b_wrong_count": int((~wrong_a & wrong_b).sum()),
                "b_right_a_wrong_count": int((wrong_a & ~wrong_b).sum()),
            }
        )

    correct_by_model = {name: (model_preds[name] == y_true) for name in names}
    unique_wins: dict[str, Any] = {}
    for name in names:
        others_wrong = np.ones(n_total, dtype=bool)
        for other in names:
            if other != name:
                others_wrong &= ~correct_by_model[other]
        win_mask = correct_by_model[name] & others_wrong
        by_class = {
            str(c): int(((y_true == c) & win_mask).sum())
            for c in VALID_LABELS
        }
        unique_wins[name] = {
            "count": int(win_mask.sum()),
            "share_pct": round(float(win_mask.sum() / max(n_total, 1) * 100.0), 4),
            "by_true_class": by_class,
        }

    # Explicit linear vs GBDT complementary breakdown if linear + tree families are present
    family_complementarity: dict[str, Any] = {}
    if "sparse_linear" in names and any(k in names for k in ("lightgbm", "catboost")):
        gbdt_keys = [k for k in ("lightgbm", "catboost") if k in names]
        lin_right = correct_by_model["sparse_linear"]
        all_gbdt_right = np.all([correct_by_model[k] for k in gbdt_keys], axis=0)
        any_gbdt_right = np.any([correct_by_model[k] for k in gbdt_keys], axis=0)
        all_gbdt_wrong = ~any_gbdt_right

        lin_wins_mask = lin_right & all_gbdt_wrong
        gbdt_wins_mask = (~lin_right) & all_gbdt_right

        texts = train_df[TEXT_COLUMN].fillna("").astype(str).tolist()
        lin_win_idx = np.flatnonzero(lin_wins_mask)[:max_exemplars]
        gbdt_win_idx = np.flatnonzero(gbdt_wins_mask)[:max_exemplars]

        family_complementarity = {
            "gbdt_models": gbdt_keys,
            "sparse_linear_right_all_gbdt_wrong": {
                "count": int(lin_wins_mask.sum()),
                "share_pct": round(float(lin_wins_mask.sum() / max(n_total, 1) * 100.0), 4),
                "by_true_class": {
                    str(c): int(((y_true == c) & lin_wins_mask).sum()) for c in VALID_LABELS
                },
                "exemplars": [
                    {
                        "row_id": int(idx),
                        "true_label": int(y_true[idx]),
                        "sparse_linear_pred": int(model_preds["sparse_linear"][idx]),
                        "comment_snippet": texts[idx][:200],
                    }
                    for idx in lin_win_idx
                ],
            },
            "all_gbdt_right_sparse_linear_wrong": {
                "count": int(gbdt_wins_mask.sum()),
                "share_pct": round(float(gbdt_wins_mask.sum() / max(n_total, 1) * 100.0), 4),
                "by_true_class": {
                    str(c): int(((y_true == c) & gbdt_wins_mask).sum()) for c in VALID_LABELS
                },
                "exemplars": [
                    {
                        "row_id": int(idx),
                        "true_label": int(y_true[idx]),
                        "sparse_linear_pred": int(model_preds["sparse_linear"][idx]),
                        "comment_snippet": texts[idx][:200],
                    }
                    for idx in gbdt_win_idx
                ],
            },
        }

    # Oracle upper bound across compared models
    any_correct = np.any(list(correct_by_model.values()), axis=0)
    oracle_preds = np.where(any_correct, y_true, model_preds[primary_model])
    oracle_cm = _confusion_matrix_4x4(y_true, oracle_preds)
    oracle_f1 = _macro_f1_from_cm(oracle_cm, present_only=False)
    oracle_per_class = _per_class_stats_from_cm(oracle_cm)

    single_f1s = {
        name: _macro_f1_from_cm(_confusion_matrix_4x4(y_true, model_preds[name]), present_only=False)
        for name in names
    }
    best_single_name = max(single_f1s, key=lambda k: single_f1s[k])
    best_single_f1 = single_f1s[best_single_name]

    mean_probs = np.mean(list(model_probs.values()), axis=0)
    mean_probs = mean_probs / np.maximum(mean_probs.sum(axis=1, keepdims=True), 1e-15)
    equal_blend_eval = evaluate_multiclass(y_true, mean_probs)

    return {
        "compared_models": names,
        "pairwise": pairwise,
        "unique_wins_per_model": unique_wins,
        "family_complementarity": family_complementarity,
        "oracle_upper_bound": {
            "accuracy": round(float(any_correct.mean()), 6),
            "macro_f1": round(oracle_f1, 6),
            "per_class": oracle_per_class,
            "best_single_model": best_single_name,
            "best_single_macro_f1": round(float(best_single_f1), 6),
            "oracle_gain_over_best_single_f1": round(float(oracle_f1 - best_single_f1), 6),
            "all_models_wrong_count": int((~any_correct).sum()),
            "all_models_wrong_pct": round(float((~any_correct).mean() * 100.0), 4),
        },
        "equal_weight_prob_blend_raw": {
            "macro_f1": equal_blend_eval["macro_f1"],
            "log_loss": equal_blend_eval["log_loss"],
            "accuracy": equal_blend_eval["accuracy"],
        },
    }


def run_error_analysis(
    train_df: pd.DataFrame,
    folds: NDArray[np.int64],
    model_oof_probs: dict[str, NDArray[np.float64]],
    *,
    primary_model: str | None = None,
    decision_mode: str = "nested",
    max_exemplars: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full model-agnostic error analysis across one or more OOF probability matrices."""
    if not model_oof_probs:
        raise ValueError("At least one model OOF probability matrix must be provided.")
    if decision_mode not in {"nested", "raw"}:
        raise ValueError(f"Invalid decision_mode {decision_mode!r}; expected 'nested' or 'raw'.")

    y_true = train_df["label"].to_numpy(dtype=np.int64)
    n_rows = len(y_true)

    model_summaries: dict[str, Any] = {}
    model_preds: dict[str, NDArray[np.int64]] = {}
    for name, probs in model_oof_probs.items():
        if len(probs) != n_rows:
            raise ValueError(f"OOF row count for {name} ({len(probs)}) != train rows ({n_rows}).")
        validate_probability_matrix(probs, n_classes=len(VALID_LABELS))
        raw_eval = evaluate_multiclass(y_true, probs)
        if decision_mode == "nested":
            tuning = nested_oof_multiplier_tuning(y_true, probs, folds, seed=seed)
            preds = np.asarray(tuning["tuned_oof_preds"], dtype=np.int64)
            active_eval = tuning["nested_tuned"]
            multipliers = tuning["consensus_multipliers"]
        else:
            preds = probs.argmax(axis=1).astype(np.int64)
            active_eval = raw_eval
            multipliers = [1.0, 1.0, 1.0, 1.0]

        model_preds[name] = preds
        model_summaries[name] = {
            "decision_mode": decision_mode,
            "raw_macro_f1": raw_eval["macro_f1"],
            "raw_log_loss": raw_eval["log_loss"],
            "active_macro_f1": active_eval["macro_f1"],
            "active_accuracy": active_eval["accuracy"],
            "consensus_multipliers": multipliers,
            "per_class": active_eval["per_class"],
        }

    chosen_primary = primary_model or max(
        model_summaries,
        key=lambda k: float(model_summaries[k]["active_macro_f1"]),
    )
    if chosen_primary not in model_oof_probs:
        raise ValueError(f"Primary model {chosen_primary!r} not in loaded models {list(model_oof_probs)}.")

    p_probs = model_oof_probs[chosen_primary]
    p_preds = model_preds[chosen_primary]
    base_df = extract_base_features(train_df)

    report: dict[str, Any] = {
        "n_rows": n_rows,
        "decision_mode": decision_mode,
        "primary_model": chosen_primary,
        "models_overview": model_summaries,
        "confusion_pair_attribution": compute_confusion_pair_attribution(
            y_true,
            p_probs,
            p_preds,
            train_df,
            max_exemplars=max_exemplars,
        ),
        "regime_diagnostics": compute_regime_diagnostics(y_true, p_probs, p_preds, base_df),
        "identity_subgroups": compute_identity_subgroup_diagnostics(
            y_true,
            p_probs,
            p_preds,
            base_df,
            train_df,
        ),
        "identity_fairness_audit": compute_identity_fairness_audit(
            y_true,
            p_probs,
            p_preds,
            base_df,
            train_df,
        ),
        "length_perturbation_and_calibration": compute_length_perturbation_and_calibration_slices(
            y_true,
            p_probs,
            p_preds,
            base_df,
        ),
    }

    if len(model_oof_probs) >= 2:
        report["cross_family_disagreement"] = compute_cross_family_disagreement(
            y_true,
            model_oof_probs,
            model_preds,
            primary_model=chosen_primary,
            train_df=train_df,
            max_exemplars=max_exemplars,
        )

    return report
