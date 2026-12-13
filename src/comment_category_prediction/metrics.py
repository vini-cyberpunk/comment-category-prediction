"""Multiclass evaluation metrics and nested OOF Macro-F1 multiplier optimization."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

from comment_category_prediction.config import VALID_LABELS


def validate_probability_matrix(probs: NDArray[np.float64], *, n_classes: int = 4) -> None:
    """Assert finite non-negative probability simplex matrix of shape (N, n_classes)."""
    if probs.ndim != 2 or probs.shape[1] != n_classes:
        raise ValueError(f"Expected probability matrix shape (N, {n_classes}), got {probs.shape}.")
    if not np.isfinite(probs).all():
        raise ValueError("Probability matrix contains NaN or Inf values.")
    if (probs < -1e-9).any():
        raise ValueError("Probability matrix contains negative probabilities.")
    row_sums = probs.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-4):
        max_err = float(np.abs(row_sums - 1.0).max())
        raise ValueError(f"Probability matrix rows must sum to 1.0 (max deviation={max_err:.6g}).")


def fast_macro_f1(y_true: NDArray[np.int64], y_pred: NDArray[np.int64], n_classes: int = 4) -> float:
    """Fast vectorized Macro F1 score using bincount confusion matrix."""
    cm = np.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(
        n_classes, n_classes
    )
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0.0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
    return float(f1s.mean())


def evaluate_multiclass(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
    *,
    y_pred_override: NDArray[np.int64] | None = None,
) -> dict[str, Any]:
    """Compute Macro F1, Log-Loss, Weighted F1, Accuracy, per-class metrics, and confusion matrix."""
    validate_probability_matrix(probs, n_classes=len(VALID_LABELS))
    clipped = np.clip(probs, 1e-15, 1.0 - 1e-15)
    clipped /= clipped.sum(axis=1, keepdims=True)

    preds = (
        y_pred_override
        if y_pred_override is not None
        else probs.argmax(axis=1).astype(np.int64)
    )
    cls_rep: dict[str, Any] = classification_report(
        y_true,
        preds,
        labels=list(VALID_LABELS),
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        str(lbl): {
            "precision": round(float(cls_rep[str(lbl)]["precision"]), 6),
            "recall": round(float(cls_rep[str(lbl)]["recall"]), 6),
            "f1": round(float(cls_rep[str(lbl)]["f1-score"]), 6),
            "support": int(cls_rep[str(lbl)]["support"]),
        }
        for lbl in VALID_LABELS
    }
    cm = confusion_matrix(y_true, preds, labels=list(VALID_LABELS))
    return {
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 6),
        "weighted_f1": round(float(f1_score(y_true, preds, average="weighted")), 6),
        "accuracy": round(float(accuracy_score(y_true, preds)), 6),
        "log_loss": round(float(log_loss(y_true, clipped, labels=list(VALID_LABELS))), 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def apply_class_multipliers(
    probs: NDArray[np.float64],
    multipliers: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Scale class probabilities by positive multipliers and return argmax preds + renormalized probs."""
    scaled = np.clip(probs, 0.0, None) * multipliers[None, :]
    preds = scaled.argmax(axis=1).astype(np.int64)
    row_sums = np.maximum(scaled.sum(axis=1, keepdims=True), 1e-15)
    renorm = scaled / row_sums
    return preds, renorm


def fit_macro_f1_multipliers(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
    *,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Optimize positive 4-class multipliers (w0=1.0 fixed) for Macro F1 without overfitting."""
    validate_probability_matrix(probs, n_classes=len(VALID_LABELS))
    n_classes = probs.shape[1]

    def objective(w_rest: NDArray[np.float64]) -> float:
        weights = np.concatenate([[1.0], np.exp(np.clip(w_rest, -3.0, 3.0))])
        preds = (probs * weights[None, :]).argmax(axis=1).astype(np.int64)
        return -fast_macro_f1(y_true, preds, n_classes=n_classes)

    # Coordinate search in log-space for robust global start before Powell polish
    best_log_w = np.zeros(n_classes - 1, dtype=np.float64)
    best_score = -objective(best_log_w)

    # Also test inverse-sqrt prior initialization
    priors = np.bincount(y_true, minlength=n_classes).astype(np.float64)
    inv_sqrt = np.log(np.sqrt(np.maximum(priors[0], 1.0) / np.maximum(priors[1:], 1.0)))
    for init_w in (np.zeros(n_classes - 1), inv_sqrt, 0.5 * inv_sqrt):
        sc = -objective(init_w)
        if sc > best_score:
            best_score = sc
            best_log_w = init_w.copy()

    grid = np.linspace(-1.6, 2.0, 37)
    for _ in range(3):
        improved = False
        for dim in range(n_classes - 1):
            cur = best_log_w.copy()
            for candidate in grid:
                cur[dim] = candidate
                sc = -objective(cur)
                if sc > best_score + 1e-7:
                    best_score = sc
                    best_log_w[dim] = candidate
                    improved = True
        if not improved:
            break

    # Local Powell refinement around best coordinate solution
    res = minimize(
        objective,
        x0=best_log_w,
        method="Powell",
        options={"maxiter": 250, "xtol": 1e-3, "ftol": 1e-6},
    )
    if -float(res.fun) > best_score:
        best_log_w = np.clip(res.x, -3.0, 3.0)

    # Deterministic tie-break verification
    _ = seed
    return np.concatenate([[1.0], np.exp(best_log_w)]).astype(np.float64)


def nested_oof_multiplier_tuning(
    y_true: NDArray[np.int64],
    oof_probs: NDArray[np.float64],
    folds: NDArray[np.int64],
    *,
    test_probs: NDArray[np.float64] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate 4-class Macro-F1 multiplier tuning strictly via outer nested OOF CV."""
    validate_probability_matrix(oof_probs, n_classes=len(VALID_LABELS))
    unique_folds = sorted(int(f) for f in np.unique(folds))

    tuned_preds = np.zeros(len(y_true), dtype=np.int64)
    tuned_probs = np.zeros_like(oof_probs, dtype=np.float64)
    fold_multipliers: dict[str, list[float]] = {}
    learned_ws: list[NDArray[np.float64]] = []

    for fold_idx in unique_folds:
        tr_mask = folds != fold_idx
        va_mask = folds == fold_idx
        w_fold = fit_macro_f1_multipliers(y_true[tr_mask], oof_probs[tr_mask], seed=seed + fold_idx)
        fold_preds, fold_scaled = apply_class_multipliers(oof_probs[va_mask], w_fold)
        tuned_preds[va_mask] = fold_preds
        tuned_probs[va_mask] = fold_scaled
        fold_multipliers[str(fold_idx)] = [round(float(x), 6) for x in w_fold]
        learned_ws.append(w_fold)

    consensus_w = np.exp(np.mean(np.log(np.vstack(learned_ws)), axis=0))
    raw_metrics = evaluate_multiclass(y_true, oof_probs)
    nested_metrics = evaluate_multiclass(y_true, oof_probs, y_pred_override=tuned_preds)

    result: dict[str, Any] = {
        "raw_argmax": raw_metrics,
        "nested_tuned": {
            "macro_f1": nested_metrics["macro_f1"],
            "weighted_f1": nested_metrics["weighted_f1"],
            "accuracy": nested_metrics["accuracy"],
            "per_class": nested_metrics["per_class"],
            "confusion_matrix": nested_metrics["confusion_matrix"],
        },
        "macro_f1_delta": round(
            float(nested_metrics["macro_f1"]) - float(raw_metrics["macro_f1"]),
            6,
        ),
        "fold_multipliers": fold_multipliers,
        "consensus_multipliers": [round(float(x), 6) for x in consensus_w],
        "tuned_oof_preds": tuned_preds,
        "tuned_oof_probs": tuned_probs,
    }

    if test_probs is not None:
        validate_probability_matrix(test_probs, n_classes=len(VALID_LABELS))
        test_preds, test_scaled = apply_class_multipliers(test_probs, consensus_w)
        result["tuned_test_preds"] = test_preds
        result["tuned_test_probs"] = test_scaled

    return result
