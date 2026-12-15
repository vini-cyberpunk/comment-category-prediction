"""Out-of-fold regime-aware Level-2 classical stacking and submission validation."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from comment_category_prediction.compat import make_logistic_regression
from comment_category_prediction.config import (
    SAMPLE_COLUMNS,
    TARGET_COLUMN,
    VALID_LABELS,
    ClassicalPaths,
    DLPaths,
    ForensicsPaths,
)
from comment_category_prediction.cv import verify_cv_invariants
from comment_category_prediction.features import extract_base_features
from comment_category_prediction.metrics import (
    apply_class_multipliers,
    evaluate_multiclass,
    nested_oof_multiplier_tuning,
    validate_probability_matrix,
)
from comment_category_prediction.schema import (
    load_and_validate_raw_data,
    validate_sample_submission,
)
from comment_category_prediction.text_utils import compute_file_sha256

PREFERRED_STACK_MODEL_ORDER: tuple[str, ...] = (
    "sparse_linear",
    "nbsvm",
    "lightgbm",
    "xgboost",
    "catboost_text",
    "catboost",
    "linear_word",
)

PREFERRED_DL_MODEL_ORDER: tuple[str, ...] = (
    "ultrabert_150m_mm",
    "ultrabert_380m_mm",
    "deberta_v3_base_mm",
    "roberta_large_mm",
)

REGIME_CONTEXT_COLUMNS: tuple[str, ...] = (
    "if2_eq_10",
    "if2_eq_4",
    "if1_gt_0",
    "word_len_log1p",
    "any_identity_tag",
)

DEFAULT_ALPHA_GRID: tuple[float, ...] = (0.1, 0.5, 1.0, 5.0, 20.0, 50.0)


def discover_available_models(
    artifacts_dir: Path,
    *,
    exclude: tuple[str, ...] = ("classical_stack",),
    preferred_order: tuple[str, ...] = PREFERRED_STACK_MODEL_ORDER,
) -> list[str]:
    """Discover completed <model>_oof.npy + <model>_test.npy pairs in artifacts_dir."""
    if not artifacts_dir.exists():
        return []
    excluded = set(exclude)
    discovered: set[str] = set()
    for oof_path in artifacts_dir.glob("*_oof.npy"):
        stem = oof_path.name[: -len("_oof.npy")]
        if not stem or stem in excluded:
            continue
        if (artifacts_dir / f"{stem}_test.npy").exists():
            discovered.add(stem)

    ordered = [m for m in preferred_order if m in discovered]
    extras = sorted(m for m in discovered if m not in preferred_order)
    return ordered + extras


def resolve_stack_models(
    artifacts_dir: Path,
    models_arg: str,
    *,
    exclude: tuple[str, ...] = ("classical_stack",),
    preferred_order: tuple[str, ...] = PREFERRED_STACK_MODEL_ORDER,
) -> list[str]:
    """Parse --models argument ('auto' or comma-separated model keys) and check artifact presence."""
    raw = models_arg.strip()
    if not raw or raw.lower() == "auto":
        selected = discover_available_models(
            artifacts_dir,
            exclude=exclude,
            preferred_order=preferred_order,
        )
        if not selected:
            raise FileNotFoundError(
                f"No completed <model>_oof.npy / <model>_test.npy pairs found in {artifacts_dir}."
            )
        return selected

    excluded = set(exclude)
    requested = [tok.strip() for tok in raw.split(",") if tok.strip()]
    deduped: list[str] = []
    seen: set[str] = set()
    for m in requested:
        if m in excluded:
            raise ValueError(f"Cannot include '{m}' as a Level-1 input model.")
        if m not in seen:
            seen.add(m)
            deduped.append(m)

    missing = [
        m
        for m in deduped
        if not ((artifacts_dir / f"{m}_oof.npy").exists() and (artifacts_dir / f"{m}_test.npy").exists())
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing OOF/test .npy artifacts in {artifacts_dir} for model(s): {missing}"
        )
    return deduped


def _row_centered_logodds(probs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert probability matrix (N, C) into row-centered clipped log-odds."""
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    clipped /= clipped.sum(axis=1, keepdims=True)
    log_p = np.log(clipped)
    return (log_p - log_p.mean(axis=1, keepdims=True)).astype(np.float64)


def build_stacking_meta_features(
    model_probs: dict[str, NDArray[np.float64]],
    base_df: pd.DataFrame,
    *,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float64,
) -> tuple[NDArray[Any], list[str]]:
    """Build Level-2 meta-features from Level-1 probabilities, disagreement, and regime context."""
    if not model_probs:
        raise ValueError("model_probs must contain at least one Level-1 model.")

    names = list(model_probs.keys())
    n_rows = len(base_df)
    n_classes = len(VALID_LABELS)
    blocks: list[NDArray[Any]] = []
    feature_names: list[str] = []

    stacked_probs: list[NDArray[np.float64]] = []
    entropies: list[NDArray[np.float64]] = []
    argmax_preds: list[NDArray[np.int64]] = []

    for m in names:
        p = np.asarray(model_probs[m], dtype=np.float64)
        validate_probability_matrix(p, n_classes=n_classes)
        if len(p) != n_rows:
            raise ValueError(
                f"Length mismatch for model '{m}': probs has {len(p)} rows vs base_df {n_rows}."
            )
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        p_clip /= p_clip.sum(axis=1, keepdims=True)
        stacked_probs.append(p_clip)
        entropies.append(-(p_clip * np.log(p_clip)).sum(axis=1))
        argmax_preds.append(p_clip.argmax(axis=1).astype(np.int64))

        blocks.append(_row_centered_logodds(p_clip).astype(dtype))
        feature_names.extend([f"{m}_logodds_c{c}" for c in VALID_LABELS])

    prob_stack = np.stack(stacked_probs, axis=0)  # (M, N, C)
    mean_probs = prob_stack.mean(axis=0)  # (N, C)
    mean_model_entropy = np.stack(entropies, axis=0).mean(axis=0)
    ensemble_entropy = -(mean_probs * np.log(np.clip(mean_probs, 1e-6, 1.0))).sum(axis=1)
    js_divergence = np.maximum(0.0, ensemble_entropy - mean_model_entropy)

    sorted_mean = np.sort(mean_probs, axis=1)
    mean_margin = sorted_mean[:, -1] - sorted_mean[:, -2]

    n_models = len(names)
    if n_models >= 2:
        disagree_accum = np.zeros(n_rows, dtype=np.float64)
        n_pairs = 0
        for i in range(n_models):
            for j in range(i + 1, n_models):
                disagree_accum += (argmax_preds[i] != argmax_preds[j]).astype(np.float64)
                n_pairs += 1
        pairwise_disagreement = disagree_accum / float(n_pairs)
    else:
        pairwise_disagreement = np.zeros(n_rows, dtype=np.float64)

    disp_block = np.column_stack(
        [
            mean_model_entropy,
            ensemble_entropy,
            js_divergence,
            pairwise_disagreement,
            mean_margin,
        ]
    ).astype(dtype)
    blocks.append(disp_block)
    feature_names.extend(
        [
            "stack_mean_model_entropy",
            "stack_ensemble_entropy",
            "stack_js_divergence",
            "stack_pairwise_argmax_disagreement",
            "stack_mean_top1_top2_margin",
        ]
    )

    has_perturbation = (
        (base_df["double_dot_count"] > 0)
        | (base_df["double_comma_count"] > 0)
        | (base_df["vowelless_2_6_count"] > 0)
    ).to_numpy(dtype=dtype)
    regime_block = np.column_stack(
        [base_df[col].to_numpy(dtype=dtype) for col in REGIME_CONTEXT_COLUMNS]
        + [has_perturbation]
    ).astype(dtype)
    blocks.append(regime_block)
    feature_names.extend([*REGIME_CONTEXT_COLUMNS, "has_perturbation"])

    meta_matrix = np.hstack(blocks).astype(dtype)
    return meta_matrix, feature_names


def compute_pairwise_oof_correlations(
    model_oofs: dict[str, NDArray[np.float64]],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Compute pairwise probability Pearson correlation and argmax agreement matrices."""
    names = list(model_oofs.keys())
    prob_corr: dict[str, dict[str, float]] = {m: {} for m in names}
    argmax_agree: dict[str, dict[str, float]] = {m: {} for m in names}

    preds = {m: np.asarray(p).argmax(axis=1) for m, p in model_oofs.items()}
    for i, m1 in enumerate(names):
        p1 = model_oofs[m1]
        for j, m2 in enumerate(names):
            if j < i:
                prob_corr[m1][m2] = prob_corr[m2][m1]
                argmax_agree[m1][m2] = argmax_agree[m2][m1]
                continue
            if i == j:
                prob_corr[m1][m2] = 1.0
                argmax_agree[m1][m2] = 1.0
                continue
            p2 = model_oofs[m2]
            class_corrs: list[float] = []
            for c_idx in range(p1.shape[1]):
                v1 = p1[:, c_idx]
                v2 = p2[:, c_idx]
                if float(np.std(v1)) < 1e-12 or float(np.std(v2)) < 1e-12:
                    class_corrs.append(0.0)
                else:
                    corr = float(np.corrcoef(v1, v2)[0, 1])
                    class_corrs.append(0.0 if np.isnan(corr) else corr)
            prob_corr[m1][m2] = round(float(np.mean(class_corrs)), 6)
            argmax_agree[m1][m2] = round(float((preds[m1] == preds[m2]).mean()), 6)

    return prob_corr, argmax_agree


def _select_best_alpha_inner_cv(
    x_tr: NDArray[Any],
    y_tr: NDArray[np.int64],
    inner_folds: NDArray[np.int64],
    alpha_grid: tuple[float, ...],
    *,
    seed: int,
) -> tuple[float, float]:
    """Select regularization alpha via strict inner CV minimizing Log-Loss."""
    unique_inner = sorted(int(f) for f in np.unique(inner_folds))
    if len(unique_inner) < 2:
        return float(alpha_grid[len(alpha_grid) // 2]), 0.0

    best_alpha = float(alpha_grid[0])
    best_loss = float("inf")
    n_classes = len(VALID_LABELS)
    labels_arr = list(VALID_LABELS)

    for alpha in alpha_grid:
        inner_oof = np.zeros((len(y_tr), n_classes), dtype=np.float64)
        for in_f in unique_inner:
            in_tr = inner_folds != in_f
            in_va = inner_folds == in_f
            scaler = StandardScaler()
            x_in_tr = scaler.fit_transform(x_tr[in_tr])
            x_in_va = scaler.transform(x_tr[in_va])

            clf = make_logistic_regression(
                alpha=alpha,
                max_iter=400,
                tol=1e-4,
                solver="lbfgs",
                random_state=seed,
            )
            clf.fit(x_in_tr, y_tr[in_tr])
            probs = np.asarray(clf.predict_proba(x_in_va), dtype=np.float64)
            aligned = np.full((len(probs), n_classes), 1e-7, dtype=np.float64)
            for col_i, cls in enumerate(np.asarray(clf.classes_).tolist()):
                aligned[:, int(cls)] = probs[:, col_i]
            aligned /= aligned.sum(axis=1, keepdims=True)
            inner_oof[in_va] = aligned

        clipped = np.clip(inner_oof, 1e-15, 1.0 - 1e-15)
        clipped /= clipped.sum(axis=1, keepdims=True)
        loss = float(log_loss(y_tr, clipped, labels=labels_arr))
        if loss < best_loss:
            best_loss = loss
            best_alpha = float(alpha)

    return best_alpha, round(best_loss, 6)


def fit_oof_logistic_stacker(
    x_oof: NDArray[Any],
    x_test: NDArray[Any],
    y_true: NDArray[np.int64],
    folds: NDArray[np.int64],
    *,
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
    """Fit out-of-fold scaled LogisticRegression meta-learner across locked CV folds."""
    unique_folds = sorted(int(f) for f in np.unique(folds))
    n_splits = len(unique_folds)
    n_classes = len(VALID_LABELS)

    oof_probs = np.zeros((len(y_true), n_classes), dtype=np.float64)
    test_probs = np.zeros((len(x_test), n_classes), dtype=np.float64)
    fold_meta: dict[str, dict[str, Any]] = {}

    for fold_idx in unique_folds:
        t0 = time.perf_counter()
        tr_mask = folds != fold_idx
        va_mask = folds == fold_idx

        best_alpha, inner_loss = _select_best_alpha_inner_cv(
            x_oof[tr_mask],
            y_true[tr_mask],
            folds[tr_mask],
            alpha_grid,
            seed=seed + fold_idx,
        )

        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_oof[tr_mask])
        x_va_s = scaler.transform(x_oof[va_mask])
        x_te_s = scaler.transform(x_test)

        clf = make_logistic_regression(
            alpha=best_alpha,
            max_iter=500,
            tol=1e-4,
            solver="lbfgs",
            random_state=seed + fold_idx,
        )
        clf.fit(x_tr_s, y_true[tr_mask])
        val_p = np.asarray(clf.predict_proba(x_va_s), dtype=np.float64)
        te_p = np.asarray(clf.predict_proba(x_te_s), dtype=np.float64)

        val_aligned = np.full((len(val_p), n_classes), 1e-7, dtype=np.float64)
        te_aligned = np.full((len(te_p), n_classes), 1e-7, dtype=np.float64)
        for col_i, cls in enumerate(np.asarray(clf.classes_).tolist()):
            cls_i = int(cls)
            val_aligned[:, cls_i] = val_p[:, col_i]
            te_aligned[:, cls_i] = te_p[:, col_i]

        val_aligned /= val_aligned.sum(axis=1, keepdims=True)
        te_aligned /= te_aligned.sum(axis=1, keepdims=True)

        oof_probs[va_mask] = val_aligned
        test_probs += te_aligned / float(n_splits)

        fold_meta[str(fold_idx)] = {
            "best_alpha": best_alpha,
            "inner_cv_log_loss": inner_loss,
            "n_iter": [int(x) for x in np.atleast_1d(clf.n_iter_)],
            "fit_seconds": round(float(time.perf_counter() - t0), 3),
        }

    test_probs /= test_probs.sum(axis=1, keepdims=True)
    validate_probability_matrix(oof_probs, n_classes=n_classes)
    validate_probability_matrix(test_probs, n_classes=n_classes)
    return oof_probs, test_probs, fold_meta


def export_validated_submission(
    test_probs: NDArray[np.float64],
    consensus_multipliers: NDArray[np.float64],
    sample_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_path: Path,
    *,
    use_multipliers: bool = True,
) -> dict[str, Any]:
    """Apply consensus class multipliers, validate Kaggle submission contract, and write CSV."""
    validate_sample_submission(sample_df, test_df)
    validate_probability_matrix(test_probs, n_classes=len(VALID_LABELS))
    if len(test_probs) != len(test_df):
        raise ValueError(
            f"test_probs row count ({len(test_probs)}) does not match test_df ({len(test_df)})."
        )

    if use_multipliers:
        preds, _ = apply_class_multipliers(test_probs, consensus_multipliers)
    else:
        preds = test_probs.argmax(axis=1).astype(np.int64)

    sub_df = pd.DataFrame(
        {
            "ID": sample_df["ID"].to_numpy(dtype=np.int64),
            "label": preds.astype(np.int64),
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(output_path, index=False)

    # Read back written CSV to verify exact schema and zero serialization drift
    reloaded = pd.read_csv(output_path)
    if tuple(reloaded.columns) != SAMPLE_COLUMNS:
        raise ValueError(f"Exported CSV columns {tuple(reloaded.columns)} != {SAMPLE_COLUMNS}.")
    if len(reloaded) != len(sample_df):
        raise ValueError(f"Exported CSV rows {len(reloaded)} != Sample rows {len(sample_df)}.")
    if reloaded["ID"].isna().any() or reloaded["label"].isna().any():
        raise ValueError("Exported CSV contains null values.")
    if not pd.api.types.is_integer_dtype(reloaded["label"]):
        raise ValueError(f"Exported CSV label dtype must be integer, got {reloaded['label'].dtype}.")
    if not (reloaded["ID"].to_numpy() == sample_df["ID"].to_numpy()).all():
        raise ValueError("Exported CSV IDs do not match Sample.csv exactly.")

    observed_labels = set(int(v) for v in reloaded["label"].unique())
    if not observed_labels.issubset(set(VALID_LABELS)):
        raise ValueError(f"Exported CSV contains invalid labels: {observed_labels}.")

    vc = reloaded["label"].value_counts()
    class_distribution = {
        str(lbl): {
            "count": int(vc.get(lbl, 0)),
            "pct": round(float(vc.get(lbl, 0) / len(reloaded) * 100.0), 4),
        }
        for lbl in VALID_LABELS
    }
    return {
        "submission_path": str(output_path),
        "rows": len(reloaded),
        "used_consensus_multipliers": use_multipliers,
        "class_distribution": class_distribution,
    }


def _load_verified_cv_state(
    root: Path | str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, NDArray[np.int64], NDArray[np.int64], int, str]:
    """Load raw train/test/sample frames and verify locked CV SHA-256 and fold invariants."""
    f_paths = ForensicsPaths.from_root(root)
    with f_paths.manifest_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    actual_folds_sha = compute_file_sha256(f_paths.folds_path)
    expected_folds_sha = manifest["checksums_sha256"]["train_folds_parquet"]
    if actual_folds_sha != expected_folds_sha:
        raise RuntimeError(
            f"Locked CV checksum mismatch: expected {expected_folds_sha}, got {actual_folds_sha}."
        )

    train_df, test_df, sample_df, _ = load_and_validate_raw_data(f_paths)
    folds_df = pd.read_parquet(f_paths.folds_path)
    n_splits = int(manifest["n_splits"])
    verify_cv_invariants(folds_df, train_df, n_splits=n_splits)

    ordered_folds = folds_df.sort_values("row_id").reset_index(drop=True)
    folds = ordered_folds["fold"].to_numpy(dtype=np.int64)
    y = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    return train_df, test_df, sample_df, folds, y, n_splits, str(expected_folds_sha)


def _load_model_arrays(
    artifacts_dir: Path,
    model_names: list[str],
    *,
    n_train: int,
    n_test: int,
) -> tuple[dict[str, NDArray[np.float64]], dict[str, NDArray[np.float64]]]:
    """Load and validate OOF and test probability matrices for a list of models."""
    oofs: dict[str, NDArray[np.float64]] = {}
    tests: dict[str, NDArray[np.float64]] = {}
    n_classes = len(VALID_LABELS)
    for m in model_names:
        oof_p = np.asarray(np.load(artifacts_dir / f"{m}_oof.npy"), dtype=np.float64)
        te_p = np.asarray(np.load(artifacts_dir / f"{m}_test.npy"), dtype=np.float64)
        if len(oof_p) != n_train:
            raise ValueError(f"{m}_oof.npy has {len(oof_p)} rows, expected {n_train}.")
        if len(te_p) != n_test:
            raise ValueError(f"{m}_test.npy has {len(te_p)} rows, expected {n_test}.")
        validate_probability_matrix(oof_p, n_classes=n_classes)
        validate_probability_matrix(te_p, n_classes=n_classes)
        oofs[m] = oof_p
        tests[m] = te_p
    return oofs, tests


def _apply_temp_weights(
    z_stack: NDArray[np.float64],
    temps: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute temperature-scaled convex combination of logit arrays shape (M, N, C)."""
    scaled = z_stack / temps[:, None, None]
    scaled -= scaled.max(axis=-1, keepdims=True)
    exp_s = np.exp(scaled)
    probs_m = exp_s / exp_s.sum(axis=-1, keepdims=True)
    blended = np.tensordot(weights, probs_m, axes=(0, 0))
    blended = np.clip(blended, 1e-15, 1.0)
    blended /= blended.sum(axis=1, keepdims=True)
    return blended.astype(np.float64)


def _temp_blend_loss_and_grad(
    theta: NDArray[np.float64],
    z_tr: NDArray[np.float64],
    y_tr: NDArray[np.int64],
    row_idx_tr: NDArray[np.int64],
) -> tuple[float, NDArray[np.float64]]:
    """Evaluate multiclass NLL and exact analytical gradient wrt (temps, unnormalized_weights)."""
    m_cnt, n_tr, _ = z_tr.shape
    temps = theta[:m_cnt]
    u = theta[m_cnt:]

    u_shift = u - float(u.max())
    exp_u = np.exp(u_shift)
    w = exp_u / float(exp_u.sum())

    scaled = z_tr / temps[:, None, None]
    scaled -= scaled.max(axis=-1, keepdims=True)
    exp_s = np.exp(scaled)
    probs_m = exp_s / exp_s.sum(axis=-1, keepdims=True)  # (M, N_tr, C)

    p_blend = np.tensordot(w, probs_m, axes=(0, 0))  # (N_tr, C)
    p_y = np.maximum(p_blend[row_idx_tr, y_tr], 1e-15)
    nll = -float(np.log(p_y).mean()) + 1e-9 * float(np.sum(u * u))

    inv_n_py = -1.0 / (float(n_tr) * p_y)
    q_y = probs_m[:, row_idx_tr, y_tr]  # (M, N_tr)
    grad_w = np.sum(q_y * inv_n_py[None, :], axis=1)
    w_dot_gw = float(np.dot(w, grad_w))
    grad_u = w * (grad_w - w_dot_gw) + 2e-9 * u

    ez_m = np.sum(probs_m * z_tr, axis=-1)  # (M, N_tr)
    z_y = z_tr[:, row_idx_tr, y_tr]  # (M, N_tr)
    dq_dt = (q_y / (temps[:, None] ** 2)) * (ez_m - z_y)
    grad_t = np.sum((w[:, None] * dq_dt) * inv_n_py[None, :], axis=1)

    return nll, np.concatenate([grad_t, grad_u]).astype(np.float64)


def fit_oof_temp_scaled_blend(
    model_oofs: dict[str, NDArray[np.float64]],
    model_tests: dict[str, NDArray[np.float64]],
    y_true: NDArray[np.int64],
    folds: NDArray[np.int64],
    *,
    temp_bounds: tuple[float, float] = (0.5, 2.5),
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
    """Fit fold-safe per-model temperature scaling + simplex weights minimizing train Log-Loss."""
    names = list(model_oofs.keys())
    if not names:
        raise ValueError("model_oofs must contain at least one model for temp_blend.")

    z_oof = np.stack([_row_centered_logodds(model_oofs[m]) for m in names], axis=0)
    z_test = np.stack([_row_centered_logodds(model_tests[m]) for m in names], axis=0)

    unique_folds = sorted(int(f) for f in np.unique(folds))
    n_splits = len(unique_folds)
    n_classes = len(VALID_LABELS)
    m_cnt = len(names)

    oof_probs = np.zeros((len(y_true), n_classes), dtype=np.float64)
    test_probs = np.zeros((z_test.shape[1], n_classes), dtype=np.float64)
    fold_meta: dict[str, dict[str, Any]] = {}

    theta0 = np.concatenate([np.ones(m_cnt, dtype=np.float64), np.zeros(m_cnt, dtype=np.float64)])
    bounds = [temp_bounds] * m_cnt + [(-12.0, 12.0)] * m_cnt

    for fold_idx in unique_folds:
        t0 = time.perf_counter()
        tr_mask = folds != fold_idx
        va_mask = folds == fold_idx
        y_tr = y_true[tr_mask]
        row_idx_tr = np.arange(len(y_tr), dtype=np.int64)
        z_tr = z_oof[:, tr_mask, :]

        res = minimize(
            _temp_blend_loss_and_grad,
            x0=theta0,
            args=(z_tr, y_tr, row_idx_tr),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 200, "ftol": 1e-9},
        )
        opt = np.asarray(res.x, dtype=np.float64)
        temps = np.clip(opt[:m_cnt], temp_bounds[0], temp_bounds[1])
        u = opt[m_cnt:]
        u_shift = u - float(u.max())
        exp_u = np.exp(u_shift)
        weights = exp_u / float(exp_u.sum())

        va_p = _apply_temp_weights(z_oof[:, va_mask, :], temps, weights)
        te_p = _apply_temp_weights(z_test, temps, weights)
        oof_probs[va_mask] = va_p
        test_probs += te_p / float(n_splits)

        va_clip = np.clip(va_p, 1e-15, 1.0 - 1e-15)
        va_clip /= va_clip.sum(axis=1, keepdims=True)
        fold_meta[str(fold_idx)] = {
            "temperatures": {m: round(float(temps[i]), 6) for i, m in enumerate(names)},
            "weights": {m: round(float(weights[i]), 6) for i, m in enumerate(names)},
            "train_log_loss": round(float(res.fun), 6),
            "val_log_loss": round(float(log_loss(y_true[va_mask], va_clip, labels=list(VALID_LABELS))), 6),
            "fit_seconds": round(float(time.perf_counter() - t0), 3),
        }

    test_probs /= test_probs.sum(axis=1, keepdims=True)
    validate_probability_matrix(oof_probs, n_classes=n_classes)
    validate_probability_matrix(test_probs, n_classes=n_classes)
    return oof_probs, test_probs, fold_meta


def _compute_clean_perturbed_slices(
    y: NDArray[np.int64],
    probs: NDArray[np.float64],
    tuned_preds: NDArray[np.int64],
    perturbed_mask: NDArray[np.bool_],
) -> dict[str, dict[str, Any]]:
    clean_mask = ~perturbed_mask
    slice_eval: dict[str, dict[str, Any]] = {}
    for slice_name, smask in (("clean", clean_mask), ("perturbed", perturbed_mask)):
        if smask.any():
            raw_m = evaluate_multiclass(y[smask], probs[smask])
            tuned_m = evaluate_multiclass(y[smask], probs[smask], y_pred_override=tuned_preds[smask])
            slice_eval[slice_name] = {
                "n_rows": int(smask.sum()),
                "raw_macro_f1": raw_m["macro_f1"],
                "tuned_macro_f1": tuned_m["macro_f1"],
                "log_loss": raw_m["log_loss"],
            }
    return slice_eval


def run_classical_stacking(
    root: Path | str | None = None,
    *,
    models: str = "auto",
    export_submission: Path | None = None,
    use_multipliers_for_submission: bool = True,
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID,
    seed: int = 42,
) -> dict[str, Any]:
    """Run strictly OOF Level-2 classical stacking on completed Level-1 OOF/test matrices."""
    t_start = time.perf_counter()
    paths = ClassicalPaths.from_root(root)
    train_df, test_df, sample_df, folds, y, n_splits, expected_folds_sha = _load_verified_cv_state(
        paths.root
    )

    selected_models = resolve_stack_models(paths.artifacts_dir, models)
    model_oofs, model_tests = _load_model_arrays(
        paths.artifacts_dir,
        selected_models,
        n_train=len(train_df),
        n_test=len(test_df),
    )

    base_train = extract_base_features(train_df)
    base_test = extract_base_features(test_df)

    x_oof, meta_feature_names = build_stacking_meta_features(model_oofs, base_train)
    x_test, _ = build_stacking_meta_features(model_tests, base_test)

    stack_oof, stack_test, fold_meta = fit_oof_logistic_stacker(
        x_oof,
        x_test,
        y,
        folds,
        alpha_grid=alpha_grid,
        seed=seed,
    )

    paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    np.save(paths.stack_oof_path, stack_oof)
    np.save(paths.stack_test_path, stack_test)

    stack_tuning = nested_oof_multiplier_tuning(
        y,
        stack_oof,
        folds,
        test_probs=stack_test,
        seed=seed,
    )

    level1_metrics: dict[str, dict[str, Any]] = {}
    for m in selected_models:
        l1_tune = nested_oof_multiplier_tuning(y, model_oofs[m], folds, seed=seed)
        level1_metrics[m] = {
            "raw_argmax": l1_tune["raw_argmax"],
            "nested_tuned": l1_tune["nested_tuned"],
            "macro_f1_delta": l1_tune["macro_f1_delta"],
            "consensus_multipliers": l1_tune["consensus_multipliers"],
        }

    prob_corr, argmax_agree = compute_pairwise_oof_correlations(model_oofs)

    best_l1_raw = max(float(v["raw_argmax"]["macro_f1"]) for v in level1_metrics.values())
    best_l1_tuned = max(float(v["nested_tuned"]["macro_f1"]) for v in level1_metrics.values())
    stack_raw_f1 = float(stack_tuning["raw_argmax"]["macro_f1"])
    stack_tuned_f1 = float(stack_tuning["nested_tuned"]["macro_f1"])

    summary: dict[str, Any] = {
        "cv_manifest_sha256": expected_folds_sha,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "n_splits": n_splits,
        "models_included": selected_models,
        "n_meta_features": len(meta_feature_names),
        "meta_feature_names": meta_feature_names,
        "alpha_grid": [float(a) for a in alpha_grid],
        "fold_metadata": fold_meta,
        "pairwise_oof_prob_correlation": prob_corr,
        "pairwise_oof_argmax_agreement": argmax_agree,
        "level1_metrics": level1_metrics,
        "stacked": {
            "oof_npy": str(paths.stack_oof_path.relative_to(paths.root)),
            "test_npy": str(paths.stack_test_path.relative_to(paths.root)),
            "raw_argmax": stack_tuning["raw_argmax"],
            "nested_tuned": stack_tuning["nested_tuned"],
            "macro_f1_delta": stack_tuning["macro_f1_delta"],
            "fold_multipliers": stack_tuning["fold_multipliers"],
            "consensus_multipliers": stack_tuning["consensus_multipliers"],
            "best_level1_raw_macro_f1": round(best_l1_raw, 6),
            "best_level1_tuned_macro_f1": round(best_l1_tuned, 6),
            "gain_over_best_level1_raw_f1": round(stack_raw_f1 - best_l1_raw, 6),
            "gain_over_best_level1_tuned_f1": round(stack_tuned_f1 - best_l1_tuned, 6),
        },
        "elapsed_seconds": round(float(time.perf_counter() - t_start), 2),
    }

    if export_submission is not None:
        consensus_w = np.asarray(stack_tuning["consensus_multipliers"], dtype=np.float64)
        sub_path = (
            export_submission if export_submission.is_absolute() else (paths.root / export_submission)
        )
        sub_report = export_validated_submission(
            stack_test,
            consensus_w,
            sample_df,
            test_df,
            sub_path,
            use_multipliers=use_multipliers_for_submission,
        )
        summary["submission"] = sub_report

    with paths.stack_summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    return summary


def run_multimodal_stacking(
    root: Path | str | None = None,
    *,
    dl_models: str = "auto",
    classical_models: str = "auto",
    export_submission: Path | None = None,
    use_multipliers_for_submission: bool = False,
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID,
    logreg_weight: float = 0.65,
    seed: int = 42,
) -> dict[str, Any]:
    """Run fold-safe Grand Multimodal Meta-Stacker combining DL + Classical models."""
    t_start = time.perf_counter()
    dl_paths = DLPaths.from_root(root)
    c_paths = ClassicalPaths.from_root(dl_paths.root)
    train_df, test_df, sample_df, folds, y, n_splits, expected_folds_sha = _load_verified_cv_state(
        dl_paths.root
    )

    n_train = len(train_df)
    n_test = len(test_df)

    dl_names = resolve_stack_models(
        dl_paths.artifacts_dir,
        dl_models,
        exclude=("grand_ensemble",),
        preferred_order=PREFERRED_DL_MODEL_ORDER,
    )
    classical_names = resolve_stack_models(
        c_paths.artifacts_dir,
        classical_models,
        exclude=("classical_stack",),
        preferred_order=PREFERRED_STACK_MODEL_ORDER,
    )
    overlap = set(dl_names) & set(classical_names)
    if overlap:
        raise ValueError(f"Duplicate model names across DL and classical artifacts: {sorted(overlap)}")

    dl_oofs, dl_tests = _load_model_arrays(
        dl_paths.artifacts_dir,
        dl_names,
        n_train=n_train,
        n_test=n_test,
    )
    cl_oofs, cl_tests = _load_model_arrays(
        c_paths.artifacts_dir,
        classical_names,
        n_train=n_train,
        n_test=n_test,
    )

    all_l1_oofs = {**dl_oofs, **cl_oofs}
    all_l1_tests = {**dl_tests, **cl_tests}

    # (a) Temp-Scaled Convex Blend over [all DL models + classical_stack]
    temp_oofs: dict[str, NDArray[np.float64]] = dict(dl_oofs)
    temp_tests: dict[str, NDArray[np.float64]] = dict(dl_tests)
    if c_paths.stack_oof_path.exists() and c_paths.stack_test_path.exists():
        cs_oof, cs_test = _load_model_arrays(
            c_paths.artifacts_dir,
            ["classical_stack"],
            n_train=n_train,
            n_test=n_test,
        )
        temp_oofs.update(cs_oof)
        temp_tests.update(cs_test)
    else:
        print(
            "[multimodal-stack] classical_stack not found; temp_blend falling back to DL + L1 classical",
            flush=True,
        )
        temp_oofs.update(cl_oofs)
        temp_tests.update(cl_tests)

    temp_oof, temp_test, temp_fold_meta = fit_oof_temp_scaled_blend(
        temp_oofs,
        temp_tests,
        y,
        folds,
    )

    # (b) Regime-Aware Level-2 LogisticRegression over [all DL models + all Level-1 classical models]
    base_train = extract_base_features(train_df)
    perturbed_mask = (
        (base_train["double_dot_count"] > 0)
        | (base_train["double_comma_count"] > 0)
        | (base_train["vowelless_2_6_count"] > 0)
    ).to_numpy(dtype=bool)
    x_oof, meta_feature_names = build_stacking_meta_features(
        all_l1_oofs,
        base_train,
        dtype=np.float32,
    )
    del base_train

    base_test = extract_base_features(test_df)
    x_test, _ = build_stacking_meta_features(
        all_l1_tests,
        base_test,
        dtype=np.float32,
    )
    del base_test
    gc.collect()

    logreg_oof, logreg_test, logreg_fold_meta = fit_oof_logistic_stacker(
        x_oof,
        x_test,
        y,
        folds,
        alpha_grid=alpha_grid,
        seed=seed,
    )
    del x_oof, x_test
    gc.collect()

    w_lr = float(logreg_weight)
    w_tb = 1.0 - w_lr
    grand_oof = w_lr * logreg_oof + w_tb * temp_oof
    grand_oof /= grand_oof.sum(axis=1, keepdims=True)
    grand_test = w_lr * logreg_test + w_tb * temp_test
    grand_test /= grand_test.sum(axis=1, keepdims=True)
    validate_probability_matrix(grand_oof, n_classes=len(VALID_LABELS))
    validate_probability_matrix(grand_test, n_classes=len(VALID_LABELS))

    dl_paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    np.save(dl_paths.grand_oof_path, grand_oof)
    np.save(dl_paths.grand_test_path, grand_test)

    temp_tuning = nested_oof_multiplier_tuning(y, temp_oof, folds, seed=seed)
    logreg_tuning = nested_oof_multiplier_tuning(y, logreg_oof, folds, seed=seed)
    grand_tuning = nested_oof_multiplier_tuning(
        y,
        grand_oof,
        folds,
        test_probs=grand_test,
        seed=seed,
    )

    input_metrics: dict[str, dict[str, Any]] = {}
    eval_inputs = {**all_l1_oofs}
    if "classical_stack" in temp_oofs:
        eval_inputs["classical_stack"] = temp_oofs["classical_stack"]
    for m_key, m_probs in eval_inputs.items():
        m_tune = nested_oof_multiplier_tuning(y, m_probs, folds, seed=seed)
        input_metrics[m_key] = {
            "raw_argmax": m_tune["raw_argmax"],
            "nested_tuned": m_tune["nested_tuned"],
            "macro_f1_delta": m_tune["macro_f1_delta"],
            "consensus_multipliers": m_tune["consensus_multipliers"],
        }

    prob_corr, argmax_agree = compute_pairwise_oof_correlations(all_l1_oofs)

    # Multi-model Oracle F1 across all included DL + Level-1 classical models
    any_correct = np.any([probs.argmax(axis=1) == y for probs in all_l1_oofs.values()], axis=0)
    oracle_preds = np.where(any_correct, y, grand_oof.argmax(axis=1).astype(np.int64))
    oracle_eval = evaluate_multiclass(y, grand_oof, y_pred_override=oracle_preds)

    best_in_raw = max(float(v["raw_argmax"]["macro_f1"]) for v in input_metrics.values())
    best_in_tuned = max(float(v["nested_tuned"]["macro_f1"]) for v in input_metrics.values())
    grand_raw_f1 = float(grand_tuning["raw_argmax"]["macro_f1"])
    grand_tuned_f1 = float(grand_tuning["nested_tuned"]["macro_f1"])
    grand_tuned_preds = np.asarray(grand_tuning["tuned_oof_preds"], dtype=np.int64)

    summary: dict[str, Any] = {
        "cv_manifest_sha256": expected_folds_sha,
        "n_train": n_train,
        "n_test": n_test,
        "n_splits": n_splits,
        "dl_models_included": dl_names,
        "classical_level1_models_included": classical_names,
        "temp_blend_models_included": list(temp_oofs.keys()),
        "logreg_all_models_included": list(all_l1_oofs.keys()),
        "n_meta_features": len(meta_feature_names),
        "meta_feature_names": meta_feature_names,
        "hybrid_weights": {"logreg_all": round(w_lr, 4), "temp_blend": round(w_tb, 4)},
        "alpha_grid": [float(a) for a in alpha_grid],
        "temp_blend": {
            "raw_argmax": temp_tuning["raw_argmax"],
            "nested_tuned": temp_tuning["nested_tuned"],
            "macro_f1_delta": temp_tuning["macro_f1_delta"],
            "fold_metadata": temp_fold_meta,
        },
        "logreg_all": {
            "raw_argmax": logreg_tuning["raw_argmax"],
            "nested_tuned": logreg_tuning["nested_tuned"],
            "macro_f1_delta": logreg_tuning["macro_f1_delta"],
            "fold_metadata": logreg_fold_meta,
        },
        "pairwise_oof_prob_correlation": prob_corr,
        "pairwise_oof_argmax_agreement": argmax_agree,
        "input_model_metrics": input_metrics,
        "oracle_upper_bound": {
            "n_models": len(all_l1_oofs),
            "accuracy": round(float(any_correct.mean()), 6),
            "macro_f1": oracle_eval["macro_f1"],
            "per_class": oracle_eval["per_class"],
            "all_models_wrong_count": int((~any_correct).sum()),
            "all_models_wrong_pct": round(float((~any_correct).mean() * 100.0), 4),
        },
        "grand_ensemble": {
            "oof_npy": str(dl_paths.grand_oof_path.relative_to(dl_paths.root)),
            "test_npy": str(dl_paths.grand_test_path.relative_to(dl_paths.root)),
            "raw_argmax": grand_tuning["raw_argmax"],
            "nested_tuned": grand_tuning["nested_tuned"],
            "macro_f1_delta": grand_tuning["macro_f1_delta"],
            "fold_multipliers": grand_tuning["fold_multipliers"],
            "consensus_multipliers": grand_tuning["consensus_multipliers"],
            "perturbation_slices": _compute_clean_perturbed_slices(
                y, grand_oof, grand_tuned_preds, perturbed_mask
            ),
            "best_input_raw_macro_f1": round(best_in_raw, 6),
            "best_input_tuned_macro_f1": round(best_in_tuned, 6),
            "gain_over_best_input_raw_f1": round(grand_raw_f1 - best_in_raw, 6),
            "gain_over_best_input_tuned_f1": round(grand_tuned_f1 - best_in_tuned, 6),
        },
        "elapsed_seconds": round(float(time.perf_counter() - t_start), 2),
    }

    if export_submission is not None:
        consensus_w = np.asarray(grand_tuning["consensus_multipliers"], dtype=np.float64)
        sub_path = (
            export_submission if export_submission.is_absolute() else (dl_paths.root / export_submission)
        )
        sub_report = export_validated_submission(
            grand_test,
            consensus_w,
            sample_df,
            test_df,
            sub_path,
            use_multipliers=use_multipliers_for_submission,
        )
        summary["submission"] = sub_report

    with dl_paths.grand_summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    return summary
