"""Out-of-fold regime-aware Level-2 classical stacking and submission validation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from comment_category_prediction.compat import make_logistic_regression
from comment_category_prediction.config import (
    SAMPLE_COLUMNS,
    TARGET_COLUMN,
    VALID_LABELS,
    ClassicalPaths,
    ForensicsPaths,
)
from comment_category_prediction.cv import verify_cv_invariants
from comment_category_prediction.features import extract_base_features
from comment_category_prediction.metrics import (
    apply_class_multipliers,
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

REGIME_CONTEXT_COLUMNS: tuple[str, ...] = (
    "if2_eq_10",
    "if2_eq_4",
    "if1_gt_0",
    "word_len_log1p",
    "any_identity_tag",
)

DEFAULT_ALPHA_GRID: tuple[float, ...] = (0.1, 0.5, 1.0, 5.0, 20.0, 50.0)


def discover_available_models(artifacts_dir: Path) -> list[str]:
    """Discover completed Level-1 <model>_oof.npy + <model>_test.npy pairs in artifacts_dir."""
    if not artifacts_dir.exists():
        return []
    discovered: set[str] = set()
    for oof_path in artifacts_dir.glob("*_oof.npy"):
        stem = oof_path.name[: -len("_oof.npy")]
        if not stem or stem == "classical_stack":
            continue
        if (artifacts_dir / f"{stem}_test.npy").exists():
            discovered.add(stem)

    ordered = [m for m in PREFERRED_STACK_MODEL_ORDER if m in discovered]
    extras = sorted(m for m in discovered if m not in PREFERRED_STACK_MODEL_ORDER)
    return ordered + extras


def resolve_stack_models(artifacts_dir: Path, models_arg: str) -> list[str]:
    """Parse --models argument ('auto' or comma-separated model keys) and check artifact presence."""
    raw = models_arg.strip()
    if not raw or raw.lower() == "auto":
        selected = discover_available_models(artifacts_dir)
        if not selected:
            raise FileNotFoundError(
                f"No completed <model>_oof.npy / <model>_test.npy pairs found in {artifacts_dir}."
            )
        return selected

    requested = [tok.strip() for tok in raw.split(",") if tok.strip()]
    deduped: list[str] = []
    seen: set[str] = set()
    for m in requested:
        if m == "classical_stack":
            raise ValueError("Cannot include 'classical_stack' as a Level-1 input model.")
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
) -> tuple[NDArray[np.float64], list[str]]:
    """Build Level-2 meta-features from Level-1 probabilities, disagreement, and regime context."""
    if not model_probs:
        raise ValueError("model_probs must contain at least one Level-1 model.")

    names = list(model_probs.keys())
    n_rows = len(base_df)
    n_classes = len(VALID_LABELS)
    blocks: list[NDArray[np.float64]] = []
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

        blocks.append(_row_centered_logodds(p_clip))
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
    )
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
    ).to_numpy(dtype=np.float64)
    regime_block = np.column_stack(
        [base_df[col].to_numpy(dtype=np.float64) for col in REGIME_CONTEXT_COLUMNS]
        + [has_perturbation]
    )
    blocks.append(regime_block)
    feature_names.extend([*REGIME_CONTEXT_COLUMNS, "has_perturbation"])

    meta_matrix = np.hstack(blocks).astype(np.float64)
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
    x_tr: NDArray[np.float64],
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
    x_oof: NDArray[np.float64],
    x_test: NDArray[np.float64],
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
    f_paths = ForensicsPaths.from_root(paths.root)

    with paths.manifest_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    actual_folds_sha = compute_file_sha256(paths.folds_path)
    expected_folds_sha = manifest["checksums_sha256"]["train_folds_parquet"]
    if actual_folds_sha != expected_folds_sha:
        raise RuntimeError(
            f"Locked CV checksum mismatch: expected {expected_folds_sha}, got {actual_folds_sha}."
        )

    train_df, test_df, sample_df, _ = load_and_validate_raw_data(f_paths)
    folds_df = pd.read_parquet(paths.folds_path)
    n_splits = int(manifest["n_splits"])
    verify_cv_invariants(folds_df, train_df, n_splits=n_splits)

    ordered_folds = folds_df.sort_values("row_id").reset_index(drop=True)
    folds = ordered_folds["fold"].to_numpy(dtype=np.int64)
    y = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)

    selected_models = resolve_stack_models(paths.artifacts_dir, models)
    model_oofs: dict[str, NDArray[np.float64]] = {}
    model_tests: dict[str, NDArray[np.float64]] = {}
    for m in selected_models:
        oof_p = np.asarray(np.load(paths.artifacts_dir / f"{m}_oof.npy"), dtype=np.float64)
        te_p = np.asarray(np.load(paths.artifacts_dir / f"{m}_test.npy"), dtype=np.float64)
        if len(oof_p) != len(train_df):
            raise ValueError(f"{m}_oof.npy has {len(oof_p)} rows, expected {len(train_df)}.")
        if len(te_p) != len(test_df):
            raise ValueError(f"{m}_test.npy has {len(te_p)} rows, expected {len(test_df)}.")
        validate_probability_matrix(oof_p, n_classes=len(VALID_LABELS))
        validate_probability_matrix(te_p, n_classes=len(VALID_LABELS))
        model_oofs[m] = oof_p
        model_tests[m] = te_p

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
