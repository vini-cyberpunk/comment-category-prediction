"""Resumable CLI and orchestration for classical ML training and evaluation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from comment_category_prediction.classical_models import (
    GBDTTextFeatures,
    benchmark_single_comment_latency,
    build_gbdt_text_features_fold,
    train_catboost_fold,
    train_lightgbm_fold,
    train_sparse_linear_fold,
)
from comment_category_prediction.config import (
    TARGET_COLUMN,
    VALID_LABELS,
    ClassicalPaths,
    ForensicsPaths,
)
from comment_category_prediction.cv import verify_cv_invariants
from comment_category_prediction.features import extract_base_features
from comment_category_prediction.legacy import prepare_legacy_frame, train_legacy_fold
from comment_category_prediction.metrics import (
    evaluate_multiclass,
    nested_oof_multiplier_tuning,
    validate_probability_matrix,
)
from comment_category_prediction.schema import load_and_validate_raw_data
from comment_category_prediction.text_utils import compute_file_sha256

ALL_MODEL_GROUPS = ("legacy", "linear_word", "linear", "lgbm", "catboost")


def _parse_models_arg(raw: str) -> list[str]:
    tokens = [t.strip().lower() for t in raw.split(",") if t.strip()]
    if not tokens or "all" in tokens:
        return list(ALL_MODEL_GROUPS)
    valid = set(ALL_MODEL_GROUPS)
    invalid = [t for t in tokens if t not in valid]
    if invalid:
        raise ValueError(f"Unknown model group(s) {invalid}. Valid options: all, {sorted(valid)}")
    return [m for m in ALL_MODEL_GROUPS if m in set(tokens)]


def _parse_folds_arg(raw: str, n_splits: int) -> list[int]:
    folds = sorted({int(t.strip()) for t in raw.split(",") if t.strip()})
    if not folds:
        raise ValueError("At least one fold index must be specified.")
    invalid = [f for f in folds if f < 0 or f >= n_splits]
    if invalid:
        raise ValueError(f"Invalid fold indices {invalid}; expected values in 0..{n_splits - 1}.")
    return folds


def _fold_ckpt_path(paths: ClassicalPaths, model_key: str, fold_idx: int) -> Path:
    return paths.checkpoints_dir / model_key / f"fold_{fold_idx}.npz"


def _save_fold_checkpoint(
    path: Path,
    val_idx: NDArray[np.int64],
    val_probs: NDArray[np.float64],
    test_probs: NDArray[np.float64],
    meta: dict[str, Any],
) -> None:
    validate_probability_matrix(val_probs, n_classes=len(VALID_LABELS))
    validate_probability_matrix(test_probs, n_classes=len(VALID_LABELS))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        val_idx=val_idx.astype(np.int64),
        val_probs=val_probs.astype(np.float64),
        test_probs=test_probs.astype(np.float64),
        meta_json=np.array(json.dumps(meta)),
    )


def _load_or_build_gbdt_text_features(
    paths: ClassicalPaths,
    base_train: pd.DataFrame,
    base_val: pd.DataFrame,
    base_test: pd.DataFrame,
    y_train: NDArray[np.int64],
    groups_train: NDArray[Any],
    fold_idx: int,
    *,
    overwrite: bool,
    seed: int,
) -> GBDTTextFeatures:
    ckpt = paths.checkpoints_dir / "gbdt_text" / f"fold_{fold_idx}.npz"
    if ckpt.exists() and not overwrite:
        print(f"[classical] fold={fold_idx} loading cached gbdt_text features", flush=True)
        data = np.load(ckpt, allow_pickle=False)
        names = [str(x) for x in data["feature_names"].tolist()]
        return GBDTTextFeatures(
            train_feats=pd.DataFrame(data["train_feats"], index=base_train.index, columns=names),
            val_feats=pd.DataFrame(data["val_feats"], index=base_val.index, columns=names),
            test_feats=pd.DataFrame(data["test_feats"], index=base_test.index, columns=names),
            feature_names=names,
        )

    t0 = time.perf_counter()
    print(f"[classical] fold={fold_idx} building SVD + inner-CV text features...", flush=True)
    feats = build_gbdt_text_features_fold(
        base_train["comment_raw"],
        base_val["comment_raw"],
        base_test["comment_raw"],
        y_train,
        groups_train,
        seed=seed + fold_idx,
    )
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ckpt,
        train_feats=feats.train_feats.to_numpy(dtype=np.float32),
        val_feats=feats.val_feats.to_numpy(dtype=np.float32),
        test_feats=feats.test_feats.to_numpy(dtype=np.float32),
        feature_names=np.array(feats.feature_names),
    )
    print(
        f"[classical] fold={fold_idx} gbdt_text built in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return feats


def assemble_completed_model(
    paths: ClassicalPaths,
    model_key: str,
    y: NDArray[np.int64],
    folds: NDArray[np.int64],
    n_splits: int,
    n_test: int,
    perturbed_mask: NDArray[np.bool_],
    *,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Assemble 5-fold OOF/test arrays if all folds exist, tune multipliers, and save .npy."""
    ckpt_paths = [_fold_ckpt_path(paths, model_key, k) for k in range(n_splits)]
    if not all(p.exists() for p in ckpt_paths):
        return None

    n_train = len(y)
    n_classes = len(VALID_LABELS)
    oof_probs = np.zeros((n_train, n_classes), dtype=np.float64)
    test_probs = np.zeros((n_test, n_classes), dtype=np.float64)
    seen_mask = np.zeros(n_train, dtype=bool)
    fold_metas: dict[str, dict[str, Any]] = {}

    for k, p in enumerate(ckpt_paths):
        data = np.load(p, allow_pickle=False)
        val_idx = data["val_idx"].astype(np.int64)
        val_p = data["val_probs"].astype(np.float64)
        te_p = data["test_probs"].astype(np.float64)
        if seen_mask[val_idx].any():
            raise ValueError(f"Overlapping validation indices in {model_key} fold {k}.")
        seen_mask[val_idx] = True
        oof_probs[val_idx] = val_p
        test_probs += te_p / float(n_splits)
        fold_metas[str(k)] = json.loads(str(data["meta_json"].item()))

    if not seen_mask.all():
        raise ValueError(f"Incomplete OOF coverage for {model_key}: {int((~seen_mask).sum())} missing.")

    validate_probability_matrix(oof_probs, n_classes=n_classes)
    validate_probability_matrix(test_probs, n_classes=n_classes)

    paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    oof_path = paths.artifacts_dir / f"{model_key}_oof.npy"
    test_path = paths.artifacts_dir / f"{model_key}_test.npy"
    np.save(oof_path, oof_probs)
    np.save(test_path, test_probs)

    tuning = nested_oof_multiplier_tuning(
        y,
        oof_probs,
        folds,
        test_probs=test_probs,
        seed=seed,
    )

    tuned_preds = np.asarray(tuning["tuned_oof_preds"], dtype=np.int64)
    clean_mask = ~perturbed_mask
    slice_eval = {}
    for slice_name, smask in (("clean", clean_mask), ("perturbed", perturbed_mask)):
        if smask.any():
            raw_m = evaluate_multiclass(y[smask], oof_probs[smask])
            tuned_m = evaluate_multiclass(
                y[smask],
                oof_probs[smask],
                y_pred_override=tuned_preds[smask],
            )
            slice_eval[slice_name] = {
                "n_rows": int(smask.sum()),
                "raw_macro_f1": raw_m["macro_f1"],
                "tuned_macro_f1": tuned_m["macro_f1"],
                "log_loss": raw_m["log_loss"],
            }

    return {
        "model_key": model_key,
        "oof_npy": str(oof_path.relative_to(paths.root)),
        "test_npy": str(test_path.relative_to(paths.root)),
        "raw_argmax": tuning["raw_argmax"],
        "nested_tuned": tuning["nested_tuned"],
        "macro_f1_delta": tuning["macro_f1_delta"],
        "fold_multipliers": tuning["fold_multipliers"],
        "consensus_multipliers": tuning["consensus_multipliers"],
        "perturbation_slices": slice_eval,
        "fold_metadata": fold_metas,
    }


def _load_existing_summary(path: Path) -> dict[str, Any]:
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            loaded: dict[str, Any] = json.load(fh)
            return loaded
    return {"models": {}}


def run_classical_pipeline(
    root: Path | str | None = None,
    *,
    models: str = "all",
    folds_arg: str = "0,1,2,3,4",
    device: str = "cpu",
    overwrite: bool = False,
    legacy_max_features: int | None = None,
    legacy_lgbm_estimators: int = 400,
    catboost_native_text: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute requested classical ML models/folds and update classical_benchmark_summary.json."""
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

    train_df, test_df, _, _ = load_and_validate_raw_data(f_paths)
    folds_df = pd.read_parquet(paths.folds_path)
    n_splits = int(manifest["n_splits"])
    verify_cv_invariants(folds_df, train_df, n_splits=n_splits)

    selected_groups = _parse_models_arg(models)
    selected_folds = _parse_folds_arg(folds_arg, n_splits)
    print(
        f"[classical] models={selected_groups} folds={selected_folds} device={device} "
        f"overwrite={overwrite}",
        flush=True,
    )

    ordered_folds = folds_df.sort_values("row_id").reset_index(drop=True)
    folds = ordered_folds["fold"].to_numpy(dtype=np.int64)
    groups = ordered_folds["canonical_comment_hash"].to_numpy()
    y = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)

    need_unified_base = any(m in selected_groups for m in ("linear_word", "linear", "lgbm", "catboost"))
    t_feat = time.perf_counter()
    base_train_all = extract_base_features(train_df) if need_unified_base else pd.DataFrame()
    base_test_all = extract_base_features(test_df) if need_unified_base else pd.DataFrame()
    if need_unified_base:
        print(
            f"[classical] extracted base features in {time.perf_counter() - t_feat:.1f}s",
            flush=True,
        )

    if "legacy" in selected_groups:
        leg_tr_all = prepare_legacy_frame(train_df)
        leg_te_all = prepare_legacy_frame(test_df)
        for fold_idx in selected_folds:
            p_lr = _fold_ckpt_path(paths, "legacy_lr", fold_idx)
            p_lgbm = _fold_ckpt_path(paths, "legacy_lgbm", fold_idx)
            p_blend = _fold_ckpt_path(paths, "legacy_voting_blend", fold_idx)
            if not overwrite and p_lr.exists() and p_lgbm.exists() and p_blend.exists():
                print(f"[classical] legacy fold={fold_idx} skipped (cached)", flush=True)
                continue
            t_fold = time.perf_counter()
            print(f"[classical] legacy fold={fold_idx} start...", flush=True)
            tr_mask = folds != fold_idx
            va_mask = folds == fold_idx
            val_idx = np.flatnonzero(va_mask).astype(np.int64)
            out = train_legacy_fold(
                leg_tr_all,
                leg_te_all,
                tr_mask,
                va_mask,
                y[tr_mask],
                max_features_lgbm=legacy_max_features,
                n_estimators_lgbm=legacy_lgbm_estimators,
            )
            for key in ("legacy_lr", "legacy_lgbm", "legacy_voting_blend"):
                vp, tp = out[key]
                _save_fold_checkpoint(
                    _fold_ckpt_path(paths, key, fold_idx),
                    val_idx,
                    vp,
                    tp,
                    {"legacy_max_features": legacy_max_features},
                )
            print(
                f"[classical] legacy fold={fold_idx} done in {time.perf_counter() - t_fold:.1f}s",
                flush=True,
            )

    latency_report: dict[str, float] | None = None

    for fold_idx in selected_folds:
        if not need_unified_base:
            break
        tr_mask = folds != fold_idx
        va_mask = folds == fold_idx
        val_idx = np.flatnonzero(va_mask).astype(np.int64)

        b_tr = base_train_all.loc[tr_mask]
        b_va = base_train_all.loc[va_mask]
        y_tr = y[tr_mask]
        y_va = y[va_mask]
        g_tr = groups[tr_mask]

        if "linear_word" in selected_groups:
            p_lw = _fold_ckpt_path(paths, "linear_word", fold_idx)
            if overwrite or not p_lw.exists():
                print(f"[classical] linear_word fold={fold_idx} start...", flush=True)
                vp, tp, _, meta = train_sparse_linear_fold(
                    b_tr,
                    b_va,
                    base_test_all,
                    y_tr,
                    g_tr,
                    include_char_ngrams=False,
                    seed=seed + fold_idx,
                )
                _save_fold_checkpoint(p_lw, val_idx, vp, tp, meta)
                print(
                    f"[classical] linear_word fold={fold_idx} done in {meta['fit_seconds']:.1f}s",
                    flush=True,
                )
            else:
                print(f"[classical] linear_word fold={fold_idx} skipped (cached)", flush=True)

        if "linear" in selected_groups:
            p_lin = _fold_ckpt_path(paths, "sparse_linear", fold_idx)
            if overwrite or not p_lin.exists():
                print(f"[classical] sparse_linear fold={fold_idx} start...", flush=True)
                vp, tp, bundle, meta = train_sparse_linear_fold(
                    b_tr,
                    b_va,
                    base_test_all,
                    y_tr,
                    g_tr,
                    include_char_ngrams=True,
                    seed=seed + fold_idx,
                )
                _save_fold_checkpoint(p_lin, val_idx, vp, tp, meta)
                print(
                    f"[classical] sparse_linear fold={fold_idx} done in {meta['fit_seconds']:.1f}s",
                    flush=True,
                )
                if latency_report is None:
                    latency_report = benchmark_single_comment_latency(
                        bundle,
                        test_df.iloc[: min(200, len(test_df))],
                    )
            else:
                print(f"[classical] sparse_linear fold={fold_idx} skipped (cached)", flush=True)

        need_gbdt_text = any(m in selected_groups for m in ("lgbm", "catboost"))
        if need_gbdt_text:
            lgb_missing = "lgbm" in selected_groups and (
                overwrite or not _fold_ckpt_path(paths, "lightgbm", fold_idx).exists()
            )
            cb_missing = "catboost" in selected_groups and (
                overwrite or not _fold_ckpt_path(paths, "catboost", fold_idx).exists()
            )
            if lgb_missing or cb_missing:
                gbdt_txt = _load_or_build_gbdt_text_features(
                    paths,
                    b_tr,
                    b_va,
                    base_test_all,
                    y_tr,
                    g_tr,
                    fold_idx,
                    overwrite=overwrite,
                    seed=seed,
                )
                if lgb_missing:
                    print(f"[classical] lightgbm fold={fold_idx} start...", flush=True)
                    vp, tp, imps, meta = train_lightgbm_fold(
                        b_tr,
                        b_va,
                        base_test_all,
                        y_tr,
                        y_va,
                        g_tr,
                        gbdt_txt,
                        fold_idx=fold_idx,
                        device=device,
                        seed=seed,
                    )
                    top_imps = dict(
                        sorted(imps.items(), key=lambda kv: kv[1], reverse=True)[:25]
                    )
                    meta["top_feature_importances"] = top_imps
                    _save_fold_checkpoint(
                        _fold_ckpt_path(paths, "lightgbm", fold_idx),
                        val_idx,
                        vp,
                        tp,
                        meta,
                    )
                    print(
                        f"[classical] lightgbm fold={fold_idx} done in {meta['fit_seconds']:.1f}s "
                        f"(best_iter={meta['best_iteration']})",
                        flush=True,
                    )
                elif "lgbm" in selected_groups:
                    print(f"[classical] lightgbm fold={fold_idx} skipped (cached)", flush=True)

                if cb_missing:
                    print(f"[classical] catboost fold={fold_idx} start...", flush=True)
                    vp, tp, imps, meta = train_catboost_fold(
                        b_tr,
                        b_va,
                        base_test_all,
                        y_tr,
                        y_va,
                        g_tr,
                        gbdt_txt,
                        fold_idx=fold_idx,
                        device=device,
                        use_native_text=catboost_native_text,
                        seed=seed,
                    )
                    top_imps = dict(
                        sorted(imps.items(), key=lambda kv: kv[1], reverse=True)[:25]
                    )
                    meta["top_feature_importances"] = top_imps
                    _save_fold_checkpoint(
                        _fold_ckpt_path(paths, "catboost", fold_idx),
                        val_idx,
                        vp,
                        tp,
                        meta,
                    )
                    print(
                        f"[classical] catboost fold={fold_idx} done in {meta['fit_seconds']:.1f}s "
                        f"(best_iter={meta['best_iteration']})",
                        flush=True,
                    )
                elif "catboost" in selected_groups:
                    print(f"[classical] catboost fold={fold_idx} skipped (cached)", flush=True)
            else:
                if "lgbm" in selected_groups:
                    print(f"[classical] lightgbm fold={fold_idx} skipped (cached)", flush=True)
                if "catboost" in selected_groups:
                    print(f"[classical] catboost fold={fold_idx} skipped (cached)", flush=True)

    if base_train_all.empty:
        base_train_all = extract_base_features(train_df)
    perturbed_mask = (
        (base_train_all["double_dot_count"] > 0)
        | (base_train_all["double_comma_count"] > 0)
        | (base_train_all["vowelless_2_6_count"] > 0)
    ).to_numpy(dtype=bool)

    summary = _load_existing_summary(paths.summary_path)
    summary["cv_manifest_sha256"] = expected_folds_sha
    summary["n_train"] = len(train_df)
    summary["n_test"] = len(test_df)
    summary["n_splits"] = n_splits
    if latency_report is not None:
        summary["sparse_linear_cpu_latency_ms"] = latency_report

    all_keys = (
        "legacy_lr",
        "legacy_lgbm",
        "legacy_voting_blend",
        "linear_word",
        "sparse_linear",
        "lightgbm",
        "catboost",
    )
    for model_key in all_keys:
        assembled = assemble_completed_model(
            paths,
            model_key,
            y,
            folds,
            n_splits,
            len(test_df),
            perturbed_mask,
            seed=seed,
        )
        if assembled is not None:
            summary["models"][model_key] = assembled

    paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    with paths.summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print(
        f"[classical] summary updated at {paths.summary_path} in "
        f"{time.perf_counter() - t_start:.1f}s",
        flush=True,
    )
    return summary


def main() -> None:
    """CLI entrypoint for resumable classical ML training and evaluation."""
    parser = argparse.ArgumentParser(
        description="Resumable leak-free classical ML training and evaluation on locked 5-fold CV."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root path.")
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="cpu",
        help="Execution device preference for GBDT families.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="all",
        help="Comma-separated model groups: all or subset of legacy,linear_word,linear,lgbm,catboost.",
    )
    parser.add_argument(
        "--folds",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated CV fold indices to run (e.g. 0,1,2,3,4).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run folds even if checkpoints already exist.",
    )
    parser.add_argument(
        "--legacy-max-features",
        type=int,
        default=None,
        help="Optional TF-IDF max_features cap for legacy LightGBM reproduction.",
    )
    parser.add_argument(
        "--legacy-lgbm-estimators",
        type=int,
        default=400,
        help="Number of trees for legacy LightGBM reproduction (default: 400).",
    )
    parser.add_argument(
        "--catboost-native-text",
        action="store_true",
        help="Enable CatBoost native text_features in addition to SVD and inner text features.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    args = parser.parse_args()

    summary = run_classical_pipeline(
        args.root,
        models=args.models,
        folds_arg=args.folds,
        device=args.device,
        overwrite=args.overwrite,
        legacy_max_features=args.legacy_max_features,
        legacy_lgbm_estimators=args.legacy_lgbm_estimators,
        catboost_native_text=args.catboost_native_text,
        seed=args.seed,
    )
    completed = sorted(summary.get("models", {}).keys())
    print(f"Completed classical models in summary: {completed}", flush=True)
    for key in completed:
        m = summary["models"][key]
        print(
            f"  {key:20s} | raw_F1={m['raw_argmax']['macro_f1']:.4f} "
            f"| tuned_F1={m['nested_tuned']['macro_f1']:.4f} "
            f"| log_loss={m['raw_argmax']['log_loss']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
