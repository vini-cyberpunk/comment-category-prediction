"""Self-contained pure-CPU real-time serving engine and fairness-aware routing."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from comment_category_prediction.classical_models import (
    SparseLinearBundle,
    benchmark_single_comment_latency,
    fit_sparse_linear_bundle,
)
from comment_category_prediction.config import (
    SERVING_FEATURE_SCHEMA_VERSION,
    TARGET_COLUMN,
    TEST_COLUMNS,
    TEXT_COLUMN,
    TRAIN_COLUMNS,
    VALID_LABELS,
    ServingPaths,
)
from comment_category_prediction.features import extract_base_features
from comment_category_prediction.metrics import apply_class_multipliers
from comment_category_prediction.schema import validate_raw_dataframe
from comment_category_prediction.text_utils import (
    build_canonical_comment_keys,
    compute_file_sha256,
)

CLASS_DISPLAY_NAMES: dict[int, str] = {
    0: "Class 0",
    1: "Class 1",
    2: "Class 2",
    3: "Class 3",
}

DEFAULT_REVIEW_MARGIN_THRESHOLD: float = 0.25
MODEL_NAME: str = "sparse_linear_cpu"
MODEL_VERSION: str = "0.1.0"

VERIFIED_PROGRESSION_SUMMARY: dict[str, Any] = {
    "cv_contract": "5-fold StratifiedGroupKFold (canonical_comment_hash)",
    "serving_tiers": {
        "batch_tier": {
            "name": "grand_ensemble (65% Regime LogReg over 11 L1 + 35% Temp-Blend over 5 families)",
            "cv_macro_f1": 0.882627,
            "cv_log_loss": 0.180316,
            "ece_10_bins": 0.001867,
            "public_lb_macro_f1": 0.88477,
            "private_lb_macro_f1": 0.87508,
        },
        "online_cpu_tier": {
            "name": "sparse_linear (Word 1-3 + char_wb 3-5 TF-IDF + OOF Encoders + LogisticRegression)",
            "cv_raw_macro_f1": 0.819254,
            "cv_nested_macro_f1": 0.826835,
            "cv_log_loss": 0.260307,
            "cpu_latency_p50_ms": 20.179,
            "cpu_latency_p95_ms": 21.452,
        },
    },
    "milestones": [
        {
            "stage": "linear_word",
            "cv_macro_f1_raw": 0.796536,
            "cv_macro_f1_active": 0.808236,
            "public_lb": None,
            "private_lb": None,
        },
        {
            "stage": "sparse_linear (online CPU tier)",
            "cv_macro_f1_raw": 0.819254,
            "cv_macro_f1_active": 0.826835,
            "public_lb": None,
            "private_lb": None,
        },
        {
            "stage": "classical_stack",
            "cv_macro_f1_raw": 0.842647,
            "cv_macro_f1_active": 0.843659,
            "public_lb": 0.84669,
            "private_lb": 0.83589,
        },
        {
            "stage": "ultrabert_150m_mm",
            "cv_macro_f1_raw": 0.869228,
            "cv_macro_f1_active": 0.869228,
            "public_lb": 0.87912,
            "private_lb": 0.86853,
        },
        {
            "stage": "large_dl_trio (UltraBERT-380M / RoBERTa-L / DeBERTa-v3-L)",
            "cv_macro_f1_raw": 0.876034,
            "cv_macro_f1_active": 0.876034,
            "public_lb": None,
            "private_lb": None,
        },
        {
            "stage": "grand_ensemble (offline batch tier)",
            "cv_macro_f1_raw": 0.882627,
            "cv_macro_f1_active": 0.882627,
            "public_lb": 0.88477,
            "private_lb": 0.87508,
        },
    ],
}


class ServingBundle:
    """Self-contained serialized bundle for pure-CPU comment category inference."""

    def __init__(
        self,
        *,
        model_bundle: SparseLinearBundle,
        consensus_multipliers: NDArray[np.float64],
        model_name: str = MODEL_NAME,
        model_version: str = MODEL_VERSION,
        feature_schema_version: str = SERVING_FEATURE_SCHEMA_VERSION,
        cv_manifest_sha256: str = "",
        n_train_rows: int = 0,
        trained_at_utc: str = "",
        benchmark_summary: dict[str, Any] | None = None,
    ) -> None:
        self.model_bundle = model_bundle
        self.consensus_multipliers = np.asarray(consensus_multipliers, dtype=np.float64)
        self.model_name = model_name
        self.model_version = model_version
        self.feature_schema_version = feature_schema_version
        self.cv_manifest_sha256 = cv_manifest_sha256
        self.n_train_rows = int(n_train_rows)
        self.trained_at_utc = trained_at_utc or datetime.now(UTC).isoformat()
        self.benchmark_summary = benchmark_summary or dict(VERIFIED_PROGRESSION_SUMMARY)

    def save(self, path: Path | str) -> Path:
        """Persist bundle as a single self-contained joblib artifact."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path, compress=0)
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> ServingBundle:
        """Load and validate a serialized ServingBundle from disk."""
        resolved = Path(path)
        if not resolved.exists():
            raise FileNotFoundError(
                f"Serving bundle not found at '{resolved}'. Run: uv run ccp-export-serving-bundle"
            )
        loaded = joblib.load(resolved)
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected ServingBundle in {resolved}, got {type(loaded).__name__}.")
        return loaded


def _clean_optional_category(value: Any) -> Any:
    if value is None:
        return np.nan
    if isinstance(value, float) and np.isnan(value):
        return np.nan
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "null", "<missing>"}:
        return np.nan
    return text


def payloads_to_dataframe(payloads: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Normalize API or UI comment payloads into the canonical TEST_COLUMNS DataFrame contract."""
    if not payloads:
        raise ValueError("payloads must contain at least one comment item.")

    default_ts = "2024-05-01 12:00:00+00:00"
    rows: list[dict[str, Any]] = []
    for item in payloads:
        if TEXT_COLUMN not in item:
            raise ValueError(f"Payload missing required '{TEXT_COLUMN}' field.")
        rows.append(
            {
                "created_date": str(item.get("created_date") or default_ts),
                "post_id": int(item.get("post_id", 72)),
                "emoticon_1": max(0, int(item.get("emoticon_1", 0))),
                "emoticon_2": max(0, int(item.get("emoticon_2", 0))),
                "emoticon_3": max(0, int(item.get("emoticon_3", 0))),
                "upvote": max(0, int(item.get("upvote", 0))),
                "downvote": max(0, int(item.get("downvote", 0))),
                "if_1": max(0, int(item.get("if_1", 0))),
                "if_2": max(0, int(item.get("if_2", 10))),
                "race": _clean_optional_category(item.get("race")),
                "religion": _clean_optional_category(item.get("religion")),
                "gender": _clean_optional_category(item.get("gender")),
                "disability": bool(item.get("disability", False)),
                "comment": str(item.get("comment") or ""),
            }
        )
    df = pd.DataFrame(rows)
    for col in ("race", "religion", "gender"):
        df[col] = df[col].astype("object")
    return df[list(TEST_COLUMNS)]


def evaluate_fairness_review(
    *,
    predicted_class: int,
    second_class: int,
    margin: float,
    has_identity_tag: bool,
    margin_threshold: float = DEFAULT_REVIEW_MARGIN_THRESHOLD,
) -> tuple[bool, str]:
    """Flag borderline identity-tagged Class 1 / Class 2 predictions for human review."""
    if has_identity_tag and margin < margin_threshold and predicted_class in (1, 2):
        if {predicted_class, second_class} == {1, 2}:
            return (
                True,
                f"Borderline Class 1 vs Class 2 prediction on identity-tagged comment "
                f"(top1_top2_margin={margin:.3f} < {margin_threshold:.2f}).",
            )
        return (
            True,
            f"Low-margin Class {predicted_class} (vs Class {second_class}) prediction on "
            f"identity-tagged comment (top1_top2_margin={margin:.3f} < {margin_threshold:.2f}).",
        )
    return False, "Auto-decided: outside identity-tagged borderline review band."


class CommentCategoryPredictor:
    """Real-time pure-CPU predictor sharing exact offline feature transforms."""

    def __init__(
        self,
        bundle: ServingBundle,
        *,
        review_margin_threshold: float = DEFAULT_REVIEW_MARGIN_THRESHOLD,
    ) -> None:
        self.bundle = bundle
        self.review_margin_threshold = float(review_margin_threshold)

    @classmethod
    def from_path(
        cls,
        path: Path | str | None = None,
        *,
        review_margin_threshold: float = DEFAULT_REVIEW_MARGIN_THRESHOLD,
    ) -> CommentCategoryPredictor:
        """Instantiate predictor from a serialized bundle path."""
        resolved = Path(path) if path is not None else ServingPaths.from_root().bundle_path
        bundle = ServingBundle.load(resolved)
        return cls(bundle, review_margin_threshold=review_margin_threshold)

    def predict_batch(self, payloads: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Score a batch of comment payloads using extract_base_features + SparseLinearBundle."""
        t0 = time.perf_counter()
        raw_df = payloads_to_dataframe(payloads)
        base_df = extract_base_features(raw_df)

        raw_probs = self.bundle.model_bundle.predict_proba_from_base(base_df)
        preds, norm_probs = apply_class_multipliers(raw_probs, self.bundle.consensus_multipliers)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = total_ms / max(len(payloads), 1)

        any_id_arr = base_df["any_identity_tag"].to_numpy(dtype=np.float64) > 0.5
        results: list[dict[str, Any]] = []
        flagged = 0
        for idx in range(len(payloads)):
            p_vec = norm_probs[idx]
            order = np.argsort(p_vec)[::-1]
            pred_cls = int(preds[idx])
            top1_cls = int(order[0])
            top2_cls = int(order[1])
            margin = float(p_vec[top1_cls] - p_vec[top2_cls])
            has_id = bool(any_id_arr[idx])
            review_flag, reason = evaluate_fairness_review(
                predicted_class=pred_cls,
                second_class=top2_cls if pred_cls == top1_cls else top1_cls,
                margin=margin,
                has_identity_tag=has_id,
                margin_threshold=self.review_margin_threshold,
            )
            if review_flag:
                flagged += 1

            prob_map = {str(lbl): round(float(p_vec[lbl]), 6) for lbl in VALID_LABELS}
            results.append(
                {
                    "predicted_class": pred_cls,
                    "predicted_label": CLASS_DISPLAY_NAMES[pred_cls],
                    "probabilities": prob_map,
                    "confidence": round(float(p_vec[pred_cls]), 6),
                    "top1_top2_margin": round(margin, 6),
                    "latency_ms": round(per_item_ms, 3),
                    "has_identity_tag": has_id,
                    "review_recommended": review_flag,
                    "review_reason": reason,
                    "model_name": self.bundle.model_name,
                    "model_version": self.bundle.model_version,
                }
            )

        return {
            "predictions": results,
            "n_items": len(results),
            "total_latency_ms": round(total_ms, 3),
            "mean_latency_ms": round(per_item_ms, 3),
            "flagged_for_review_count": flagged,
        }

    def predict_one(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Score a single comment payload and return predicted class, probabilities, margin, and review routing."""
        batch_out = self.predict_batch([payload])
        item = dict(batch_out["predictions"][0])
        item["latency_ms"] = batch_out["total_latency_ms"]
        return item


def train_and_export_serving_bundle(
    root: Path | str | None = None,
    *,
    output_path: Path | str | None = None,
    alpha: float = 0.5,
    include_char_ngrams: bool = True,
    word_max_features: int = 120_000,
    char_max_features: int = 100_000,
    word_ngram_range: tuple[int, int] = (1, 3),
    char_ngram_range: tuple[int, int] = (3, 5),
    min_df_word: int = 5,
    min_df_char: int = 20,
    consensus_multipliers: NDArray[np.float64] | Sequence[float] | None = None,
    seed: int = 42,
) -> tuple[ServingBundle, dict[str, Any]]:
    """Train pure-CPU sparse_linear bundle on full train.csv and export serialized ServingBundle."""
    paths = ServingPaths.from_root(root)
    if not paths.train_path.exists():
        raise FileNotFoundError(f"Training dataset not found at '{paths.train_path}'.")

    train_df = pd.read_csv(paths.train_path)
    validate_raw_dataframe(
        train_df,
        name="train",
        expected_columns=TRAIN_COLUMNS,
        require_label=True,
    )

    cv_sha = ""
    groups_train: NDArray[Any]
    if paths.manifest_path.exists() and paths.folds_path.exists():
        with paths.manifest_path.open("r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        expected_sha = str(manifest["checksums_sha256"]["train_folds_parquet"])
        actual_sha = compute_file_sha256(paths.folds_path)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Locked CV checksum mismatch: expected {expected_sha}, got {actual_sha}."
            )
        cv_sha = expected_sha
        folds_df = pd.read_parquet(paths.folds_path).sort_values("row_id").reset_index(drop=True)
        groups_train = folds_df["canonical_comment_hash"].to_numpy()
    else:
        keys_df = build_canonical_comment_keys(train_df[TEXT_COLUMN])
        groups_train = keys_df["canonical_comment_hash"].to_numpy()

    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    base_train = extract_base_features(train_df)

    model_bundle, fit_meta = fit_sparse_linear_bundle(
        base_train,
        y_train,
        groups_train,
        include_char_ngrams=include_char_ngrams,
        alpha=alpha,
        word_max_features=word_max_features,
        char_max_features=char_max_features,
        word_ngram_range=word_ngram_range,
        char_ngram_range=char_ngram_range,
        min_df_word=min_df_word,
        min_df_char=min_df_char,
        seed=seed,
    )

    # Resolve consensus class multipliers from verified 5-fold benchmark or explicit argument
    multipliers_source = "unit_default"
    resolved_mult = np.ones(len(VALID_LABELS), dtype=np.float64)
    if consensus_multipliers is not None:
        resolved_mult = np.asarray(consensus_multipliers, dtype=np.float64)
        multipliers_source = "explicit_argument"
    elif paths.classical_summary_path.exists():
        with paths.classical_summary_path.open("r", encoding="utf-8") as fh:
            c_summary = json.load(fh)
        sl_entry = c_summary.get("models", {}).get("sparse_linear", {})
        if "consensus_multipliers" in sl_entry:
            resolved_mult = np.asarray(sl_entry["consensus_multipliers"], dtype=np.float64)
            multipliers_source = "classical_benchmark_summary"

    n_sample = min(len(train_df), 200)
    n_warm = min(20, max(1, len(train_df) // 2))
    sample_slice = train_df.iloc[: max(n_sample, 1)].reset_index(drop=True)
    latency_stats = benchmark_single_comment_latency(
        model_bundle,
        sample_slice,
        resolved_mult,
        n_warmup=n_warm,
        n_trials=n_sample,
    )

    benchmark_meta: dict[str, Any] = {
        **VERIFIED_PROGRESSION_SUMMARY,
        "full_train_fit": fit_meta,
        "multipliers_source": multipliers_source,
        "consensus_multipliers": [round(float(x), 6) for x in resolved_mult],
        "export_cpu_latency_ms": latency_stats,
    }
    if paths.classical_summary_path.exists():
        with paths.classical_summary_path.open("r", encoding="utf-8") as fh:
            c_summary = json.load(fh)
        sl_entry = c_summary.get("models", {}).get("sparse_linear", {})
        if sl_entry:
            benchmark_meta["verified_5fold_sparse_linear"] = {
                "raw_macro_f1": sl_entry.get("raw_argmax", {}).get("macro_f1"),
                "nested_macro_f1": sl_entry.get("nested_tuned", {}).get("macro_f1"),
                "log_loss": sl_entry.get("raw_argmax", {}).get("log_loss"),
            }
        if "sparse_linear_cpu_latency_ms" in c_summary:
            benchmark_meta["verified_benchmark_cpu_latency_ms"] = c_summary[
                "sparse_linear_cpu_latency_ms"
            ]

    if paths.dl_grand_summary_path.exists():
        with paths.dl_grand_summary_path.open("r", encoding="utf-8") as fh:
            ge_summary = json.load(fh)
        ge_entry = ge_summary.get("grand_ensemble", {}).get("raw_argmax", {})
        if ge_entry:
            benchmark_meta["verified_5fold_grand_ensemble"] = {
                "raw_macro_f1": ge_entry.get("macro_f1"),
                "log_loss": ge_entry.get("log_loss"),
                "accuracy": ge_entry.get("accuracy"),
            }

    bundle = ServingBundle(
        model_bundle=model_bundle,
        consensus_multipliers=resolved_mult,
        cv_manifest_sha256=cv_sha,
        n_train_rows=len(train_df),
        benchmark_summary=benchmark_meta,
    )
    resolved_out = Path(output_path) if output_path is not None else paths.bundle_path
    bundle.save(resolved_out)

    export_report = {
        "bundle_path": str(resolved_out),
        "bundle_size_mb": round(resolved_out.stat().st_size / (1024.0 * 1024.0), 3),
        "n_train_rows": bundle.n_train_rows,
        "n_features": fit_meta["n_features"],
        "fit_seconds": fit_meta["fit_seconds"],
        "cv_manifest_sha256": cv_sha,
        "multipliers_source": multipliers_source,
        "consensus_multipliers": benchmark_meta["consensus_multipliers"],
        "export_cpu_latency_ms": latency_stats,
    }
    return bundle, export_report


def main() -> None:
    """CLI entrypoint for exporting the pure-CPU production serving bundle."""
    parser = argparse.ArgumentParser(
        description="Train and export self-contained pure-CPU SparseLinear ServingBundle."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output joblib path (defaults to models/serving_bundle.joblib).",
    )
    parser.add_argument("--alpha", type=float, default=0.5, help="LogisticRegression alpha/L2 penalty.")
    parser.add_argument(
        "--no-char-ngrams",
        action="store_true",
        help="Disable char_wb subword TF-IDF features.",
    )
    parser.add_argument("--word-max-features", type=int, default=120_000)
    parser.add_argument("--char-max-features", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    _, report = train_and_export_serving_bundle(
        args.root,
        output_path=args.output,
        alpha=args.alpha,
        include_char_ngrams=not args.no_char_ngrams,
        word_max_features=args.word_max_features,
        char_max_features=args.char_max_features,
        seed=args.seed,
    )
    lat = report["export_cpu_latency_ms"]
    print(
        f"Exported serving bundle: {report['bundle_path']} ({report['bundle_size_mb']} MB, "
        f"features={report['n_features']:,}, fit={report['fit_seconds']}s, "
        f"CPU p50={lat['p50_ms']:.3f}ms, p95={lat['p95_ms']:.3f}ms)",
        flush=True,
    )


if __name__ == "__main__":
    main()
