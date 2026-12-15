"""CLI entrypoint for model-agnostic error analysis and cross-family diagnostics."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from comment_category_prediction.config import ClassicalPaths, ForensicsPaths
from comment_category_prediction.cv import verify_cv_invariants
from comment_category_prediction.error_analysis import run_error_analysis
from comment_category_prediction.schema import load_and_validate_raw_data
from comment_category_prediction.text_utils import compute_file_sha256

_DEFAULT_CLASSICAL_MODELS = ("sparse_linear", "lightgbm", "catboost")


def _resolve_model_specs(
    raw_models: str | None,
    artifacts_dir: Path,
) -> dict[str, Path]:
    """Parse explicit 'name=path,...' specs or auto-discover classical OOF .npy arrays."""
    if raw_models is None or not raw_models.strip():
        found: dict[str, Path] = {}
        for name in _DEFAULT_CLASSICAL_MODELS:
            candidate = artifacts_dir / f"{name}_oof.npy"
            if candidate.exists():
                found[name] = candidate
        if not found:
            raise FileNotFoundError(
                f"No default OOF .npy files found under {artifacts_dir}. "
                "Provide --models name=path/to/oof.npy."
            )
        return found

    specs: dict[str, Path] = {}
    for token in raw_models.split(","):
        item = token.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"Invalid --models spec {item!r}; expected 'model_name=path/to/oof.npy'."
            )
        name, path_str = item.split("=", 1)
        clean_name = name.strip()
        if not clean_name:
            raise ValueError(f"Empty model name in --models spec {item!r}.")
        p = Path(path_str.strip())
        if not p.exists():
            raise FileNotFoundError(f"OOF file for model {clean_name!r} does not exist: {p}")
        specs[clean_name] = p

    if not specs:
        raise ValueError("No valid model specs parsed from --models.")
    return specs


def run_error_analysis_pipeline(
    root: Path | str | None = None,
    *,
    models_arg: str | None = None,
    primary_model: str | None = None,
    decision_mode: str = "nested",
    output_path: Path | None = None,
    max_exemplars: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Load locked CV data and OOF probability arrays, run error analysis, and write JSON."""
    t0 = time.perf_counter()
    f_paths = ForensicsPaths.from_root(root)
    c_paths = ClassicalPaths.from_root(f_paths.root)

    with f_paths.manifest_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    actual_folds_sha = compute_file_sha256(f_paths.folds_path)
    expected_folds_sha = manifest["checksums_sha256"]["train_folds_parquet"]
    if actual_folds_sha != expected_folds_sha:
        raise RuntimeError(
            f"Locked CV checksum mismatch: expected {expected_folds_sha}, got {actual_folds_sha}."
        )

    train_df, _, _, _ = load_and_validate_raw_data(f_paths)
    folds_df = pd.read_parquet(f_paths.folds_path)
    verify_cv_invariants(folds_df, train_df, n_splits=int(manifest["n_splits"]))
    ordered_folds = folds_df.sort_values("row_id").reset_index(drop=True)
    folds = ordered_folds["fold"].to_numpy(dtype=np.int64)

    model_specs = _resolve_model_specs(models_arg, c_paths.artifacts_dir)
    loaded_probs: dict[str, NDArray[np.float64]] = {
        name: np.asarray(np.load(path), dtype=np.float64)
        for name, path in model_specs.items()
    }
    print(
        f"[error-analysis] analyzing models={list(loaded_probs.keys())} "
        f"decision_mode={decision_mode}...",
        flush=True,
    )

    report = run_error_analysis(
        train_df,
        folds,
        loaded_probs,
        primary_model=primary_model,
        decision_mode=decision_mode,
        max_exemplars=max_exemplars,
        seed=seed,
    )
    report["cv_manifest_sha256"] = expected_folds_sha
    report["model_sources"] = {name: str(path) for name, path in model_specs.items()}

    out_file = output_path or c_paths.error_analysis_path
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    prim = report["primary_model"]
    prim_ov = report["models_overview"][prim]
    cal = report["length_perturbation_and_calibration"]["calibration"]
    print(
        f"[error-analysis] primary={prim} active_F1={prim_ov['active_macro_f1']:.4f} "
        f"ECE={cal['ece_10_bins']:.4f} wrote {out_file} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return report


def main() -> None:
    """CLI entrypoint for model-agnostic error analysis."""
    parser = argparse.ArgumentParser(
        description="Run model-agnostic error, subgroup, calibration, and disagreement analysis."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root path.")
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help=(
            "Comma-separated name=path_to_oof.npy specs. "
            "Defaults to auto-discovering sparse_linear,lightgbm,catboost under artifacts/classical/."
        ),
    )
    parser.add_argument(
        "--primary",
        type=str,
        default=None,
        help="Primary model name for detailed confusion/regime/subgroup slices.",
    )
    parser.add_argument(
        "--decision-mode",
        choices=("nested", "raw"),
        default="nested",
        help="Evaluate nested OOF tuned multipliers ('nested') or raw argmax ('raw').",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: artifacts/classical/error_analysis_summary.json).",
    )
    parser.add_argument(
        "--max-exemplars",
        type=int,
        default=5,
        help="Maximum representative error exemplars per confusion pair.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    run_error_analysis_pipeline(
        args.root,
        models_arg=args.models,
        primary_model=args.primary,
        decision_mode=args.decision_mode,
        output_path=args.output,
        max_exemplars=args.max_exemplars,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
