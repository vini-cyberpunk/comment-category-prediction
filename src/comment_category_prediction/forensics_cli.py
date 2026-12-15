"""CLI entrypoint for raw schema validation, data forensics, diversity audit, and CV locking."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from comment_category_prediction.config import CVConfig, ForensicsPaths
from comment_category_prediction.cv import build_cv_splits, save_cv_artifacts
from comment_category_prediction.forensics import run_diversity_audit, run_full_forensics
from comment_category_prediction.schema import load_and_validate_raw_data


def run_forensics_pipeline(
    root: Path | str | None = None,
    *,
    random_state: int = 42,
    n_splits: int = 5,
    mode: str = "all",
) -> dict[str, Any]:
    """Run raw validation, forensic audit, diversity/OOV audit, and CV locking."""
    if mode not in {"all", "forensics", "diversity"}:
        raise ValueError(f"Invalid mode {mode!r}; expected one of 'all', 'forensics', 'diversity'.")

    paths = ForensicsPaths.from_root(root)
    t0 = time.perf_counter()
    print(f"[forensics] loading and validating raw data from {paths.raw_dir}...", flush=True)
    train_df, test_df, sample_df, schema_report = load_and_validate_raw_data(paths)
    paths.artifacts_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {}

    if mode in {"all", "forensics"}:
        t_f = time.perf_counter()
        print("[forensics] computing distribution parity, duplicate, and regime audit...", flush=True)
        forensics_summary = run_full_forensics(train_df, test_df, sample_df, schema_report)
        with paths.forensics_path.open("w", encoding="utf-8") as fh:
            json.dump(forensics_summary, fh, indent=2)
            fh.write("\n")

        cv_cfg = CVConfig(n_splits=n_splits, random_state=random_state)
        folds_df, verification = build_cv_splits(train_df, cv_cfg)
        cv_manifest = save_cv_artifacts(folds_df, verification, paths, cv_cfg)
        result["forensics"] = forensics_summary
        result["cv_manifest"] = cv_manifest
        print(
            f"[forensics] audit + CV lock written in {time.perf_counter() - t_f:.1f}s "
            f"(train_folds_sha256={cv_manifest['checksums_sha256']['train_folds_parquet'][:12]}...)",
            flush=True,
        )

    if mode in {"all", "diversity"}:
        t_d = time.perf_counter()
        print("[forensics] running 3-fold adversarial validation and test OOV audit...", flush=True)
        diversity_summary = run_diversity_audit(train_df, test_df, seed=random_state)
        with paths.diversity_path.open("w", encoding="utf-8") as fh:
            json.dump(diversity_summary, fh, indent=2)
            fh.write("\n")
        result["diversity"] = diversity_summary
        adv = diversity_summary["adversarial_validation"]
        oov = diversity_summary["oov_audit"]
        print(
            f"[forensics] diversity audit complete in {time.perf_counter() - t_d:.1f}s: "
            f"adv_auc={adv['oof_roc_auc']:.4f} ({adv['verdict']}), "
            f"oov_token_mass raw={oov['raw_whitespace']['test_token_mass_oov_pct']:.2f}% -> "
            f"norm={oov['light_normalized']['test_token_mass_oov_pct']:.2f}%",
            flush=True,
        )

    print(f"[forensics] finished in {time.perf_counter() - t0:.1f}s", flush=True)
    return result


def main() -> None:
    """Parse CLI arguments and run forensics, CV locking, and/or diversity audits."""
    parser = argparse.ArgumentParser(
        description="Validate raw data, lock 5-fold CV, and run train-vs-test diversity/OOV audits."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing data/raw/.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting and audits.")
    parser.add_argument("--splits", type=int, default=5, help="Number of CV folds.")
    parser.add_argument(
        "--mode",
        choices=("all", "forensics", "diversity"),
        default="all",
        help="Run full forensics + diversity audit ('all'), CV/forensics only, or diversity/OOV only.",
    )
    args = parser.parse_args()

    run_forensics_pipeline(
        args.root,
        random_state=args.seed,
        n_splits=args.splits,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()
