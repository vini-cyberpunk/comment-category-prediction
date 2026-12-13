"""CLI entrypoint for Stage 1 schema validation, forensics audit, and CV locking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from comment_category_prediction.config import CVConfig, Stage1Paths
from comment_category_prediction.cv import build_cv_splits, save_cv_artifacts
from comment_category_prediction.forensics import run_full_forensics
from comment_category_prediction.schema import load_and_validate_raw_data


def run_stage1_pipeline(
    root: Path | str | None = None,
    *,
    random_state: int = 42,
    n_splits: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Stage 1 validation, forensic audit, and locked CV generation end-to-end."""
    paths = Stage1Paths.from_root(root)
    train_df, test_df, sample_df, schema_report = load_and_validate_raw_data(paths)

    forensics_summary = run_full_forensics(train_df, test_df, sample_df, schema_report)
    paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    with paths.forensics_path.open("w", encoding="utf-8") as fh:
        json.dump(forensics_summary, fh, indent=2)
        fh.write("\n")

    cv_cfg = CVConfig(n_splits=n_splits, random_state=random_state)
    folds_df, verification = build_cv_splits(train_df, cv_cfg)
    cv_manifest = save_cv_artifacts(folds_df, verification, paths, cv_cfg)

    return forensics_summary, cv_manifest


def main() -> None:
    """Parse CLI arguments and run Stage 1 audit and CV locking."""
    parser = argparse.ArgumentParser(
        description="Stage 1: validate raw data, run forensics/parity audit, and lock 5-fold CV."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing data/raw/.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for CV splitting.")
    parser.add_argument("--splits", type=int, default=5, help="Number of CV folds.")
    args = parser.parse_args()

    forensics, manifest = run_stage1_pipeline(
        args.root,
        random_state=args.seed,
        n_splits=args.splits,
    )
    print(
        f"Stage 1 complete: train={forensics['dataset_sizes']['train_rows']}, "
        f"test={forensics['dataset_sizes']['test_rows']}, "
        f"folds={manifest['n_splits']}, "
        f"train_folds_sha256={manifest['checksums_sha256']['train_folds_parquet'][:12]}..."
    )


if __name__ == "__main__":
    main()
