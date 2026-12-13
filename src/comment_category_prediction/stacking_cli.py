"""CLI entrypoint for Level-2 classical stacking and validated submission export."""

from __future__ import annotations

import argparse
from pathlib import Path

from comment_category_prediction.stacking import run_classical_stacking


def main() -> None:
    """CLI entrypoint for Level-2 classical stacking and optional Kaggle CSV export."""
    parser = argparse.ArgumentParser(
        description="Regime-aware Level-2 OOF LogisticRegression stacker over Level-1 classical models."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root path.")
    parser.add_argument(
        "--models",
        type=str,
        default="auto",
        help="Comma-separated Level-1 model keys (e.g. sparse_linear,nbsvm,lightgbm,xgboost,catboost_text) or 'auto'.",
    )
    parser.add_argument(
        "--export-submission",
        type=Path,
        default=None,
        help="Optional output CSV path for validated Kaggle submission (e.g. submissions/classical_stack.csv).",
    )
    parser.add_argument(
        "--raw-argmax-submission",
        action="store_true",
        help="Export raw argmax stacked predictions instead of consensus-multiplier tuned predictions.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    args = parser.parse_args()

    summary = run_classical_stacking(
        args.root,
        models=args.models,
        export_submission=args.export_submission,
        use_multipliers_for_submission=not args.raw_argmax_submission,
        seed=args.seed,
    )

    print(f"Stacked models: {summary['models_included']} ({summary['n_meta_features']} meta features)", flush=True)
    for model_key, metrics in summary["level1_metrics"].items():
        print(
            f"  L1 {model_key:16s} | raw_F1={metrics['raw_argmax']['macro_f1']:.4f} "
            f"| tuned_F1={metrics['nested_tuned']['macro_f1']:.4f} "
            f"| log_loss={metrics['raw_argmax']['log_loss']:.4f}",
            flush=True,
        )

    st = summary["stacked"]
    print(
        f"  L2 {'classical_stack':16s} | raw_F1={st['raw_argmax']['macro_f1']:.4f} "
        f"| tuned_F1={st['nested_tuned']['macro_f1']:.4f} "
        f"| log_loss={st['raw_argmax']['log_loss']:.4f} "
        f"(gain_vs_best_L1_tuned={st['gain_over_best_level1_tuned_f1']:+.4f})",
        flush=True,
    )
    if "submission" in summary:
        sub = summary["submission"]
        print(
            f"Exported validated submission: {sub['submission_path']} "
            f"({sub['rows']} rows) shares={sub['class_distribution']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
