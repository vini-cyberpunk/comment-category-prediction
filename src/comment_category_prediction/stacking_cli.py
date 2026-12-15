"""CLI entrypoints for classical and Grand Multimodal stacking with CSV submission export."""

from __future__ import annotations

import argparse
from pathlib import Path

from comment_category_prediction.stacking import run_classical_stacking, run_multimodal_stacking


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


def main_multimodal() -> None:
    """CLI entrypoint for Grand Multimodal Meta-Stacker (temp_blend + logreg_all hybrid)."""
    parser = argparse.ArgumentParser(
        description="Grand Multimodal Meta-Stacker combining DL + Classical models on locked 5-fold CV."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root path.")
    parser.add_argument(
        "--dl-models",
        type=str,
        default="auto",
        help="Comma-separated DL run keys under artifacts/dl/ or 'auto'.",
    )
    parser.add_argument(
        "--classical-models",
        type=str,
        default="auto",
        help="Comma-separated classical L1 model keys under artifacts/classical/ or 'auto'.",
    )
    parser.add_argument(
        "--export-submission",
        type=Path,
        default=None,
        help="Optional output CSV path for validated Kaggle submission (e.g. submissions/grand_ensemble.csv).",
    )
    parser.add_argument(
        "--raw-argmax-submission",
        action="store_true",
        help="Export raw argmax hybrid predictions (default behavior for calibrated multimodal stack).",
    )
    parser.add_argument(
        "--tuned-submission",
        action="store_true",
        help="Apply nested consensus multipliers instead of raw argmax when exporting submission.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    args = parser.parse_args()

    use_multipliers = bool(args.tuned_submission and not args.raw_argmax_submission)
    summary = run_multimodal_stacking(
        args.root,
        dl_models=args.dl_models,
        classical_models=args.classical_models,
        export_submission=args.export_submission,
        use_multipliers_for_submission=use_multipliers,
        seed=args.seed,
    )

    print(
        f"Grand Multimodal inputs | DL={summary['dl_models_included']} "
        f"| Classical={summary['classical_level1_models_included']}",
        flush=True,
    )
    for model_key, metrics in summary["input_model_metrics"].items():
        print(
            f"  IN  {model_key:22s} | raw_F1={metrics['raw_argmax']['macro_f1']:.4f} "
            f"| tuned_F1={metrics['nested_tuned']['macro_f1']:.4f} "
            f"| log_loss={metrics['raw_argmax']['log_loss']:.4f}",
            flush=True,
        )

    tb = summary["temp_blend"]
    lr = summary["logreg_all"]
    ge = summary["grand_ensemble"]
    print(
        f"  MM  {'temp_blend':22s} | raw_F1={tb['raw_argmax']['macro_f1']:.4f} "
        f"| tuned_F1={tb['nested_tuned']['macro_f1']:.4f} "
        f"| log_loss={tb['raw_argmax']['log_loss']:.4f}",
        flush=True,
    )
    print(
        f"  MM  {'logreg_all':22s} | raw_F1={lr['raw_argmax']['macro_f1']:.4f} "
        f"| tuned_F1={lr['nested_tuned']['macro_f1']:.4f} "
        f"| log_loss={lr['raw_argmax']['log_loss']:.4f}",
        flush=True,
    )
    print(
        f"  MM  {'grand_ensemble':22s} | raw_F1={ge['raw_argmax']['macro_f1']:.4f} "
        f"| tuned_F1={ge['nested_tuned']['macro_f1']:.4f} "
        f"| log_loss={ge['raw_argmax']['log_loss']:.4f} "
        f"(gain_vs_best_raw={ge['gain_over_best_input_raw_f1']:+.4f})",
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
