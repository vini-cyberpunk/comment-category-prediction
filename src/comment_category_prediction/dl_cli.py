"""Resumable CLI entrypoint for single-GPU and 2xT4 DDP multimodal Deep Learning training."""

from __future__ import annotations

import argparse
from pathlib import Path

from comment_category_prediction.dl_train import run_dl_pipeline


def main() -> None:
    """CLI entrypoint for multimodal text + tabular Deep Learning training."""
    parser = argparse.ArgumentParser(
        description="Resumable 5-fold and DDP multimodal Transformer + Tabular trainer."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root path.")
    parser.add_argument(
        "--backbone",
        type=str,
        default="dmis-lab/UltraBERT-150M",
        help="HuggingFace model identifier or local path.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="ultrabert_150m_mm",
        help="Run identifier for checkpoints and summary artifacts under artifacts/dl/.",
    )
    parser.add_argument(
        "--folds",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated CV fold indices to run (e.g. 0,1,2,3,4).",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs per fold.")
    parser.add_argument("--batch-size", type=int, default=16, help="Per-GPU training batch size.")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps.")
    parser.add_argument("--max-len", type=int, default=256, help="Maximum sequence length.")
    parser.add_argument(
        "--truncation-mode",
        choices=("head_tail", "right"),
        default="head_tail",
        help="Token truncation strategy when length exceeds --max-len (default: head_tail).",
    )
    parser.add_argument(
        "--eval-per-epoch",
        type=int,
        default=2,
        help="Number of validation evaluations evenly spaced within each epoch.",
    )
    parser.add_argument("--backbone-lr", type=float, default=2e-5, help="Top transformer layer LR.")
    parser.add_argument("--head-lr", type=float, default=3e-4, help="Tabular + fusion head LR.")
    parser.add_argument("--llrd", type=float, default=0.95, help="Layer-wise LR decay factor.")
    parser.add_argument(
        "--rdrop-alpha",
        type=float,
        default=0.0,
        help="Symmetric KL R-Drop weight (0.0 disables doubled-batch pass).",
    )
    parser.add_argument(
        "--logit-adj-tau",
        type=float,
        default=0.0,
        help="Menon et al. Logit-Adjusted CE temperature (0.0 uses standard unweighted CE).",
    )
    parser.add_argument(
        "--precision",
        choices=("auto", "fp16", "bf16", "fp32"),
        default="auto",
        help="Mixed-precision mode (auto -> fp16 on T4/sm<80, bf16 on Ampere+, fp32 on CPU).",
    )
    parser.add_argument(
        "--attn-impl",
        type=str,
        default="auto",
        help="Optional HuggingFace attn_implementation override (auto|sdpa|eager|flash_attention_2).",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable non-reentrant gradient checkpointing on the backbone to fit 355M-380M models on 15GB T4.",
    )
    parser.add_argument(
        "--ddp-find-unused",
        action="store_true",
        help="Opt-in DDP find_unused_parameters=True escape hatch if remote backbones have unused weights.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Pre-flight smoke test: stop after N optimizer steps and skip writing fold checkpoints.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run folds even if checkpoint .npz files already exist.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    args = parser.parse_args()

    summary = run_dl_pipeline(
        args.root,
        backbone=args.backbone,
        run_name=args.run_name,
        folds_arg=args.folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_len=args.max_len,
        truncation_mode=args.truncation_mode,
        eval_per_epoch=args.eval_per_epoch,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        llrd=args.llrd,
        rdrop_alpha=args.rdrop_alpha,
        logit_adj_tau=args.logit_adj_tau,
        precision=args.precision,
        attn_impl=args.attn_impl,
        gradient_checkpointing=args.gradient_checkpointing,
        ddp_find_unused=args.ddp_find_unused,
        max_steps=args.max_steps,
        overwrite=args.overwrite,
        seed=args.seed,
    )

    if summary is not None:
        raw = summary["raw_argmax"]
        tuned = summary["nested_tuned"]
        print(
            f"[dl] completed {summary['run_name']} | raw_F1={raw['macro_f1']:.4f} "
            f"| tuned_F1={tuned['macro_f1']:.4f} | log_loss={raw['log_loss']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
