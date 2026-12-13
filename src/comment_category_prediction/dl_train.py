"""Leak-free, resumable 5-fold and 2xT4 DDP PyTorch multimodal training pipeline."""

from __future__ import annotations

import inspect
import json
import math
import os
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as fn
from numpy.typing import NDArray
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from comment_category_prediction.config import (
    TARGET_COLUMN,
    VALID_LABELS,
    DLPaths,
    ForensicsPaths,
)
from comment_category_prediction.cv import verify_cv_invariants
from comment_category_prediction.dl_models import (
    FoldTabularPreprocessor,
    MultimodalTextTabularClassifier,
    build_optimizer_param_groups,
    compute_multimodal_loss,
    format_multimodal_text,
)
from comment_category_prediction.features import extract_base_features
from comment_category_prediction.metrics import (
    evaluate_multiclass,
    nested_oof_multiplier_tuning,
    validate_probability_matrix,
)
from comment_category_prediction.schema import load_and_validate_raw_data
from comment_category_prediction.text_utils import compute_file_sha256


@dataclass(frozen=True)
class DistributedEnv:
    """Resolved single-process or torchrun DDP runtime state."""

    is_distributed: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    initialized_by_us: bool


def init_distributed_env() -> DistributedEnv:
    """Initialize DDP when launched via torchrun (WORLD_SIZE > 1), else single-device."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    has_cuda = torch.cuda.is_available()

    if world_size > 1:
        device = torch.device(f"cuda:{local_rank}") if has_cuda else torch.device("cpu")
        if has_cuda:
            torch.cuda.set_device(local_rank)
        initialized_by_us = False
        if not dist.is_initialized():
            backend = "nccl" if has_cuda else "gloo"
            dist.init_process_group(backend=backend)
            initialized_by_us = True
        return DistributedEnv(
            is_distributed=True,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            device=device,
            initialized_by_us=initialized_by_us,
        )

    device = torch.device("cuda:0") if has_cuda else torch.device("cpu")
    return DistributedEnv(
        is_distributed=False,
        rank=0,
        local_rank=0,
        world_size=1,
        device=device,
        initialized_by_us=False,
    )


def resolve_precision(
    requested: str,
    device: torch.device,
) -> tuple[str, torch.dtype | None, bool]:
    """Select precision mode, autocast dtype, and GradScaler flag safely by device capability."""
    if device.type != "cuda":
        return "fp32", None, False

    mode = requested.lower()
    if mode == "auto":
        major, _ = torch.cuda.get_device_capability(device)
        mode = "bf16" if major >= 8 else "fp16"

    if mode == "fp16":
        return "fp16", torch.float16, True
    if mode == "bf16":
        return "bf16", torch.bfloat16, False
    if mode == "fp32":
        return "fp32", None, False
    raise ValueError(f"Unsupported precision mode '{requested}'. Expected auto|fp16|bf16|fp32.")


def _make_grad_scaler(device: torch.device, *, enabled: bool) -> Any:
    params = inspect.signature(torch.amp.GradScaler.__init__).parameters
    if "device" in params:
        return torch.amp.GradScaler(device.type, enabled=enabled)
    return torch.amp.GradScaler(enabled=enabled)


class MultimodalCommentDataset(Dataset[dict[str, Any]]):
    """Dataset returning tokenized text, tabular arrays, exact row_pos, and optional label."""

    def __init__(
        self,
        input_ids: list[list[int]],
        num_feats: NDArray[np.float32],
        cat_feats: NDArray[np.int64],
        labels: NDArray[np.int64] | None = None,
    ) -> None:
        if len(input_ids) != len(num_feats) or len(input_ids) != len(cat_feats):
            raise ValueError("Mismatched row counts across tokenized text and tabular features.")
        if labels is not None and len(labels) != len(input_ids):
            raise ValueError("Mismatched row count between labels and features.")
        self.input_ids = input_ids
        self.num_feats = np.ascontiguousarray(num_feats, dtype=np.float32)
        self.cat_feats = np.ascontiguousarray(cat_feats, dtype=np.int64)
        self.labels = np.ascontiguousarray(labels, dtype=np.int64) if labels is not None else None

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "input_ids": self.input_ids[idx],
            "num_feats": self.num_feats[idx],
            "cat_feats": self.cat_feats[idx],
            "row_pos": idx,
        }
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


class DynamicPaddingCollator:
    """Dynamically pad input_ids up to batch max length (rounded cleanly when possible)."""

    def __init__(
        self,
        *,
        pad_token_id: int = 0,
        max_len: int = 256,
        pad_to_multiple_of: int = 8,
    ) -> None:
        self.pad_token_id = int(pad_token_id)
        self.max_len = max(1, int(max_len))
        self.pad_to_multiple_of = max(1, int(pad_to_multiple_of))

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        raw_seqs = [item["input_ids"][: self.max_len] for item in batch]
        longest = max((len(seq) for seq in raw_seqs), default=1)
        longest = max(1, longest)
        if self.pad_to_multiple_of > 1 and self.max_len >= self.pad_to_multiple_of:
            rem = longest % self.pad_to_multiple_of
            if rem != 0:
                longest = min(self.max_len, longest + (self.pad_to_multiple_of - rem))

        bsz = len(batch)
        input_ids = torch.full((bsz, longest), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, longest), dtype=torch.long)
        for i, seq in enumerate(raw_seqs):
            slen = len(seq)
            if slen > 0:
                input_ids[i, :slen] = torch.tensor(seq, dtype=torch.long)
                attention_mask[i, :slen] = 1

        num_arr = np.stack([item["num_feats"] for item in batch], axis=0)
        cat_arr = np.stack([item["cat_feats"] for item in batch], axis=0)
        pos_arr = np.array([item["row_pos"] for item in batch], dtype=np.int64)

        out: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "num_feats": torch.from_numpy(num_arr.astype(np.float32)),
            "cat_feats": torch.from_numpy(cat_arr.astype(np.int64)),
            "row_pos": torch.from_numpy(pos_arr),
        }
        if "labels" in batch[0]:
            lbl_arr = np.array([item["labels"] for item in batch], dtype=np.int64)
            out["labels"] = torch.from_numpy(lbl_arr)
        return out


def deduplicate_indexed_predictions(
    row_pos: NDArray[np.int64],
    probs: NDArray[np.float64],
    expected_len: int,
    *,
    n_classes: int = len(VALID_LABELS),
) -> NDArray[np.float64]:
    """Reassemble rank-gathered (row_pos, probs) while deduplicating DistributedSampler padding."""
    if len(row_pos) != len(probs):
        raise ValueError(f"row_pos length ({len(row_pos)}) != probs length ({len(probs)}).")

    out = np.zeros((expected_len, n_classes), dtype=np.float64)
    seen = np.zeros(expected_len, dtype=bool)
    pos_int = row_pos.astype(np.int64)

    for i in range(len(pos_int)):
        rp = int(pos_int[i])
        if rp < 0 or rp >= expected_len:
            raise ValueError(f"Out-of-bounds row_pos={rp} for expected_len={expected_len}.")
        if not seen[rp]:
            out[rp] = probs[i]
            seen[rp] = True

    if not seen.all():
        missing = int((~seen).sum())
        raise RuntimeError(f"Incomplete gathered predictions: {missing} of {expected_len} rows missing.")

    validate_probability_matrix(out, n_classes=n_classes)
    return out


def _predict_local_split(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    model.eval()
    pos_parts: list[NDArray[np.int64]] = []
    prob_parts: list[NDArray[np.float64]] = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            num_feats = batch["num_feats"].to(device, non_blocking=True)
            cat_feats = batch["cat_feats"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(input_ids, attention_mask, num_feats, cat_feats)
            probs = fn.softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float64)
            pos_parts.append(batch["row_pos"].numpy().astype(np.int64))
            prob_parts.append(probs)

    pos_arr = np.concatenate(pos_parts, axis=0) if pos_parts else np.zeros(0, dtype=np.int64)
    prob_arr = (
        np.concatenate(prob_parts, axis=0)
        if prob_parts
        else np.zeros((0, len(VALID_LABELS)), dtype=np.float64)
    )
    return pos_arr, prob_arr


def _gather_predictions(
    local_pos: NDArray[np.int64],
    local_probs: NDArray[np.float64],
    expected_len: int,
    env: DistributedEnv,
) -> NDArray[np.float64] | None:
    if not env.is_distributed:
        return deduplicate_indexed_predictions(local_pos, local_probs, expected_len)

    gathered: list[tuple[NDArray[np.int64], NDArray[np.float64]] | None] = [None] * env.world_size
    dist.all_gather_object(gathered, (local_pos, local_probs))
    if env.rank != 0:
        return None

    all_pos: list[NDArray[np.int64]] = []
    all_probs: list[NDArray[np.float64]] = []
    for item in gathered:
        if item is not None:
            p_arr, pr_arr = item
            all_pos.append(p_arr)
            all_probs.append(pr_arr)
    cat_pos = np.concatenate(all_pos, axis=0)
    cat_probs = np.concatenate(all_probs, axis=0)
    return deduplicate_indexed_predictions(cat_pos, cat_probs, expected_len)


def _tokenize_texts(tokenizer: Any, texts: list[str], *, max_len: int) -> list[list[int]]:
    if not texts:
        return []
    encoded = tokenizer(texts, truncation=True, max_length=max_len, padding=False)
    ids = encoded["input_ids"]
    return [[int(tok) for tok in seq] for seq in ids]


def _fold_ckpt_path(paths: DLPaths, run_name: str, fold_idx: int) -> Path:
    return paths.checkpoints_dir / run_name / f"fold_{fold_idx}.npz"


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


def _freeze_unused_pooler(model: MultimodalTextTabularClassifier) -> None:
    pooler = getattr(model.backbone, "pooler", None)
    if isinstance(pooler, nn.Module):
        for p in pooler.parameters():
            p.requires_grad = False


def train_dl_fold(
    *,
    fold_idx: int,
    val_idx: NDArray[np.int64],
    base_train: pd.DataFrame,
    base_val: pd.DataFrame,
    base_test: pd.DataFrame,
    tr_ids: list[list[int]],
    va_ids: list[list[int]],
    te_ids: list[list[int]],
    y_train: NDArray[np.int64],
    y_val: NDArray[np.int64],
    groups_train: NDArray[Any],
    pad_token_id: int,
    backbone: str | Callable[[], nn.Module],
    checkpoint_dir: Path,
    env: DistributedEnv,
    epochs: int = 3,
    batch_size: int = 16,
    grad_accum: int = 2,
    max_len: int = 256,
    eval_per_epoch: int = 2,
    backbone_lr: float = 2e-5,
    head_lr: float = 3e-4,
    llrd: float = 0.95,
    rdrop_alpha: float = 0.0,
    logit_adj_tau: float = 0.0,
    precision: str = "auto",
    attn_impl: str = "auto",
    seed: int = 42,
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, dict[str, Any]]:
    """Train one CV fold (single process or DDP) and return Rank-0 (val_probs, test_probs, meta)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed + fold_idx)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + fold_idx)

    prep = FoldTabularPreprocessor(smoothing_m=20.0, random_state=seed + fold_idx)
    tab_tr = prep.fit_transform(base_train, y_train, groups_train)
    tab_va = prep.transform(base_val)
    tab_te = prep.transform(base_test)

    train_ds = MultimodalCommentDataset(tr_ids, tab_tr.numeric, tab_tr.categorical, labels=y_train)
    val_ds = MultimodalCommentDataset(va_ids, tab_va.numeric, tab_va.categorical, labels=y_val)
    test_ds = MultimodalCommentDataset(te_ids, tab_te.numeric, tab_te.categorical, labels=None)

    collator = DynamicPaddingCollator(pad_token_id=pad_token_id, max_len=max_len)
    num_workers = 2 if (env.device.type == "cuda" and len(train_ds) >= 1000) else 0
    pin_mem = env.device.type == "cuda"

    tr_sampler: DistributedSampler[dict[str, Any]] | None = None
    va_sampler: DistributedSampler[dict[str, Any]] | None = None
    te_sampler: DistributedSampler[dict[str, Any]] | None = None
    if env.is_distributed:
        tr_sampler = DistributedSampler(
            train_ds,
            num_replicas=env.world_size,
            rank=env.rank,
            shuffle=True,
            seed=seed + fold_idx,
        )
        va_sampler = DistributedSampler(
            val_ds,
            num_replicas=env.world_size,
            rank=env.rank,
            shuffle=False,
            drop_last=False,
        )
        te_sampler = DistributedSampler(
            test_ds,
            num_replicas=env.world_size,
            rank=env.rank,
            shuffle=False,
            drop_last=False,
        )

    train_loader: DataLoader[dict[str, Any]] = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(tr_sampler is None),
        sampler=tr_sampler,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    val_loader: DataLoader[dict[str, Any]] = DataLoader(
        val_ds,
        batch_size=max(1, batch_size * 2),
        shuffle=False,
        sampler=va_sampler,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    test_loader: DataLoader[dict[str, Any]] = DataLoader(
        test_ds,
        batch_size=max(1, batch_size * 2),
        shuffle=False,
        sampler=te_sampler,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    resolved_backbone: str | nn.Module = backbone if isinstance(backbone, str) else backbone()
    raw_model = MultimodalTextTabularClassifier(
        resolved_backbone,
        n_num_features=prep.n_num_features,
        cat_vocab_sizes=prep.cat_vocab_sizes,
        attn_impl=attn_impl,
    )
    _freeze_unused_pooler(raw_model)
    raw_model.to(env.device)

    train_model: nn.Module = raw_model
    if env.is_distributed:
        device_ids = [env.local_rank] if env.device.type == "cuda" else None
        train_model = DistributedDataParallel(
            raw_model,
            device_ids=device_ids,
            find_unused_parameters=True,
        )

    prec_name, amp_dtype, use_scaler = resolve_precision(precision, env.device)
    scaler = _make_grad_scaler(env.device, enabled=use_scaler)

    param_groups = build_optimizer_param_groups(
        raw_model,
        backbone_lr=backbone_lr,
        head_lr=head_lr,
        llrd=llrd,
    )
    optimizer = torch.optim.AdamW(param_groups)

    eff_accum_cfg = max(1, int(grad_accum))
    n_batches = max(1, len(train_loader))
    steps_per_epoch = math.ceil(n_batches / eff_accum_cfg)
    total_steps = max(1, steps_per_epoch * max(1, epochs))
    warmup_steps = max(1, round(0.06 * total_steps)) if total_steps >= 20 else max(0, total_steps // 10)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    counts = np.bincount(y_train, minlength=len(VALID_LABELS)).astype(np.float64)
    priors_np = np.maximum(counts, 1.0) / float(counts.sum())
    class_priors = torch.tensor(priors_np, dtype=torch.float32, device=env.device)

    eff_evals = max(1, int(eval_per_epoch))
    eval_points = {max(1, round(n_batches * i / eff_evals)) for i in range(1, eff_evals + 1)}

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_weights_path = checkpoint_dir / f"tmp_fold_{fold_idx}_best.pt"

    best_f1 = -1.0
    best_loss = float("inf")
    best_val_probs: NDArray[np.float64] | None = None
    best_epoch = 0.0
    best_step = 0
    global_step = 0

    for epoch_idx in range(epochs):
        if tr_sampler is not None:
            tr_sampler.set_epoch(epoch_idx)
        train_model.train()
        optimizer.zero_grad(set_to_none=True)

        for batch_i, batch in enumerate(train_loader):
            window_start = (batch_i // eff_accum_cfg) * eff_accum_cfg
            window_end = min(n_batches, window_start + eff_accum_cfg)
            cur_window_len = max(1, window_end - window_start)
            is_step_batch = (batch_i + 1) == window_end

            input_ids = batch["input_ids"].to(env.device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(env.device, non_blocking=True)
            num_feats = batch["num_feats"].to(env.device, non_blocking=True)
            cat_feats = batch["cat_feats"].to(env.device, non_blocking=True)
            labels = batch["labels"].to(env.device, non_blocking=True)

            sync_ctx: Any = (
                train_model.no_sync()  # type: ignore[operator]
                if (env.is_distributed and not is_step_batch)
                else nullcontext()
            )
            with sync_ctx:
                with torch.amp.autocast(
                    device_type=env.device.type,
                    dtype=amp_dtype,
                    enabled=amp_dtype is not None,
                ):
                    logits1 = train_model(input_ids, attention_mask, num_feats, cat_feats)
                    logits2 = (
                        train_model(input_ids, attention_mask, num_feats, cat_feats)
                        if rdrop_alpha > 0.0
                        else None
                    )
                    loss = compute_multimodal_loss(
                        logits1,
                        labels,
                        class_priors=class_priors,
                        logit_adj_tau=logit_adj_tau,
                        logits_second=logits2,
                        rdrop_alpha=rdrop_alpha,
                    ) / float(cur_window_len)

                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    cast(Any, loss).backward()

            if is_step_batch:
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            if (batch_i + 1) in eval_points:
                loc_pos, loc_probs = _predict_local_split(
                    train_model,
                    val_loader,
                    device=env.device,
                    amp_dtype=amp_dtype,
                )
                val_probs = _gather_predictions(loc_pos, loc_probs, len(val_ds), env)
                if env.rank == 0 and val_probs is not None:
                    metrics = evaluate_multiclass(y_val, val_probs)
                    cur_f1 = float(metrics["macro_f1"])
                    cur_loss = float(metrics["log_loss"])
                    cur_ep = round(epoch_idx + (batch_i + 1) / float(n_batches), 3)
                    improved = (cur_f1 > best_f1 + 1e-7) or (
                        abs(cur_f1 - best_f1) <= 1e-7 and cur_loss < best_loss
                    )
                    if improved:
                        best_f1 = cur_f1
                        best_loss = cur_loss
                        best_val_probs = val_probs.copy()
                        best_epoch = cur_ep
                        best_step = global_step
                        torch.save(raw_model.state_dict(), best_weights_path)
                    print(
                        f"[dl] fold={fold_idx} ep={cur_ep:.2f} step={global_step} "
                        f"val_macro_f1={cur_f1:.4f} val_loss={cur_loss:.4f} "
                        f"best_f1={best_f1:.4f}",
                        flush=True,
                    )
                train_model.train()

    if env.is_distributed:
        dist.barrier()

    state = torch.load(best_weights_path, map_location=env.device, weights_only=True)
    raw_model.load_state_dict(state)

    loc_te_pos, loc_te_probs = _predict_local_split(
        train_model,
        test_loader,
        device=env.device,
        amp_dtype=amp_dtype,
    )
    test_probs = _gather_predictions(loc_te_pos, loc_te_probs, len(test_ds), env)

    if env.is_distributed:
        dist.barrier()
    if env.rank == 0 and best_weights_path.exists():
        best_weights_path.unlink()

    meta: dict[str, Any] = {
        "fit_seconds": round(float(time.perf_counter() - t0), 2),
        "best_macro_f1": round(best_f1, 6),
        "best_log_loss": round(best_loss, 6),
        "best_epoch": best_epoch,
        "best_step": best_step,
        "precision": prec_name,
        "world_size": env.world_size,
        "n_val": len(val_idx),
    }
    return best_val_probs, test_probs, meta


def _assemble_dl_summary(
    paths: DLPaths,
    run_name: str,
    backbone: str,
    y: NDArray[np.int64],
    folds: NDArray[np.int64],
    n_splits: int,
    n_test: int,
    perturbed_mask: NDArray[np.bool_],
    manifest_sha: str,
    hparams: dict[str, Any],
    *,
    seed: int,
) -> dict[str, Any] | None:
    ckpt_paths = [_fold_ckpt_path(paths, run_name, k) for k in range(n_splits)]
    if not all(p.exists() for p in ckpt_paths):
        return None

    n_train = len(y)
    n_classes = len(VALID_LABELS)
    oof_probs = np.zeros((n_train, n_classes), dtype=np.float64)
    test_probs = np.zeros((n_test, n_classes), dtype=np.float64)
    seen_mask = np.zeros(n_train, dtype=bool)
    fold_metas: dict[str, dict[str, Any]] = {}

    for k, ckpt_p in enumerate(ckpt_paths):
        data = np.load(ckpt_p, allow_pickle=False)
        v_idx = data["val_idx"].astype(np.int64)
        v_probs = data["val_probs"].astype(np.float64)
        t_probs = data["test_probs"].astype(np.float64)
        if seen_mask[v_idx].any():
            raise ValueError(f"Overlapping validation indices in DL run '{run_name}' fold {k}.")
        seen_mask[v_idx] = True
        oof_probs[v_idx] = v_probs
        test_probs += t_probs / float(n_splits)
        fold_metas[str(k)] = json.loads(str(data["meta_json"].item()))

    if not seen_mask.all():
        missing = int((~seen_mask).sum())
        raise ValueError(f"Incomplete OOF coverage for '{run_name}': {missing} rows missing.")

    validate_probability_matrix(oof_probs, n_classes=n_classes)
    validate_probability_matrix(test_probs, n_classes=n_classes)

    paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    oof_path = paths.artifacts_dir / f"{run_name}_oof.npy"
    test_path = paths.artifacts_dir / f"{run_name}_test.npy"
    np.save(oof_path, oof_probs)
    np.save(test_path, test_probs)

    tuning = nested_oof_multiplier_tuning(y, oof_probs, folds, test_probs=test_probs, seed=seed)
    tuned_preds = np.asarray(tuning["tuned_oof_preds"], dtype=np.int64)

    clean_mask = ~perturbed_mask
    slice_eval: dict[str, dict[str, Any]] = {}
    for sname, smask in (("clean", clean_mask), ("perturbed", perturbed_mask)):
        if smask.any():
            raw_m = evaluate_multiclass(y[smask], oof_probs[smask])
            tuned_m = evaluate_multiclass(y[smask], oof_probs[smask], y_pred_override=tuned_preds[smask])
            slice_eval[sname] = {
                "n_rows": int(smask.sum()),
                "raw_macro_f1": raw_m["macro_f1"],
                "tuned_macro_f1": tuned_m["macro_f1"],
                "log_loss": raw_m["log_loss"],
            }

    summary: dict[str, Any] = {
        "cv_manifest_sha256": manifest_sha,
        "run_name": run_name,
        "backbone": backbone,
        "n_train": n_train,
        "n_test": n_test,
        "n_splits": n_splits,
        "hyperparameters": hparams,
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

    summary_path = paths.artifacts_dir / f"{run_name}_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    return summary


def run_dl_pipeline(
    root: Path | str | None = None,
    *,
    backbone: str = "dmis-lab/UltraBERT-150M",
    run_name: str = "ultrabert_150m_mm",
    folds_arg: str = "0,1,2,3,4",
    epochs: int = 3,
    batch_size: int = 16,
    grad_accum: int = 2,
    max_len: int = 256,
    eval_per_epoch: int = 2,
    backbone_lr: float = 2e-5,
    head_lr: float = 3e-4,
    llrd: float = 0.95,
    rdrop_alpha: float = 0.0,
    logit_adj_tau: float = 0.0,
    precision: str = "auto",
    attn_impl: str = "auto",
    overwrite: bool = False,
    seed: int = 42,
    tokenizer_override: Any = None,
    backbone_factory: Callable[[], nn.Module] | None = None,
) -> dict[str, Any] | None:
    """Execute resumable 5-fold (or subset) multimodal DL training and assemble OOF/test."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    env = init_distributed_env()

    try:
        paths = DLPaths.from_root(root)
        f_paths = ForensicsPaths.from_root(paths.root)

        with paths.manifest_path.open("r", encoding="utf-8") as fh:
            manifest = json.load(fh)

        actual_sha = compute_file_sha256(paths.folds_path)
        expected_sha = manifest["checksums_sha256"]["train_folds_parquet"]
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Locked CV checksum mismatch: expected {expected_sha}, got {actual_sha}."
            )

        train_df, test_df, _, _ = load_and_validate_raw_data(f_paths)
        folds_df = pd.read_parquet(paths.folds_path)
        n_splits = int(manifest["n_splits"])
        verify_cv_invariants(folds_df, train_df, n_splits=n_splits)

        selected_folds = sorted({int(t.strip()) for t in folds_arg.split(",") if t.strip()})
        if not selected_folds or any(f < 0 or f >= n_splits for f in selected_folds):
            raise ValueError(f"Invalid folds '{folds_arg}'; expected subset of 0..{n_splits - 1}.")

        ordered_folds = folds_df.sort_values("row_id").reset_index(drop=True)
        folds = ordered_folds["fold"].to_numpy(dtype=np.int64)
        groups = ordered_folds["canonical_comment_hash"].to_numpy()
        y = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)

        base_train_all = extract_base_features(train_df)
        base_test_all = extract_base_features(test_df)

        tokenizer = (
            tokenizer_override
            if tokenizer_override is not None
            else AutoTokenizer.from_pretrained(backbone, trust_remote_code=True)
        )
        raw_pad = getattr(tokenizer, "pad_token_id", None)
        if raw_pad is None:
            raw_pad = getattr(tokenizer, "eos_token_id", 0)
        pad_token_id = int(raw_pad if raw_pad is not None else 0)

        train_texts = format_multimodal_text(train_df)
        test_texts = format_multimodal_text(test_df)
        all_tr_ids = _tokenize_texts(tokenizer, train_texts, max_len=max_len)
        te_ids = _tokenize_texts(tokenizer, test_texts, max_len=max_len)

        backbone_source: str | Callable[[], nn.Module] = (
            backbone_factory if backbone_factory is not None else backbone
        )

        if env.rank == 0:
            print(
                f"[dl] run={run_name} backbone={backbone} world_size={env.world_size} "
                f"device={env.device} folds={selected_folds} max_len={max_len}",
                flush=True,
            )

        for fold_idx in selected_folds:
            ckpt_p = _fold_ckpt_path(paths, run_name, fold_idx)
            skip_fold = ckpt_p.exists() and not overwrite
            if env.is_distributed:
                flag = torch.tensor([1 if skip_fold else 0], dtype=torch.int64, device=env.device)
                dist.broadcast(flag, src=0)
                skip_fold = bool(int(flag.item()))

            if skip_fold:
                if env.rank == 0:
                    print(f"[dl] fold={fold_idx} skipped (cached)", flush=True)
                continue

            tr_mask = folds != fold_idx
            va_mask = folds == fold_idx
            tr_idx = np.flatnonzero(tr_mask)
            va_idx = np.flatnonzero(va_mask).astype(np.int64)

            val_probs, test_probs, meta = train_dl_fold(
                fold_idx=fold_idx,
                val_idx=va_idx,
                base_train=base_train_all.loc[tr_mask],
                base_val=base_train_all.loc[va_mask],
                base_test=base_test_all,
                tr_ids=[all_tr_ids[int(i)] for i in tr_idx],
                va_ids=[all_tr_ids[int(i)] for i in va_idx],
                te_ids=te_ids,
                y_train=y[tr_mask],
                y_val=y[va_mask],
                groups_train=groups[tr_mask],
                pad_token_id=pad_token_id,
                backbone=backbone_source,
                checkpoint_dir=paths.checkpoints_dir / run_name,
                env=env,
                epochs=epochs,
                batch_size=batch_size,
                grad_accum=grad_accum,
                max_len=max_len,
                eval_per_epoch=eval_per_epoch,
                backbone_lr=backbone_lr,
                head_lr=head_lr,
                llrd=llrd,
                rdrop_alpha=rdrop_alpha,
                logit_adj_tau=logit_adj_tau,
                precision=precision,
                attn_impl=attn_impl,
                seed=seed,
            )

            if env.rank == 0 and val_probs is not None and test_probs is not None:
                _save_fold_checkpoint(ckpt_p, va_idx, val_probs, test_probs, meta)
                print(
                    f"[dl] saved {ckpt_p} | best_f1={meta['best_macro_f1']:.4f} "
                    f"best_loss={meta['best_log_loss']:.4f} ({meta['fit_seconds']:.1f}s)",
                    flush=True,
                )
            if env.is_distributed:
                dist.barrier()

        if env.rank != 0:
            return None

        perturbed_mask = (
            (base_train_all["double_dot_count"] > 0)
            | (base_train_all["double_comma_count"] > 0)
            | (base_train_all["vowelless_2_6_count"] > 0)
        ).to_numpy(dtype=bool)

        hparams = {
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "world_size": env.world_size,
            "max_len": max_len,
            "eval_per_epoch": eval_per_epoch,
            "backbone_lr": backbone_lr,
            "head_lr": head_lr,
            "llrd": llrd,
            "rdrop_alpha": rdrop_alpha,
            "logit_adj_tau": logit_adj_tau,
            "precision": precision,
            "attn_impl": attn_impl,
            "seed": seed,
        }
        return _assemble_dl_summary(
            paths,
            run_name,
            backbone,
            y,
            folds,
            n_splits,
            len(test_df),
            perturbed_mask,
            expected_sha,
            hparams,
            seed=seed,
        )
    finally:
        if env.initialized_by_us and dist.is_initialized():
            dist.destroy_process_group()
