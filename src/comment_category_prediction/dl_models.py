"""Fold-safe multimodal text + tabular PyTorch architecture, LLRD, and losses."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as fn
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler
from transformers import AutoConfig, AutoModel

from comment_category_prediction.config import VALID_LABELS
from comment_category_prediction.features import (
    BASE_CATEGORICAL_COLUMNS,
    BASE_NUMERIC_COLUMNS,
    SmoothedOOFTargetEncoder,
)

_EMPTY_META_TAGS = frozenset({"", "none", "<missing>", "nan"})
_LAYER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\.encoder\.layer\.(\d+)\."),
    re.compile(r"\.encoder\.layers\.(\d+)\."),
    re.compile(r"\.model\.layers\.(\d+)\."),
    re.compile(r"\.transformer\.layer\.(\d+)\."),
    re.compile(r"\.transformer\.layers\.(\d+)\."),
    re.compile(r"\.transformer_encoder\.(\d+)\."),
    re.compile(r"(?:^|\.)layers\.(\d+)\."),
)
_NO_DECAY_KEYWORDS = ("layernorm", "layer_norm", "rmsnorm", "rms_norm")


def format_multimodal_text(df: pd.DataFrame) -> list[str]:
    """Format regime-conditioned metadata prefix and raw comment without touching labels."""
    if1_vals = df["if_1"].to_numpy(dtype=np.int64)
    if2_vals = df["if_2"].to_numpy(dtype=np.int64)
    post_vals = df["post_id"].to_numpy(dtype=np.int64)
    up_vals = df["upvote"].to_numpy(dtype=np.int64)
    down_vals = df["downvote"].to_numpy(dtype=np.int64)
    dis_vals = df["disability"].fillna(False).to_numpy(dtype=bool)

    race_list = df["race"].tolist()
    rel_list = df["religion"].tolist()
    gen_list = df["gender"].tolist()
    comm_list = df["comment"].fillna("").astype(str).tolist()

    formatted: list[str] = []
    for idx in range(len(df)):
        tags: list[str] = []
        for col_name, raw_val in (
            ("race", race_list[idx]),
            ("religion", rel_list[idx]),
            ("gender", gen_list[idx]),
        ):
            if raw_val is not None and not (isinstance(raw_val, float) and math.isnan(raw_val)):
                s_val = str(raw_val).strip()
                if s_val.lower() not in _EMPTY_META_TAGS:
                    tags.append(f"{col_name}:{s_val}")
        if dis_vals[idx]:
            tags.append("disability")

        id_summary = ",".join(tags) if tags else "none"
        formatted.append(
            f"[META] if1={int(if1_vals[idx])} if2={int(if2_vals[idx])} "
            f"post={int(post_vals[idx])} id={id_summary} "
            f"votes=+{int(up_vals[idx])}/-{int(down_vals[idx])} [TEXT] {comm_list[idx]}"
        )
    return formatted


@dataclass
class EncodedTabularSplit:
    """Fold-safe scaled numeric array and <UNK>-guarded categorical ID matrix."""

    numeric: NDArray[np.float32]
    categorical: NDArray[np.int64]


class FoldTabularPreprocessor:
    """Fit OOF target encoding, standardization, and categorical vocabularies on train fold only."""

    def __init__(self, *, smoothing_m: float = 20.0, random_state: int = 42) -> None:
        self.smoothing_m = smoothing_m
        self.random_state = random_state
        self.target_encoder = SmoothedOOFTargetEncoder(
            smoothing_m=smoothing_m,
            random_state=random_state,
        )
        self.scaler = StandardScaler()
        self.numeric_cols: tuple[str, ...] = BASE_NUMERIC_COLUMNS
        self.categorical_cols: tuple[str, ...] = BASE_CATEGORICAL_COLUMNS
        self.cat_vocabs: dict[str, dict[str, int]] = {}
        self.cat_vocab_sizes: list[int] = []
        self.n_num_features: int = 0
        self._fitted: bool = False

    def fit_transform(
        self,
        base_train: pd.DataFrame,
        y_train: NDArray[np.int64],
        groups_train: NDArray[Any],
    ) -> EncodedTabularSplit:
        """Fit OOF target encoder, StandardScaler, and categorical maps strictly on train fold."""
        te_tr = self.target_encoder.fit_transform(base_train, y_train, groups_train)
        raw_num = np.hstack(
            [
                base_train[list(self.numeric_cols)].to_numpy(dtype=np.float32),
                te_tr.to_numpy(dtype=np.float32),
            ]
        )
        scaled = self.scaler.fit_transform(raw_num)
        clean_num = np.clip(
            np.nan_to_num(scaled, nan=0.0, posinf=10.0, neginf=-10.0),
            -10.0,
            10.0,
        ).astype(np.float32)

        self.cat_vocabs = {}
        self.cat_vocab_sizes = []
        cat_arrays: list[NDArray[np.int64]] = []
        for col in self.categorical_cols:
            vals = sorted(base_train[col].astype(str).unique().tolist())
            mapping = {v: i + 1 for i, v in enumerate(vals)}
            self.cat_vocabs[col] = mapping
            self.cat_vocab_sizes.append(len(mapping) + 1)  # 0 reserved for <UNK>
            mapped = np.fromiter(
                (mapping.get(str(v), 0) for v in base_train[col].tolist()),
                dtype=np.int64,
                count=len(base_train),
            )
            cat_arrays.append(mapped)

        self.n_num_features = int(clean_num.shape[1])
        self._fitted = True
        cat_mat = np.column_stack(cat_arrays) if cat_arrays else np.zeros((len(base_train), 0), dtype=np.int64)
        return EncodedTabularSplit(numeric=clean_num, categorical=cat_mat)

    def transform(self, base_df: pd.DataFrame) -> EncodedTabularSplit:
        """Transform validation, test, or inference rows with training-fold statistics only."""
        if not self._fitted:
            raise RuntimeError("FoldTabularPreprocessor must be fit before calling transform().")

        te_df = self.target_encoder.transform(base_df)
        raw_num = np.hstack(
            [
                base_df[list(self.numeric_cols)].to_numpy(dtype=np.float32),
                te_df.to_numpy(dtype=np.float32),
            ]
        )
        scaled = self.scaler.transform(raw_num)
        clean_num = np.clip(
            np.nan_to_num(scaled, nan=0.0, posinf=10.0, neginf=-10.0),
            -10.0,
            10.0,
        ).astype(np.float32)

        cat_arrays: list[NDArray[np.int64]] = []
        for col in self.categorical_cols:
            mapping = self.cat_vocabs[col]
            mapped = np.fromiter(
                (mapping.get(str(v), 0) for v in base_df[col].tolist()),
                dtype=np.int64,
                count=len(base_df),
            )
            cat_arrays.append(mapped)

        cat_mat = np.column_stack(cat_arrays) if cat_arrays else np.zeros((len(base_df), 0), dtype=np.int64)
        return EncodedTabularSplit(numeric=clean_num, categorical=cat_mat)


class WeightedLastKLayerPooling(nn.Module):
    """Softmax-weighted mixture of the last k Transformer hidden states."""

    def __init__(self, k: int = 4) -> None:
        super().__init__()
        self.k = max(1, k)
        self.layer_logits = nn.Parameter(torch.zeros(self.k))

    def forward(self, hidden_states: tuple[torch.Tensor, ...]) -> torch.Tensor:
        # HuggingFace hidden_states includes embedding output at index 0 followed by layer outputs.
        layers = hidden_states[1:] if len(hidden_states) > 1 else hidden_states
        eff_k = min(self.k, len(layers))
        selected = torch.stack(layers[-eff_k:], dim=0)  # (eff_k, B, L, D)
        weights = torch.softmax(self.layer_logits[-eff_k:].float(), dim=0).to(dtype=selected.dtype)
        return (selected * weights.view(eff_k, 1, 1, 1)).sum(dim=0)


class PLRNumericalEmbedding(nn.Module):
    """Periodic-Linear-ReLU/SiLU embeddings for continuous scalar features (Gorishniy et al.)."""

    def __init__(
        self,
        n_features: int,
        *,
        n_frequencies: int = 8,
        d_token: int = 8,
        sigma: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.n_frequencies = n_frequencies
        self.d_token = d_token

        self.freqs = nn.Parameter(torch.randn(n_features, n_frequencies) * sigma)
        self.weight = nn.Parameter(torch.empty(n_features, 2 * n_frequencies, d_token))
        self.bias = nn.Parameter(torch.zeros(n_features, d_token))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.act = nn.SiLU()

    @property
    def output_dim(self) -> int:
        """Total flattened embedding dimension across all numerical features."""
        return self.n_features * self.d_token

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float()
            angles = 2.0 * math.pi * x_fp32.unsqueeze(-1) * self.freqs.float().unsqueeze(0)
            periodic = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
            projected = torch.einsum("bnf,nfd->bnd", periodic, self.weight.float()) + self.bias.float().unsqueeze(0)
            out = self.act(projected)
        return cast(torch.Tensor, out.reshape(x.shape[0], -1))


class _GatedResidualBlock(nn.Module):
    """Two-step Gated Residual Network block with GLU gating and LayerNorm."""

    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, 2 * dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.drop(self.act(self.fc1(x)))
        gated = fn.glu(self.fc2(h), dim=-1)
        return cast(torch.Tensor, self.norm(residual + gated))


class GatedTabularEncoder(nn.Module):
    """PLR numeric embeddings + learned categorical embeddings encoded via 2-layer GRN."""

    def __init__(
        self,
        n_num_features: int,
        cat_vocab_sizes: list[int],
        *,
        tab_dim: int = 256,
        cat_emb_dim: int = 16,
        plr_frequencies: int = 8,
        plr_d_token: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.plr = PLRNumericalEmbedding(
            n_num_features,
            n_frequencies=plr_frequencies,
            d_token=plr_d_token,
        )
        self.cat_embeddings = nn.ModuleList(
            [nn.Embedding(max(2, v_size), cat_emb_dim) for v_size in cat_vocab_sizes]
        )
        with torch.no_grad():
            for emb in self.cat_embeddings:
                assert isinstance(emb, nn.Embedding)
                emb.weight[0].zero_()
        in_dim = self.plr.output_dim + len(cat_vocab_sizes) * cat_emb_dim
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, tab_dim),
            nn.SiLU(),
            nn.LayerNorm(tab_dim),
        )
        self.grn1 = _GatedResidualBlock(tab_dim, dropout=dropout)
        self.grn2 = _GatedResidualBlock(tab_dim, dropout=dropout)

    def forward(self, num_x: torch.Tensor, cat_x: torch.Tensor) -> torch.Tensor:
        num_emb = self.plr(num_x)
        cat_parts = [emb(cat_x[:, idx]) for idx, emb in enumerate(self.cat_embeddings)]
        combined = torch.cat([num_emb, *cat_parts], dim=-1) if cat_parts else num_emb
        h = self.input_proj(combined)
        return cast(torch.Tensor, self.grn2(self.grn1(h)))


class TabularGuidedCrossAttentionPooling(nn.Module):
    """Multi-head cross-attention where tabular embedding queries token hidden states H."""

    def __init__(
        self,
        text_dim: int,
        tab_dim: int = 256,
        *,
        attn_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if attn_dim % num_heads != 0:
            raise ValueError(f"attn_dim ({attn_dim}) must be divisible by num_heads ({num_heads}).")
        self.attn_dim = attn_dim
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads

        self.q_proj = nn.Linear(tab_dim, attn_dim)
        self.k_proj = nn.Linear(text_dim, attn_dim)
        self.v_proj = nn.Linear(text_dim, attn_dim)
        self.out_proj = nn.Linear(attn_dim, attn_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(attn_dim)

    def forward(
        self,
        tab_emb: torch.Tensor,
        token_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = token_states.shape
        q = self.q_proj(tab_emb).view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(token_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(token_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        with torch.amp.autocast(device_type=token_states.device.type, enabled=False):
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            pad_mask = (attention_mask == 0).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
            scores = scores.masked_fill(pad_mask, -1e4)
            weights = self.attn_drop(torch.softmax(scores, dim=-1))
            attended = torch.matmul(weights, v.float())

        merged = attended.transpose(1, 2).contiguous().view(bsz, self.attn_dim)
        return cast(torch.Tensor, self.norm(self.out_proj(merged)))


def load_hf_backbone(
    backbone_name: str,
    *,
    attn_impl: str = "auto",
) -> tuple[nn.Module, int]:
    """Load a HuggingFace AutoModel backbone with hidden states enabled."""
    cfg = AutoConfig.from_pretrained(backbone_name, trust_remote_code=True)
    cfg.output_hidden_states = True

    kwargs: dict[str, Any] = {
        "config": cfg,
        "trust_remote_code": True,
    }
    if attn_impl != "auto":
        kwargs["attn_implementation"] = attn_impl
    try:
        model = AutoModel.from_pretrained(backbone_name, **kwargs)
    except (TypeError, ValueError):
        if attn_impl != "auto":
            kwargs.pop("attn_implementation", None)
            model = AutoModel.from_pretrained(backbone_name, **kwargs)
        else:
            raise

    model = model.float()
    hidden_size = int(getattr(model.config, "hidden_size", getattr(cfg, "hidden_size", 768)))
    return model, hidden_size


class MultimodalTextTabularClassifier(nn.Module):
    """Multimodal classifier combining WeightedLastK, PLR+GRN, Cross-Attention, FiLM, and MSD."""

    def __init__(
        self,
        backbone: str | nn.Module,
        *,
        n_num_features: int,
        cat_vocab_sizes: list[int],
        num_classes: int = len(VALID_LABELS),
        hidden_size: int | None = None,
        last_k: int = 4,
        tab_dim: int = 256,
        attn_impl: str = "auto",
    ) -> None:
        super().__init__()
        if isinstance(backbone, str):
            self.backbone, resolved_dim = load_hf_backbone(backbone, attn_impl=attn_impl)
        else:
            self.backbone = backbone
            cfg = getattr(backbone, "config", None)
            resolved_dim = (
                int(hidden_size)
                if hidden_size is not None
                else int(getattr(cfg, "hidden_size", 768))
            )

        self.text_dim = resolved_dim
        self.tab_dim = tab_dim
        self.num_classes = num_classes

        self.layer_pooling = WeightedLastKLayerPooling(k=last_k)
        self.tabular_encoder = GatedTabularEncoder(
            n_num_features=n_num_features,
            cat_vocab_sizes=cat_vocab_sizes,
            tab_dim=tab_dim,
        )
        self.cross_attn = TabularGuidedCrossAttentionPooling(
            text_dim=self.text_dim,
            tab_dim=tab_dim,
            attn_dim=tab_dim,
            num_heads=4,
        )
        self.mean_norm = nn.LayerNorm(self.text_dim)
        self.film_proj = nn.Linear(tab_dim, 2 * self.text_dim)
        # Initialize FiLM near identity modulation (gamma=0, beta=0) at start of training.
        nn.init.zeros_(self.film_proj.weight)
        nn.init.zeros_(self.film_proj.bias)

        fusion_dim = self.text_dim + tab_dim + tab_dim
        self.fusion_norm = nn.LayerNorm(fusion_dim)
        self.dropouts = nn.ModuleList(
            [nn.Dropout(p) for p in (0.1, 0.15, 0.2, 0.25, 0.3)]
        )
        self.classifier = nn.Linear(fusion_dim, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_feats: torch.Tensor,
        cat_feats: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None:
            last_h = getattr(outputs, "last_hidden_state", None)
            if last_h is None and isinstance(outputs, (tuple, list)):
                last_h = outputs[0]
            if last_h is None:
                raise RuntimeError("Backbone output must expose hidden_states or last_hidden_state.")
            hidden_states = (last_h,)

        token_h = self.layer_pooling(tuple(hidden_states))  # (B, L, D)
        tab_emb = self.tabular_encoder(num_feats, cat_feats)  # (B, 256)

        text_cross_emb = self.cross_attn(tab_emb, token_h, attention_mask)  # (B, 256)

        with torch.amp.autocast(device_type=token_h.device.type, enabled=False):
            mask_f = attention_mask.unsqueeze(-1).float()
            denom = mask_f.sum(dim=1).clamp(min=1.0)
            text_mean = (token_h.float() * mask_f).sum(dim=1) / denom  # (B, D)

            gamma, beta = self.film_proj(tab_emb.float()).chunk(2, dim=-1)
            text_film = (1.0 + gamma) * self.mean_norm(text_mean) + beta

            fused = self.fusion_norm(
                torch.cat([text_film, text_cross_emb.float(), tab_emb.float()], dim=-1)
            )
            logits = torch.stack([self.classifier(dp(fused)) for dp in self.dropouts], dim=0).mean(dim=0)

        return logits


def compute_multimodal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    class_priors: torch.Tensor | None = None,
    logit_adj_tau: float = 0.0,
    logits_second: torch.Tensor | None = None,
    rdrop_alpha: float = 0.0,
) -> torch.Tensor:
    """Compute unweighted or logit-adjusted CrossEntropy loss plus optional R-Drop KL."""
    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        adj_logits = logits.float()
        adj_logits_2 = logits_second.float() if logits_second is not None else None

        if logit_adj_tau > 0.0:
            if class_priors is None:
                raise ValueError("class_priors must be provided when logit_adj_tau > 0.")
            log_pi = torch.log(class_priors.float().to(logits.device).clamp(min=1e-12)).unsqueeze(0)
            adj_logits = adj_logits + float(logit_adj_tau) * log_pi
            if adj_logits_2 is not None:
                adj_logits_2 = adj_logits_2 + float(logit_adj_tau) * log_pi

        ce_loss = fn.cross_entropy(adj_logits, targets)
        if logits_second is not None and rdrop_alpha > 0.0:
            assert adj_logits_2 is not None
            ce_loss_2 = fn.cross_entropy(adj_logits_2, targets)
            ce_loss = 0.5 * (ce_loss + ce_loss_2)
            l1 = logits.float()
            l2 = logits_second.float()
            kl_12 = fn.kl_div(fn.log_softmax(l1, dim=-1), fn.softmax(l2, dim=-1), reduction="batchmean")
            kl_21 = fn.kl_div(fn.log_softmax(l2, dim=-1), fn.softmax(l1, dim=-1), reduction="batchmean")
            return ce_loss + float(rdrop_alpha) * 0.5 * (kl_12 + kl_21)

        return ce_loss


def _extract_layer_index(param_name: str) -> int | None:
    for pat in _LAYER_PATTERNS:
        m = pat.search(param_name)
        if m:
            return int(m.group(1))
    return None


def _is_no_decay(param_name: str, param: torch.Tensor) -> bool:
    if param.ndim <= 1 or param_name.endswith(".bias"):
        return True
    lower = param_name.lower()
    if any(tok in lower for tok in _NO_DECAY_KEYWORDS):
        return True
    return ".norm." in lower or lower.endswith(".norm.weight")


def build_optimizer_param_groups(
    model: nn.Module,
    *,
    backbone_lr: float = 2e-5,
    head_lr: float = 3e-4,
    llrd: float = 0.95,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with layer-wise LR decay and bias/norm decay exclusion."""
    named_params: list[tuple[str, nn.Parameter]] = [
        (name, param) for name, param in model.named_parameters() if param.requires_grad
    ]
    backbone_layers = [
        idx
        for name, _ in named_params
        if name.startswith("backbone.") and (idx := _extract_layer_index(name)) is not None
    ]
    max_layer = max(backbone_layers) if backbone_layers else None

    grouped: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, param in named_params:
        eff_wd = 0.0 if _is_no_decay(name, param) else float(weight_decay)
        if not name.startswith("backbone."):
            eff_lr = float(head_lr)
        elif max_layer is None:
            eff_lr = float(backbone_lr)
        else:
            layer_idx = _extract_layer_index(name)
            if layer_idx is not None:
                depth_from_top = max(0, max_layer - layer_idx)
                eff_lr = float(backbone_lr) * (float(llrd) ** depth_from_top)
            elif "embeddings" in name or "embed" in name:
                eff_lr = float(backbone_lr) * (float(llrd) ** (max_layer + 1))
            else:
                eff_lr = float(backbone_lr)

        grouped.setdefault((eff_lr, eff_wd), []).append(param)

    param_groups: list[dict[str, Any]] = []
    for (eff_lr, eff_wd), params in grouped.items():
        param_groups.append({"params": params, "lr": eff_lr, "weight_decay": eff_wd})
    return param_groups


def iter_parameter_lr_map(
    model: nn.Module,
    *,
    backbone_lr: float = 2e-5,
    head_lr: float = 3e-4,
    llrd: float = 0.95,
    weight_decay: float = 0.01,
) -> Iterable[tuple[str, float, float]]:
    """Yield (param_name, lr, weight_decay) for diagnostics and unit testing."""
    groups = build_optimizer_param_groups(
        model,
        backbone_lr=backbone_lr,
        head_lr=head_lr,
        llrd=llrd,
        weight_decay=weight_decay,
    )
    ptr_to_cfg: dict[int, tuple[float, float]] = {}
    for g in groups:
        lr_val = float(g["lr"])
        wd_val = float(g["weight_decay"])
        for p in g["params"]:
            ptr_to_cfg[id(p)] = (lr_val, wd_val)
    for name, p in model.named_parameters():
        if p.requires_grad:
            lr_v, wd_v = ptr_to_cfg[id(p)]
            yield name, lr_v, wd_v
