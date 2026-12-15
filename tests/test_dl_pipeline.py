"""Fast synthetic unit and contract tests for multimodal DL pipeline (zero network calls)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from comment_category_prediction.config import CVConfig, DLPaths, ForensicsPaths
from comment_category_prediction.cv import build_cv_splits, save_cv_artifacts
from comment_category_prediction.features import extract_base_features
from comment_category_prediction.metrics import validate_probability_matrix

try:
    import torch
    import torch.nn as nn
    import transformers as _transformers  # noqa: F401

    from comment_category_prediction.dl_models import (
        FoldTabularPreprocessor,
        MultimodalTextTabularClassifier,
        build_optimizer_param_groups,
        compute_multimodal_loss,
        format_multimodal_text,
        iter_parameter_lr_map,
        load_hf_backbone,
    )
    from comment_category_prediction.dl_train import (
        DistributedEnv,
        DynamicPaddingCollator,
        MultimodalCommentDataset,
        _tokenize_texts,
        deduplicate_indexed_predictions,
        enable_backbone_gradient_checkpointing,
        resolve_precision,
        run_dl_pipeline,
        train_dl_fold,
        truncate_token_ids,
    )
except ImportError:
    pytest.skip(
        "Optional DL dependencies (torch/transformers) not installed.",
        allow_module_level=True,
    )


class _MockLayerBlock(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        self.layernorm = nn.LayerNorm(hidden_size)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layernorm(x + self.act(self.linear(x)))


class _MockTransformerBackbone(nn.Module):
    """Tiny 4-layer offline transformer mock enforcing no token_type_ids requirement."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, num_hidden_layers=n_layers)
        self.embeddings = nn.Embedding(vocab_size, hidden_size)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([_MockLayerBlock(hidden_size) for _ in range(n_layers)])
        self.pooler = nn.Linear(hidden_size, hidden_size)  # Intentionally unused, matching BERT pooler

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        output_hidden_states: bool = True,
    ) -> SimpleNamespace:
        _ = output_hidden_states
        h = self.embeddings(input_ids) * attention_mask.unsqueeze(-1).to(dtype=torch.float32)
        states: list[torch.Tensor] = [h]
        layers = self.encoder.layer
        assert isinstance(layers, nn.ModuleList)
        for block in layers:
            h = block(h) * attention_mask.unsqueeze(-1).to(dtype=h.dtype)
            states.append(h)
        return SimpleNamespace(last_hidden_state=h, hidden_states=tuple(states))


class _MockTokenizer:
    """Fast offline deterministic tokenizer supporting batched HuggingFace call signature."""

    pad_token_id = 0

    def __call__(
        self,
        texts: list[str],
        *,
        truncation: bool = True,
        max_length: int = 32,
        padding: bool = False,
    ) -> dict[str, list[list[int]]]:
        _ = (truncation, padding)
        seqs: list[list[int]] = []
        for text in texts:
            toks = [1 + (sum(ord(ch) for ch in tok) % 120) for tok in text.split()]
            if not toks:
                toks = [1]
            if truncation:
                toks = toks[:max_length]
            seqs.append(toks)
        return {"input_ids": seqs}


class _MockTransformerEncoderStyleBackbone(nn.Module):
    """Tiny offline mock using `.transformer_encoder.N.` and gradient_checkpointing_enable."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 24, n_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=n_layers,
            use_cache=True,
        )
        self.embeddings = nn.Embedding(vocab_size, hidden_size)
        self.transformer_encoder = nn.ModuleList([_MockLayerBlock(hidden_size) for _ in range(n_layers)])
        self.gc_kwargs_seen: dict[str, Any] | None = None

    def gradient_checkpointing_enable(
        self,
        gradient_checkpointing_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.gc_kwargs_seen = gradient_checkpointing_kwargs

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        output_hidden_states: bool = True,
    ) -> SimpleNamespace:
        _ = output_hidden_states
        h = self.embeddings(input_ids) * attention_mask.unsqueeze(-1).to(dtype=torch.float32)
        states: list[torch.Tensor] = [h]
        for block in self.transformer_encoder:
            h = block(h) * attention_mask.unsqueeze(-1).to(dtype=h.dtype)
            states.append(h)
        return SimpleNamespace(last_hidden_state=h, hidden_states=tuple(states))


def _make_synthetic_raw_frames(
    n_train: int = 64,
    n_test: int = 17,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    def _build(n: int, *, with_label: bool) -> pd.DataFrame:
        comments = [
            f"Comment {i} "
            + (
                "awful slur attack.. qxzk "
                if i % 4 == 2
                else (
                    "race targeted insult "
                    if i % 4 == 1
                    else ("violent kill threat!! " if i % 4 == 3 else "calm constructive civic point. ")
                )
            )
            + f"tok{i % 11}"
            for i in range(n)
        ]
        if1 = [4 if i % 4 == 1 else (0 if i % 2 == 0 else 6) for i in range(n)]
        if2 = [10 if i % 4 in (1, 2, 3) else 4 for i in range(n)]
        df_map: dict[str, Any] = {
            "created_date": [f"2024-05-{(i % 25) + 1:02d} 09:30:00+00:00" for i in range(n)],
            "post_id": [72 if i % 3 == 0 else (39 if i % 3 == 1 else 120) for i in range(n)],
            "emoticon_1": rng.integers(0, 3, size=n),
            "emoticon_2": rng.integers(0, 2, size=n),
            "emoticon_3": rng.integers(0, 2, size=n),
            "upvote": rng.integers(0, 8, size=n),
            "downvote": rng.integers(0, 4, size=n),
            "if_1": if1,
            "if_2": if2,
            "race": [np.nan if v == 0 else ("black" if i % 4 == 1 else "none") for i, v in enumerate(if1)],
            "religion": [np.nan if v == 0 else "none" for v in if1],
            "gender": [np.nan if v == 0 else ("female" if i % 3 == 1 else "none") for i, v in enumerate(if1)],
            "disability": [i % 8 == 1 for i in range(n)],
            "comment": comments,
        }
        if with_label:
            df_map["label"] = [i % 4 for i in range(n)]
        return pd.DataFrame(df_map)

    train_df = _build(n_train, with_label=True)
    test_df = _build(n_test, with_label=False)
    sample_df = pd.DataFrame({"ID": np.arange(1, n_test + 1, dtype=np.int64), "label": 0})
    return train_df, test_df, sample_df


def test_fold_tabular_preprocessor_and_text_formatting_isolation() -> None:
    train_df, test_df, _ = _make_synthetic_raw_frames(48, 12, seed=7)
    test_df.loc[0, "race"] = "unseen_race_xyz"
    test_df.loc[1, "post_id"] = 999999

    texts_with_label = format_multimodal_text(train_df)
    texts_no_label = format_multimodal_text(train_df.drop(columns=["label"]))
    assert texts_with_label == texts_no_label
    assert "[META] if1=" in texts_with_label[1]
    assert "id=race:black" in texts_with_label[1]
    assert "id=none" in texts_with_label[0]
    assert "[TEXT] " in texts_with_label[0]

    base_tr = extract_base_features(train_df)
    base_te = extract_base_features(test_df)
    y_tr = train_df["label"].to_numpy(dtype=np.int64)
    groups_tr = np.array([f"g_{i}" for i in range(len(train_df))])

    prep = FoldTabularPreprocessor(smoothing_m=10.0, random_state=42)
    tr_split = prep.fit_transform(base_tr, y_tr, groups_tr)
    te_split = prep.transform(base_te)

    assert tr_split.numeric.dtype == np.float32
    assert tr_split.categorical.dtype == np.int64
    assert np.isfinite(tr_split.numeric).all()
    assert np.isfinite(te_split.numeric).all()
    assert (tr_split.numeric >= -10.0).all() and (tr_split.numeric <= 10.0).all()
    assert (te_split.numeric >= -10.0).all() and (te_split.numeric <= 10.0).all()

    # Unseen race (col 0) and unseen post_id_cat (col 3) map strictly to <UNK>=0
    assert te_split.categorical[0, 0] == 0
    assert te_split.categorical[1, 3] == 0

    # Mutating test features must never change fitted train transforms
    base_te_mut = base_te.copy()
    base_te_mut["upvote"] = 9999.0
    prep2 = FoldTabularPreprocessor(smoothing_m=10.0, random_state=42)
    tr_split_2 = prep2.fit_transform(base_tr, y_tr, groups_tr)
    assert np.allclose(tr_split.numeric, tr_split_2.numeric, atol=1e-12)
    assert np.array_equal(tr_split.categorical, tr_split_2.categorical)


def test_multimodal_classifier_forward_backward_masking_and_losses() -> None:
    torch.manual_seed(42)
    backbone = _MockTransformerBackbone(vocab_size=128, hidden_size=32, n_layers=4)
    model = MultimodalTextTabularClassifier(
        backbone,
        n_num_features=12,
        cat_vocab_sizes=[5, 4, 6],
        num_classes=4,
    )

    bsz, seq_len = 6, 10
    input_ids = torch.randint(1, 100, (bsz, seq_len))
    attention_mask = torch.ones((bsz, seq_len), dtype=torch.long)
    attention_mask[0, 5:] = 0
    attention_mask[3, 7:] = 0
    num_feats = torch.randn((bsz, 12), dtype=torch.float32)
    cat_feats = torch.randint(0, 4, (bsz, 3), dtype=torch.long)
    targets = torch.tensor([0, 1, 2, 3, 0, 2], dtype=torch.long)

    # Verify strict invariance when masked pad positions change
    model.eval()
    with torch.no_grad():
        logits_a = model(input_ids, attention_mask, num_feats, cat_feats)
        input_ids_pad_mut = input_ids.clone()
        input_ids_pad_mut[attention_mask == 0] = 111
        logits_b = model(input_ids_pad_mut, attention_mask, num_feats, cat_feats)
    assert torch.allclose(logits_a, logits_b, atol=1e-6)

    # Verify <UNK> embedding row 0 is zero-initialized across all categorical tables
    for emb in model.tabular_encoder.cat_embeddings:
        assert torch.allclose(emb.weight[0], torch.zeros_like(emb.weight[0]))

    # Verify forward + backward pass with Logit-Adjusted CE + R-Drop
    model.train()
    logits1 = model(input_ids, attention_mask, num_feats, cat_feats)
    logits2 = model(input_ids, attention_mask, num_feats, cat_feats)
    priors = torch.tensor([0.55, 0.08, 0.34, 0.03], dtype=torch.float32)

    loss_plain = compute_multimodal_loss(logits1, targets)
    loss_abl = compute_multimodal_loss(
        logits1,
        targets,
        class_priors=priors,
        logit_adj_tau=0.5,
        logits_second=logits2,
        rdrop_alpha=0.3,
    )
    assert torch.isfinite(loss_plain) and torch.isfinite(loss_abl)
    loss_abl.backward()

    checked_grads = 0
    for name, p in model.named_parameters():
        if name.startswith("backbone.pooler."):
            continue
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
            checked_grads += 1
    assert checked_grads > 10

    with pytest.raises(ValueError, match="class_priors"):
        compute_multimodal_loss(logits1, targets, logit_adj_tau=0.5)


def test_llrd_optimizer_param_groups_and_no_decay() -> None:
    backbone = _MockTransformerBackbone(vocab_size=64, hidden_size=24, n_layers=4)
    model = MultimodalTextTabularClassifier(
        backbone,
        n_num_features=8,
        cat_vocab_sizes=[3, 3],
        num_classes=4,
    )
    groups = build_optimizer_param_groups(
        model,
        backbone_lr=2e-5,
        head_lr=3e-4,
        llrd=0.9,
        weight_decay=0.01,
    )
    assert len(groups) > 2

    lr_map = {name: (lr, wd) for name, lr, wd in iter_parameter_lr_map(
        model, backbone_lr=2e-5, head_lr=3e-4, llrd=0.9, weight_decay=0.01
    )}
    assert lr_map["backbone.encoder.layer.3.linear.weight"][0] == pytest.approx(2e-5)
    assert lr_map["backbone.encoder.layer.2.linear.weight"][0] == pytest.approx(2e-5 * 0.9)
    assert lr_map["backbone.encoder.layer.0.linear.weight"][0] == pytest.approx(2e-5 * (0.9**3))
    assert lr_map["backbone.embeddings.weight"][0] == pytest.approx(2e-5 * (0.9**4))
    assert lr_map["classifier.weight"][0] == pytest.approx(3e-4)
    assert lr_map["tabular_encoder.plr.weight"][0] == pytest.approx(3e-4)

    # Biases and LayerNorm weights must have weight_decay == 0.0
    assert lr_map["classifier.bias"][1] == 0.0
    assert lr_map["backbone.encoder.layer.3.linear.bias"][1] == 0.0
    assert lr_map["backbone.encoder.layer.3.layernorm.weight"][1] == 0.0
    assert lr_map["fusion_norm.weight"][1] == 0.0
    # Regular linear weights retain weight_decay == 0.01
    assert lr_map["classifier.weight"][1] == pytest.approx(0.01)
    assert lr_map["backbone.encoder.layer.3.linear.weight"][1] == pytest.approx(0.01)

    # Verify `.transformer_encoder.N.` naming pattern LLRD support
    te_backbone = _MockTransformerEncoderStyleBackbone(vocab_size=64, hidden_size=24, n_layers=2)
    te_model = MultimodalTextTabularClassifier(
        te_backbone,
        n_num_features=8,
        cat_vocab_sizes=[3, 3],
        num_classes=4,
    )
    te_lr = {
        name: lr
        for name, lr, _ in iter_parameter_lr_map(
            te_model, backbone_lr=2e-5, head_lr=3e-4, llrd=0.8, weight_decay=0.01
        )
    }
    assert te_lr["backbone.transformer_encoder.1.linear.weight"] == pytest.approx(2e-5)
    assert te_lr["backbone.transformer_encoder.0.linear.weight"] == pytest.approx(2e-5 * 0.8)
    assert te_lr["backbone.embeddings.weight"] == pytest.approx(2e-5 * (0.8**2))


def test_ddp_indexed_gather_deduplication_and_collator() -> None:
    ds = MultimodalCommentDataset(
        input_ids=[[1, 2, 3], [4, 5], [6, 7, 8, 9, 10]],
        num_feats=np.ones((3, 4), dtype=np.float32),
        cat_feats=np.zeros((3, 2), dtype=np.int64),
        labels=np.array([0, 2, 1], dtype=np.int64),
    )
    collator = DynamicPaddingCollator(pad_token_id=0, max_len=24, pad_to_multiple_of=8)
    batch = collator([ds[0], ds[1], ds[2]])
    assert batch["input_ids"].shape == (3, 8)
    assert batch["attention_mask"].sum().item() == 3 + 2 + 5
    assert batch["row_pos"].tolist() == [0, 1, 2]

    # Simulate DistributedSampler for N=17, world_size=2 (rank 0 pads an extra duplicate of index 0)
    rng = np.random.default_rng(19)
    raw_probs = rng.dirichlet(np.ones(4), size=17)
    rank0_idx = np.arange(0, 17, 2)  # len=9: [0,2,4,6,8,10,12,14,16]
    rank1_idx = np.append(np.arange(1, 17, 2), 0)  # len=9 with padded duplicate idx 0
    gathered_pos = np.concatenate([rank0_idx, rank1_idx])
    gathered_probs = np.vstack([raw_probs[rank0_idx], raw_probs[rank1_idx]])

    reassembled = deduplicate_indexed_predictions(gathered_pos, gathered_probs, expected_len=17)
    validate_probability_matrix(reassembled)
    assert np.allclose(reassembled, raw_probs, atol=1e-12)

    with pytest.raises(RuntimeError, match="missing"):
        deduplicate_indexed_predictions(rank0_idx, raw_probs[rank0_idx], expected_len=17)

    prec_name, amp_dtype, use_scaler = resolve_precision("auto", torch.device("cpu"))
    assert prec_name == "fp32" and amp_dtype is None and use_scaler is False


def test_head_tail_vs_right_truncation_and_chunked_tokenization() -> None:
    seq = list(range(10, 40))  # len=30: 10..39
    ht = truncate_token_ids(seq, max_len=15, mode="head_tail")
    assert len(ht) == 15
    assert ht == list(range(10, 20)) + list(range(35, 40))

    rt = truncate_token_ids(seq, max_len=15, mode="right")
    assert rt == list(range(10, 25))

    tok = _MockTokenizer()
    texts = [
        "[META] if1=4 if2=10 post=72 [TEXT] " + " ".join(f"w{j}_{i}" for j in range(30))
        for i in range(7)
    ]
    ht_seqs = _tokenize_texts(tok, texts, max_len=18, truncation_mode="head_tail", chunk_size=3)
    rt_seqs = _tokenize_texts(tok, texts, max_len=18, truncation_mode="right", chunk_size=3)
    full_seqs = tok(texts, truncation=False)["input_ids"]

    assert len(ht_seqs) == len(texts)
    for i in range(len(texts)):
        assert len(ht_seqs[i]) == 18
        assert len(rt_seqs[i]) == 18
        # Head preserves opening [META] prefix; tail preserves final token of long text
        assert ht_seqs[i][:12] == full_seqs[i][:12]
        assert ht_seqs[i][-6:] == full_seqs[i][-6:]
        assert rt_seqs[i] == full_seqs[i][:18]


def test_rdrop_doubled_batch_gradient_checkpointing_and_max_steps_smoke(tmp_path: Path) -> None:
    train_df, test_df, _ = _make_synthetic_raw_frames(32, 10, seed=55)
    base_tr = extract_base_features(train_df.iloc[:24])
    base_va = extract_base_features(train_df.iloc[24:])
    base_te = extract_base_features(test_df)
    y_tr = train_df.iloc[:24]["label"].to_numpy(dtype=np.int64)
    y_va = train_df.iloc[24:]["label"].to_numpy(dtype=np.int64)
    g_tr = np.array([f"g_{i}" for i in range(24)])

    tok = _MockTokenizer()
    tr_ids = _tokenize_texts(tok, format_multimodal_text(train_df.iloc[:24]), max_len=24)
    va_ids = _tokenize_texts(tok, format_multimodal_text(train_df.iloc[24:]), max_len=24)
    te_ids = _tokenize_texts(tok, format_multimodal_text(test_df), max_len=24)

    # Check gradient checkpointing fallback safely on plain mock without method
    no_gc_model = MultimodalTextTabularClassifier(
        _MockTransformerBackbone(vocab_size=128, hidden_size=24, n_layers=2),
        n_num_features=10,
        cat_vocab_sizes=[3],
    )
    assert enable_backbone_gradient_checkpointing(no_gc_model, rank=0) is False

    created_backbones: list[_MockTransformerEncoderStyleBackbone] = []

    def _make_gc_backbone() -> nn.Module:
        bb = _MockTransformerEncoderStyleBackbone(vocab_size=128, hidden_size=24, n_layers=2)
        created_backbones.append(bb)
        return bb

    ckpt_dir = tmp_path / "smoke_ckpts"
    env = DistributedEnv(
        is_distributed=False,
        rank=0,
        local_rank=0,
        world_size=1,
        device=torch.device("cpu"),
        initialized_by_us=False,
    )
    val_p, test_p, meta = train_dl_fold(
        fold_idx=0,
        val_idx=np.arange(24, 32, dtype=np.int64),
        base_train=base_tr,
        base_val=base_va,
        base_test=base_te,
        tr_ids=tr_ids,
        va_ids=va_ids,
        te_ids=te_ids,
        y_train=y_tr,
        y_val=y_va,
        groups_train=g_tr,
        pad_token_id=0,
        backbone=_make_gc_backbone,
        checkpoint_dir=ckpt_dir,
        env=env,
        epochs=2,
        batch_size=4,
        grad_accum=2,
        max_len=24,
        eval_per_epoch=1,
        rdrop_alpha=0.2,
        gradient_checkpointing=True,
        max_steps=2,
        seed=42,
    )
    assert val_p is None and test_p is None
    assert meta["smoke_test"] is True
    assert meta["steps_executed"] == 2
    assert meta["gradient_checkpointing"] is True
    assert meta["sec_per_step"] >= 0.0
    assert created_backbones[0].gc_kwargs_seen == {"use_reentrant": False}
    assert created_backbones[0].config.use_cache is False
    assert not ckpt_dir.exists() or not list(ckpt_dir.glob("*"))


def test_end_to_end_resumable_dl_pipeline_with_mock_encoder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_df, test_df, sample_df = _make_synthetic_raw_frames(40, 13, seed=99)
    f_paths = ForensicsPaths.from_root(tmp_path)
    dl_paths = DLPaths.from_root(tmp_path)
    f_paths.raw_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(f_paths.train_path, index=False)
    test_df.to_csv(f_paths.test_path, index=False)
    sample_df.to_csv(f_paths.sample_path, index=False)

    cfg = CVConfig(n_splits=2, random_state=42)
    folds_df, verification = build_cv_splits(train_df, cfg)
    save_cv_artifacts(folds_df, verification, f_paths, cfg)

    tok = _MockTokenizer()

    def _make_backbone() -> nn.Module:
        return _MockTransformerBackbone(vocab_size=128, hidden_size=32, n_layers=4)

    # Pre-flight smoke test via run_dl_pipeline must never write checkpoints or summary
    smoke = run_dl_pipeline(
        tmp_path,
        backbone="mock/tiny-encoder",
        run_name="mock_mm",
        folds_arg="0",
        epochs=1,
        batch_size=8,
        grad_accum=1,
        max_len=24,
        max_steps=2,
        seed=42,
        tokenizer_override=tok,
        backbone_factory=_make_backbone,
    )
    assert smoke is None
    assert not (dl_paths.checkpoints_dir / "mock_mm" / "fold_0.npz").exists()
    assert not (dl_paths.artifacts_dir / "mock_mm_summary.json").exists()

    # First run only fold 0 -> checkpoint written, full summary deferred
    partial = run_dl_pipeline(
        tmp_path,
        backbone="mock/tiny-encoder",
        run_name="mock_mm",
        folds_arg="0",
        epochs=1,
        batch_size=8,
        grad_accum=2,
        max_len=24,
        eval_per_epoch=2,
        overwrite=False,
        seed=42,
        tokenizer_override=tok,
        backbone_factory=_make_backbone,
    )
    assert partial is None
    fold0_ckpt = dl_paths.checkpoints_dir / "mock_mm" / "fold_0.npz"
    assert fold0_ckpt.exists()
    mtime0 = fold0_ckpt.stat().st_mtime_ns

    # Resume with folds 0,1 -> fold 0 skipped cleanly, fold 1 trained, OOF/test/summary assembled
    summary = run_dl_pipeline(
        tmp_path,
        backbone="mock/tiny-encoder",
        run_name="mock_mm",
        folds_arg="0,1",
        epochs=1,
        batch_size=8,
        grad_accum=2,
        max_len=24,
        eval_per_epoch=2,
        overwrite=False,
        seed=42,
        tokenizer_override=tok,
        backbone_factory=_make_backbone,
    )
    assert summary is not None
    assert fold0_ckpt.stat().st_mtime_ns == mtime0
    assert (dl_paths.checkpoints_dir / "mock_mm" / "fold_1.npz").exists()
    assert not list((dl_paths.checkpoints_dir / "mock_mm").glob("tmp_fold_*_best.pt"))

    oof_p = np.load(dl_paths.artifacts_dir / "mock_mm_oof.npy")
    test_p = np.load(dl_paths.artifacts_dir / "mock_mm_test.npy")
    assert oof_p.shape == (40, 4)
    assert test_p.shape == (13, 4)
    validate_probability_matrix(oof_p)
    validate_probability_matrix(test_p)

    summary_path = dl_paths.artifacts_dir / "mock_mm_summary.json"
    assert summary_path.exists()
    disk_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert disk_summary["run_name"] == "mock_mm"
    assert "raw_argmax" in disk_summary and "nested_tuned" in disk_summary
    assert "clean" in disk_summary["perturbation_slices"]
    assert "perturbed" in disk_summary["perturbation_slices"]

    # Fast cached-fold assembly: must succeed without loading AutoTokenizer or tokenizing texts
    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Cached-fold fast assembly must not invoke tokenizer or text formatting.")

    monkeypatch.setattr("comment_category_prediction.dl_train.AutoTokenizer.from_pretrained", _forbid)
    monkeypatch.setattr("comment_category_prediction.dl_train.format_multimodal_text", _forbid)
    summary_cached = run_dl_pipeline(
        tmp_path,
        backbone="nonexistent/should-never-download",
        run_name="mock_mm",
        folds_arg="0,1",
        overwrite=False,
        seed=42,
    )
    assert summary_cached is not None
    assert summary_cached["raw_argmax"] == disk_summary["raw_argmax"]


def test_load_hf_backbone_casts_fp16_weights_to_float32(monkeypatch: pytest.MonkeyPatch) -> None:
    fp16_backbone = _MockTransformerBackbone(vocab_size=64, hidden_size=32, n_layers=2).half()
    assert all(p.dtype == torch.float16 for p in fp16_backbone.parameters())

    def _fake_config(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(hidden_size=32, output_hidden_states=False)

    def _fake_model(*_args: Any, **_kwargs: Any) -> nn.Module:
        return fp16_backbone

    monkeypatch.setattr("comment_category_prediction.dl_models.AutoConfig.from_pretrained", _fake_config)
    monkeypatch.setattr("comment_category_prediction.dl_models.AutoModel.from_pretrained", _fake_model)

    loaded, hidden_size = load_hf_backbone("mock/fp16-hub-model")
    assert hidden_size == 32
    assert all(p.dtype == torch.float32 for p in loaded.parameters())
