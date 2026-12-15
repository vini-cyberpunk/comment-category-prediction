"""Unit tests for text utilities, parity statistics, duplicate noise floor, and perturbations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from comment_category_prediction.config import ForensicsPaths
from comment_category_prediction.forensics import (
    analyze_duplicates_and_noise_floor,
    compute_adversarial_validation,
    compute_categorical_psi_and_tvd,
    compute_numeric_psi,
    compute_test_oov_audit,
    run_diversity_audit,
)
from comment_category_prediction.forensics_cli import run_forensics_pipeline
from comment_category_prediction.text_utils import (
    build_canonical_comment_keys,
    compute_perturbation_stats,
    compute_text_length_frame,
    estimate_subword_tokens,
    normalize_comment,
)


def test_normalize_comment_and_canonical_hierarchy() -> None:
    assert normalize_comment(None) == ""
    assert normalize_comment(float("nan")) == ""
    assert normalize_comment("  Hello,   WORLD!! ") == "hello world"

    comments = pd.Series(
        [
            "Agree!!",
            "agree",
            ":-)",
            "...",
            "Different comment altogether here",
            None,
        ]
    )
    keys = build_canonical_comment_keys(comments, denoise_long_singletons=True)
    # Normalized duplicates share norm_hash and canonical_hash
    assert keys.loc[0, "norm_hash"] == keys.loc[1, "norm_hash"]
    assert keys.loc[0, "canonical_hash"] == keys.loc[1, "canonical_hash"]
    # Distinct punctuation-only comments stay separated via empty::<exact_hash>
    assert keys.loc[2, "norm_hash"] != keys.loc[3, "norm_hash"]
    assert keys.loc[2, "canonical_hash"] != keys.loc[3, "canonical_hash"]
    assert keys.loc[5, "raw_text"] == ""


def test_large_corpus_denoised_near_duplicate_grouping() -> None:
    filler = [f"unique baseline sentence number {i} in corpus" for i in range(1200)]
    c3 = "all common sense people know policy fails completely today qmwfz"
    c4 = "all common sense people know policy fails completely today vzrpk"
    series2 = pd.Series([c3, c4, *filler])
    keys2 = build_canonical_comment_keys(
        series2,
        denoise_long_singletons=True,
        min_corpus_size_for_denoise=1000,
    )
    assert keys2.loc[0, "norm_hash"] != keys2.loc[1, "norm_hash"]
    assert keys2.loc[0, "canonical_hash"] == keys2.loc[1, "canonical_hash"]


def test_subword_proxy_and_length_frame() -> None:
    assert estimate_subword_tokens("") == 2
    assert estimate_subword_tokens(None) == 2
    assert estimate_subword_tokens("hello world") == 4
    assert estimate_subword_tokens("supercalifragilistic") > estimate_subword_tokens("hi")

    frame = compute_text_length_frame(pd.Series(["hello world!", None]))
    assert frame.loc[0, "char_len"] == 12
    assert frame.loc[0, "word_len"] == 2
    assert frame.loc[0, "subword_proxy_len"] == 5
    assert frame.loc[1, "char_len"] == 0
    assert frame.loc[1, "word_len"] == 0


def test_numeric_psi_and_categorical_parity() -> None:
    rng = np.random.default_rng(7)
    zero_inflated = pd.Series(np.where(rng.random(500) < 0.8, 0, rng.integers(1, 20, size=500)))
    assert compute_numeric_psi(zero_inflated, zero_inflated) == pytest.approx(0.0, abs=1e-6)

    shifted = zero_inflated + 10
    assert compute_numeric_psi(zero_inflated, shifted) > 0.25

    cat_a = pd.Series(["white", None, "black", "none", None])
    same = compute_categorical_psi_and_tvd(cat_a, cat_a)
    assert same["psi"] == pytest.approx(0.0, abs=1e-6)
    assert same["tvd"] == pytest.approx(0.0, abs=1e-6)
    assert same["train_missing_pct"] == pytest.approx(40.0)

    cat_b = pd.Series(["white", "white", "white", "none", "black"])
    diff = compute_categorical_psi_and_tvd(cat_a, cat_b)
    assert diff["tvd"] > 0.2


def test_duplicates_and_noise_floor() -> None:
    train_comments = pd.Series(
        [
            "Exact match.",
            "Exact match.",
            "exact match",
            "Unique comment one",
            "Unique comment two",
        ]
    )
    test_comments = pd.Series(["Exact match.", "Never seen before"])
    y = pd.Series([0, 2, 2, 0, 1])

    report = analyze_duplicates_and_noise_floor(train_comments, test_comments, y)
    assert report["exact"]["train_multi_row_groups"] == 1
    assert report["exact"]["train_rows_in_multi_groups"] == 2
    assert report["exact"]["train_conflicting_groups"] == 1
    assert report["exact"]["train_minority_label_disagreements"] == 1
    assert report["exact"]["test_rows_matching_train"] == 1

    assert report["normalized"]["train_multi_row_groups"] == 1
    assert report["normalized"]["train_rows_in_multi_groups"] == 3
    assert report["normalized"]["train_minority_label_disagreements"] == 1


def test_perturbation_detector_flags_known_artifacts() -> None:
    base = ["this would make sense"] * 30
    train_s = pd.Series(
        [
            *base,
            "this wouldm ake sense",
            "looking at talkingpointsmemo..com",
            "pure consonant zqxw noise",
            "random token xkqp inserted",
        ]
    )
    test_s = pd.Series(
        [
            "this should make sense",
            "bad punctuation,, here",
        ]
    )
    stats = compute_perturbation_stats(train_s, test_s)
    assert stats["train"]["double_dot_pct"] > 0.0
    assert stats["train"]["vowelless_rare_2_6_pct"] > 0.0
    assert stats["train"]["hapax_2_5_lower_pct"] > 0.0
    assert stats["train"]["space_shift_typo_pct"] > 0.0
    assert stats["test"]["double_comma_pct"] == pytest.approx(50.0)


def _make_mini_frame(n: int, *, shift: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(100 if shift else 42)
    return pd.DataFrame(
        {
            "created_date": [f"2024-02-{(i % 20) + 1:02d} 12:00:00+00:00" for i in range(n)],
            "post_id": [99 if shift else 72 for _ in range(n)],
            "emoticon_1": rng.integers(0, 2, size=n),
            "emoticon_2": np.zeros(n, dtype=np.int64),
            "emoticon_3": np.zeros(n, dtype=np.int64),
            "upvote": rng.integers(20, 40, size=n) if shift else rng.integers(0, 3, size=n),
            "downvote": np.zeros(n, dtype=np.int64),
            "if_1": np.full(n, 4 if shift else 0, dtype=np.int64),
            "if_2": np.full(n, 10 if shift else 4, dtype=np.int64),
            "race": ["black" if shift else np.nan for _ in range(n)],
            "religion": ["none" if shift else np.nan for _ in range(n)],
            "gender": ["male" if shift else np.nan for _ in range(n)],
            "disability": [False] * n,
            "comment": [
                f"{'Shifted test vocabulary xkqp' if shift else 'Baseline train comment'} item {i}"
                for i in range(n)
            ],
        }
    )


def test_adversarial_validation_and_oov_audit(tmp_path: Path) -> None:
    tr_df = _make_mini_frame(40, shift=False)
    tr_df["label"] = [i % 4 for i in range(len(tr_df))]
    te_same = _make_mini_frame(30, shift=False)
    te_shift = _make_mini_frame(30, shift=True)

    same_adv = compute_adversarial_validation(tr_df, te_same, n_splits=3, max_tfidf_features=500)
    assert 0.0 <= same_adv["oof_roc_auc"] <= 1.0
    assert len(same_adv["fold_roc_aucs"]) == 3

    shift_adv = compute_adversarial_validation(tr_df, te_shift, n_splits=3, max_tfidf_features=500)
    assert shift_adv["oof_roc_auc"] > 0.90
    assert shift_adv["verdict"] == "shift_detected"
    assert len(shift_adv["top_discriminating_features"]) > 0

    oov = compute_test_oov_audit(
        pd.Series(["Hello world.", "Policy debate continues"]),
        pd.Series(["HELLO, world..", "Policy xzqpq unknown"]),
    )
    assert oov["raw_whitespace"]["test_oov_types"] > oov["light_normalized"]["test_oov_types"]
    assert oov["light_normalized"]["test_oov_types"] == 2
    assert oov["light_normalized"]["oov_perturbation_profile"]["oov_types_len_2_5_alpha_pct"] == pytest.approx(50.0)
    assert oov["light_normalized"]["oov_perturbation_profile"]["oov_types_vowelless_2_6_pct"] == pytest.approx(50.0)

    div = run_diversity_audit(tr_df, te_shift, n_splits=3, max_tfidf_features=500)
    assert div["dataset_sizes"] == {"train_rows": 40, "test_rows": 30}

    # Test CLI mode='diversity' end-to-end on tiny synthetic raw CSVs
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    tr_df.to_csv(raw_dir / "train.csv", index=False)
    te_shift.to_csv(raw_dir / "test.csv", index=False)
    pd.DataFrame({"ID": np.arange(1, len(te_shift) + 1), "label": 0}).to_csv(
        raw_dir / "Sample.csv", index=False
    )

    out = run_forensics_pipeline(tmp_path, mode="diversity")
    f_paths = ForensicsPaths.from_root(tmp_path)
    assert f_paths.diversity_path.exists()
    assert not f_paths.forensics_path.exists()
    assert "diversity" in out
