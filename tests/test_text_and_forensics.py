"""Unit tests for text utilities, parity statistics, duplicate noise floor, and perturbations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from comment_category_prediction.forensics import (
    analyze_duplicates_and_noise_floor,
    compute_categorical_psi_and_tvd,
    compute_numeric_psi,
)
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
