"""Text normalization, canonical hashing, subword token estimation, and perturbation checks."""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

_PUNCT_SPACE_RE = re.compile(r"[^\w\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_LOWER_ALPHA_WORD_RE = re.compile(r"\b[a-z]+\b")
_SUBWORD_CHUNK_RE = re.compile(r"[A-Za-z]+|[0-9]+|[^\w\s]")
_DOUBLE_DOT_RE = re.compile(r"(?<!\.)\.\.(?!\.)")
_DOUBLE_COMMA_RE = re.compile(r",,")
_VOWELS = frozenset("aeiouy")


def normalize_comment(text: object) -> str:
    """Lowercase, strip punctuation, and collapse whitespace."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    cleaned = _PUNCT_SPACE_RE.sub(" ", str(text).lower())
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def sha256_text(text: str) -> str:
    """Return hex SHA-256 digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_file_sha256(path: object, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 digest of a file without loading it entirely into memory."""
    from pathlib import Path

    h = hashlib.sha256()
    with Path(str(path)).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def build_canonical_comment_keys(
    comments: pd.Series,
    *,
    denoise_long_singletons: bool = True,
    min_corpus_size_for_denoise: int = 1000,
) -> pd.DataFrame:
    """Compute exact, normalized, and noise-robust canonical comment hashes.

    Guarantees strict hierarchy:
      identical raw text -> identical normalized text -> identical canonical hash.
    Singleton 2-5 char lowercase noise tokens are stripped only on large corpora
    when >= 4 tokens and >= 20 chars remain, preventing spurious collapses on short text.
    """
    raw_series = comments.fillna("").astype(str)
    norm_series = raw_series.map(normalize_comment)

    raw_texts = raw_series.tolist()
    norm_texts = norm_series.tolist()

    exact_hashes = [sha256_text(t) for t in raw_texts]
    norm_hashes = [
        sha256_text(nt) if nt else f"empty::{eh}"
        for nt, eh in zip(norm_texts, exact_hashes, strict=True)
    ]

    if denoise_long_singletons and len(raw_texts) >= min_corpus_size_for_denoise:
        token_counts: Counter[str] = Counter()
        for raw in raw_texts:
            token_counts.update(_LOWER_ALPHA_WORD_RE.findall(raw))

        denoised_texts: list[str] = []
        for raw, nt in zip(raw_texts, norm_texts, strict=True):
            if not nt:
                denoised_texts.append("")
                continue
            alnum_tokens = _ALNUM_TOKEN_RE.findall(raw.lower())
            kept = [
                tok
                for tok in alnum_tokens
                if not (2 <= len(tok) <= 5 and tok.isalpha() and token_counts[tok] == 1)
            ]
            candidate = " ".join(kept)
            if len(kept) >= 4 and len(candidate) >= 20:
                denoised_texts.append(candidate)
            else:
                denoised_texts.append(nt)
    else:
        denoised_texts = list(norm_texts)

    canonical_hashes = [
        sha256_text(dt) if dt else nh
        for dt, nh in zip(denoised_texts, norm_hashes, strict=True)
    ]

    return pd.DataFrame(
        {
            "raw_text": raw_texts,
            "norm_text": norm_texts,
            "denoised_text": denoised_texts,
            "exact_hash": exact_hashes,
            "norm_hash": norm_hashes,
            "canonical_hash": canonical_hashes,
        },
        index=comments.index,
    )


def estimate_subword_tokens(text: object) -> int:
    """Deterministic subword-proxy token count approximating BPE/SentencePiece length.

    Counts punctuation symbols individually, splits words > 5 chars into ~4-char subwords,
    splits digit sequences into ~3-digit chunks, and adds 2 boundary special tokens.
    """
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return 2
    s = str(text)
    if not s:
        return 2
    total = 2
    for piece in _SUBWORD_CHUNK_RE.findall(s):
        if piece[0].isalpha():
            n = len(piece)
            total += 1 if n <= 5 else 1 + math.ceil((n - 5) / 4)
        elif piece[0].isdigit():
            total += math.ceil(len(piece) / 3)
        else:
            total += 1
    return total


def compute_text_length_frame(comments: pd.Series) -> pd.DataFrame:
    """Compute character, whitespace word, and subword-proxy token lengths."""
    s = comments.fillna("").astype(str)
    char_len = s.str.len().to_numpy(dtype=np.int64)
    word_len = np.fromiter(
        (len(t.split()) for t in s.tolist()),
        dtype=np.int64,
        count=len(s),
    )
    subword_len = np.fromiter(
        (estimate_subword_tokens(t) for t in s.tolist()),
        dtype=np.int64,
        count=len(s),
    )
    return pd.DataFrame(
        {
            "char_len": char_len,
            "word_len": word_len,
            "subword_proxy_len": subword_len,
        },
        index=comments.index,
    )


def _flag_split_perturbation_rates(
    comments: pd.Series,
    combined_counts: Counter[str],
    common_vocab: frozenset[str],
    rare_vocab_limit: int = 3,
) -> dict[str, float]:
    """Compute synthetic typo/perturbation prevalence metrics for one split."""
    s = comments.fillna("").astype(str)
    has_double_dot = s.str.contains(_DOUBLE_DOT_RE, regex=True).to_numpy()
    has_double_comma = s.str.contains(_DOUBLE_COMMA_RE, regex=True).to_numpy()

    n = len(s)
    has_hapax_2_5 = np.zeros(n, dtype=bool)
    has_vowelless_2_6 = np.zeros(n, dtype=bool)
    has_space_shift = np.zeros(n, dtype=bool)

    for idx, text in enumerate(s.tolist()):
        lower_words = _LOWER_ALPHA_WORD_RE.findall(text)
        for tok in lower_words:
            tlen = len(tok)
            cnt = combined_counts[tok]
            if 2 <= tlen <= 5 and cnt == 1:
                has_hapax_2_5[idx] = True
            if 2 <= tlen <= 6 and cnt <= rare_vocab_limit and not (set(tok) & _VOWELS):
                has_vowelless_2_6[idx] = True

        ws_tokens = text.split()
        for a, b in itertools.pairwise(ws_tokens):
            if (
                len(a) >= 2
                and len(b) >= 2
                and a.isalpha()
                and b.isalpha()
                and a.islower()
                and b.islower()
                and (combined_counts[a] <= rare_vocab_limit or combined_counts[b] <= rare_vocab_limit)
            ):
                shift_right = a[:-1] in common_vocab and (a[-1] + b) in common_vocab
                shift_left = (a + b[0]) in common_vocab and b[1:] in common_vocab
                if shift_right or shift_left:
                    has_space_shift[idx] = True
                    break

    any_perturbation = (
        has_double_dot
        | has_double_comma
        | has_hapax_2_5
        | has_vowelless_2_6
        | has_space_shift
    )

    return {
        "double_dot_pct": round(float(has_double_dot.mean() * 100.0), 4),
        "double_comma_pct": round(float(has_double_comma.mean() * 100.0), 4),
        "hapax_2_5_lower_pct": round(float(has_hapax_2_5.mean() * 100.0), 4),
        "vowelless_rare_2_6_pct": round(float(has_vowelless_2_6.mean() * 100.0), 4),
        "space_shift_typo_pct": round(float(has_space_shift.mean() * 100.0), 4),
        "any_perturbation_pct": round(float(any_perturbation.mean() * 100.0), 4),
    }


def compute_perturbation_stats(
    train_comments: pd.Series,
    test_comments: pd.Series,
) -> dict[str, Any]:
    """Measure synthetic noise/typo prevalence symmetrically across train and test."""
    train_counts: Counter[str] = Counter()
    for text in train_comments.fillna("").astype(str).tolist():
        train_counts.update(_LOWER_ALPHA_WORD_RE.findall(text))

    test_counts: Counter[str] = Counter()
    for text in test_comments.fillna("").astype(str).tolist():
        test_counts.update(_LOWER_ALPHA_WORD_RE.findall(text))

    combined_counts = train_counts + test_counts
    min_common_freq = max(2, min(20, len(train_comments) // 50))
    common_vocab = frozenset(
        tok for tok, cnt in train_counts.items() if cnt >= min_common_freq
    )

    train_rates = _flag_split_perturbation_rates(train_comments, combined_counts, common_vocab)
    test_rates = _flag_split_perturbation_rates(test_comments, combined_counts, common_vocab)

    return {
        "train": train_rates,
        "test": test_rates,
        "common_vocab_size": len(common_vocab),
        "combined_hapax_2_5_vocab_count": sum(
            1 for tok, cnt in combined_counts.items() if cnt == 1 and 2 <= len(tok) <= 5
        ),
    }
