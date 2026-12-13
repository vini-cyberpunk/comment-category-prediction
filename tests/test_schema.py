"""Unit tests for raw schema validation and structural missingness checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from comment_category_prediction.config import TEST_COLUMNS, TRAIN_COLUMNS
from comment_category_prediction.forensics import analyze_structural_missingness
from comment_category_prediction.schema import validate_raw_dataframe, validate_sample_submission


def _make_sample_train(n: int = 8) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "created_date": [f"2024-01-0{(i % 8) + 1} 12:00:00+00:00" for i in range(n)],
            "post_id": [72, 39, 72, 120, 39, 72, 31, 73][:n],
            "emoticon_1": [0] * n,
            "emoticon_2": [0] * n,
            "emoticon_3": [0] * n,
            "upvote": [1, 2, 0, 3, 0, 1, 4, 0][:n],
            "downvote": [0] * n,
            "if_1": [0, 4, 0, 10, 0, 6, 0, 0][:n],
            "if_2": [4, 10, 4, 10, 6, 10, 4, 10][:n],
            "race": [np.nan, "none", np.nan, "black", np.nan, "white", np.nan, np.nan][:n],
            "religion": [np.nan, "none", np.nan, "muslim", np.nan, "none", np.nan, np.nan][:n],
            "gender": [np.nan, "female", np.nan, "none", np.nan, "male", np.nan, np.nan][:n],
            "disability": [False] * n,
            "comment": [f"Sample comment number {i}" for i in range(n)],
            "label": [0, 1, 0, 2, 0, 1, 0, 3][:n],
        }
    )


def test_validate_raw_dataframe_happy_path() -> None:
    df = _make_sample_train()
    summary = validate_raw_dataframe(
        df,
        name="train",
        expected_columns=TRAIN_COLUMNS,
        require_label=True,
    )
    assert summary["rows"] == 8
    assert summary["columns"] == 15
    assert summary["invalid_created_date_count"] == 0
    assert summary["target_distribution"]["0"]["count"] == 4


def test_validate_raw_dataframe_rejects_bad_schema_or_values() -> None:
    df = _make_sample_train()
    test_df = df.drop(columns=["label"])
    summary = validate_raw_dataframe(
        test_df,
        name="test",
        expected_columns=TEST_COLUMNS,
        require_label=False,
    )
    assert summary["rows"] == 8

    with pytest.raises(ValueError, match="schema mismatch"):
        validate_raw_dataframe(
            df.drop(columns=["post_id"]),
            name="train",
            expected_columns=TRAIN_COLUMNS,
            require_label=True,
        )

    bad_neg = df.copy()
    bad_neg.loc[0, "upvote"] = -1
    with pytest.raises(ValueError, match="negative counts"):
        validate_raw_dataframe(
            bad_neg,
            name="train",
            expected_columns=TRAIN_COLUMNS,
            require_label=True,
        )

    bad_lbl = df.copy()
    bad_lbl.loc[0, "label"] = 9
    with pytest.raises(ValueError, match="invalid labels"):
        validate_raw_dataframe(
            bad_lbl,
            name="train",
            expected_columns=TRAIN_COLUMNS,
            require_label=True,
        )

    bad_date = df.copy()
    bad_date.loc[0, "created_date"] = "not-a-timestamp"
    with pytest.raises(ValueError, match="unparseable timestamps"):
        validate_raw_dataframe(
            bad_date,
            name="train",
            expected_columns=TRAIN_COLUMNS,
            require_label=True,
        )


def test_validate_sample_submission() -> None:
    test_df = _make_sample_train(5).drop(columns=["label"])
    sample_df = pd.DataFrame({"ID": [1, 2, 3, 4, 5], "label": [0, 0, 0, 0, 0]})
    report = validate_sample_submission(sample_df, test_df)
    assert report["rows"] == 5
    assert report["id_max"] == 5

    bad_ids = pd.DataFrame({"ID": [0, 1, 2, 3, 4], "label": [0] * 5})
    with pytest.raises(ValueError, match="contiguous"):
        validate_sample_submission(bad_ids, test_df)


def test_structural_missingness_if1_alignment() -> None:
    df = _make_sample_train()
    report = analyze_structural_missingness(df)
    assert report["columns"]["race"]["exact_alignment_with_if1_eq_0"] is True
    assert report["columns"]["religion"]["exact_alignment_with_if1_eq_0"] is True
    assert report["columns"]["gender"]["exact_alignment_with_if1_eq_0"] is True
    assert report["columns"]["disability"]["exact_alignment_with_if1_eq_0"] is False

    broken = df.copy()
    broken.loc[1, "race"] = np.nan
    broken_report = analyze_structural_missingness(broken)
    assert broken_report["columns"]["race"]["exact_alignment_with_if1_eq_0"] is False
