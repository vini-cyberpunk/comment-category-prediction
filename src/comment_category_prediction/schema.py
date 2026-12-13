"""Raw dataset schema and contract validation."""

from __future__ import annotations

from typing import Any

import pandas as pd

from comment_category_prediction.config import (
    BOOLEAN_COLUMNS,
    NON_NEGATIVE_COUNT_COLUMNS,
    SAMPLE_COLUMNS,
    TARGET_COLUMN,
    TEST_COLUMNS,
    TEXT_COLUMN,
    TRAIN_COLUMNS,
    VALID_LABELS,
    ForensicsPaths,
)


def validate_raw_dataframe(
    df: pd.DataFrame,
    *,
    name: str,
    expected_columns: tuple[str, ...],
    require_label: bool,
) -> dict[str, Any]:
    """Validate schema, dtypes, timestamps, counts, and missingness for train/test."""
    actual_cols = tuple(df.columns)
    if actual_cols != expected_columns:
        missing = sorted(set(expected_columns) - set(actual_cols))
        extra = sorted(set(actual_cols) - set(expected_columns))
        raise ValueError(
            f"{name} schema mismatch. Expected {expected_columns}, got {actual_cols}. "
            f"Missing={missing}, Extra={extra}"
        )

    if len(df) == 0:
        raise ValueError(f"{name} dataframe is empty.")

    for col in NON_NEGATIVE_COUNT_COLUMNS:
        if df[col].isna().any():
            raise ValueError(f"{name}.{col} contains missing values.")
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"{name}.{col} must be numeric, got {df[col].dtype}.")
        if (df[col] < 0).any():
            raise ValueError(f"{name}.{col} contains negative counts.")

    if df["post_id"].isna().any() or not pd.api.types.is_integer_dtype(df["post_id"]):
        raise ValueError(f"{name}.post_id must be non-null integer dtype.")

    for col in BOOLEAN_COLUMNS:
        if df[col].isna().any() or not pd.api.types.is_bool_dtype(df[col]):
            raise ValueError(f"{name}.{col} must be non-null boolean dtype, got {df[col].dtype}.")

    parsed_dates = pd.to_datetime(df["created_date"], format="ISO8601", utc=True, errors="coerce")
    invalid_dates = int(parsed_dates.isna().sum())
    if invalid_dates > 0:
        raise ValueError(f"{name}.created_date has {invalid_dates} unparseable timestamps.")

    if require_label:
        if df[TARGET_COLUMN].isna().any():
            raise ValueError(f"{name}.{TARGET_COLUMN} contains missing values.")
        if not pd.api.types.is_integer_dtype(df[TARGET_COLUMN]):
            raise ValueError(f"{name}.{TARGET_COLUMN} must be integer dtype.")
        observed_labels = set(int(v) for v in df[TARGET_COLUMN].unique())
        if not observed_labels.issubset(set(VALID_LABELS)):
            raise ValueError(f"{name}.{TARGET_COLUMN} contains invalid labels: {observed_labels}")

    text_na = int(df[TEXT_COLUMN].isna().sum())
    text_str = df[TEXT_COLUMN].fillna("").astype(str)
    text_empty = int((text_str == "").sum())
    text_whitespace_only = int((text_str.str.strip() == "").sum())

    summary: dict[str, Any] = {
        "rows": len(df),
        "columns": df.shape[1],
        "column_names": list(actual_cols),
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
        "null_counts": {str(k): int(v) for k, v in df.isna().sum().items()},
        "text_null_count": text_na,
        "text_empty_count": text_empty,
        "text_whitespace_only_count": text_whitespace_only,
        "invalid_created_date_count": invalid_dates,
    }
    if require_label:
        vc = df[TARGET_COLUMN].value_counts().sort_index()
        summary["target_distribution"] = {
            str(int(str(k))): {
                "count": int(v),
                "pct": round(float(v / len(df) * 100.0), 4),
            }
            for k, v in vc.items()
        }
    return summary


def validate_sample_submission(
    sample_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Validate Sample.csv columns, row alignment with test.csv, and ID integrity."""
    actual_cols = tuple(sample_df.columns)
    if actual_cols != SAMPLE_COLUMNS:
        raise ValueError(f"Sample schema mismatch: expected {SAMPLE_COLUMNS}, got {actual_cols}")

    if len(sample_df) != len(test_df):
        raise ValueError(
            f"Sample row count ({len(sample_df)}) does not match test row count ({len(test_df)})."
        )

    if sample_df["ID"].isna().any() or sample_df["ID"].duplicated().any():
        raise ValueError("Sample.ID must be non-null and unique.")

    expected_ids = pd.RangeIndex(start=1, stop=len(test_df) + 1)
    if not (sample_df["ID"].to_numpy() == expected_ids.to_numpy()).all():
        raise ValueError("Sample.ID must be contiguous 1..len(test).")

    return {
        "rows": len(sample_df),
        "columns": list(actual_cols),
        "id_min": int(sample_df["ID"].min()),
        "id_max": int(sample_df["ID"].max()),
        "placeholder_label_counts": {
            str(k): int(v) for k, v in sample_df["label"].value_counts().sort_index().items()
        },
    }


def load_and_validate_raw_data(
    paths: ForensicsPaths,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load raw CSV files and validate all schema contracts."""
    train_df = pd.read_csv(paths.train_path)
    test_df = pd.read_csv(paths.test_path)
    sample_df = pd.read_csv(paths.sample_path)

    train_summary = validate_raw_dataframe(
        train_df,
        name="train",
        expected_columns=TRAIN_COLUMNS,
        require_label=True,
    )
    test_summary = validate_raw_dataframe(
        test_df,
        name="test",
        expected_columns=TEST_COLUMNS,
        require_label=False,
    )
    sample_summary = validate_sample_submission(sample_df, test_df)

    schema_report = {
        "train": train_summary,
        "test": test_summary,
        "sample": sample_summary,
    }
    return train_df, test_df, sample_df, schema_report
