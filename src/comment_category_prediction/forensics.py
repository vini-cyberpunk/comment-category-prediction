"""Deep data forensics, train-vs-test parity, and leakage/noise diagnostics."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, hstack
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, mutual_info_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from comment_category_prediction.compat import make_logistic_regression
from comment_category_prediction.config import (
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
    TEXT_COLUMN,
)
from comment_category_prediction.text_utils import (
    build_canonical_comment_keys,
    compute_perturbation_stats,
    compute_text_length_frame,
)


def compute_ks_parity(train_vals: pd.Series, test_vals: pd.Series) -> dict[str, float]:
    """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
    a = train_vals.dropna().to_numpy(dtype=np.float64)
    b = test_vals.dropna().to_numpy(dtype=np.float64)
    res = ks_2samp(a, b)
    return {
        "ks_stat": round(float(res.statistic), 6),
        "p_value": round(float(res.pvalue), 6),
    }


def compute_numeric_psi(
    train_vals: pd.Series,
    test_vals: pd.Series,
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between train and test numeric arrays."""
    a = train_vals.dropna().to_numpy(dtype=np.float64)
    b = test_vals.dropna().to_numpy(dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        raise ValueError("Cannot compute PSI on empty series.")

    unique_train = np.unique(a)
    if len(unique_train) == 1:
        interior = np.array([unique_train[0]], dtype=np.float64)
    elif len(unique_train) <= 15:
        interior = (unique_train[:-1] + unique_train[1:]) / 2.0
    else:
        q_edges = np.quantile(a, np.linspace(0.0, 1.0, n_bins + 1))
        interior = np.unique(q_edges[1:-1])
        if len(interior) == 0:
            interior = np.array([unique_train[0]], dtype=np.float64)

    n_buckets = len(interior) + 1
    tr_idx = np.searchsorted(interior, a, side="right")
    te_idx = np.searchsorted(interior, b, side="right")

    tr_counts = np.bincount(tr_idx, minlength=n_buckets).astype(np.float64)
    te_counts = np.bincount(te_idx, minlength=n_buckets).astype(np.float64)

    tr_pct = np.clip(tr_counts / tr_counts.sum(), eps, None)
    te_pct = np.clip(te_counts / te_counts.sum(), eps, None)
    tr_pct /= tr_pct.sum()
    te_pct /= te_pct.sum()

    psi = float(np.sum((te_pct - tr_pct) * np.log(te_pct / tr_pct)))
    return round(psi, 6)


def compute_categorical_psi_and_tvd(
    train_series: pd.Series,
    test_series: pd.Series,
    *,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute PSI, Total Variation Distance, and category distributions with explicit nulls."""
    tr_s = train_series.fillna("<MISSING>").astype(str)
    te_s = test_series.fillna("<MISSING>").astype(str)

    tr_vc = tr_s.value_counts(normalize=True)
    te_vc = te_s.value_counts(normalize=True)
    cats = sorted(set(tr_vc.index) | set(te_vc.index))

    p_tr = np.array([float(tr_vc.get(c, 0.0)) for c in cats], dtype=np.float64)
    p_te = np.array([float(te_vc.get(c, 0.0)) for c in cats], dtype=np.float64)

    tvd = float(0.5 * np.abs(p_tr - p_te).sum())
    max_abs_diff_pp = float(np.abs(p_tr - p_te).max() * 100.0)

    p_tr_s = np.clip(p_tr, eps, None)
    p_te_s = np.clip(p_te, eps, None)
    p_tr_s /= p_tr_s.sum()
    p_te_s /= p_te_s.sum()
    psi = float(np.sum((p_te_s - p_tr_s) * np.log(p_te_s / p_tr_s)))

    return {
        "n_categories_union": len(cats),
        "train_missing_pct": round(float(train_series.isna().mean() * 100.0), 4),
        "test_missing_pct": round(float(test_series.isna().mean() * 100.0), 4),
        "psi": round(psi, 6),
        "tvd": round(tvd, 6),
        "max_abs_diff_pp": round(max_abs_diff_pp, 4),
        "category_shares_pct": {
            cat: {
                "train_pct": round(float(tr_vc.get(cat, 0.0) * 100.0), 4),
                "test_pct": round(float(te_vc.get(cat, 0.0) * 100.0), 4),
            }
            for cat in cats
        },
    }


def analyze_structural_missingness(df: pd.DataFrame) -> dict[str, Any]:
    """Verify whether race/religion/gender missingness aligns exactly with if_1 == 0."""
    if1_zero = df["if_1"] == 0
    n_zero = int(if1_zero.sum())
    n_pos = int((~if1_zero).sum())

    cols_report: dict[str, Any] = {}
    for col in (*CATEGORICAL_COLUMNS, "disability"):
        na = df[col].isna()
        na_when_zero = int((na & if1_zero).sum())
        na_when_pos = int((na & ~if1_zero).sum())
        cols_report[col] = {
            "total_na": int(na.sum()),
            "total_na_pct": round(float(na.mean() * 100.0), 4),
            "na_when_if1_eq_0": na_when_zero,
            "na_when_if1_gt_0": na_when_pos,
            "exact_alignment_with_if1_eq_0": bool(na_when_zero == n_zero and na_when_pos == 0),
        }

    return {
        "rows": len(df),
        "if_1_eq_0_rows": n_zero,
        "if_1_gt_0_rows": n_pos,
        "columns": cols_report,
    }


def _summarize_duplicate_tier(
    train_key: pd.Series,
    test_key: pd.Series,
    y: pd.Series,
) -> dict[str, Any]:
    """Compute within-train duplicates, train-vs-test overlap, and label disagreement floor."""
    n_train = len(train_key)
    n_test = len(test_key)
    train_unique = int(train_key.nunique())

    df_grp = pd.DataFrame({"key": train_key.to_numpy(), "label": y.to_numpy()})
    vc_counts = df_grp.groupby(["key", "label"]).size().unstack(fill_value=0)
    group_sizes = vc_counts.sum(axis=1)
    multi_mask = group_sizes > 1

    multi_sizes = group_sizes[multi_mask]
    multi_vc = vc_counts.loc[multi_mask]

    n_multi_groups = int(multi_mask.sum())
    n_multi_rows = int(multi_sizes.sum())
    n_extra_dup_rows = int(n_train - train_unique)

    n_unique_labels_per_multi = (multi_vc > 0).sum(axis=1)
    conflicting_mask = n_unique_labels_per_multi > 1
    n_conflicting_groups = int(conflicting_mask.sum())
    n_rows_in_conflicting_groups = int(multi_sizes[conflicting_mask].sum())

    minority_disagreements = int((multi_sizes - multi_vc.max(axis=1)).sum())
    noise_floor_multi_pct = (
        round(float(minority_disagreements / n_multi_rows * 100.0), 4)
        if n_multi_rows > 0
        else 0.0
    )

    train_key_set = set(train_key.tolist())
    test_in_train = test_key.isin(train_key_set)
    n_test_overlap = int(test_in_train.sum())
    n_test_unique_overlap = int(test_key[test_in_train].nunique())

    return {
        "train_unique_groups": train_unique,
        "train_multi_row_groups": n_multi_groups,
        "train_rows_in_multi_groups": n_multi_rows,
        "train_rows_in_multi_groups_pct": round(float(n_multi_rows / n_train * 100.0), 4),
        "train_extra_duplicate_rows": n_extra_dup_rows,
        "train_extra_duplicate_pct": round(float(n_extra_dup_rows / n_train * 100.0), 4),
        "train_max_group_size": int(group_sizes.max()),
        "train_conflicting_groups": n_conflicting_groups,
        "train_conflicting_group_pct_of_multi": (
            round(float(n_conflicting_groups / n_multi_groups * 100.0), 4)
            if n_multi_groups > 0
            else 0.0
        ),
        "train_rows_in_conflicting_groups": n_rows_in_conflicting_groups,
        "train_rows_in_conflicting_pct": round(
            float(n_rows_in_conflicting_groups / n_train * 100.0), 4
        ),
        "train_minority_label_disagreements": minority_disagreements,
        "noise_floor_among_multi_rows_pct": noise_floor_multi_pct,
        "noise_floor_lower_bound_train_pct": round(
            float(minority_disagreements / n_train * 100.0), 4
        ),
        "test_rows_matching_train": n_test_overlap,
        "test_rows_matching_train_pct": round(float(n_test_overlap / n_test * 100.0), 4),
        "test_unique_keys_matching_train": n_test_unique_overlap,
    }


def analyze_duplicates_and_noise_floor(
    train_comments: pd.Series,
    test_comments: pd.Series,
    y: pd.Series,
) -> dict[str, Any]:
    """Run duplicate & label-noise forensics across exact, normalized, and denoised keys."""
    combined = pd.concat(
        [train_comments.reset_index(drop=True), test_comments.reset_index(drop=True)],
        ignore_index=True,
    )
    n_train = len(train_comments)
    combined_keys = build_canonical_comment_keys(combined, denoise_long_singletons=True)
    tr_keys = combined_keys.iloc[:n_train].reset_index(drop=True)
    te_keys = combined_keys.iloc[n_train:].reset_index(drop=True)

    # Also compute train-only canonical keys (used for leak-free CV grouping without looking at test)
    tr_only_keys = build_canonical_comment_keys(train_comments, denoise_long_singletons=True)

    return {
        "exact": _summarize_duplicate_tier(tr_keys["exact_hash"], te_keys["exact_hash"], y),
        "normalized": _summarize_duplicate_tier(tr_keys["norm_hash"], te_keys["norm_hash"], y),
        "canonical_denoised_combined": _summarize_duplicate_tier(
            tr_keys["canonical_hash"], te_keys["canonical_hash"], y
        ),
        "canonical_denoised_train_only_groups": int(tr_only_keys["canonical_hash"].nunique()),
    }


def _legacy_if1_bin(x: int) -> str:
    if x == 0:
        return "zero"
    if 0 < x <= 4:
        return "low"
    if 5 <= x < 500:
        return "mid"
    return "high"


def _legacy_if2_bin(x: int) -> str:
    if x <= 8:
        return "low"
    if 8 < x <= 500:
        return "mid"
    return "high"


def _feature_target_signal(feature: pd.Series, y: pd.Series) -> dict[str, Any]:
    """Compute MI, Cramers V, and single-feature majority-class lookup metrics."""
    mi = float(mutual_info_score(y, feature))
    ct = pd.crosstab(feature, y)
    chi2, p_val, _, _ = chi2_contingency(ct)
    n = len(y)
    min_dim = max(1, min(ct.shape) - 1)
    cramers_v = float(np.sqrt(chi2 / (n * min_dim)))

    majority_map = y.groupby(feature).agg(lambda s: int(s.mode().iloc[0]))
    pred = feature.map(majority_map)
    acc = float((y == pred).mean())
    macro_f1 = float(f1_score(y, pred, average="macro"))

    return {
        "n_unique": int(feature.nunique()),
        "mutual_info_nats": round(mi, 6),
        "cramers_v": round(cramers_v, 6),
        "chi2_p_value": float(p_val),
        "lookup_accuracy": round(acc, 6),
        "lookup_macro_f1": round(macro_f1, 6),
    }


def analyze_if_regimes_and_post_id(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Quantify if_1/if_2 discrete regime structure, signal lost by legacy binning, and post_id."""
    y = train[TARGET_COLUMN]

    if1_binned = pd.Series(
        [_legacy_if1_bin(int(v)) for v in train["if_1"].tolist()],
        index=train.index,
    )
    if2_binned = pd.Series(
        [_legacy_if2_bin(int(v)) for v in train["if_2"].tolist()],
        index=train.index,
    )
    joint_binned = if1_binned + "__" + if2_binned
    joint_raw = train["if_1"].astype(str) + "__" + train["if_2"].astype(str)

    signal_table = {
        "if1_binned_legacy": _feature_target_signal(if1_binned, y),
        "if1_raw": _feature_target_signal(train["if_1"], y),
        "if2_binned_legacy": _feature_target_signal(if2_binned, y),
        "if2_raw": _feature_target_signal(train["if_2"], y),
        "joint_binned_legacy": _feature_target_signal(joint_binned, y),
        "joint_raw": _feature_target_signal(joint_raw, y),
        "post_id": _feature_target_signal(train["post_id"], y),
    }

    if2_regimes: list[dict[str, Any]] = []
    regime_bounds: list[tuple[str, int | None, int | None]] = [
        ("if_2<=3", None, 3),
        ("if_2==4", 4, 4),
        ("5<=if_2<=8", 5, 8),
        ("if_2==9", 9, 9),
        ("if_2==10", 10, 10),
        ("11<=if_2<=19", 11, 19),
        ("20<=if_2<=49", 20, 49),
        ("50<=if_2<=499", 50, 499),
        ("if_2>=500", 500, None),
    ]
    for label_name, lo, hi in regime_bounds:
        tr_m = pd.Series(True, index=train.index)
        te_m = pd.Series(True, index=test.index)
        if lo is not None:
            tr_m &= train["if_2"] >= lo
            te_m &= test["if_2"] >= lo
        if hi is not None:
            tr_m &= train["if_2"] <= hi
            te_m &= test["if_2"] <= hi
        dist = (
            train.loc[tr_m, TARGET_COLUMN].value_counts(normalize=True).sort_index().to_dict()
            if tr_m.any()
            else {}
        )
        if2_regimes.append(
            {
                "regime": label_name,
                "train_count": int(tr_m.sum()),
                "train_pct": round(float(tr_m.mean() * 100.0), 4),
                "test_count": int(te_m.sum()),
                "test_pct": round(float(te_m.mean() * 100.0), 4),
                "label_shares_pct": {
                    str(int(str(k))): round(float(v * 100.0), 2) for k, v in dist.items()
                },
            }
        )

    tr_pids = set(int(v) for v in train["post_id"].unique())
    te_pids = set(int(v) for v in test["post_id"].unique())
    overlap_pids = tr_pids & te_pids
    train_only_pids = tr_pids - te_pids
    test_only_pids = te_pids - tr_pids

    pid_parity = compute_categorical_psi_and_tvd(
        train["post_id"].astype(str),
        test["post_id"].astype(str),
    )

    tr_pid_vc = train["post_id"].value_counts()
    te_pid_vc = test["post_id"].value_counts()
    top_post_ids: list[dict[str, Any]] = []
    for pid, cnt in tr_pid_vc.head(10).items():
        pid_int = int(str(pid))
        pid_dist = train.loc[train["post_id"] == pid_int, TARGET_COLUMN].value_counts(normalize=True)
        top_post_ids.append(
            {
                "post_id": pid_int,
                "train_count": int(cnt),
                "train_pct": round(float(cnt / len(train) * 100.0), 4),
                "test_count": int(te_pid_vc.get(pid_int, 0)),
                "test_pct": round(float(te_pid_vc.get(pid_int, 0) / len(test) * 100.0), 4),
                "label_shares_pct": {
                    str(lbl): round(float(pid_dist.get(lbl, 0.0) * 100.0), 2)
                    for lbl in (0, 1, 2, 3)
                },
            }
        )

    return {
        "signal_comparison": signal_table,
        "legacy_binning_mi_loss_nats": {
            "if1_raw_minus_binned": round(
                signal_table["if1_raw"]["mutual_info_nats"]
                - signal_table["if1_binned_legacy"]["mutual_info_nats"],
                6,
            ),
            "if2_raw_minus_binned": round(
                signal_table["if2_raw"]["mutual_info_nats"]
                - signal_table["if2_binned_legacy"]["mutual_info_nats"],
                6,
            ),
            "joint_raw_minus_binned": round(
                signal_table["joint_raw"]["mutual_info_nats"]
                - signal_table["joint_binned_legacy"]["mutual_info_nats"],
                6,
            ),
        },
        "if2_regimes": if2_regimes,
        "post_id_audit": {
            "train_unique": len(tr_pids),
            "test_unique": len(te_pids),
            "overlap_count": len(overlap_pids),
            "train_only_count": len(train_only_pids),
            "train_only_rows": int(train["post_id"].isin(train_only_pids).sum()),
            "test_only_count": len(test_only_pids),
            "test_rows_seen_in_train_pct": round(
                float(test["post_id"].isin(tr_pids).mean() * 100.0), 4
            ),
            "top2_post_ids_combined_train_pct": round(
                float(tr_pid_vc.head(2).sum() / len(train) * 100.0), 4
            ),
            "train_group_size_min": int(tr_pid_vc.min()),
            "train_group_size_median": float(tr_pid_vc.median()),
            "train_group_size_max": int(tr_pid_vc.max()),
            "share_psi": pid_parity["psi"],
            "share_tvd": pid_parity["tvd"],
            "top_10_post_ids": top_post_ids,
        },
    }


def analyze_temporal_parity(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Analyze created_date time spans, monthly volume parity, and monthly target drift."""
    tr_dt = pd.to_datetime(train["created_date"], format="ISO8601", utc=True)
    te_dt = pd.to_datetime(test["created_date"], format="ISO8601", utc=True)

    tr_ym = tr_dt.dt.strftime("%Y-%m")
    te_ym = te_dt.dt.strftime("%Y-%m")

    ym_parity = compute_categorical_psi_and_tvd(tr_ym, te_ym)
    months = sorted(set(tr_ym.unique()) | set(te_ym.unique()))

    tr_counts = tr_ym.value_counts()
    te_counts = te_ym.value_counts()
    monthly_rows: list[dict[str, Any]] = []
    for m in months:
        tr_c = int(tr_counts.get(m, 0))
        te_c = int(te_counts.get(m, 0))
        monthly_rows.append(
            {
                "month": m,
                "train_count": tr_c,
                "test_count": te_c,
                "train_pct": round(float(tr_c / len(train) * 100.0), 4),
                "test_pct": round(float(te_c / len(test) * 100.0), 4),
            }
        )

    # Monthly class distribution in train (for months with >= 500 samples to avoid tiny-N noise)
    ym_df = pd.DataFrame({"month": tr_ym, "label": train[TARGET_COLUMN]})
    ym_ct = pd.crosstab(ym_df["month"], ym_df["label"], normalize="index") * 100.0
    ym_n = ym_df.groupby("month").size()
    major_months = ym_ct.loc[ym_n >= 500]
    class_drift = {
        str(lbl): {
            "min_pct": round(float(major_months[lbl].min()), 2),
            "max_pct": round(float(major_months[lbl].max()), 2),
        }
        for lbl in (0, 1, 2, 3)
        if not major_months.empty
    }

    return {
        "train_min_utc": tr_dt.min().isoformat(),
        "train_max_utc": tr_dt.max().isoformat(),
        "test_min_utc": te_dt.min().isoformat(),
        "test_max_utc": te_dt.max().isoformat(),
        "train_is_sorted": bool(tr_dt.is_monotonic_increasing),
        "test_is_sorted": bool(te_dt.is_monotonic_increasing),
        "monthly_volume_psi": ym_parity["psi"],
        "monthly_volume_tvd": ym_parity["tvd"],
        "monthly_max_abs_diff_pp": ym_parity["max_abs_diff_pp"],
        "split_type_verdict": (
            "random_stratified_across_time"
            if ym_parity["psi"] < 0.01 and ym_parity["tvd"] < 0.02
            else "temporal_shift_detected"
        ),
        "monthly_volumes": monthly_rows,
        "train_major_months_class_range_pct": class_drift,
    }


def _length_percentiles(series: pd.Series) -> dict[str, float]:
    q = series.quantile([0.5, 0.9, 0.95, 0.99, 1.0])
    return {
        "mean": round(float(series.mean()), 2),
        "p50": float(q.loc[0.5]),
        "p90": float(q.loc[0.9]),
        "p95": float(q.loc[0.95]),
        "p99": float(q.loc[0.99]),
        "max": float(q.loc[1.0]),
    }


def analyze_text_lengths_and_minority_classes(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, Any]:
    """Compute text length percentiles, Transformer max_len coverage, and minority class profiles."""
    tr_len = compute_text_length_frame(train[TEXT_COLUMN])
    te_len = compute_text_length_frame(test[TEXT_COLUMN])

    length_stats: dict[str, Any] = {}
    for col in ("char_len", "word_len", "subword_proxy_len"):
        length_stats[col] = {
            "train": _length_percentiles(tr_len[col]),
            "test": _length_percentiles(te_len[col]),
            **compute_ks_parity(tr_len[col], te_len[col]),
            "psi": compute_numeric_psi(tr_len[col], te_len[col]),
        }

    coverage: dict[str, dict[str, float]] = {}
    for max_len in (128, 192, 256, 384, 512):
        coverage[str(max_len)] = {
            "train_pct": round(float((tr_len["subword_proxy_len"] <= max_len).mean() * 100.0), 4),
            "test_pct": round(float((te_len["subword_proxy_len"] <= max_len).mean() * 100.0), 4),
        }

    # Class profiles (especially minority Classes 1 & 3)
    class_profiles: dict[str, Any] = {}
    has_any_identity = (
        (train["race"].fillna("none") != "none")
        | (train["religion"].fillna("none") != "none")
        | (train["gender"].fillna("none") != "none")
        | train["disability"]
    )
    enriched = pd.DataFrame(
        {
            "label": train[TARGET_COLUMN],
            "if1_gt_0": (train["if_1"] > 0).astype(float),
            "if2_eq_4": (train["if_2"] == 4).astype(float),
            "if2_ge_10": (train["if_2"] >= 10).astype(float),
            "has_identity_tag": has_any_identity.astype(float),
            "disability": train["disability"].astype(float),
            "upvote": train["upvote"].astype(float),
            "downvote": train["downvote"].astype(float),
            "char_len": tr_len["char_len"].astype(float),
            "word_len": tr_len["word_len"].astype(float),
        }
    )
    for lbl in (0, 1, 2, 3):
        sub = enriched[enriched["label"] == lbl]
        class_profiles[str(lbl)] = {
            "count": len(sub),
            "pct": round(float(len(sub) / len(train) * 100.0), 4),
            "if1_gt_0_pct": round(float(sub["if1_gt_0"].mean() * 100.0), 2),
            "if2_eq_4_pct": round(float(sub["if2_eq_4"].mean() * 100.0), 2),
            "if2_ge_10_pct": round(float(sub["if2_ge_10"].mean() * 100.0), 2),
            "has_identity_tag_pct": round(float(sub["has_identity_tag"].mean() * 100.0), 2),
            "disability_pct": round(float(sub["disability"].mean() * 100.0), 2),
            "mean_upvote": round(float(sub["upvote"].mean()), 3),
            "mean_downvote": round(float(sub["downvote"].mean()), 3),
            "median_word_len": float(sub["word_len"].median()),
        }

    minority_samples: dict[str, list[dict[str, Any]]] = {}
    for lbl in (1, 3):
        sub_df = train[train[TARGET_COLUMN] == lbl].sample(
            n=min(5, int((train[TARGET_COLUMN] == lbl).sum())),
            random_state=42,
        )
        samples: list[dict[str, Any]] = []
        for idx, row in sub_df.iterrows():
            samples.append(
                {
                    "row_id": int(idx) if isinstance(idx, (int, np.integer)) else 0,
                    "post_id": int(row["post_id"]),
                    "if_1": int(row["if_1"]),
                    "if_2": int(row["if_2"]),
                    "race": None if pd.isna(row["race"]) else str(row["race"]),
                    "religion": None if pd.isna(row["religion"]) else str(row["religion"]),
                    "gender": None if pd.isna(row["gender"]) else str(row["gender"]),
                    "disability": bool(row["disability"]),
                    "upvote": int(row["upvote"]),
                    "downvote": int(row["downvote"]),
                    "comment_snippet": str(row[TEXT_COLUMN])[:240],
                }
            )
        minority_samples[str(lbl)] = samples

    return {
        "length_percentiles": length_stats,
        "subword_max_len_coverage": coverage,
        "recommended_transformer_max_len": 256,
        "class_profiles": class_profiles,
        "minority_class_samples": minority_samples,
    }


def run_full_forensics(
    train: pd.DataFrame,
    test: pd.DataFrame,
    sample: pd.DataFrame,
    schema_report: dict[str, Any],
) -> dict[str, Any]:
    """Execute complete Stage 1 forensic audit and train-vs-test parity analysis."""
    numeric_parity: dict[str, Any] = {}
    for col in NUMERIC_COLUMNS:
        numeric_parity[col] = {
            "train_min": float(train[col].min()),
            "train_median": float(train[col].median()),
            "train_p99": float(train[col].quantile(0.99)),
            "train_max": float(train[col].max()),
            "test_min": float(test[col].min()),
            "test_median": float(test[col].median()),
            "test_p99": float(test[col].quantile(0.99)),
            "test_max": float(test[col].max()),
            **compute_ks_parity(train[col], test[col]),
            "psi": compute_numeric_psi(train[col], test[col]),
        }

    categorical_parity: dict[str, Any] = {}
    for col in (*CATEGORICAL_COLUMNS, "disability"):
        categorical_parity[col] = compute_categorical_psi_and_tvd(train[col], test[col])

    structural_missingness = {
        "train": analyze_structural_missingness(train),
        "test": analyze_structural_missingness(test),
    }

    duplicates_and_noise = analyze_duplicates_and_noise_floor(
        train[TEXT_COLUMN],
        test[TEXT_COLUMN],
        train[TARGET_COLUMN],
    )

    if_regimes_and_post_id = analyze_if_regimes_and_post_id(train, test)
    temporal_parity = analyze_temporal_parity(train, test)
    text_and_minority = analyze_text_lengths_and_minority_classes(train, test)
    perturbations = compute_perturbation_stats(train[TEXT_COLUMN], test[TEXT_COLUMN])

    return {
        "schema": schema_report,
        "dataset_sizes": {
            "train_rows": len(train),
            "test_rows": len(test),
            "sample_rows": len(sample),
            "total_rows": len(train) + len(test),
            "train_share_pct": round(float(len(train) / (len(train) + len(test)) * 100.0), 4),
            "test_share_pct": round(float(len(test) / (len(train) + len(test)) * 100.0), 4),
        },
        "structural_missingness": structural_missingness,
        "numeric_parity": numeric_parity,
        "categorical_parity": categorical_parity,
        "temporal_parity": temporal_parity,
        "duplicates_and_noise_floor": duplicates_and_noise,
        "if_regimes_and_post_id": if_regimes_and_post_id,
        "text_and_minority_classes": text_and_minority,
        "synthetic_perturbations": perturbations,
    }


_LIGHT_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
_VOWELS = frozenset("aeiouy")


def compute_adversarial_validation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    n_splits: int = 3,
    max_tfidf_features: int = 40_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run 3-fold adversarial validation (train=0 vs test=1) on tabular + TF-IDF features."""
    n_train = len(train_df)
    n_test = len(test_df)
    combined = pd.concat(
        [
            train_df.drop(columns=[TARGET_COLUMN], errors="ignore").reset_index(drop=True),
            test_df.drop(columns=[TARGET_COLUMN], errors="ignore").reset_index(drop=True),
        ],
        ignore_index=True,
    )
    y_adv = np.concatenate(
        [
            np.zeros(n_train, dtype=np.int64),
            np.ones(n_test, dtype=np.int64),
        ]
    )

    text_series = combined[TEXT_COLUMN].fillna("").astype(str)
    text_list = text_series.tolist()

    num_frame = pd.DataFrame(
        {
            "post_id": combined["post_id"].to_numpy(dtype=np.float32),
            "emoticon_1": combined["emoticon_1"].to_numpy(dtype=np.float32),
            "emoticon_2": combined["emoticon_2"].to_numpy(dtype=np.float32),
            "emoticon_3": combined["emoticon_3"].to_numpy(dtype=np.float32),
            "upvote": combined["upvote"].to_numpy(dtype=np.float32),
            "downvote": combined["downvote"].to_numpy(dtype=np.float32),
            "if_1": combined["if_1"].to_numpy(dtype=np.float32),
            "if_2": combined["if_2"].to_numpy(dtype=np.float32),
            "disability": combined["disability"].astype(np.int64).to_numpy(dtype=np.float32),
            "char_len": text_series.str.len().to_numpy(dtype=np.float32),
            "word_len": np.fromiter(
                (len(t.split()) for t in text_list),
                dtype=np.float32,
                count=len(text_list),
            ),
        }
    )
    num_cols = list(num_frame.columns)
    num_mat = num_frame.to_numpy(dtype=np.float32)

    cat_frame = pd.DataFrame(
        {
            col: combined[col].where(combined[col].notna(), "<MISSING>").astype(str)
            for col in CATEGORICAL_COLUMNS
        }
    )

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_preds = np.zeros(len(combined), dtype=np.float64)
    fold_aucs: list[float] = []
    coef_sums: dict[str, float] = {}

    for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(num_mat, y_adv)):
        scaler = StandardScaler()
        x_num_tr = csr_matrix(
            np.clip(scaler.fit_transform(num_mat[tr_idx]), -10.0, 10.0).astype(np.float32)
        )
        x_num_va = csr_matrix(
            np.clip(scaler.transform(num_mat[va_idx]), -10.0, 10.0).astype(np.float32)
        )

        ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
        x_cat_tr = ohe.fit_transform(cat_frame.iloc[tr_idx])
        x_cat_va = ohe.transform(cat_frame.iloc[va_idx])

        eff_min_df = min(5, max(1, len(tr_idx) // 50))
        tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=eff_min_df,
            max_features=max_tfidf_features,
            sublinear_tf=True,
            dtype=np.float32,
            token_pattern=r"(?u)\b\w+\b",
        )
        x_txt_tr = tfidf.fit_transform(text_series.iloc[tr_idx])
        x_txt_va = tfidf.transform(text_series.iloc[va_idx])

        x_tr = csr_matrix(hstack([x_num_tr, x_cat_tr, x_txt_tr]).tocsr())
        x_va = csr_matrix(hstack([x_num_va, x_cat_va, x_txt_va]).tocsr())

        clf = make_logistic_regression(
            alpha=1.0,
            max_iter=150,
            tol=1e-3,
            solver="lbfgs",
            random_state=seed + fold_idx,
        )
        clf.fit(x_tr, y_adv[tr_idx])
        va_probs = np.asarray(clf.predict_proba(x_va), dtype=np.float64)[:, 1]
        oof_preds[va_idx] = va_probs
        fold_aucs.append(round(float(roc_auc_score(y_adv[va_idx], va_probs)), 6))

        feat_names = (
            num_cols
            + [f"cat::{name}" for name in ohe.get_feature_names_out(list(CATEGORICAL_COLUMNS))]
            + [f"tfidf::{name}" for name in tfidf.get_feature_names_out()]
        )
        coefs: NDArray[np.float64] = np.asarray(clf.coef_, dtype=np.float64).ravel()
        for fname, val in zip(feat_names, coefs.tolist(), strict=True):
            coef_sums[fname] = coef_sums.get(fname, 0.0) + float(val)

    oof_auc = round(float(roc_auc_score(y_adv, oof_preds)), 6)
    shift_detected = oof_auc > 0.52
    top_features: list[dict[str, Any]] = []
    if shift_detected:
        ranked = sorted(
            (
                (fname, total / float(n_splits))
                for fname, total in coef_sums.items()
            ),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )[:15]
        for fname, mean_coef in ranked:
            top_features.append(
                {
                    "feature": fname,
                    "mean_coef": round(float(mean_coef), 6),
                    "abs_coef": round(float(abs(mean_coef)), 6),
                    "direction": "test_enriched" if mean_coef > 0.0 else "train_enriched",
                }
            )

    return {
        "n_splits": n_splits,
        "train_rows": n_train,
        "test_rows": n_test,
        "oof_roc_auc": oof_auc,
        "fold_roc_aucs": fold_aucs,
        "shift_threshold_auc": 0.52,
        "verdict": "shift_detected" if shift_detected else "indistinguishable",
        "top_discriminating_features": top_features,
    }


def _evaluate_oov_mode(
    train_texts: list[str],
    test_texts: list[str],
    *,
    light_normalize: bool,
) -> dict[str, Any]:
    def _tokenize(text: str) -> list[str]:
        if light_normalize:
            return _LIGHT_WORD_RE.findall(text.lower())
        return text.split()

    train_vocab: set[str] = set()
    for text in train_texts:
        train_vocab.update(_tokenize(text))

    test_counts: Counter[str] = Counter()
    test_total_tokens = 0
    rows_with_oov = 0
    for text in test_texts:
        toks = _tokenize(text)
        test_total_tokens += len(toks)
        test_counts.update(toks)
        if any(tok not in train_vocab for tok in toks):
            rows_with_oov += 1

    oov_counts = Counter({tok: cnt for tok, cnt in test_counts.items() if tok not in train_vocab})
    test_vocab_size = len(test_counts)
    test_oov_types = len(oov_counts)
    test_oov_occ = int(sum(oov_counts.values()))

    result: dict[str, Any] = {
        "train_vocab_size": len(train_vocab),
        "test_vocab_size": test_vocab_size,
        "test_oov_types": test_oov_types,
        "test_type_oov_pct": round(float(test_oov_types / max(test_vocab_size, 1) * 100.0), 4),
        "test_total_tokens": test_total_tokens,
        "test_oov_token_occurrences": test_oov_occ,
        "test_token_mass_oov_pct": round(float(test_oov_occ / max(test_total_tokens, 1) * 100.0), 4),
        "test_rows_with_oov_pct": round(float(rows_with_oov / max(len(test_texts), 1) * 100.0), 4),
        "top_frequent_oov_tokens": [
            {"token": tok, "count": int(cnt)} for tok, cnt in oov_counts.most_common(15)
        ],
    }

    if light_normalize and test_oov_types > 0:
        len_2_5_alpha = sum(1 for tok in oov_counts if 2 <= len(tok) <= 5 and tok.isalpha())
        vowelless_2_6 = sum(
            1
            for tok in oov_counts
            if 2 <= len(tok) <= 6 and tok.isalpha() and not (set(tok) & _VOWELS)
        )
        digit_containing = sum(1 for tok in oov_counts if any(ch.isdigit() for ch in tok))
        result["oov_perturbation_profile"] = {
            "oov_types_len_2_5_alpha_pct": round(float(len_2_5_alpha / test_oov_types * 100.0), 4),
            "oov_types_vowelless_2_6_pct": round(float(vowelless_2_6 / test_oov_types * 100.0), 4),
            "oov_types_digit_containing_pct": round(
                float(digit_containing / test_oov_types * 100.0), 4
            ),
        }

    return result


def compute_test_oov_audit(
    train_comments: pd.Series,
    test_comments: pd.Series,
) -> dict[str, Any]:
    """Compare unseen test vocabulary & token-mass OOV rates under raw vs light normalization."""
    train_texts = train_comments.fillna("").astype(str).tolist()
    test_texts = test_comments.fillna("").astype(str).tolist()

    raw_stats = _evaluate_oov_mode(train_texts, test_texts, light_normalize=False)
    norm_stats = _evaluate_oov_mode(train_texts, test_texts, light_normalize=True)

    return {
        "raw_whitespace": raw_stats,
        "light_normalized": norm_stats,
        "type_oov_reduction_pp": round(
            float(raw_stats["test_type_oov_pct"] - norm_stats["test_type_oov_pct"]),
            4,
        ),
        "token_mass_oov_reduction_pp": round(
            float(raw_stats["test_token_mass_oov_pct"] - norm_stats["test_token_mass_oov_pct"]),
            4,
        ),
    }


def run_diversity_audit(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    n_splits: int = 3,
    max_tfidf_features: int = 40_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run adversarial validation and test vocabulary OOV audit across train and test."""
    adversarial = compute_adversarial_validation(
        train_df,
        test_df,
        n_splits=n_splits,
        max_tfidf_features=max_tfidf_features,
        seed=seed,
    )
    oov = compute_test_oov_audit(train_df[TEXT_COLUMN], test_df[TEXT_COLUMN])
    return {
        "dataset_sizes": {
            "train_rows": len(train_df),
            "test_rows": len(test_df),
        },
        "adversarial_validation": adversarial,
        "oov_audit": oov,
    }
