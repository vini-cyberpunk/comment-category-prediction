"""Unified, leak-free feature engineering shared across train, val, test, and serving."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedGroupKFold

from comment_category_prediction.config import CATEGORICAL_COLUMNS, TEXT_COLUMN, VALID_LABELS

_SENTENCE_END_PAT = r"[\.!\?]+"
_UPPER_CHAR_PAT = r"[A-Z]"
_UPPER_WORD_PAT = r"\b[A-Z]{2,}\b"
_DIGIT_PAT = r"\d"
_SPECIAL_CHAR_PAT = r"[^a-zA-Z0-9\.!\?\s]"
_URL_PAT = r"https?://|www\."
_DOUBLE_DOT_PAT = r"(?<!\.)\.\.(?!\.)"
_DOUBLE_COMMA_PAT = r",,"
_VOWELLESS_2_6_PAT = r"\b[bcdfghjklmnpqrstvwxz]{2,6}\b"

BASE_CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "race",
    "religion",
    "gender",
    "post_id_cat",
    "if1_regime_cat",
    "if2_regime_cat",
    "if_pair_cat",
)

BASE_NUMERIC_COLUMNS: tuple[str, ...] = (
    "if_1",
    "if_2",
    "if_1_log1p",
    "if_2_log1p",
    "if_sum",
    "if_diff",
    "if_ratio",
    "if1_eq_0",
    "if1_gt_0",
    "if2_eq_4",
    "if2_5_to_8",
    "if2_eq_9",
    "if2_eq_10",
    "if2_11_to_19",
    "if2_20_to_49",
    "if2_50_to_499",
    "if2_ge_500",
    "disability_int",
    "has_race_tag",
    "has_religion_tag",
    "has_gender_tag",
    "identity_tag_count",
    "any_identity_tag",
    "upvote",
    "downvote",
    "upvote_log1p",
    "downvote_log1p",
    "total_votes",
    "total_votes_log1p",
    "vote_diff",
    "upvote_ratio",
    "downvote_ratio",
    "emoticon_1",
    "emoticon_2",
    "emoticon_3",
    "emoticon1_log1p",
    "emoticon2_log1p",
    "emoticon3_log1p",
    "total_emoticons",
    "total_emoticons_log1p",
    "any_emoticon",
    "created_hour",
    "created_weekday",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "char_len",
    "char_len_log1p",
    "word_len",
    "word_len_log1p",
    "unique_word_len",
    "unique_word_ratio",
    "avg_word_len",
    "sentence_count",
    "sentence_count_log1p",
    "avg_sentence_len",
    "exclamation_count",
    "exclamation_log1p",
    "exclamation_ratio",
    "question_count",
    "question_log1p",
    "question_ratio",
    "dot_count",
    "dot_ratio",
    "upper_char_count",
    "upper_char_ratio",
    "upper_word_count",
    "upper_word_ratio",
    "digit_count",
    "digit_ratio",
    "special_char_count",
    "special_char_ratio",
    "url_count",
    "has_url",
    "newline_count",
    "quote_count",
    "emoticon_density",
    "double_dot_count",
    "double_comma_count",
    "vowelless_2_6_count",
)


def _map_if1_regime(val: int) -> str:
    if val == 0:
        return "0"
    if val <= 3:
        return "1_3"
    if val == 4:
        return "4"
    if val == 5:
        return "5"
    if val == 6:
        return "6"
    if val <= 9:
        return "7_9"
    if val == 10:
        return "10"
    if val < 500:
        return "11_499"
    return "ge500"


def _map_if2_regime(val: int) -> str:
    if val <= 3:
        return "le3"
    if val == 4:
        return "eq4"
    if val <= 8:
        return "5_8"
    if val == 9:
        return "eq9"
    if val == 10:
        return "eq10"
    if val <= 19:
        return "11_19"
    if val <= 49:
        return "20_49"
    if val <= 499:
        return "50_499"
    return "ge500"


def extract_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute stateless row-level tabular, regime, stylometric, and perturbation features.

    Shared identically across train, validation, test, and single-row inference.
    """
    out = pd.DataFrame(index=df.index)
    raw_text = df[TEXT_COLUMN].fillna("").astype(str)
    text_list = raw_text.tolist()

    # Exact internal platform features + regime boundaries identified during data forensics
    if_1 = df["if_1"].to_numpy(dtype=np.float64)
    if_2 = df["if_2"].to_numpy(dtype=np.float64)
    if1_int = df["if_1"].to_numpy(dtype=np.int64)
    if2_int = df["if_2"].to_numpy(dtype=np.int64)

    out["if_1"] = if_1
    out["if_2"] = if_2
    out["if_1_log1p"] = np.log1p(np.maximum(if_1, 0.0))
    out["if_2_log1p"] = np.log1p(np.maximum(if_2, 0.0))
    out["if_sum"] = if_1 + if_2
    out["if_diff"] = if_2 - if_1
    out["if_ratio"] = if_1 / (if_2 + 1.0)
    out["if1_eq_0"] = (if1_int == 0).astype(np.float64)
    out["if1_gt_0"] = (if1_int > 0).astype(np.float64)

    out["if2_eq_4"] = (if2_int == 4).astype(np.float64)
    out["if2_5_to_8"] = ((if2_int >= 5) & (if2_int <= 8)).astype(np.float64)
    out["if2_eq_9"] = (if2_int == 9).astype(np.float64)
    out["if2_eq_10"] = (if2_int == 10).astype(np.float64)
    out["if2_11_to_19"] = ((if2_int >= 11) & (if2_int <= 19)).astype(np.float64)
    out["if2_20_to_49"] = ((if2_int >= 20) & (if2_int <= 49)).astype(np.float64)
    out["if2_50_to_499"] = ((if2_int >= 50) & (if2_int <= 499)).astype(np.float64)
    out["if2_ge_500"] = (if2_int >= 500).astype(np.float64)

    if1_cats = [_map_if1_regime(int(v)) for v in if1_int]
    if2_cats = [_map_if2_regime(int(v)) for v in if2_int]
    out["if1_regime_cat"] = if1_cats
    out["if2_regime_cat"] = if2_cats
    out["if_pair_cat"] = [f"{a}__{b}" for a, b in zip(if1_cats, if2_cats, strict=True)]
    out["post_id_cat"] = df["post_id"].astype(int).astype(str)

    # Identity metadata with explicit <MISSING> state (aligned 100% with if_1 == 0)
    for col in CATEGORICAL_COLUMNS:
        out[col] = df[col].fillna("<MISSING>").astype(str)

    disability_int = df["disability"].astype(np.int64).to_numpy(dtype=np.float64)
    has_race = ((~df["race"].isna()) & (df["race"] != "none")).to_numpy(dtype=np.float64)
    has_rel = ((~df["religion"].isna()) & (df["religion"] != "none")).to_numpy(dtype=np.float64)
    has_gen = ((~df["gender"].isna()) & (df["gender"] != "none")).to_numpy(dtype=np.float64)

    out["disability_int"] = disability_int
    out["has_race_tag"] = has_race
    out["has_religion_tag"] = has_rel
    out["has_gender_tag"] = has_gen
    id_count = has_race + has_rel + has_gen + disability_int
    out["identity_tag_count"] = id_count
    out["any_identity_tag"] = (id_count > 0).astype(np.float64)

    # Engagement & emoticons
    up = df["upvote"].to_numpy(dtype=np.float64)
    dn = df["downvote"].to_numpy(dtype=np.float64)
    tot_votes = up + dn
    out["upvote"] = up
    out["downvote"] = dn
    out["upvote_log1p"] = np.log1p(np.maximum(up, 0.0))
    out["downvote_log1p"] = np.log1p(np.maximum(dn, 0.0))
    out["total_votes"] = tot_votes
    out["total_votes_log1p"] = np.log1p(np.maximum(tot_votes, 0.0))
    out["vote_diff"] = up - dn
    out["upvote_ratio"] = up / (tot_votes + 1.0)
    out["downvote_ratio"] = dn / (tot_votes + 1.0)

    em1 = df["emoticon_1"].to_numpy(dtype=np.float64)
    em2 = df["emoticon_2"].to_numpy(dtype=np.float64)
    em3 = df["emoticon_3"].to_numpy(dtype=np.float64)
    tot_em = em1 + em2 + em3
    out["emoticon_1"] = em1
    out["emoticon_2"] = em2
    out["emoticon_3"] = em3
    out["emoticon1_log1p"] = np.log1p(np.maximum(em1, 0.0))
    out["emoticon2_log1p"] = np.log1p(np.maximum(em2, 0.0))
    out["emoticon3_log1p"] = np.log1p(np.maximum(em3, 0.0))
    out["total_emoticons"] = tot_em
    out["total_emoticons_log1p"] = np.log1p(np.maximum(tot_em, 0.0))
    out["any_emoticon"] = (tot_em > 0).astype(np.float64)

    # Temporal cyclicals (no year/month overfitting since train/test share identical time span)
    dt = pd.to_datetime(df["created_date"], format="ISO8601", utc=True)
    hour = dt.dt.hour.to_numpy(dtype=np.float64)
    weekday = dt.dt.day_of_week.to_numpy(dtype=np.float64)
    out["created_hour"] = hour
    out["created_weekday"] = weekday
    out["hour_sin"] = np.sin(2.0 * math.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * math.pi * hour / 24.0)
    out["weekday_sin"] = np.sin(2.0 * math.pi * weekday / 7.0)
    out["weekday_cos"] = np.cos(2.0 * math.pi * weekday / 7.0)

    # Non-destructive text stylometrics & perturbation signals
    char_len = raw_text.str.len().to_numpy(dtype=np.float64)
    word_len = np.fromiter(
        (len(t.split()) for t in text_list),
        dtype=np.float64,
        count=len(text_list),
    )
    unique_word_len = np.fromiter(
        (len(set(t.split())) for t in text_list),
        dtype=np.float64,
        count=len(text_list),
    )
    sent_cnt = raw_text.str.count(_SENTENCE_END_PAT).to_numpy(dtype=np.float64)
    excl_cnt = raw_text.str.count("!").to_numpy(dtype=np.float64)
    quest_cnt = raw_text.str.count(r"\?").to_numpy(dtype=np.float64)
    dot_cnt = raw_text.str.count(r"\.").to_numpy(dtype=np.float64)
    upper_ch = raw_text.str.count(_UPPER_CHAR_PAT).to_numpy(dtype=np.float64)
    upper_wd = raw_text.str.count(_UPPER_WORD_PAT).to_numpy(dtype=np.float64)
    digit_cnt = raw_text.str.count(_DIGIT_PAT).to_numpy(dtype=np.float64)
    spec_cnt = raw_text.str.count(_SPECIAL_CHAR_PAT).to_numpy(dtype=np.float64)
    url_cnt = raw_text.str.count(_URL_PAT).to_numpy(dtype=np.float64)
    nl_cnt = raw_text.str.count("\n").to_numpy(dtype=np.float64)
    quote_cnt = raw_text.str.count(r'["\']').to_numpy(dtype=np.float64)
    ddot_cnt = raw_text.str.count(_DOUBLE_DOT_PAT).to_numpy(dtype=np.float64)
    dcomma_cnt = raw_text.str.count(_DOUBLE_COMMA_PAT).to_numpy(dtype=np.float64)
    vowelless_cnt = raw_text.str.count(_VOWELLESS_2_6_PAT).to_numpy(dtype=np.float64)

    out["char_len"] = char_len
    out["char_len_log1p"] = np.log1p(char_len)
    out["word_len"] = word_len
    out["word_len_log1p"] = np.log1p(word_len)
    out["unique_word_len"] = unique_word_len
    out["unique_word_ratio"] = unique_word_len / (word_len + 1.0)
    out["avg_word_len"] = char_len / (word_len + 1.0)
    out["sentence_count"] = sent_cnt
    out["sentence_count_log1p"] = np.log1p(sent_cnt)
    out["avg_sentence_len"] = word_len / (sent_cnt + 1.0)
    out["exclamation_count"] = excl_cnt
    out["exclamation_log1p"] = np.log1p(excl_cnt)
    out["exclamation_ratio"] = excl_cnt / (char_len + 1.0)
    out["question_count"] = quest_cnt
    out["question_log1p"] = np.log1p(quest_cnt)
    out["question_ratio"] = quest_cnt / (char_len + 1.0)
    out["dot_count"] = dot_cnt
    out["dot_ratio"] = dot_cnt / (char_len + 1.0)
    out["upper_char_count"] = upper_ch
    out["upper_char_ratio"] = upper_ch / (char_len + 1.0)
    out["upper_word_count"] = upper_wd
    out["upper_word_ratio"] = upper_wd / (word_len + 1.0)
    out["digit_count"] = digit_cnt
    out["digit_ratio"] = digit_cnt / (char_len + 1.0)
    out["special_char_count"] = spec_cnt
    out["special_char_ratio"] = spec_cnt / (char_len + 1.0)
    out["url_count"] = url_cnt
    out["has_url"] = (url_cnt > 0).astype(np.float64)
    out["newline_count"] = nl_cnt
    out["quote_count"] = quote_cnt
    out["emoticon_density"] = tot_em / (char_len + 1.0)
    out["double_dot_count"] = ddot_cnt
    out["double_comma_count"] = dcomma_cnt
    out["vowelless_2_6_count"] = vowelless_cnt
    out["comment_raw"] = raw_text

    return out


class SmoothedOOFTargetEncoder:
    """Fold-safe Bayesian m-estimate multiclass target encoder for discrete metadata.

    Inside the training fold, encodings are generated via inner StratifiedGroupKFold
    so no training row ever observes its own target label. Validation and test rows
    are mapped using full training-fold statistics only.
    """

    def __init__(
        self,
        columns: tuple[str, ...] = ("post_id_cat", "if_pair_cat", "race", "religion", "gender"),
        *,
        smoothing_m: float = 20.0,
        n_inner_splits: int = 4,
        random_state: int = 42,
    ) -> None:
        self.columns = columns
        self.smoothing_m = smoothing_m
        self.n_inner_splits = n_inner_splits
        self.random_state = random_state
        self.global_priors_: NDArray[np.float64] = np.full(len(VALID_LABELS), 0.25, dtype=np.float64)
        self.mappings_: dict[str, dict[str, NDArray[np.float64]]] = {}
        self.freq_mappings_: dict[str, dict[str, float]] = {}
        self.output_columns_: list[str] = []

    def _compute_stats(
        self,
        series: pd.Series,
        y: NDArray[np.int64],
        priors: NDArray[np.float64],
    ) -> tuple[dict[str, NDArray[np.float64]], dict[str, float]]:
        df_tmp = pd.DataFrame({"cat": series.astype(str).to_numpy(), "y": y})
        total_n = float(len(df_tmp))
        counts = df_tmp.groupby(["cat", "y"]).size().unstack(fill_value=0)
        for lbl in VALID_LABELS:
            if lbl not in counts.columns:
                counts[lbl] = 0
        counts = counts[list(VALID_LABELS)]
        row_totals = counts.sum(axis=1).to_numpy(dtype=np.float64)
        cat_names = counts.index.tolist()
        mat = counts.to_numpy(dtype=np.float64)

        m = self.smoothing_m
        smoothed = (mat + m * priors[None, :]) / (row_totals[:, None] + m)
        target_map = {str(cat): smoothed[i] for i, cat in enumerate(cat_names)}
        freq_map = {
            str(cat): float(row_totals[i] / max(total_n, 1.0))
            for i, cat in enumerate(cat_names)
        }
        return target_map, freq_map

    def _apply_stats(
        self,
        df: pd.DataFrame,
        mappings: dict[str, dict[str, NDArray[np.float64]]],
        freq_mappings: dict[str, dict[str, float]],
        priors: NDArray[np.float64],
    ) -> pd.DataFrame:
        encoded: dict[str, NDArray[np.float64]] = {}
        for col in self.columns:
            t_map = mappings[col]
            cats = df[col].astype(str).tolist()
            mat = np.vstack([t_map.get(c, priors) for c in cats])
            for c_idx, lbl in enumerate(VALID_LABELS):
                encoded[f"te_{col}_c{lbl}"] = mat[:, c_idx]
            if col == "post_id_cat":
                f_map = freq_mappings[col]
                encoded["freq_post_id"] = np.array(
                    [f_map.get(c, 0.0) for c in cats],
                    dtype=np.float64,
                )
        return pd.DataFrame(encoded, index=df.index)

    def fit_transform(
        self,
        df_train: pd.DataFrame,
        y_train: NDArray[np.int64],
        groups_train: NDArray[Any],
    ) -> pd.DataFrame:
        """Fit full train-fold mapping tables and return inner-OOF encoded train features."""
        n = len(df_train)
        class_counts = np.bincount(y_train, minlength=len(VALID_LABELS)).astype(np.float64)
        self.global_priors_ = class_counts / max(float(n), 1.0)

        self.mappings_ = {}
        self.freq_mappings_ = {}
        for col in self.columns:
            t_map, f_map = self._compute_stats(df_train[col], y_train, self.global_priors_)
            self.mappings_[col] = t_map
            self.freq_mappings_[col] = f_map

        # Build strictly out-of-fold inner encodings for df_train
        inner_splits = min(self.n_inner_splits, max(2, len(np.unique(groups_train))))
        splitter = StratifiedGroupKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=self.random_state,
        )

        dummy_x = np.zeros(n, dtype=np.int8)
        oof_parts: list[pd.DataFrame] = []
        for in_tr_idx, in_val_idx in splitter.split(dummy_x, y_train, groups=groups_train):
            y_in_tr = y_train[in_tr_idx]
            in_priors = np.bincount(y_in_tr, minlength=len(VALID_LABELS)).astype(np.float64) / max(
                float(len(in_tr_idx)), 1.0
            )
            fold_t_maps: dict[str, dict[str, NDArray[np.float64]]] = {}
            fold_f_maps: dict[str, dict[str, float]] = {}
            df_in_tr = df_train.iloc[in_tr_idx]
            df_in_val = df_train.iloc[in_val_idx]
            for col in self.columns:
                t_m, f_m = self._compute_stats(df_in_tr[col], y_in_tr, in_priors)
                fold_t_maps[col] = t_m
                fold_f_maps[col] = f_m
            oof_parts.append(self._apply_stats(df_in_val, fold_t_maps, fold_f_maps, in_priors))

        result = pd.concat(oof_parts, axis=0).loc[df_train.index]
        self.output_columns_ = list(result.columns)
        return result

    def transform(self, df_eval: pd.DataFrame) -> pd.DataFrame:
        """Transform validation, test, or single-row inference features using fitted train stats."""
        if not self.mappings_:
            raise RuntimeError("SmoothedOOFTargetEncoder must be fit before transform().")
        return self._apply_stats(
            df_eval,
            self.mappings_,
            self.freq_mappings_,
            self.global_priors_,
        )
