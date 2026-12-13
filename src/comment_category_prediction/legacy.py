"""Faithful, fold-safe reproduction of the legacy notebook baseline (Step 0)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from comment_category_prediction.compat import make_logistic_regression
from comment_category_prediction.config import VALID_LABELS
from comment_category_prediction.metrics import evaluate_multiclass

_URL_RE = re.compile(r"http\S+|www\S+")
_HTML_RE = re.compile(r"<.*?>")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_SINGLE_CHAR_RE = re.compile(r"\b[a-z]\b")
_MULTI_SPACE_RE = re.compile(r"\s+")

LEGACY_SS_COLS: list[str] = ["unique_word_count", "question_count", "exclamation_count"]
LEGACY_RS_COLS: list[str] = [
    "total_votes",
    "vote_diff",
    "emoticon2_log",
    "emoticon3_log",
    "emoticon1_log",
]
LEGACY_PASS_COLS: list[str] = ["disability"]
LEGACY_CAT_COLS: list[str] = ["gender", "race", "religion", "if1_binned", "if2_binned"]


def legacy_text_cleaning(text: object) -> str:
    """Apply the destructive text cleaning regex pipeline from the legacy notebook."""
    s = str("" if text is None else text).strip().lower()
    s = _URL_RE.sub(" ", s)
    s = _HTML_RE.sub(" ", s)
    s = s.replace("won't", " would not ")
    s = s.replace("can't", " can not ")
    s = s.replace("n't", " not ")
    s = s.replace("'re", " are ")
    s = s.replace("'ll", " will ")
    s = s.replace("'ve", " have ")
    s = _NON_ALPHA_RE.sub(" ", s)
    s = _REPEAT_CHAR_RE.sub(r"\1\1", s)
    s = _SINGLE_CHAR_RE.sub(" ", s)
    return _MULTI_SPACE_RE.sub(" ", s).strip()


def _legacy_if1_bin(val: int) -> str:
    if val == 0:
        return "zero"
    if 0 < val <= 4:
        return "low"
    if 5 <= val < 500:
        return "mid"
    return "high"


def _legacy_if2_bin(val: int) -> str:
    if val <= 8:
        return "low"
    if 8 < val <= 500:
        return "mid"
    return "high"


def prepare_legacy_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Construct legacy tabular + cleaned text columns without fitting stateful statistics."""
    raw_comment = df["comment"].fillna("").astype(str)
    out = pd.DataFrame(index=df.index)
    out["race"] = df["race"].fillna("unknown").astype(str)
    out["gender"] = df["gender"].fillna("unknown").astype(str)
    out["religion"] = df["religion"].fillna("unknown").astype(str)
    out["disability"] = df["disability"].astype(np.int64)
    out["if1_binned"] = [_legacy_if1_bin(int(v)) for v in df["if_1"].tolist()]
    out["if2_binned"] = [_legacy_if2_bin(int(v)) for v in df["if_2"].tolist()]

    out["unique_word_count"] = np.fromiter(
        (len(set(t.split())) for t in raw_comment.tolist()),
        dtype=np.float64,
        count=len(raw_comment),
    )
    out["question_count"] = raw_comment.str.count(r"\?").to_numpy(dtype=np.float64)
    out["exclamation_count"] = raw_comment.str.count("!").to_numpy(dtype=np.float64)

    up = df["upvote"].to_numpy(dtype=np.float64)
    dn = df["downvote"].to_numpy(dtype=np.float64)
    out["total_votes"] = up + dn
    out["vote_diff"] = up - dn
    out["emoticon1_log"] = np.log1p(df["emoticon_1"].to_numpy(dtype=np.float64))
    out["emoticon2_log"] = np.log1p(df["emoticon_2"].to_numpy(dtype=np.float64))
    out["emoticon3_log"] = np.log1p(df["emoticon_3"].to_numpy(dtype=np.float64))
    out["comment_clean"] = [legacy_text_cleaning(t) for t in raw_comment.tolist()]
    return out


def _build_legacy_preprocessor(
    *,
    drop_first_ohe: bool,
    max_features_tfidf: int | None = None,
) -> ColumnTransformer:
    vect = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=5,
        max_features=max_features_tfidf,
        lowercase=True,
        sublinear_tf=True,
        smooth_idf=True,
        dtype=np.float32,
    )
    if drop_first_ohe:
        return ColumnTransformer(
            transformers=[
                ("num1", StandardScaler(), LEGACY_SS_COLS),
                ("num2", RobustScaler(), LEGACY_RS_COLS),
                ("pass", "passthrough", LEGACY_PASS_COLS),
                ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), LEGACY_CAT_COLS),
                ("text", vect, "comment_clean"),
            ],
            remainder="drop",
        )
    return ColumnTransformer(
        transformers=[
            ("num1", "passthrough", LEGACY_SS_COLS),
            ("num2", "passthrough", LEGACY_RS_COLS),
            ("pass", "passthrough", LEGACY_PASS_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), LEGACY_CAT_COLS),
            ("text", vect, "comment_clean"),
        ],
        remainder="drop",
    )


def train_legacy_fold(
    legacy_tr_all: pd.DataFrame,
    legacy_te_all: pd.DataFrame,
    tr_mask: NDArray[np.bool_],
    va_mask: NDArray[np.bool_],
    y_train: NDArray[np.int64],
    *,
    max_features_lgbm: int | None = None,
    n_estimators_lgbm: int = 400,
) -> dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Train Legacy LR and Legacy LightGBM for a single outer fold without leakage."""
    clip_cols = ["emoticon1_log", "emoticon3_log"]
    x_tr = legacy_tr_all.loc[tr_mask].copy()
    x_va = legacy_tr_all.loc[va_mask].copy()
    x_te = legacy_te_all.copy()

    # Fit 0.5%-99.5% winsorization bounds strictly inside training fold
    for col in clip_cols:
        lo = float(np.quantile(x_tr[col], 0.005))
        hi = float(np.quantile(x_tr[col], 0.995))
        x_tr[col] = x_tr[col].clip(lo, hi)
        x_va[col] = x_va[col].clip(lo, hi)
        x_te[col] = x_te[col].clip(lo, hi)

    prep_lr = _build_legacy_preprocessor(drop_first_ohe=True, max_features_tfidf=None)
    mat_tr_lr = prep_lr.fit_transform(x_tr)
    mat_va_lr = prep_lr.transform(x_va)
    mat_te_lr = prep_lr.transform(x_te)

    lr_model = make_logistic_regression(
        alpha=1.0 / 2.1544346900318834,
        max_iter=300,
        tol=1e-3,
        class_weight="balanced",
        random_state=45,
        solver="lbfgs",
    )
    lr_model.fit(mat_tr_lr, y_train)
    va_lr = np.asarray(lr_model.predict_proba(mat_va_lr), dtype=np.float64)
    te_lr = np.asarray(lr_model.predict_proba(mat_te_lr), dtype=np.float64)

    prep_lgbm = _build_legacy_preprocessor(
        drop_first_ohe=False,
        max_features_tfidf=max_features_lgbm,
    )
    mat_tr_lgbm = prep_lgbm.fit_transform(x_tr)
    mat_va_lgbm = prep_lgbm.transform(x_va)
    mat_te_lgbm = prep_lgbm.transform(x_te)

    lgbm_model = LGBMClassifier(
        learning_rate=0.05,
        n_estimators=n_estimators_lgbm,
        num_leaves=127,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        force_col_wise=True,
        verbose=-1,
    )
    lgbm_model.fit(mat_tr_lgbm, y_train)
    va_lgbm = np.asarray(lgbm_model.predict_proba(mat_va_lgbm), dtype=np.float64)
    te_lgbm = np.asarray(lgbm_model.predict_proba(mat_te_lgbm), dtype=np.float64)

    va_blend = 0.55 * va_lr + 0.45 * va_lgbm
    te_blend = 0.55 * te_lr + 0.45 * te_lgbm

    return {
        "legacy_lr": (va_lr, te_lr),
        "legacy_lgbm": (va_lgbm, te_lgbm),
        "legacy_voting_blend": (va_blend, te_blend),
    }


def run_legacy_baseline_cv(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    folds: NDArray[np.int64],
    y: NDArray[np.int64],
    *,
    max_features_lgbm: int | None = None,
    n_estimators_lgbm: int = 400,
) -> dict[str, Any]:
    """Reproduce legacy LR, LightGBM, and 0.55/0.45 Voting blend on the locked 5-fold CV."""
    n_train = len(train_df)
    n_test = len(test_df)
    n_classes = len(VALID_LABELS)
    unique_folds = sorted(int(f) for f in np.unique(folds))

    legacy_tr_all = prepare_legacy_frame(train_df)
    legacy_te_all = prepare_legacy_frame(test_df)

    oof_lr = np.zeros((n_train, n_classes), dtype=np.float64)
    oof_lgbm = np.zeros((n_train, n_classes), dtype=np.float64)
    test_lr = np.zeros((n_test, n_classes), dtype=np.float64)
    test_lgbm = np.zeros((n_test, n_classes), dtype=np.float64)

    for fold_idx in unique_folds:
        tr_mask = folds != fold_idx
        va_mask = folds == fold_idx
        fold_out = train_legacy_fold(
            legacy_tr_all,
            legacy_te_all,
            tr_mask,
            va_mask,
            y[tr_mask],
            max_features_lgbm=max_features_lgbm,
            n_estimators_lgbm=n_estimators_lgbm,
        )
        va_lr, te_lr = fold_out["legacy_lr"]
        va_lgbm, te_lgbm = fold_out["legacy_lgbm"]
        oof_lr[va_mask] = va_lr
        oof_lgbm[va_mask] = va_lgbm
        test_lr += te_lr / float(len(unique_folds))
        test_lgbm += te_lgbm / float(len(unique_folds))

    oof_blend = 0.55 * oof_lr + 0.45 * oof_lgbm
    test_blend = 0.55 * test_lr + 0.45 * test_lgbm

    return {
        "legacy_lr": {
            "metrics": evaluate_multiclass(y, oof_lr),
            "oof_probs": oof_lr,
            "test_probs": test_lr,
        },
        "legacy_lgbm": {
            "metrics": evaluate_multiclass(y, oof_lgbm),
            "oof_probs": oof_lgbm,
            "test_probs": test_lgbm,
        },
        "legacy_voting_blend": {
            "metrics": evaluate_multiclass(y, oof_blend),
            "oof_probs": oof_blend,
            "test_probs": test_blend,
        },
    }
