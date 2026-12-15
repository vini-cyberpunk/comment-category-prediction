"""Independent Level-1 classical model trainers and CPU serving latency benchmark."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, diags, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from comment_category_prediction.compat import (
    fit_lgbm_early_stopping,
    make_calibrated_classifier,
    make_logistic_regression,
)
from comment_category_prediction.config import VALID_LABELS
from comment_category_prediction.features import (
    BASE_CATEGORICAL_COLUMNS,
    BASE_NUMERIC_COLUMNS,
    SmoothedOOFTargetEncoder,
    extract_base_features,
)
from comment_category_prediction.metrics import apply_class_multipliers

_UNBOUNDED_LINEAR_DROP = frozenset(
    {
        "if_1",
        "if_2",
        "if_sum",
        "if_diff",
        "upvote",
        "downvote",
        "total_votes",
        "vote_diff",
        "emoticon_1",
        "emoticon_2",
        "emoticon_3",
        "total_emoticons",
        "char_len",
        "word_len",
        "unique_word_len",
        "sentence_count",
        "exclamation_count",
        "question_count",
        "dot_count",
        "upper_char_count",
        "upper_word_count",
        "digit_count",
        "special_char_count",
        "url_count",
        "newline_count",
        "quote_count",
        "double_dot_count",
        "double_comma_count",
        "vowelless_2_6_count",
    }
)

LINEAR_BOUNDED_NUMERIC_COLUMNS: tuple[str, ...] = tuple(
    col for col in BASE_NUMERIC_COLUMNS if col not in _UNBOUNDED_LINEAR_DROP
)


@dataclass
class SparseLinearBundle:
    """Fold-fit Sparse Linear inference bundle guaranteeing zero train/serving skew."""

    target_encoder: SmoothedOOFTargetEncoder
    scaler: StandardScaler
    ohe: OneHotEncoder
    word_vec: TfidfVectorizer
    char_vec: TfidfVectorizer | None
    classifier: LogisticRegression
    numeric_cols: tuple[str, ...]
    cat_cols: tuple[str, ...]

    def transform_base_frame(self, base_df: pd.DataFrame) -> csr_matrix:
        """Transform a pre-extracted base feature DataFrame into sparse design matrix."""
        te_feats = self.target_encoder.transform(base_df)
        num_raw = np.hstack(
            [
                base_df[list(self.numeric_cols)].to_numpy(dtype=np.float32),
                te_feats.to_numpy(dtype=np.float32),
            ]
        )
        num_scaled = csr_matrix(
            np.clip(self.scaler.transform(num_raw), -10.0, 10.0).astype(np.float32)
        )
        cat_ohe = self.ohe.transform(base_df[list(self.cat_cols)])
        word_mat = self.word_vec.transform(base_df["comment_raw"])
        parts = [num_scaled, cat_ohe, word_mat]
        if self.char_vec is not None:
            parts.append(self.char_vec.transform(base_df["comment_raw"]))
        return csr_matrix(hstack(parts).tocsr())

    def predict_proba_from_base(self, base_df: pd.DataFrame) -> NDArray[np.float64]:
        """Predict 4-class probabilities from a pre-extracted base feature frame."""
        mat = self.transform_base_frame(base_df)
        return np.asarray(self.classifier.predict_proba(mat), dtype=np.float64)

    def predict_proba_raw(self, raw_df: pd.DataFrame) -> NDArray[np.float64]:
        """Run full stateless + stateful inference from raw input DataFrame."""
        base_df = extract_base_features(raw_df)
        return self.predict_proba_from_base(base_df)


@dataclass
class _LinearDesignFold:
    """Fold-fit sparse linear and NB-SVM design components shared across linear models."""

    target_encoder: SmoothedOOFTargetEncoder
    scaler: StandardScaler
    ohe: OneHotEncoder
    word_vec: TfidfVectorizer
    char_vec: TfidfVectorizer | None
    num_cols: tuple[str, ...]
    cat_cols: tuple[str, ...]
    num_tr: csr_matrix
    num_va: csr_matrix
    num_te: csr_matrix
    cat_tr: csr_matrix
    cat_va: csr_matrix
    cat_te: csr_matrix
    w_tr: csr_matrix
    w_va: csr_matrix
    w_te: csr_matrix
    c_tr: csr_matrix | None
    c_va: csr_matrix | None
    c_te: csr_matrix | None


def _fit_linear_transformers(
    base_train: pd.DataFrame,
    y_train: NDArray[np.int64],
    groups_train: NDArray[Any],
    *,
    include_char_ngrams: bool,
    word_ngram_range: tuple[int, int],
    char_ngram_range: tuple[int, int],
    word_max_features: int,
    char_max_features: int,
    min_df_word: int,
    min_df_char: int,
    seed: int,
) -> tuple[
    SmoothedOOFTargetEncoder,
    StandardScaler,
    OneHotEncoder,
    TfidfVectorizer,
    TfidfVectorizer | None,
    csr_matrix,
    csr_matrix,
    csr_matrix,
    csr_matrix | None,
]:
    """Fit OOF target encoder, scaler, OHE, and word/char TF-IDF strictly on training data."""
    te = SmoothedOOFTargetEncoder(random_state=seed)
    te_tr = te.fit_transform(base_train, y_train, groups_train)

    num_cols = LINEAR_BOUNDED_NUMERIC_COLUMNS
    cat_cols = BASE_CATEGORICAL_COLUMNS

    num_raw = np.hstack(
        [
            base_train[list(num_cols)].to_numpy(dtype=np.float32),
            te_tr.to_numpy(dtype=np.float32),
        ]
    )
    scaler = StandardScaler()
    num_tr_arr = np.clip(scaler.fit_transform(num_raw), -10.0, 10.0).astype(np.float32)

    ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    cat_tr = csr_matrix(ohe.fit_transform(base_train[list(cat_cols)]).tocsr())

    eff_min_df_w = min(min_df_word, max(1, len(base_train) // 50))
    eff_min_df_c = min(min_df_char, max(1, len(base_train) // 50))

    word_vec = TfidfVectorizer(
        ngram_range=word_ngram_range,
        min_df=eff_min_df_w,
        max_features=word_max_features,
        sublinear_tf=True,
        dtype=np.float32,
        token_pattern=r"(?u)\b\w+\b",
    )
    w_tr = csr_matrix(word_vec.fit_transform(base_train["comment_raw"]).tocsr())

    char_vec: TfidfVectorizer | None = None
    c_tr: csr_matrix | None = None
    if include_char_ngrams:
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=char_ngram_range,
            min_df=eff_min_df_c,
            max_features=char_max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        c_tr = csr_matrix(char_vec.fit_transform(base_train["comment_raw"]).tocsr())

    return (
        te,
        scaler,
        ohe,
        word_vec,
        char_vec,
        csr_matrix(num_tr_arr),
        cat_tr,
        w_tr,
        c_tr,
    )


def _build_linear_design_fold(
    base_train: pd.DataFrame,
    base_val: pd.DataFrame,
    base_test: pd.DataFrame,
    y_train: NDArray[np.int64],
    groups_train: NDArray[Any],
    *,
    include_char_ngrams: bool,
    word_ngram_range: tuple[int, int],
    char_ngram_range: tuple[int, int],
    word_max_features: int,
    char_max_features: int,
    min_df_word: int,
    min_df_char: int,
    seed: int,
) -> _LinearDesignFold:
    """Fit OOF target encoding, scaler, OHE, and word/char TF-IDF strictly on training fold."""
    te, scaler, ohe, word_vec, char_vec, num_tr, cat_tr, w_tr, c_tr = _fit_linear_transformers(
        base_train,
        y_train,
        groups_train,
        include_char_ngrams=include_char_ngrams,
        word_ngram_range=word_ngram_range,
        char_ngram_range=char_ngram_range,
        word_max_features=word_max_features,
        char_max_features=char_max_features,
        min_df_word=min_df_word,
        min_df_char=min_df_char,
        seed=seed,
    )

    num_cols = LINEAR_BOUNDED_NUMERIC_COLUMNS
    cat_cols = BASE_CATEGORICAL_COLUMNS

    def _transform_num(df: pd.DataFrame) -> csr_matrix:
        te_df = te.transform(df)
        raw = np.hstack(
            [
                df[list(num_cols)].to_numpy(dtype=np.float32),
                te_df.to_numpy(dtype=np.float32),
            ]
        )
        return csr_matrix(np.clip(scaler.transform(raw), -10.0, 10.0).astype(np.float32))

    num_va = _transform_num(base_val)
    num_te = _transform_num(base_test)
    cat_va = csr_matrix(ohe.transform(base_val[list(cat_cols)]).tocsr())
    cat_te = csr_matrix(ohe.transform(base_test[list(cat_cols)]).tocsr())
    w_va = csr_matrix(word_vec.transform(base_val["comment_raw"]).tocsr())
    w_te = csr_matrix(word_vec.transform(base_test["comment_raw"]).tocsr())

    c_va: csr_matrix | None = None
    c_te: csr_matrix | None = None
    if char_vec is not None:
        c_va = csr_matrix(char_vec.transform(base_val["comment_raw"]).tocsr())
        c_te = csr_matrix(char_vec.transform(base_test["comment_raw"]).tocsr())

    return _LinearDesignFold(
        target_encoder=te,
        scaler=scaler,
        ohe=ohe,
        word_vec=word_vec,
        char_vec=char_vec,
        num_cols=num_cols,
        cat_cols=cat_cols,
        num_tr=num_tr,
        num_va=num_va,
        num_te=num_te,
        cat_tr=cat_tr,
        cat_va=cat_va,
        cat_te=cat_te,
        w_tr=w_tr,
        w_va=w_va,
        w_te=w_te,
        c_tr=c_tr,
        c_va=c_va,
        c_te=c_te,
    )


def _make_safe_group_splits(
    y_arr: NDArray[np.int64],
    groups_arr: NDArray[Any],
    *,
    max_splits: int,
    seed: int,
) -> list[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Generate stratified group-aware inner splits resilient to small synthetic inputs."""
    counts = np.bincount(y_arr)
    min_cls = int(counts[counts > 0].min()) if np.any(counts > 0) else 0
    n_groups = len(np.unique(groups_arr))
    eff_splits = min(max_splits, min_cls, n_groups)
    n_expected_cls = int(np.sum(counts > 0))
    dummy_x = np.zeros(len(y_arr), dtype=np.int8)

    if eff_splits >= 2:
        sgkf = StratifiedGroupKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
        splits = list(sgkf.split(dummy_x, y_arr, groups=groups_arr))
        if all(len(np.unique(y_arr[tr])) == n_expected_cls for tr, _ in splits):
            return [(tr.astype(np.intp), va.astype(np.intp)) for tr, va in splits]

    skf_splits = max(2, min(max_splits, min_cls))
    skf = StratifiedKFold(n_splits=skf_splits, shuffle=True, random_state=seed)
    return [(tr.astype(np.intp), va.astype(np.intp)) for tr, va in skf.split(dummy_x, y_arr)]


def fit_sparse_linear_bundle(
    base_train: pd.DataFrame,
    y_train: NDArray[np.int64],
    groups_train: NDArray[Any],
    *,
    include_char_ngrams: bool = True,
    alpha: float = 0.5,
    word_max_features: int = 120_000,
    char_max_features: int = 100_000,
    word_ngram_range: tuple[int, int] = (1, 3),
    char_ngram_range: tuple[int, int] = (3, 5),
    min_df_word: int = 5,
    min_df_char: int = 20,
    seed: int = 42,
) -> tuple[SparseLinearBundle, dict[str, Any]]:
    """Fit self-contained Sparse Linear (Word + optional char_wb) bundle purely on training data."""
    t0 = time.perf_counter()
    te, scaler, ohe, word_vec, char_vec, num_tr, cat_tr, w_tr, c_tr = _fit_linear_transformers(
        base_train,
        y_train,
        groups_train,
        include_char_ngrams=include_char_ngrams,
        word_ngram_range=word_ngram_range,
        char_ngram_range=char_ngram_range,
        word_max_features=word_max_features,
        char_max_features=char_max_features,
        min_df_word=min_df_word,
        min_df_char=min_df_char,
        seed=seed,
    )
    parts_tr: list[csr_matrix] = [num_tr, cat_tr, w_tr]
    if c_tr is not None:
        parts_tr.append(c_tr)
    x_tr_mat = csr_matrix(hstack(parts_tr).tocsr())

    clf = make_logistic_regression(
        alpha=alpha,
        max_iter=300,
        tol=1e-3,
        solver="lbfgs",
        random_state=seed,
    )
    clf.fit(x_tr_mat, y_train)

    bundle = SparseLinearBundle(
        target_encoder=te,
        scaler=scaler,
        ohe=ohe,
        word_vec=word_vec,
        char_vec=char_vec,
        classifier=clf,
        numeric_cols=LINEAR_BOUNDED_NUMERIC_COLUMNS,
        cat_cols=BASE_CATEGORICAL_COLUMNS,
    )
    meta = {
        "fit_seconds": round(float(time.perf_counter() - t0), 2),
        "n_features": int(x_tr_mat.shape[1]),
        "n_iter": [int(x) for x in np.atleast_1d(clf.n_iter_)],
        "include_char_ngrams": include_char_ngrams,
        "alpha": alpha,
        "word_ngram_range": list(word_ngram_range),
        "char_ngram_range": list(char_ngram_range),
    }
    return bundle, meta


def train_sparse_linear_fold(
    base_train: pd.DataFrame,
    base_val: pd.DataFrame,
    base_test: pd.DataFrame,
    y_train: NDArray[np.int64],
    groups_train: NDArray[Any],
    *,
    include_char_ngrams: bool = True,
    alpha: float = 0.5,
    word_max_features: int = 120_000,
    char_max_features: int = 100_000,
    word_ngram_range: tuple[int, int] = (1, 3),
    char_ngram_range: tuple[int, int] = (3, 5),
    min_df_word: int = 5,
    min_df_char: int = 20,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64], SparseLinearBundle, dict[str, Any]]:
    """Train fold-isolated Sparse Linear (Word or Word + char_wb) classifier."""
    t0 = time.perf_counter()
    bundle, meta = fit_sparse_linear_bundle(
        base_train,
        y_train,
        groups_train,
        include_char_ngrams=include_char_ngrams,
        alpha=alpha,
        word_max_features=word_max_features,
        char_max_features=char_max_features,
        word_ngram_range=word_ngram_range,
        char_ngram_range=char_ngram_range,
        min_df_word=min_df_word,
        min_df_char=min_df_char,
        seed=seed,
    )
    val_probs = bundle.predict_proba_from_base(base_val)
    test_probs = bundle.predict_proba_from_base(base_test)
    meta["fit_seconds"] = round(float(time.perf_counter() - t0), 2)
    return val_probs, test_probs, bundle, meta


def train_nbsvm_fold(
    base_train: pd.DataFrame,
    base_val: pd.DataFrame,
    base_test: pd.DataFrame,
    y_train: NDArray[np.int64],
    groups_train: NDArray[Any],
    *,
    svm_c: float = 0.25,
    nb_alpha: float = 1.0,
    word_max_features: int = 120_000,
    char_max_features: int = 100_000,
    word_ngram_range: tuple[int, int] = (1, 3),
    char_ngram_range: tuple[int, int] = (3, 5),
    min_df_word: int = 5,
    min_df_char: int = 20,
    n_cal_splits: int = 3,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
    """Train fold-isolated 1-vs-rest NBSVM with Platt probability calibration."""
    t0 = time.perf_counter()
    design = _build_linear_design_fold(
        base_train,
        base_val,
        base_test,
        y_train,
        groups_train,
        include_char_ngrams=True,
        word_ngram_range=word_ngram_range,
        char_ngram_range=char_ngram_range,
        word_max_features=word_max_features,
        char_max_features=char_max_features,
        min_df_word=min_df_word,
        min_df_char=min_df_char,
        seed=seed,
    )
    assert design.c_tr is not None and design.c_va is not None and design.c_te is not None

    tab_tr = csr_matrix(hstack([design.num_tr, design.cat_tr]).tocsr())
    tab_va = csr_matrix(hstack([design.num_va, design.cat_va]).tocsr())
    tab_te = csr_matrix(hstack([design.num_te, design.cat_te]).tocsr())

    tfidf_tr = csr_matrix(hstack([design.w_tr, design.c_tr]).tocsr())
    tfidf_va = csr_matrix(hstack([design.w_va, design.c_va]).tocsr())
    tfidf_te = csr_matrix(hstack([design.w_te, design.c_te]).tocsr())

    n_classes = len(VALID_LABELS)
    val_probs = np.zeros((len(base_val), n_classes), dtype=np.float64)
    test_probs = np.zeros((len(base_test), n_classes), dtype=np.float64)

    for c_idx, cls in enumerate(VALID_LABELS):
        y_bin = (y_train == cls).astype(np.int64)
        pos_mask = y_bin == 1
        neg_mask = ~pos_mask

        p_c = np.asarray(tfidf_tr[pos_mask].sum(axis=0)).ravel().astype(np.float64) + nb_alpha
        q_c = np.asarray(tfidf_tr[neg_mask].sum(axis=0)).ravel().astype(np.float64) + nb_alpha
        r_c = np.log((p_c / p_c.sum()) / (q_c / q_c.sum())).astype(np.float32)
        diag_r = diags(r_c, format="csr", dtype=np.float32)

        x_tr_c = csr_matrix(hstack([tab_tr, tfidf_tr @ diag_r]).tocsr())
        x_va_c = csr_matrix(hstack([tab_va, tfidf_va @ diag_r]).tocsr())
        x_te_c = csr_matrix(hstack([tab_te, tfidf_te @ diag_r]).tocsr())

        splits = _make_safe_group_splits(
            y_bin,
            groups_train,
            max_splits=n_cal_splits,
            seed=seed + cls,
        )
        base_svc = LinearSVC(
            C=svm_c,
            dual="auto",
            max_iter=2500,
            tol=1e-3,
            random_state=seed + cls,
        )
        cal = make_calibrated_classifier(base_svc, method="sigmoid", cv=splits, n_jobs=None)
        cal.fit(x_tr_c, y_bin)
        pos_col = int(np.where(np.asarray(cal.classes_) == 1)[0][0])
        val_probs[:, c_idx] = np.asarray(cal.predict_proba(x_va_c)[:, pos_col], dtype=np.float64)
        test_probs[:, c_idx] = np.asarray(cal.predict_proba(x_te_c)[:, pos_col], dtype=np.float64)

    val_probs = np.clip(val_probs, 1e-7, 1.0 - 1e-7)
    val_probs /= val_probs.sum(axis=1, keepdims=True)
    test_probs = np.clip(test_probs, 1e-7, 1.0 - 1e-7)
    test_probs /= test_probs.sum(axis=1, keepdims=True)

    meta = {
        "fit_seconds": round(float(time.perf_counter() - t0), 2),
        "n_features": int(tab_tr.shape[1] + tfidf_tr.shape[1]),
        "svm_c": svm_c,
        "nb_alpha": nb_alpha,
        "n_cal_splits": n_cal_splits,
        "word_ngram_range": list(word_ngram_range),
        "char_ngram_range": list(char_ngram_range),
    }
    return val_probs, test_probs, meta


@dataclass
class GBDTTextFeatures:
    """Fold-safe dense text representations independent from outer Sparse Linear."""

    train_feats: pd.DataFrame
    val_feats: pd.DataFrame
    test_feats: pd.DataFrame
    feature_names: list[str]


def _align_class_outputs(
    raw: NDArray[Any],
    fitted_classes: NDArray[Any],
    *,
    n_classes: int,
    fill_value: float = 0.0,
) -> NDArray[np.float32]:
    """Align model output columns onto canonical class indices 0..n_classes-1."""
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.column_stack([-arr, arr]).astype(np.float32)
    out = np.full((arr.shape[0], n_classes), fill_value, dtype=np.float32)
    for col_idx, cls in enumerate(fitted_classes.tolist()):
        cls_int = int(cls)
        if 0 <= cls_int < n_classes and col_idx < arr.shape[1]:
            out[:, cls_int] = arr[:, col_idx]
    return out


def _centered_logodds(probs: NDArray[np.float32]) -> NDArray[np.float32]:
    """Convert probabilities to row-centered clipped log-odds."""
    clipped = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    clipped /= clipped.sum(axis=1, keepdims=True)
    log_p = np.log(clipped)
    centered = log_p - log_p.mean(axis=1, keepdims=True)
    return centered.astype(np.float32)


def _fit_tfidf_centroids(
    x_norm: csr_matrix,
    y_arr: NDArray[np.int64],
    *,
    n_classes: int,
) -> NDArray[np.float32]:
    """Compute L2-normalized class centroids from training TF-IDF vectors."""
    n_feat = x_norm.shape[1]
    centroids = np.zeros((n_feat, n_classes), dtype=np.float32)
    for c_idx in range(n_classes):
        mask = y_arr == c_idx
        if not np.any(mask):
            continue
        raw_sum = np.asarray(x_norm[mask].sum(axis=0)).ravel().astype(np.float64)
        norm = float(np.linalg.norm(raw_sum))
        if norm > 0.0:
            centroids[:, c_idx] = (raw_sum / norm).astype(np.float32)
    return centroids


def build_gbdt_text_features_fold(
    train_texts: pd.Series,
    val_texts: pd.Series,
    test_texts: pd.Series,
    y_train: NDArray[np.int64],
    groups_train: NDArray[Any],
    *,
    n_svd: int = 32,
    n_inner_splits: int = 4,
    word_max_features: int = 80_000,
    char_max_features: int = 60_000,
    min_df_word: int = 5,
    min_df_char: int = 20,
    lr_alpha: float = 0.5,
    svc_c: float = 0.3,
    nb_alpha: float = 0.5,
    seed: int = 42,
) -> GBDTTextFeatures:
    """Build fold-fit TruncatedSVD + strictly inner-CV LR/SVC/NB/centroid text features.

    All TF-IDF, SVD, inner LogisticRegression, LinearSVC, word/char ComplementNB, and
    L2-normalized class centroids fit strictly inside train_texts without accessing
    validation/test targets or outer Sparse Linear predictions.
    """
    eff_min_df_w = min(min_df_word, max(1, len(train_texts) // 50))
    eff_min_df_c = min(min_df_char, max(1, len(train_texts) // 50))

    w_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=eff_min_df_w,
        max_features=word_max_features,
        sublinear_tf=True,
        dtype=np.float32,
        token_pattern=r"(?u)\b\w+\b",
    )
    c_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        min_df=eff_min_df_c,
        max_features=char_max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )

    w_tr = csr_matrix(w_vec.fit_transform(train_texts).tocsr())
    w_va = csr_matrix(w_vec.transform(val_texts).tocsr())
    w_te = csr_matrix(w_vec.transform(test_texts).tocsr())

    c_tr = csr_matrix(c_vec.fit_transform(train_texts).tocsr())
    c_va = csr_matrix(c_vec.transform(val_texts).tocsr())
    c_te = csr_matrix(c_vec.transform(test_texts).tocsr())

    x_tr = csr_matrix(normalize(hstack([w_tr, c_tr]).tocsr(), norm="l2", copy=False))
    x_va = csr_matrix(normalize(hstack([w_va, c_va]).tocsr(), norm="l2", copy=False))
    x_te = csr_matrix(normalize(hstack([w_te, c_te]).tocsr(), norm="l2", copy=False))

    eff_svd = min(n_svd, max(2, x_tr.shape[1] - 1), max(2, len(train_texts) - 1))
    svd = TruncatedSVD(n_components=eff_svd, random_state=seed)
    z_tr = svd.fit_transform(x_tr).astype(np.float32)
    z_va = svd.transform(x_va).astype(np.float32)
    z_te = svd.transform(x_te).astype(np.float32)

    n_classes = len(VALID_LABELS)
    n_tr = len(y_train)
    n_va = len(val_texts)
    n_te = len(test_texts)

    tr_lr_prob = np.zeros((n_tr, n_classes), dtype=np.float32)
    va_lr_prob = np.zeros((n_va, n_classes), dtype=np.float32)
    te_lr_prob = np.zeros((n_te, n_classes), dtype=np.float32)

    tr_svc = np.zeros((n_tr, n_classes), dtype=np.float32)
    va_svc = np.zeros((n_va, n_classes), dtype=np.float32)
    te_svc = np.zeros((n_te, n_classes), dtype=np.float32)

    tr_nb_word = np.zeros((n_tr, n_classes), dtype=np.float32)
    va_nb_word = np.zeros((n_va, n_classes), dtype=np.float32)
    te_nb_word = np.zeros((n_te, n_classes), dtype=np.float32)

    tr_nb_char = np.zeros((n_tr, n_classes), dtype=np.float32)
    va_nb_char = np.zeros((n_va, n_classes), dtype=np.float32)
    te_nb_char = np.zeros((n_te, n_classes), dtype=np.float32)

    tr_centroid = np.zeros((n_tr, n_classes), dtype=np.float32)

    splits = _make_safe_group_splits(y_train, groups_train, max_splits=n_inner_splits, seed=seed)
    inv_splits = 1.0 / float(len(splits))
    uniform_fallback = 1.0 / float(n_classes)

    for split_i, (in_tr, in_va) in enumerate(splits):
        y_in = y_train[in_tr]

        lr = make_logistic_regression(
            alpha=lr_alpha,
            max_iter=250,
            tol=1e-3,
            solver="lbfgs",
            random_state=seed + split_i,
        )
        lr.fit(x_tr[in_tr], y_in)
        lr_cls = np.asarray(lr.classes_)
        tr_lr_prob[in_va] = _align_class_outputs(
            lr.predict_proba(x_tr[in_va]), lr_cls, n_classes=n_classes, fill_value=uniform_fallback
        )
        va_lr_prob += (
            _align_class_outputs(
                lr.predict_proba(x_va), lr_cls, n_classes=n_classes, fill_value=uniform_fallback
            )
            * inv_splits
        )
        te_lr_prob += (
            _align_class_outputs(
                lr.predict_proba(x_te), lr_cls, n_classes=n_classes, fill_value=uniform_fallback
            )
            * inv_splits
        )

        svc = LinearSVC(
            C=svc_c,
            dual="auto",
            max_iter=2000,
            tol=1e-3,
            random_state=seed + split_i,
        )
        svc.fit(x_tr[in_tr], y_in)
        svc_cls = np.asarray(svc.classes_)
        tr_svc[in_va] = _align_class_outputs(
            svc.decision_function(x_tr[in_va]), svc_cls, n_classes=n_classes, fill_value=0.0
        )
        va_svc += (
            _align_class_outputs(
                svc.decision_function(x_va), svc_cls, n_classes=n_classes, fill_value=0.0
            )
            * inv_splits
        )
        te_svc += (
            _align_class_outputs(
                svc.decision_function(x_te), svc_cls, n_classes=n_classes, fill_value=0.0
            )
            * inv_splits
        )

        nb_w = ComplementNB(alpha=nb_alpha)
        nb_w.fit(w_tr[in_tr], y_in)
        nbw_cls = np.asarray(nb_w.classes_)
        tr_nb_word[in_va] = _align_class_outputs(
            nb_w.predict_proba(w_tr[in_va]), nbw_cls, n_classes=n_classes, fill_value=uniform_fallback
        )
        va_nb_word += (
            _align_class_outputs(
                nb_w.predict_proba(w_va), nbw_cls, n_classes=n_classes, fill_value=uniform_fallback
            )
            * inv_splits
        )
        te_nb_word += (
            _align_class_outputs(
                nb_w.predict_proba(w_te), nbw_cls, n_classes=n_classes, fill_value=uniform_fallback
            )
            * inv_splits
        )

        nb_c = ComplementNB(alpha=nb_alpha)
        nb_c.fit(c_tr[in_tr], y_in)
        nbc_cls = np.asarray(nb_c.classes_)
        tr_nb_char[in_va] = _align_class_outputs(
            nb_c.predict_proba(c_tr[in_va]), nbc_cls, n_classes=n_classes, fill_value=uniform_fallback
        )
        va_nb_char += (
            _align_class_outputs(
                nb_c.predict_proba(c_va), nbc_cls, n_classes=n_classes, fill_value=uniform_fallback
            )
            * inv_splits
        )
        te_nb_char += (
            _align_class_outputs(
                nb_c.predict_proba(c_te), nbc_cls, n_classes=n_classes, fill_value=uniform_fallback
            )
            * inv_splits
        )

        in_centroids = _fit_tfidf_centroids(x_tr[in_tr], y_in, n_classes=n_classes)
        tr_centroid[in_va] = np.asarray(x_tr[in_va] @ in_centroids, dtype=np.float32)

    full_centroids = _fit_tfidf_centroids(x_tr, y_train, n_classes=n_classes)
    va_centroid = np.asarray(x_va @ full_centroids, dtype=np.float32)
    te_centroid = np.asarray(x_te @ full_centroids, dtype=np.float32)

    tr_lr_logodds = _centered_logodds(tr_lr_prob)
    va_lr_logodds = _centered_logodds(va_lr_prob)
    te_lr_logodds = _centered_logodds(te_lr_prob)

    svd_cols = [f"svd_{i}" for i in range(eff_svd)]
    in_cols = (
        [f"inner_lr_c{c}" for c in VALID_LABELS]
        + [f"inner_lr_logodds_c{c}" for c in VALID_LABELS]
        + [f"inner_svc_margin_c{c}" for c in VALID_LABELS]
        + [f"inner_cnb_word_c{c}" for c in VALID_LABELS]
        + [f"inner_cnb_char_c{c}" for c in VALID_LABELS]
        + [f"centroid_cos_c{c}" for c in VALID_LABELS]
    )
    all_names = svd_cols + in_cols

    tr_mat = np.hstack(
        [z_tr, tr_lr_prob, tr_lr_logodds, tr_svc, tr_nb_word, tr_nb_char, tr_centroid]
    )
    va_mat = np.hstack(
        [z_va, va_lr_prob, va_lr_logodds, va_svc, va_nb_word, va_nb_char, va_centroid]
    )
    te_mat = np.hstack(
        [z_te, te_lr_prob, te_lr_logodds, te_svc, te_nb_word, te_nb_char, te_centroid]
    )

    return GBDTTextFeatures(
        train_feats=pd.DataFrame(tr_mat, index=train_texts.index, columns=all_names),
        val_feats=pd.DataFrame(va_mat, index=val_texts.index, columns=all_names),
        test_feats=pd.DataFrame(te_mat, index=test_texts.index, columns=all_names),
        feature_names=all_names,
    )


def build_gbdt_interaction_features(
    base_df: pd.DataFrame,
    text_feats_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build deterministic regime x text and uncertainty interaction features for GBDTs."""
    if len(base_df) != len(text_feats_df):
        raise ValueError("base_df and text_feats_df must have equal length.")

    prob_cols = [f"inner_lr_c{c}" for c in VALID_LABELS]
    probs = np.clip(text_feats_df[prob_cols].to_numpy(dtype=np.float32), 1e-6, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    sorted_p = np.sort(probs, axis=1)

    if2_10 = base_df["if2_eq_10"].to_numpy(dtype=np.float32)
    word_log = base_df["word_len_log1p"].to_numpy(dtype=np.float32)

    data: dict[str, NDArray[np.float32]] = {
        "if2_eq_10_x_inner_lr_c0": if2_10 * probs[:, 0],
        "if2_eq_10_x_inner_lr_c2": if2_10 * probs[:, 2],
        "if2_eq_10_x_c2_minus_c0": if2_10 * (probs[:, 2] - probs[:, 0]),
        "if2_eq_10_x_word_len_log1p": if2_10 * word_log,
        "inner_lr_entropy": -(probs * np.log(probs)).sum(axis=1),
        "inner_lr_top1_top2_margin": sorted_p[:, -1] - sorted_p[:, -2],
    }
    if "inner_cnb_word_c2" in text_feats_df.columns and "inner_cnb_char_c2" in text_feats_df.columns:
        cnb_w2 = text_feats_df["inner_cnb_word_c2"].to_numpy(dtype=np.float32)
        cnb_c2 = text_feats_df["inner_cnb_char_c2"].to_numpy(dtype=np.float32)
        data["cnb_word_char_c2_diff"] = cnb_w2 - cnb_c2

    return pd.DataFrame(data, index=base_df.index)


def _encode_fold_categoricals(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    cat_cols: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cast categorical columns using training-fold category vocabulary only."""
    tr_out = pd.DataFrame(index=df_train.index)
    va_out = pd.DataFrame(index=df_val.index)
    te_out = pd.DataFrame(index=df_test.index)
    for col in cat_cols:
        cats = sorted(df_train[col].astype(str).unique().tolist())
        dtype = pd.CategoricalDtype(categories=cats, ordered=False)
        tr_out[col] = df_train[col].astype(str).astype(dtype)
        va_out[col] = df_val[col].astype(str).astype(dtype)
        te_out[col] = df_test[col].astype(str).astype(dtype)
    return tr_out, va_out, te_out


def _assemble_gbdt_tree_frames(
    base_train: pd.DataFrame,
    base_val: pd.DataFrame,
    base_test: pd.DataFrame,
    y_train: NDArray[np.int64],
    groups_train: NDArray[Any],
    text_feats: GBDTTextFeatures,
    *,
    fold_idx: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assemble shared tabular, OOF target-encoded, text, interaction, and categorical frames."""
    te = SmoothedOOFTargetEncoder(random_state=seed + fold_idx)
    te_tr = te.fit_transform(base_train, y_train, groups_train)
    te_va = te.transform(base_val)
    te_te = te.transform(base_test)

    cat_tr, cat_va, cat_te = _encode_fold_categoricals(
        base_train,
        base_val,
        base_test,
        BASE_CATEGORICAL_COLUMNS,
    )
    inter_tr = build_gbdt_interaction_features(base_train, text_feats.train_feats)
    inter_va = build_gbdt_interaction_features(base_val, text_feats.val_feats)
    inter_te = build_gbdt_interaction_features(base_test, text_feats.test_feats)

    num_cols = list(BASE_NUMERIC_COLUMNS)
    x_tr = pd.concat([base_train[num_cols], te_tr, text_feats.train_feats, inter_tr, cat_tr], axis=1)
    x_va = pd.concat([base_val[num_cols], te_va, text_feats.val_feats, inter_va, cat_va], axis=1)
    x_te = pd.concat([base_test[num_cols], te_te, text_feats.test_feats, inter_te, cat_te], axis=1)
    return x_tr, x_va, x_te


def train_lightgbm_fold(
    base_train: pd.DataFrame,
    base_val: pd.DataFrame,
    base_test: pd.DataFrame,
    y_train: NDArray[np.int64],
    y_val: NDArray[np.int64],
    groups_train: NDArray[Any],
    text_feats: GBDTTextFeatures,
    *,
    fold_idx: int = 0,
    device: str = "cpu",
    n_estimators: int = 2000,
    early_stopping_rounds: int = 60,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, float], dict[str, Any]]:
    """Train fold-isolated LightGBM on unified tabular + OOF encodings + independent text features."""
    t0 = time.perf_counter()
    x_tr, x_va, x_te = _assemble_gbdt_tree_frames(
        base_train,
        base_val,
        base_test,
        y_train,
        groups_train,
        text_feats,
        fold_idx=fold_idx,
        seed=seed,
    )

    def _fit_lgbm(dev_type: str) -> LGBMClassifier:
        clf = LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=0.04,
            num_leaves=63,
            min_child_samples=min(50, max(2, len(x_tr) // 20)),
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=1.0,
            reg_lambda=5.0,
            device_type=dev_type,
            random_state=seed + fold_idx,
            n_jobs=-1,
            verbose=-1,
        )
        return fit_lgbm_early_stopping(
            clf,
            x_tr,
            y_train,
            x_va,
            y_val,
            early_stopping_rounds=early_stopping_rounds,
        )

    used_device = device
    try:
        model = _fit_lgbm("gpu" if device == "gpu" else "cpu")
    except Exception:
        if device == "gpu":
            used_device = "cpu_fallback"
            model = _fit_lgbm("cpu")
        else:
            raise

    val_probs = np.asarray(model.predict_proba(x_va), dtype=np.float64)
    test_probs = np.asarray(model.predict_proba(x_te), dtype=np.float64)
    importances = {
        str(col): float(imp)
        for col, imp in zip(x_tr.columns.tolist(), model.feature_importances_.tolist(), strict=True)
    }
    raw_best_iter = getattr(model, "best_iteration_", None)
    best_iter = int(raw_best_iter) if raw_best_iter is not None and raw_best_iter > 0 else n_estimators
    meta = {
        "fit_seconds": round(float(time.perf_counter() - t0), 2),
        "best_iteration": best_iter,
        "device_used": used_device,
        "n_features": int(x_tr.shape[1]),
    }
    return val_probs, test_probs, importances, meta


def train_xgboost_fold(
    base_train: pd.DataFrame,
    base_val: pd.DataFrame,
    base_test: pd.DataFrame,
    y_train: NDArray[np.int64],
    y_val: NDArray[np.int64],
    groups_train: NDArray[Any],
    text_feats: GBDTTextFeatures,
    *,
    fold_idx: int = 0,
    device: str = "cpu",
    n_estimators: int = 2000,
    early_stopping_rounds: int = 60,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, float], dict[str, Any]]:
    """Train fold-isolated depth-wise XGBoost with CUDA GPU support and CPU fallback."""
    t0 = time.perf_counter()
    x_tr, x_va, x_te = _assemble_gbdt_tree_frames(
        base_train,
        base_val,
        base_test,
        y_train,
        groups_train,
        text_feats,
        fold_idx=fold_idx,
        seed=seed,
    )

    def _fit_xgb(dev_name: str) -> XGBClassifier:
        clf = XGBClassifier(
            objective="multi:softprob",
            num_class=len(VALID_LABELS),
            eval_metric="mlogloss",
            tree_method="hist",
            device=dev_name,
            enable_categorical=True,
            n_estimators=n_estimators,
            learning_rate=0.04,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.7,
            colsample_bylevel=0.6,
            reg_alpha=1.0,
            reg_lambda=5.0,
            early_stopping_rounds=early_stopping_rounds,
            random_state=seed + fold_idx,
            n_jobs=-1,
        )
        clf.fit(x_tr, y_train, eval_set=[(x_va, y_val)], verbose=False)
        return clf

    used_device = device
    try:
        model = _fit_xgb("cuda" if device == "gpu" else "cpu")
    except Exception:
        if device == "gpu":
            used_device = "cpu_fallback"
            model = _fit_xgb("cpu")
        else:
            raise

    val_probs = np.asarray(model.predict_proba(x_va), dtype=np.float64)
    test_probs = np.asarray(model.predict_proba(x_te), dtype=np.float64)
    importances = {
        str(col): float(imp)
        for col, imp in zip(x_tr.columns.tolist(), model.feature_importances_.tolist(), strict=True)
    }
    raw_best_iter = getattr(model, "best_iteration", None)
    best_iter = int(raw_best_iter) + 1 if raw_best_iter is not None else n_estimators
    meta = {
        "fit_seconds": round(float(time.perf_counter() - t0), 2),
        "best_iteration": best_iter,
        "device_used": used_device,
        "n_features": int(x_tr.shape[1]),
    }
    return val_probs, test_probs, importances, meta


def train_catboost_fold(
    base_train: pd.DataFrame,
    base_val: pd.DataFrame,
    base_test: pd.DataFrame,
    y_train: NDArray[np.int64],
    y_val: NDArray[np.int64],
    groups_train: NDArray[Any],
    text_feats: GBDTTextFeatures | None = None,
    *,
    fold_idx: int = 0,
    device: str = "cpu",
    use_native_text: bool = False,
    iterations: int | None = None,
    early_stopping_rounds: int = 50,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, float], dict[str, Any]]:
    """Train fold-isolated CatBoost with native categoricals and optional native text features."""
    t0 = time.perf_counter()
    te = SmoothedOOFTargetEncoder(random_state=seed + fold_idx)
    te_tr = te.fit_transform(base_train, y_train, groups_train)
    te_va = te.transform(base_val)
    te_te = te.transform(base_test)

    num_cols = list(BASE_NUMERIC_COLUMNS)
    cat_cols = list(BASE_CATEGORICAL_COLUMNS)

    tr_parts = [
        base_train[num_cols].reset_index(drop=True),
        te_tr.reset_index(drop=True),
    ]
    va_parts = [
        base_val[num_cols].reset_index(drop=True),
        te_va.reset_index(drop=True),
    ]
    te_parts = [
        base_test[num_cols].reset_index(drop=True),
        te_te.reset_index(drop=True),
    ]

    if text_feats is not None:
        inter_tr = build_gbdt_interaction_features(base_train, text_feats.train_feats)
        inter_va = build_gbdt_interaction_features(base_val, text_feats.val_feats)
        inter_te = build_gbdt_interaction_features(base_test, text_feats.test_feats)
        tr_parts.extend([text_feats.train_feats.reset_index(drop=True), inter_tr.reset_index(drop=True)])
        va_parts.extend([text_feats.val_feats.reset_index(drop=True), inter_va.reset_index(drop=True)])
        te_parts.extend([text_feats.test_feats.reset_index(drop=True), inter_te.reset_index(drop=True)])

    tr_parts.append(base_train[cat_cols].astype(str).reset_index(drop=True))
    va_parts.append(base_val[cat_cols].astype(str).reset_index(drop=True))
    te_parts.append(base_test[cat_cols].astype(str).reset_index(drop=True))

    text_feature_cols: list[str] | None = None
    if use_native_text:
        text_feature_cols = ["comment_raw"]
        tr_parts.append(base_train[["comment_raw"]].astype(str).reset_index(drop=True))
        va_parts.append(base_val[["comment_raw"]].astype(str).reset_index(drop=True))
        te_parts.append(base_test[["comment_raw"]].astype(str).reset_index(drop=True))

    x_tr = pd.concat(tr_parts, axis=1)
    x_va = pd.concat(va_parts, axis=1)
    x_te = pd.concat(te_parts, axis=1)

    is_gpu = device == "gpu"
    eff_iters = iterations if iterations is not None else (2000 if is_gpu else 1500)

    def _fit_cb(gpu_mode: bool) -> CatBoostClassifier:
        params: dict[str, Any] = {
            "iterations": eff_iters,
            "learning_rate": 0.05 if gpu_mode else 0.06,
            "depth": 6,
            "l2_leaf_reg": 5.0,
            "loss_function": "MultiClass",
            "random_seed": seed + fold_idx,
            "allow_writing_files": False,
            "verbose": False,
        }
        if gpu_mode:
            params["task_type"] = "GPU"
            params["border_count"] = 128
        else:
            params["task_type"] = "CPU"
            params["thread_count"] = -1

        clf = CatBoostClassifier(**params)
        tr_pool = Pool(x_tr, y_train, cat_features=cat_cols, text_features=text_feature_cols)
        va_pool = Pool(x_va, y_val, cat_features=cat_cols, text_features=text_feature_cols)
        clf.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=early_stopping_rounds)
        return clf

    used_device = device
    try:
        model = _fit_cb(is_gpu)
    except Exception:
        if is_gpu:
            used_device = "cpu_fallback"
            model = _fit_cb(False)
        else:
            raise

    va_pool_eval = Pool(x_va, cat_features=cat_cols, text_features=text_feature_cols)
    te_pool_eval = Pool(x_te, cat_features=cat_cols, text_features=text_feature_cols)
    val_probs = np.asarray(model.predict_proba(va_pool_eval), dtype=np.float64)
    test_probs = np.asarray(model.predict_proba(te_pool_eval), dtype=np.float64)

    raw_imps = model.get_feature_importance()
    importances = {
        str(col): float(imp)
        for col, imp in zip(x_tr.columns.tolist(), raw_imps.tolist(), strict=True)
    }
    raw_best_cb = model.get_best_iteration()
    best_cb_iter = int(raw_best_cb) if raw_best_cb is not None and raw_best_cb >= 0 else eff_iters
    meta = {
        "fit_seconds": round(float(time.perf_counter() - t0), 2),
        "best_iteration": best_cb_iter,
        "device_used": used_device,
        "use_native_text": use_native_text,
        "n_features": int(x_tr.shape[1]),
    }
    return val_probs, test_probs, importances, meta


def benchmark_single_comment_latency(
    bundle: SparseLinearBundle,
    sample_df: pd.DataFrame,
    multipliers: NDArray[np.float64] | None = None,
    *,
    n_warmup: int = 20,
    n_trials: int = 200,
) -> dict[str, float]:
    """Measure single-comment end-to-end CPU serving latency (p50, p95, mean ms)."""
    n_rows = len(sample_df)
    if n_rows == 0:
        raise ValueError("sample_df must be non-empty for latency benchmark.")

    mult = multipliers if multipliers is not None else np.ones(len(VALID_LABELS), dtype=np.float64)
    row_slices = [sample_df.iloc[[i % n_rows]] for i in range(n_warmup + n_trials)]

    for row_df in row_slices[:n_warmup]:
        probs = bundle.predict_proba_raw(row_df)
        apply_class_multipliers(probs, mult)

    latencies_ms: list[float] = []
    for row_df in row_slices[n_warmup:]:
        t0 = time.perf_counter()
        probs = bundle.predict_proba_raw(row_df)
        apply_class_multipliers(probs, mult)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "n_trials": float(n_trials),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "max_ms": round(float(arr.max()), 3),
    }
