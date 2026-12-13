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
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from comment_category_prediction.compat import (
    fit_lgbm_early_stopping,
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


def train_sparse_linear_fold(
    base_train: pd.DataFrame,
    base_val: pd.DataFrame,
    base_test: pd.DataFrame,
    y_train: NDArray[np.int64],
    groups_train: NDArray[Any],
    *,
    include_char_ngrams: bool = True,
    alpha: float = 0.5,
    word_max_features: int = 80_000,
    char_max_features: int = 60_000,
    min_df_word: int = 5,
    min_df_char: int = 20,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64], SparseLinearBundle, dict[str, Any]]:
    """Train fold-isolated Sparse Linear (Word or Word + char_wb) classifier."""
    t0 = time.perf_counter()
    te = SmoothedOOFTargetEncoder(random_state=seed)
    te_tr = te.fit_transform(base_train, y_train, groups_train)

    num_cols = LINEAR_BOUNDED_NUMERIC_COLUMNS
    cat_cols = BASE_CATEGORICAL_COLUMNS

    num_tr_raw = np.hstack(
        [
            base_train[list(num_cols)].to_numpy(dtype=np.float32),
            te_tr.to_numpy(dtype=np.float32),
        ]
    )
    scaler = StandardScaler()
    num_tr_s = csr_matrix(np.clip(scaler.fit_transform(num_tr_raw), -10.0, 10.0).astype(np.float32))

    ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    cat_tr = ohe.fit_transform(base_train[list(cat_cols)])

    # Scale min_df down safely if invoked on tiny synthetic unit-test DataFrames
    eff_min_df_w = min(min_df_word, max(1, len(base_train) // 50))
    eff_min_df_c = min(min_df_char, max(1, len(base_train) // 50))

    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=eff_min_df_w,
        max_features=word_max_features,
        sublinear_tf=True,
        dtype=np.float32,
        token_pattern=r"(?u)\b\w+\b",
    )
    w_tr = word_vec.fit_transform(base_train["comment_raw"])

    parts_tr = [num_tr_s, cat_tr, w_tr]
    char_vec: TfidfVectorizer | None = None
    if include_char_ngrams:
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 4),
            min_df=eff_min_df_c,
            max_features=char_max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        c_tr = char_vec.fit_transform(base_train["comment_raw"])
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
        numeric_cols=num_cols,
        cat_cols=cat_cols,
    )

    val_probs = bundle.predict_proba_from_base(base_val)
    test_probs = bundle.predict_proba_from_base(base_test)
    meta = {
        "fit_seconds": round(float(time.perf_counter() - t0), 2),
        "n_features": int(x_tr_mat.shape[1]),
        "n_iter": [int(x) for x in np.atleast_1d(clf.n_iter_)],
        "include_char_ngrams": include_char_ngrams,
        "alpha": alpha,
    }
    return val_probs, test_probs, bundle, meta


@dataclass
class GBDTTextFeatures:
    """Fold-safe dense text representations independent from outer Sparse Linear."""

    train_feats: pd.DataFrame
    val_feats: pd.DataFrame
    test_feats: pd.DataFrame
    feature_names: list[str]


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
    seed: int = 42,
) -> GBDTTextFeatures:
    """Build fold-fit TruncatedSVD + strictly inner-OOF text-only linear/NB features.

    All TF-IDF, SVD, SGDClassifier, and ComplementNB estimators fit purely on train_texts
    without accessing validation/test texts or outer-fold Sparse Linear predictions.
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

    x_tr = csr_matrix(hstack([w_vec.fit_transform(train_texts), c_vec.fit_transform(train_texts)]).tocsr())
    x_va = csr_matrix(hstack([w_vec.transform(val_texts), c_vec.transform(val_texts)]).tocsr())
    x_te = csr_matrix(hstack([w_vec.transform(test_texts), c_vec.transform(test_texts)]).tocsr())

    eff_svd = min(n_svd, max(2, x_tr.shape[1] - 1), max(2, len(train_texts) - 1))
    svd = TruncatedSVD(n_components=eff_svd, random_state=seed)
    z_tr = svd.fit_transform(x_tr).astype(np.float32)
    z_va = svd.transform(x_va).astype(np.float32)
    z_te = svd.transform(x_te).astype(np.float32)

    n_classes = len(VALID_LABELS)
    inner_oof = np.zeros((len(y_train), 2 * n_classes), dtype=np.float32)
    inner_va_sgd = np.zeros((len(val_texts), n_classes), dtype=np.float32)
    inner_te_sgd = np.zeros((len(test_texts), n_classes), dtype=np.float32)
    inner_va_nb = np.zeros((len(val_texts), n_classes), dtype=np.float32)
    inner_te_nb = np.zeros((len(test_texts), n_classes), dtype=np.float32)

    eff_splits = min(n_inner_splits, max(2, len(np.unique(groups_train))))
    inner_splitter = StratifiedGroupKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
    dummy_x = np.zeros(len(y_train), dtype=np.int8)

    for in_tr, in_va in inner_splitter.split(dummy_x, y_train, groups=groups_train):
        sgd = SGDClassifier(
            loss="log_loss",
            alpha=1e-5,
            max_iter=30,
            tol=1e-3,
            random_state=seed,
            n_jobs=-1,
        )
        sgd.fit(x_tr[in_tr], y_train[in_tr])
        inner_oof[in_va, :n_classes] = np.asarray(sgd.predict_proba(x_tr[in_va]), dtype=np.float32)
        inner_va_sgd += np.asarray(sgd.predict_proba(x_va), dtype=np.float32) / float(eff_splits)
        inner_te_sgd += np.asarray(sgd.predict_proba(x_te), dtype=np.float32) / float(eff_splits)

        nb = ComplementNB(alpha=0.5)
        nb.fit(x_tr[in_tr], y_train[in_tr])
        inner_oof[in_va, n_classes:] = np.asarray(nb.predict_proba(x_tr[in_va]), dtype=np.float32)
        inner_va_nb += np.asarray(nb.predict_proba(x_va), dtype=np.float32) / float(eff_splits)
        inner_te_nb += np.asarray(nb.predict_proba(x_te), dtype=np.float32) / float(eff_splits)

    svd_cols = [f"svd_{i}" for i in range(eff_svd)]
    in_cols = [f"inner_sgd_c{c}" for c in VALID_LABELS] + [f"inner_nb_c{c}" for c in VALID_LABELS]
    all_names = svd_cols + in_cols

    tr_mat = np.hstack([z_tr, inner_oof])
    va_mat = np.hstack([z_va, inner_va_sgd, inner_va_nb])
    te_mat = np.hstack([z_te, inner_te_sgd, inner_te_nb])

    return GBDTTextFeatures(
        train_feats=pd.DataFrame(tr_mat, index=train_texts.index, columns=all_names),
        val_feats=pd.DataFrame(va_mat, index=val_texts.index, columns=all_names),
        test_feats=pd.DataFrame(te_mat, index=test_texts.index, columns=all_names),
        feature_names=all_names,
    )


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
    num_cols = list(BASE_NUMERIC_COLUMNS)

    x_tr = pd.concat([base_train[num_cols], te_tr, text_feats.train_feats, cat_tr], axis=1)
    x_va = pd.concat([base_val[num_cols], te_va, text_feats.val_feats, cat_va], axis=1)
    x_te = pd.concat([base_test[num_cols], te_te, text_feats.test_feats, cat_te], axis=1)

    def _fit_lgbm(dev_type: str) -> LGBMClassifier:
        clf = LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=0.04,
            num_leaves=63,
            min_child_samples=min(40, max(2, len(x_tr) // 20)),
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=2.0,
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


def train_catboost_fold(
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
    use_native_text: bool = False,
    iterations: int | None = None,
    early_stopping_rounds: int = 50,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, float], dict[str, Any]]:
    """Train fold-isolated CatBoost with native categorical handling + tabular + text features."""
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
        text_feats.train_feats.reset_index(drop=True),
        base_train[cat_cols].astype(str).reset_index(drop=True),
    ]
    va_parts = [
        base_val[num_cols].reset_index(drop=True),
        te_va.reset_index(drop=True),
        text_feats.val_feats.reset_index(drop=True),
        base_val[cat_cols].astype(str).reset_index(drop=True),
    ]
    te_parts = [
        base_test[num_cols].reset_index(drop=True),
        te_te.reset_index(drop=True),
        text_feats.test_feats.reset_index(drop=True),
        base_test[cat_cols].astype(str).reset_index(drop=True),
    ]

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
