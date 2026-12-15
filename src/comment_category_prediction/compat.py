"""Cross-version compatibility helpers for scikit-learn and LightGBM."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import lightgbm as lgb
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression


def make_logistic_regression(
    *,
    alpha: float,
    max_iter: int = 300,
    tol: float = 1e-3,
    solver: str = "lbfgs",
    class_weight: str | dict[int, float] | None = None,
    random_state: int | None = None,
) -> LogisticRegression:
    """Instantiate LogisticRegression cleanly across sklearn <1.10 (C) and >=1.10 (alpha)."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    kwargs: dict[str, Any] = {
        "max_iter": max_iter,
        "tol": tol,
        "solver": solver,
        "class_weight": class_weight,
        "random_state": random_state,
    }
    if "alpha" in params:
        kwargs["alpha"] = alpha
    else:
        kwargs["C"] = 1.0 / alpha
    return LogisticRegression(**kwargs)


def make_calibrated_classifier(
    estimator: Any,
    *,
    method: str = "sigmoid",
    cv: Any = 3,
    n_jobs: int | None = None,
) -> CalibratedClassifierCV:
    """Instantiate CalibratedClassifierCV across sklearn <1.2 (base_estimator) and >=1.2 (estimator)."""
    params = inspect.signature(CalibratedClassifierCV.__init__).parameters
    kwargs: dict[str, Any] = {
        "method": method,
        "cv": cv,
        "n_jobs": n_jobs,
    }
    if "estimator" in params:
        kwargs["estimator"] = estimator
    else:
        kwargs["base_estimator"] = estimator
    return CalibratedClassifierCV(**kwargs)


def fit_lgbm_early_stopping(
    model: LGBMClassifier,
    x_train: Any,
    y_train: Any,
    x_val: Any,
    y_val: Any,
    *,
    early_stopping_rounds: int,
) -> LGBMClassifier:
    """Fit LGBMClassifier with early stopping across LightGBM <4.7 (eval_set) and >=4.7 (eval_X)."""
    params = inspect.signature(model.fit).parameters
    callbacks: list[Callable[..., Any]] = [
        lgb.early_stopping(early_stopping_rounds, verbose=False)
    ]
    if "eval_X" in params and "eval_y" in params:
        model.fit(x_train, y_train, eval_X=x_val, eval_y=y_val, callbacks=callbacks)
    else:
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], callbacks=callbacks)
    return model
