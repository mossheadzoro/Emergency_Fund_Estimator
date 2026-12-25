"""Unified sklearn-compatible model wrappers and metric helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

from src.config import EMERGENCY_FUND_MONTHS
from src.features import build_preprocessor


class TargetModePipeline(BaseEstimator, RegressorMixin):
    """Unified pipeline holding feature engineering and estimator in ratio or direct target mode."""

    def __init__(self, estimator, target_mode: str = "ratio", scale_numeric: bool = False):
        self.estimator = estimator
        self.target_mode = target_mode
        self.scale_numeric = scale_numeric

    def fit(self, X: pd.DataFrame, y):
        if self.target_mode not in {"ratio", "direct"}:
            raise ValueError(f"Unsupported target_mode: {self.target_mode}")
        y_arr = np.asarray(y, dtype=float)
        if self.target_mode == "ratio":
            income = X["Income"].to_numpy(dtype=float)
            y_fit = y_arr / income
        else:
            y_fit = y_arr

        self.pipeline_ = Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=self.scale_numeric)),
                ("reg", clone(self.estimator)),
            ]
        )
        self.pipeline_.fit(X, y_fit)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raw_pred = np.asarray(self.pipeline_.predict(X), dtype=float)
        if self.target_mode == "ratio":
            return raw_pred * X["Income"].to_numpy(dtype=float)
        return raw_pred

    def transform_features(self, X: pd.DataFrame) -> np.ndarray:
        """Transform raw inputs using the fitted preprocessor."""
        return self.pipeline_.named_steps["prep"].transform(X)

    def get_feature_names_out(self) -> list[str]:
        return list(self.pipeline_.named_steps["prep"].named_steps["encode"].get_feature_names_out())


class WeightedEnsemblePipeline(BaseEstimator, RegressorMixin):
    """Non-negative weighted ensemble over fitted TargetModePipeline models."""

    def __init__(self, estimators: list[tuple[str, TargetModePipeline]], weights: list[float]):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X: pd.DataFrame, y):
        self.fitted_estimators_ = []
        for name, est in self.estimators:
            cloned = clone(est)
            cloned.fit(X, y)
            self.fitted_estimators_.append((name, cloned))
        self.weights_ = np.asarray(self.weights, dtype=float)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        weights = getattr(self, "weights_", np.asarray(self.weights, dtype=float))
        ests = getattr(self, "fitted_estimators_", self.estimators)
        preds = np.zeros(len(X), dtype=float)
        for w, (_, est) in zip(weights, ests):
            if w > 0:
                preds += w * est.predict(X)
        return preds


def compute_regression_metrics(
    y_true_di: np.ndarray,
    y_pred_di: np.ndarray,
    income: np.ndarray,
) -> dict[str, float]:
    """Compute Disposable_Income and Emergency_Fund metrics."""
    y_true_di = np.asarray(y_true_di, dtype=float)
    y_pred_di = np.asarray(y_pred_di, dtype=float)
    income = np.asarray(income, dtype=float)

    di_r2 = float(r2_score(y_true_di, y_pred_di))
    di_mae = float(mean_absolute_error(y_true_di, y_pred_di))
    di_rmse = float(root_mean_squared_error(y_true_di, y_pred_di))
    di_medae = float(median_absolute_error(y_true_di, y_pred_di))

    ef_true = (income - y_true_di) * EMERGENCY_FUND_MONTHS
    ef_pred = np.maximum(0.0, income - y_pred_di) * EMERGENCY_FUND_MONTHS
    ef_mae = float(mean_absolute_error(ef_true, ef_pred))

    pos_mask = ef_true > 0
    if np.any(pos_mask):
        ape = np.abs(ef_true[pos_mask] - ef_pred[pos_mask]) / ef_true[pos_mask] * 100.0
        ef_mape = float(np.mean(ape))
        ef_medape = float(np.median(ape))
    else:
        ef_mape = float("nan")
        ef_medape = float("nan")

    return {
        "di_r2": di_r2,
        "di_mae": di_mae,
        "di_rmse": di_rmse,
        "di_medae": di_medae,
        "ef_mae": ef_mae,
        "ef_mape": ef_mape,
        "ef_medape": ef_medape,
    }
