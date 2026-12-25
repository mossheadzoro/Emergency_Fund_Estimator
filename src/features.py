"""In-memory sklearn feature engineering and strict leakage guards."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALLOWED_CITY_TIERS,
    ALLOWED_OCCUPATIONS,
    CATEGORICAL_INPUT_COLUMNS,
    EXPENSE_INPUT_COLUMNS,
    FORBIDDEN_COLUMNS,
    NUMERIC_INPUT_COLUMNS,
    RAW_INPUT_COLUMNS,
)

ENGINEERED_NUMERIC_COLUMNS = (
    NUMERIC_INPUT_COLUMNS
    + [f"{col}_ratio" for col in EXPENSE_INPUT_COLUMNS]
    + [
        "known_expenses_sum",
        "known_expenses_ratio",
        "log1p_income",
        "income_per_member",
        "has_loan",
        "has_education",
    ]
)


def select_allowed_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy containing strictly the 11 allowed input columns."""
    missing = [col for col in RAW_INPUT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    return df[RAW_INPUT_COLUMNS].copy()


def assert_no_forbidden_columns(columns: Iterable[str]) -> None:
    """Raise ValueError if any forbidden leakage column is present."""
    present = sorted(set(columns).intersection(FORBIDDEN_COLUMNS))
    if present:
        raise ValueError(
            f"Leakage guard triggered: forbidden columns reached pipeline: {present}"
        )


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Build deterministic domain features strictly from the 11 allowed inputs."""

    def fit(self, X: pd.DataFrame, y=None):
        self._validate_frame(X)
        self.feature_names_in_ = np.asarray(RAW_INPUT_COLUMNS, dtype=object)
        self.n_features_in_ = len(RAW_INPUT_COLUMNS)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate_frame(X)
        out = X[RAW_INPUT_COLUMNS].copy()

        income = out["Income"].astype(float)
        if (income <= 0).any():
            raise ValueError("Income must be strictly positive (> 0) for ratio features.")

        for col in NUMERIC_INPUT_COLUMNS:
            out[col] = out[col].astype(float)

        for col in EXPENSE_INPUT_COLUMNS:
            out[f"{col}_ratio"] = out[col] / income

        known_sum = out[EXPENSE_INPUT_COLUMNS].sum(axis=1)
        out["known_expenses_sum"] = known_sum
        out["known_expenses_ratio"] = known_sum / income
        out["log1p_income"] = np.log1p(income)
        out["income_per_member"] = income / (out["Dependents"] + 1.0)
        out["has_loan"] = (out["Loan_Repayment"] > 0).astype(float)
        out["has_education"] = (out["Education"] > 0).astype(float)

        return out[ENGINEERED_NUMERIC_COLUMNS + CATEGORICAL_INPUT_COLUMNS]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(
            ENGINEERED_NUMERIC_COLUMNS + CATEGORICAL_INPUT_COLUMNS, dtype=object
        )

    @staticmethod
    def _validate_frame(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Input X must be a pandas DataFrame with named columns.")
        assert_no_forbidden_columns(X.columns)
        missing = [col for col in RAW_INPUT_COLUMNS if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")


def build_preprocessor(scale_numeric: bool = False) -> Pipeline:
    """Create a unified sklearn preprocessing pipeline for the 11 raw inputs."""
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    cat_transformer = OneHotEncoder(
        categories=[ALLOWED_OCCUPATIONS, ALLOWED_CITY_TIERS],
        handle_unknown="ignore",
        sparse_output=False,
    )

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", num_transformer, ENGINEERED_NUMERIC_COLUMNS),
            ("cat", cat_transformer, CATEGORICAL_INPUT_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("engineer", FeatureEngineer()),
            ("encode", col_transformer),
        ]
    )
