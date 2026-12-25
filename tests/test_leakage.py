"""Leakage prevention unit tests."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.config import (
    DATA_PATH,
    FORBIDDEN_COLUMNS,
    RAW_INPUT_COLUMNS,
)
from src.features import (
    ENGINEERED_NUMERIC_COLUMNS,
    build_preprocessor,
    select_allowed_inputs,
)
from src.validate import load_and_validate_data


def _sample_df(n: int = 8) -> pd.DataFrame:
    df, _ = load_and_validate_data(DATA_PATH)
    return df.head(n).copy()


def test_select_allowed_inputs_strips_forbidden():
    df = _sample_df()
    X = select_allowed_inputs(df)
    assert list(X.columns) == RAW_INPUT_COLUMNS
    assert not any(col in X.columns for col in FORBIDDEN_COLUMNS)


@pytest.mark.parametrize("forbidden_col", FORBIDDEN_COLUMNS)
def test_pipeline_rejects_any_forbidden_column(forbidden_col: str):
    df = _sample_df()
    X_clean = select_allowed_inputs(df)
    y = df["Disposable_Income"] / df["Income"]

    pipe = Pipeline([
        ("prep", build_preprocessor(scale_numeric=True)),
        ("model", Ridge()),
    ])
    pipe.fit(X_clean, y)

    X_leaky = X_clean.copy()
    X_leaky[forbidden_col] = df[forbidden_col]

    with pytest.raises(ValueError, match="Leakage guard triggered"):
        pipe.fit(X_leaky, y)

    with pytest.raises(ValueError, match="Leakage guard triggered"):
        pipe.predict(X_leaky)


def test_preprocessor_output_names_contain_no_forbidden_columns():
    df = _sample_df(20)
    X_clean = select_allowed_inputs(df)
    prep = build_preprocessor(scale_numeric=False)
    Xt = prep.fit_transform(X_clean)

    out_names = list(prep.named_steps["encode"].get_feature_names_out())
    assert Xt.shape == (20, len(ENGINEERED_NUMERIC_COLUMNS) + 7)
    for name in out_names:
        for forbidden in FORBIDDEN_COLUMNS:
            assert forbidden not in name, f"Forbidden column '{forbidden}' leaked into '{name}'"


def test_perturbing_forbidden_columns_does_not_change_predictions():
    df = _sample_df(25)
    X1 = select_allowed_inputs(df)
    y = df["Disposable_Income"] / df["Income"]

    pipe = Pipeline([
        ("prep", build_preprocessor(scale_numeric=True)),
        ("model", Ridge()),
    ])
    pipe.fit(X1, y)
    preds1 = pipe.predict(X1)

    df_perturbed = df.copy()
    for col in FORBIDDEN_COLUMNS:
        df_perturbed[col] = df_perturbed[col] * 99.0 + 12345.0

    X2 = select_allowed_inputs(df_perturbed)
    preds2 = pipe.predict(X2)
    np.testing.assert_allclose(preds1, preds2, atol=1e-12)
