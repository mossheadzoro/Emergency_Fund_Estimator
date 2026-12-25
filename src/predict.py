"""Inference helper applying saved pipeline, conformal bounds, floor/clamp rules, and range warnings."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import pandas as pd

from src.config import (
    EMERGENCY_FUND_MONTHS,
    EXPENSE_INPUT_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    NUMERIC_INPUT_COLUMNS,
    RAW_INPUT_COLUMNS,
)


@lru_cache(maxsize=1)
def load_artifacts() -> tuple[Any, dict[str, Any]]:
    """Load the saved unified pipeline and metadata once."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Model artifacts missing ({MODEL_PATH}, {METADATA_PATH}). Run `python -m src.train` first."
        )
    model = joblib.load(MODEL_PATH)
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def _format_inr(amount: float) -> str:
    return f"₹{amount:,.2f}"


def predict_emergency_fund(payload: dict[str, Any]) -> dict[str, Any]:
    """Run inference on a single validated household dictionary."""
    model, metadata = load_artifacts()

    row = {col: payload[col] for col in RAW_INPUT_COLUMNS}
    X_df = pd.DataFrame([row], columns=RAW_INPUT_COLUMNS)

    predicted_di = float(model.predict(X_df)[0])
    income = float(row["Income"])
    raw_monthly_exp = income - predicted_di
    entered_expenses_total = float(sum(float(row[c]) for c in EXPENSE_INPUT_COLUMNS))

    warnings_list: list[str] = []

    # Out-of-range warnings against training bounds
    training_ranges = metadata.get("training_ranges", {})
    for col in NUMERIC_INPUT_COLUMNS:
        bounds = training_ranges.get(col)
        if not bounds:
            continue
        val = float(row[col])
        if val < bounds["min"] or val > bounds["max"]:
            warnings_list.append(
                f"{col} ({val:,.2f}) is outside the training range "
                f"[{bounds['min']:,.2f}, {bounds['max']:,.2f}]; estimate is extrapolated."
            )

    # Clamp negative expenditure to 0
    monthly_expenditure = raw_monthly_exp
    if monthly_expenditure < 0.0:
        warnings_list.append(
            f"Model predicted negative monthly expenditure ({_format_inr(raw_monthly_exp)}); "
            "clamped to ₹0.00."
        )
        monthly_expenditure = 0.0

    # Apply entered expenses floor if entered known expenses exceed predicted expenditure
    if entered_expenses_total > monthly_expenditure:
        warnings_list.append(
            f"Entered known expenses ({_format_inr(entered_expenses_total)}) exceed the predicted "
            f"monthly expenditure ({_format_inr(monthly_expenditure)}); using entered expenses total as the floor."
        )
        monthly_expenditure = entered_expenses_total

    emergency_fund = monthly_expenditure * EMERGENCY_FUND_MONTHS

    # 80% conformal interval from OOF relative residuals
    q_80 = float(metadata["conformal_q80"])
    half_width_di = q_80 * income
    exp_floor = max(0.0, entered_expenses_total)
    raw_low_exp = max(exp_floor, raw_monthly_exp - half_width_di)
    raw_high_exp = max(monthly_expenditure, raw_monthly_exp + half_width_di)

    fund_low = raw_low_exp * EMERGENCY_FUND_MONTHS
    fund_high = max(emergency_fund, raw_high_exp * EMERGENCY_FUND_MONTHS)

    return {
        "predicted_disposable_income": round(predicted_di, 2),
        "monthly_expenditure": round(monthly_expenditure, 2),
        "emergency_fund": round(emergency_fund, 2),
        "fund_low": round(fund_low, 2),
        "fund_high": round(fund_high, 2),
        "entered_expenses_total": round(entered_expenses_total, 2),
        "warnings": warnings_list,
        "top_factors": metadata.get("top_factors", []),
    }
