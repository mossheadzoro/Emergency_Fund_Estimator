"""Pydantic request and response schemas for the Emergency Fund Analyser API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """Strict 11-input schema matching the trained ML pipeline contract."""

    model_config = ConfigDict(extra="forbid")

    Income: float = Field(..., gt=0, description="Monthly household income in INR (> 0)")
    Age: int = Field(..., ge=18, le=64, description="Primary earner age (18 to 64)")
    Dependents: int = Field(..., ge=0, le=4, description="Number of dependents (0 to 4)")
    Occupation: Literal["Professional", "Retired", "Self_Employed", "Student"]
    City_Tier: Literal["Tier_1", "Tier_2", "Tier_3"]
    Loan_Repayment: float = Field(..., ge=0, description="Monthly loan repayment in INR (>= 0)")
    Insurance: float = Field(..., ge=0, description="Monthly insurance premium in INR (>= 0)")
    Eating_Out: float = Field(..., ge=0, description="Monthly eating out spend in INR (>= 0)")
    Entertainment: float = Field(..., ge=0, description="Monthly entertainment spend in INR (>= 0)")
    Education: float = Field(..., ge=0, description="Monthly education spend in INR (>= 0)")
    Miscellaneous: float = Field(..., ge=0, description="Monthly miscellaneous spend in INR (>= 0)")


class TopFactor(BaseModel):
    feature: str
    permutation_mae_increase: float


class PredictResponse(BaseModel):
    predicted_disposable_income: float
    monthly_expenditure: float
    emergency_fund: float
    fund_low: float
    fund_high: float
    entered_expenses_total: float
    warnings: list[str]
    top_factors: list[TopFactor]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    dataset_sha256_verified: bool


class ModelInfoResponse(BaseModel):
    selected_model: str
    target_mode: str
    used_ensemble: bool
    ensemble_weights: dict[str, float]
    conformal_alpha: float
    conformal_q80: float
    cv_metrics: dict[str, float]
    test_metrics: dict[str, float] | None = None
    test_ef_coverage: float | None = None
    training_ranges: dict[str, dict[str, float]]
    top_factors: list[dict[str, Any]]
    dataset_sha256: str
