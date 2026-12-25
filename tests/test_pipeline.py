"""Pipeline prediction, hand-check formula, floor/clamp, and range warning tests."""

import pytest

from src.predict import load_artifacts, predict_emergency_fund


def test_hand_check_formula_no_clamp_or_floor():
    _, metadata = load_artifacts()
    sample = {
        "Income": 45000.0,
        "Age": 35,
        "Dependents": 2,
        "Occupation": "Professional",
        "City_Tier": "Tier_2",
        "Loan_Repayment": 2500.0,
        "Insurance": 1500.0,
        "Eating_Out": 1200.0,
        "Entertainment": 1000.0,
        "Education": 2000.0,
        "Miscellaneous": 800.0,
    }
    res = predict_emergency_fund(sample)
    expected_exp = sample["Income"] - res["predicted_disposable_income"]
    expected_fund = expected_exp * 6.0

    assert res["warnings"] == []
    assert abs(res["monthly_expenditure"] - expected_exp) < 0.02
    assert abs(res["emergency_fund"] - expected_fund) < 0.1
    assert res["fund_low"] <= res["emergency_fund"] <= res["fund_high"]
    assert metadata["conformal_q80"] > 0


def test_entered_expenses_floor_triggers_warning():
    sample = {
        "Income": 1000.0,
        "Age": 30,
        "Dependents": 1,
        "Occupation": "Professional",
        "City_Tier": "Tier_3",
        "Loan_Repayment": 10000.0,
        "Insurance": 5000.0,
        "Eating_Out": 3000.0,
        "Entertainment": 3000.0,
        "Education": 4000.0,
        "Miscellaneous": 2000.0,
    }
    entered_total = 10000.0 + 5000.0 + 3000.0 + 3000.0 + 4000.0 + 2000.0
    res = predict_emergency_fund(sample)

    assert res["monthly_expenditure"] >= entered_total
    assert res["emergency_fund"] == pytest.approx(res["monthly_expenditure"] * 6.0, abs=0.05)
    assert any("floor" in w.lower() for w in res["warnings"])


def test_out_of_range_income_emits_warning():
    sample = {
        "Income": 5000000.0,
        "Age": 45,
        "Dependents": 2,
        "Occupation": "Self_Employed",
        "City_Tier": "Tier_1",
        "Loan_Repayment": 0.0,
        "Insurance": 10000.0,
        "Eating_Out": 5000.0,
        "Entertainment": 5000.0,
        "Education": 0.0,
        "Miscellaneous": 2000.0,
    }
    res = predict_emergency_fund(sample)
    assert any("outside the training range" in w.lower() for w in res["warnings"])
