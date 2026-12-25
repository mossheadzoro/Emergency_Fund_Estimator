"""FastAPI integration and validation tests."""

from fastapi.testclient import TestClient

from api.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["dataset_sha256_verified"] is True


def test_model_info_endpoint():
    with TestClient(app) as client:
        resp = client.get("/model-info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["conformal_q80"] > 0
    assert len(body["top_factors"]) > 0
    assert body["dataset_sha256"] == "bde4924ab4a0a49c5ce66918e5afa35511b49996ea502b9cdbf4b964736ad893"


def test_predict_valid_cases():
    cases = [
        # Low-income student
        {
            "Income": 15000,
            "Age": 22,
            "Dependents": 0,
            "Occupation": "Student",
            "City_Tier": "Tier_3",
            "Loan_Repayment": 0,
            "Insurance": 300,
            "Eating_Out": 600,
            "Entertainment": 400,
            "Education": 1000,
            "Miscellaneous": 300,
        },
        # High-income professional with loan
        {
            "Income": 180000,
            "Age": 42,
            "Dependents": 3,
            "Occupation": "Professional",
            "City_Tier": "Tier_1",
            "Loan_Repayment": 25000,
            "Insurance": 6000,
            "Eating_Out": 4500,
            "Entertainment": 3500,
            "Education": 8000,
            "Miscellaneous": 2500,
        },
    ]
    with TestClient(app) as client:
        for payload in cases:
            resp = client.post("/predict", json=payload)
            assert resp.status_code == 200
            body = resp.json()
            assert body["monthly_expenditure"] >= 0
            assert body["emergency_fund"] == round(body["monthly_expenditure"] * 6.0, 2) or abs(
                body["emergency_fund"] - body["monthly_expenditure"] * 6.0
            ) <= 0.1
            assert body["fund_low"] <= body["emergency_fund"] <= body["fund_high"]


def test_predict_rejects_invalid_and_forbidden_inputs():
    base = {
        "Income": 40000,
        "Age": 30,
        "Dependents": 1,
        "Occupation": "Professional",
        "City_Tier": "Tier_2",
        "Loan_Repayment": 0,
        "Insurance": 1000,
        "Eating_Out": 1000,
        "Entertainment": 1000,
        "Education": 0,
        "Miscellaneous": 500,
    }

    invalid_variants = [
        {**base, "Income": 0},
        {**base, "Age": 17},
        {**base, "Age": 65},
        {**base, "Dependents": 5},
        {**base, "Loan_Repayment": -100},
        {**base, "Occupation": "Unemployed"},
        {**base, "City_Tier": "Tier_4"},
        {**base, "Rent": 8000},  # extra/forbidden field rejected
    ]

    with TestClient(app) as client:
        for payload in invalid_variants:
            resp = client.post("/predict", json=payload)
            assert resp.status_code == 422
