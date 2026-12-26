# Production Inference & API Audit (`PRODUCTION_INFERENCE_AUDIT.md`)

**Scope:** `src/predict.py`, `api/schemas.py`, `api/main.py`, `models/model.joblib`, `models/metadata.json`.

---

## 1. Inference Equivalence Verification (`PASS`)

Using FastAPI `TestClient(app)` across **28 stratified & extreme test rows** (first 25 test rows plus `min Income`, `max Income`, `min DI`, `max DI`):
- **`model.joblib` vs `src.predict.predict_emergency_fund`:** Maximum absolute difference on `predicted_disposable_income` and `emergency_fund` (when no floor/clamp applies) = **`0.0`**.
- **`src.predict.predict_emergency_fund` vs `POST /predict`:** Maximum absolute difference across `predicted_disposable_income`, `monthly_expenditure`, `emergency_fund`, `fund_low`, and `fund_high` = **`0.0`**.
- **`GET /health`:** Returned HTTP `200` with `{"status": "ok", "model_loaded": true, "dataset_sha256_verified": true}`.
- **`GET /model-info`:** Returned HTTP `200` with `selected_model = "WeightedEnsemble"`, `conformal_q80 = 0.028019972227193015`, `training_ranges`, `top_factors`, and `dataset_sha256`.
- **Schema Validation (`PredictRequest`):** `Age=17`, `Age=65`, `Dependents=5`, `Income=0`, and extra forbidden field `Rent=5000` all returned HTTP `422` (`extra="forbid"` confirmed).

---

## 2. Production Risk & Edge-Case Findings

| Finding | Status | Details & Location |
| --- | --- | --- |
| Single unified pipeline artifact (`models/model.joblib`) | **PASS** | Holds both `FeatureEngineer` + `ColumnTransformer` and the fitted ensemble (`WeightedEnsemblePipeline`), eliminating training/serving feature drift. |
| Out-of-range warnings (`metadata.json` `training_ranges`) | **PASS** | Correctly flags numeric inputs outside `[min, max]` of the 16,000-row training set (verified on `Income=₹1,301.19` and `Income=₹10,79,728.37`). |
| Negative expenditure clamp & entered-expenses floor (`src/predict.py`) | **PASS** | Clamps negative expenditure to `₹0.00` and enforces `monthly_expenditure >= entered_expenses_total` with explicit warnings. |
| Restrictive Pydantic domain caps (`api/schemas.py`) | **WARNING** | `Age` (`18–64`) and `Dependents` (`0–4`) mirror the training dataset bounds, rejecting valid real-world retirees (`Age >= 65`) or larger families (`Dependents >= 5`) with HTTP `422`. |
| Rounding discrepancy (`src/predict.py`) | **WARNING** | Outputs are independently rounded via `round(..., 2)`, which can introduce up to `±₹0.03` rounding difference between `emergency_fund` and `(Income - predicted_disposable_income) * 6`. |
| Heavy `/health` I/O (`api/main.py`) | **WARNING** | `health()` calls `verify_all_data_checksums()` on every request, re-reading and SHA-256 hashing ~17.2 MB (`data.csv` + `data/data.csv`) per probe. |
| Security, scaling & Docker container load | **NOT VERIFIED** | `Dockerfile` runs single-worker `uvicorn` without authentication or rate limiting; concurrent throughput and live container build were not benchmarked in this audit. |

---

## 3. Reproduction Commands

```powershell
# Run API & pipeline integration test suite
python -m pytest tests/test_pipeline.py tests/test_api.py -v
```

**Recommended Corrections (Not Implemented):**
1. Cache dataset SHA-256 verification at startup in `lifespan` instead of re-hashing on every `GET /health` probe.
2. Relax `Age` upper bound (e.g., `18–100`) and `Dependents` (`0–15`) in `PredictRequest`, relying on `metadata.json` `training_ranges` to emit extrapolation warnings.
3. Compute `emergency_fund = round(monthly_expenditure * 6, 2)` consistently or return unrounded floats for strict downstream arithmetic reconciliation.
