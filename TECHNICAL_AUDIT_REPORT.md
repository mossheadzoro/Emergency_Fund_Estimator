# Technical Audit Report — Emergency Fund Estimator

**Audit Mode:** Strictly read-only inspection and independent empirical verification (no source files, saved models, or datasets were modified).  
**Related Reports:** [DATA_LEAKAGE_AUDIT.md](DATA_LEAKAGE_AUDIT.md) | [MODEL_VALIDATION_REPORT.md](MODEL_VALIDATION_REPORT.md) | [CONFORMAL_CALIBRATION_AUDIT.md](CONFORMAL_CALIBRATION_AUDIT.md) | [PRODUCTION_INFERENCE_AUDIT.md](PRODUCTION_INFERENCE_AUDIT.md)

---

## Executive Summary

| Audit Area | Overall Status | Summary Finding |
| --- | --- | --- |
| 1. Dataset Integrity & Provenance | **WARNING** | Zero corruption, zero nulls/duplicates, exact SHA-256 (`bde4924...`), zero cross-split overlap (`PASS`); however, dataset is strongly synthetic/rule-generated and external origin/license is undocumented (`WARNING` / `NOT VERIFIED`). |
| 2. Feature Engineering (`src/features.py`) | **PASS** (minor `WARNING`) | Exact 11 raw → 28 engineered features inside unified sklearn pipeline; all 16 forbidden columns & `Income <= 0` blocked; direct `model.joblib` calls lack `Dependents >= 0` check outside API. |
| 3. Model Training (`src/train.py`) | **PASS** | Exact 80:20 split (`random_state=42`), preprocessing inside 5-fold CV, 9 families × 2 modes benchmarked, Optuna seeded (60 trials × top 3), zero test leakage into selection. |
| 4. Ratio-Target Modeling | **PASS** | `y / Income` construction verified (`[-0.0624, 0.5065]`, 0 values `> 1`), cuts CV error roughly in half over direct target on 8/9 families. |
| 5. Ensemble (`WeightedEnsemble`) | **PASS** (minor `WARNING`) | Weights (`0.8935 Ridge`, `3.34e-17 CatBoost`, `0.1065 HistGradientBoosting`) verified; reproduces `metrics.json` to `0.0` difference; `CatBoost` still runs at inference for `3.3e-17` weight (`WARNING`). |
| 6. Conformal Calibration | **PASS** (minor `WARNING`) | OOF `q_80 = 0.028020` reproduced identically (`0.0` diff); `80.425%` test coverage for both DI and EF; CV OOF calibration relies on standard CV+ assumption (`WARNING`). |
| 7. Formula Comparison | **PASS** | Verified on `n=4,000` test set: 6-expense-only formula fails (`69.00%` MAPE); rule-of-thumb formula (`2.36%` MAPE) peeks at forbidden columns; ML ensemble achieves lowest error (`₹705.54` MAE, `₹1,210.94` RMSE). |
| 8. Evaluation & Subgroups | **PASS** | All test metrics & subgroup breakdowns (`Income` quintiles, `Dependents`, `City_Tier`) independently verified. |
| 9. Production Serving | **PASS** (operational `WARNING`s) | `0.0` discrepancy between `model.joblib`, `src/predict.py`, and FastAPI `/predict`; operational caveats exist (`Age <= 64` & `Dependents <= 4` hard caps, `/health` re-hashing CSVs, unauthenticated single-worker container). |

---

## Detailed Findings by Section

### 1. Dataset Audit (`src/validate.py`, `data.csv`, `data/data.csv`)
- **[PASS] File integrity & immutability:** Both `data.csv` and `data/data.csv` match SHA-256 `bde4924ab4a0a49c5ce66918e5afa35511b49996ea502b9cdbf4b964736ad893`. Shape is `(20000, 27)` with `0` missing values and `0` duplicate rows (`load_and_validate_data`).
- **[PASS] Accounting identity:** `Disposable_Income = Income - sum(11 expenses)` holds with maximum numerical error `8.73e-11`.
- **[PASS] Zero train/test overlap:** Using `train_test_split(..., test_size=0.20, random_state=42)`, duplicate count on the 11 inputs is `0`, duplicate count on `(Income, Age, Dependents, Occupation, City_Tier)` is `0`, and overlap between the 16,000 train rows and 4,000 test rows is `0`.
- **[PASS] Outliers & negative targets retained:** `Income` is strongly right-skewed (`skewness = 4.23`, `min = ₹1,301.19`, `median = ₹30,185.38`, `max = ₹1,079,728.37`), with `1,254` upper-IQR outliers (`> ₹103,006.30`). All `112` negative `Disposable_Income` rows (`79` train, `33` test) are retained.
- **[WARNING] Synthetic / rule-generated structure:** `Rent / Income` is deterministically `0.30` (`Tier_1`), `0.20` (`Tier_2`), and `0.15` (`Tier_3`) (`max_abs_error <= 1.11e-16`). Unobserved expenses match uniform ratio bands (`Groceries` `[0.10, 0.15]`, `Transport` `[0.05, 0.08]`, `Utilities` `[0.04, 0.08]`, `Healthcare` `[0.03, 0.05]`). Real-world budgets do not follow exact deterministic percentage rules.
- **[NOT VERIFIED] External dataset provenance:** No citation, license, or upstream URL exists in the repository; the origin beyond the local `data.csv` file cannot be verified from repository artifacts.

### 2. Feature Engineering Audit (`src/features.py`)
- **[PASS] Exact 11 → 28 feature contract:** `FeatureEngineer` and `build_preprocessor` accept strictly the 11 `RAW_INPUT_COLUMNS`, engineer `21` numeric columns (`9` raw numeric + `6` ratios + `known_expenses_sum`, `known_expenses_ratio`, `log1p_income`, `income_per_member`, `has_loan`, `has_education`) and `7` one-hot columns (`Occupation` × 4, `City_Tier` × 3) = `28` features in identical order across all estimators inside `models/model.joblib`.
- **[PASS] Zero-income & leakage guards:** `FeatureEngineer._validate_frame` calls `assert_no_forbidden_columns` (verified rejecting all 16 forbidden columns on `model.joblib.predict`) and `FeatureEngineer.transform` raises `ValueError` for `Income <= 0`.
- **[WARNING] Direct `model.joblib` input bounds:** If `model.joblib` is called directly without `api/schemas.py`, `Dependents = -1` causes division by zero in `Income / (Dependents + 1.0)`, and unseen categories are silently zeroed by `OneHotEncoder(handle_unknown="ignore")`.

### 3. Model Training, Ratio Target & Ensemble Audit (`src/train.py`, `src/modeling.py`)
- **[PASS] Leakage-free CV & locked test split:** `TargetModePipeline.fit` clones `build_preprocessor` inside each fold of `run_oof_cv`, ensuring `StandardScaler` fits strictly on training folds. `X_test` (`n = 4,000`) is untouched during CV, Optuna tuning (`60` trials × top 3 families, `TPESampler(seed=42)`), and SLSQP ensemble weighting.
- **[PASS] Ratio vs. direct target:** Ratio modeling (`y / Income`) lowered CV MAE on 8/9 families (e.g., `Ridge`: `₹718.08` vs `₹1,495.72`; `HistGradientBoosting`: `₹726.17` vs `₹854.43`; `CatBoost`: `₹727.30` vs `₹819.96`).
- **[PASS] Ensemble weights & scale:** `model.joblib` stores `WeightedEnsemblePipeline` with weights `[0.893512199225982, 3.335810262749801e-17, 0.10648780077401793]` (`Ridge`, `CatBoost`, `HistGradientBoosting`) summing to `1.0`, blended in rupees (`max_blend_diff = 0.0` vs saved `metrics.json`).
- **[WARNING] Dead-weight `CatBoost` inference:** Because `3.34e-17 > 0`, `WeightedEnsemblePipeline.predict` (`if w > 0:`) still executes `CatBoostRegressor.predict` on every request for a maximum contribution of `2.84e-14` rupees.

### 4. Conformal Calibration, Formula Comparison, Evaluation & Production
- **[PASS] Conformal `q_80` & coverage:** Independently recomputed OOF quantile equals `0.028019972227193015` (`0.0` diff); test coverage is `80.425%` (`0.80425`) for both `Disposable_Income` and `Emergency_Fund`.
- **[PASS] Formula comparison & evaluation:** On `X_test`, 6-expense-only formula yields `69.00%` EF MAPE (`DI R² = -4.8646`); rule-of-thumb formula yields `2.3593%` EF MAPE (`DI MAE = ₹710.21`, `RMSE = ₹1,268.86`, relying on forbidden-column EDA priors); ML `WeightedEnsemble` achieves **`DI R² = 0.9907`, `DI MAE = ₹705.54`, `RMSE = ₹1,210.94`, `MedAE = ₹402.70`, `EF MAE = ₹4,233.26`, `EF MAPE = 2.36%`, `EF MedAPE = 2.02%`**.
- **[PASS] API equivalence:** Across 28 stratified and extreme test rows, `model.joblib`, `src/predict.py`, and FastAPI `POST /predict` match (`0.0` max diff).

---

## Overall Academic & Production Readiness Assessment

| Readiness Question | Verdict | Reasoning |
| --- | --- | --- |
| **Ready for Academic Demonstration?** | **YES (Strong Pass)** | Clean problem formulation, rigorous leakage prevention, ratio-target ablation, 9-model × 2-mode CV benchmark, Optuna tuning, OOF conformal intervals, SHAP/permutation explainability, and full test/UI verification. |
| **Ready for Real-World Deployment?** | **NO (Prototype / Baseline Only)** | Trained on rule-generated synthetic data (`Rent/Income` fixed at `0.30/0.20/0.15`), hard-caps real users to `Age` 18–64 & `Dependents` 0–4, lacks authentication/rate-limiting, and re-hashes CSVs on `/health`. |
| **What Remains Unverified?** | — | (1) External provenance/license of `data.csv`; (2) generalization error on real-world household survey data; (3) concurrency/throughput load testing of `uvicorn` & Docker container build/run. |

### Recommended Future Corrections (Not Implemented Here)
1. Prune near-zero ensemble weights (`w < 1e-6`) before saving `model.joblib` so `CatBoost` is dropped cleanly.
2. Add `Dependents >= 0` and finite-value assertions inside `FeatureEngineer._validate_frame`.
3. Cache startup CSV SHA-256 verification instead of re-hashing `17.2 MB` on every `/health` call.
4. Train on real household expenditure survey data (e.g., CES/PLFS) and relax `Age`/`Dependents` upper limits with explicit out-of-range warnings rather than HTTP `422` rejections.
