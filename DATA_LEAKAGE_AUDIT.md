# Data & Leakage Audit (`DATA_LEAKAGE_AUDIT.md`)

**Scope:** Dataset integrity, provenance, synthetic patterns, train/test overlap, feature engineering (`src/features.py`), and forbidden-column isolation.

---

## 1. Dataset Integrity & Provenance

| Check | Status | Evidence & Exact Values |
| --- | --- | --- |
| Checksum immutability (`data.csv` & `data/data.csv`) | **PASS** | Both files compute to `bde4924ab4a0a49c5ce66918e5afa35511b49996ea502b9cdbf4b964736ad893` via `src.validate.compute_sha256`. |
| Shape, missing values, exact duplicates | **PASS** | `20,000` rows × `27` columns; `0` nulls (`df.isna().sum().sum() == 0`); `0` exact duplicate rows (`df.duplicated().sum() == 0`). |
| Cross-split leakage / overlap | **PASS** | `0` duplicates on the 11 inputs (`RAW_INPUT_COLUMNS`); `0` duplicates on `(Income, Age, Dependents, Occupation, City_Tier)`; `0` exact or demographic overlap between `X_train` (`16,000`) and `X_test` (`4,000`). |
| Exact target accounting identity | **PASS** | `max |Disposable_Income - (Income - sum(ALL_EXPENSE_COLUMNS))| = 8.731e-11` (`src.validate.load_and_validate_data`). |
| Outliers & negative targets retained | **PASS** | `Income`: `min=₹1,301.19`, `Q25=₹17,604.88`, `median=₹30,185.38`, `Q75=₹51,765.45`, `max=₹1,079,728.37` (`1,254` IQR outliers `> ₹103,006.30`, skewness `4.23`). `112` negative `Disposable_Income` rows (`79` train, `33` test) are retained. |
| Real vs. synthetic / rule-generated check | **WARNING** | **Confirmed synthetic / rule-generated.** `Rent / Income` equals `0.30` (`Tier_1`), `0.20` (`Tier_2`), `0.15` (`Tier_3`) to `1.11e-16` precision. Unobserved expense ratios match narrow uniform bounds: `Groceries` `[0.1000, 0.1500]` (`std=0.01444`), `Transport` `[0.0500, 0.0800]` (`std=0.00864`), `Utilities` `[0.0400, 0.0800]` (`std=0.01157`), `Healthcare` `[0.0300, 0.0500]` (`std=0.00579`). `Potential_Savings_*` ratios also sit in uniform bands (`[0.05, 0.30]` or `[0.00, 0.05]`). |
| External source & license provenance | **NOT VERIFIED** | No external citation, license, or data dictionary exists in the repository to trace upstream authorship. |

---

## 2. Feature Engineering & Pipeline Contract (`src/features.py`)

### Input & Engineered Feature Verification (`PASS`)
- **11 Raw Inputs (`RAW_INPUT_COLUMNS` in `src/config.py`):**
  `Income`, `Age`, `Dependents`, `Occupation`, `City_Tier`, `Loan_Repayment`, `Insurance`, `Eating_Out`, `Entertainment`, `Education`, `Miscellaneous`.
- **28 Exact Model Features (Verified on `models/model.joblib`):**
  1. `0–8`: Raw numeric (`Income`, `Age`, `Dependents`, `Loan_Repayment`, `Insurance`, `Eating_Out`, `Entertainment`, `Education`, `Miscellaneous`)
  2. `9–14`: Expense-to-income ratios (`Loan_Repayment_ratio`, `Insurance_ratio`, `Eating_Out_ratio`, `Entertainment_ratio`, `Education_ratio`, `Miscellaneous_ratio`)
  3. `15–20`: Derived numeric (`known_expenses_sum`, `known_expenses_ratio`, `log1p_income`, `income_per_member`, `has_loan`, `has_education`)
  4. `21–24`: One-hot `Occupation` (`Professional`, `Retired`, `Self_Employed`, `Student`)
  5. `25–27`: One-hot `City_Tier` (`Tier_1`, `Tier_2`, `Tier_3`)
- **Scaling & Identical Pipeline (`PASS`):**
  `build_preprocessor(scale_numeric=True)` applies `StandardScaler` for `Ridge`, while `scale_numeric=False` passes numeric columns unscaled for `CatBoost` and `HistGradientBoosting`. Training and serving both execute inside `models/model.joblib`.

### Boundary & Leakage Guard Verification
- **[PASS] Forbidden column blocking (`assert_no_forbidden_columns`):** All 16 forbidden columns (`Rent`, `Groceries`, `Transport`, `Utilities`, `Healthcare`, `Desired_Savings_Percentage`, `Desired_Savings`, `Disposable_Income`, and all 8 `Potential_Savings_*` columns) raise `ValueError("Leakage guard triggered...")` when passed to `model.joblib.predict(...)` (`16 / 16` rejected in independent audit).
- **[PASS] Zero-income guard:** Passing `Income = 0.0` to `model.joblib.predict` raises `ValueError("Income must be strictly positive (> 0) for ratio features.")`.
- **[PASS] Extreme-value behavior:** `log1p(Income)` compresses right-skewed income (`₹1,301` to `₹10.80L`) without overflow; ratios scale cleanly.
- **[WARNING] Missing pipeline-level guard for `Dependents < 0` or unknown categories:** `FeatureEngineer` does not validate `Dependents >= 0` (`Dependents = -1` would divide by zero in `Income / (Dependents + 1.0)`), and `OneHotEncoder(handle_unknown="ignore")` silently maps unseen categories to all-zeros when `model.joblib` is called outside FastAPI's Pydantic layer.

---

## 3. Reproduction Commands

```powershell
# Verify SHA-256 and dataset invariants
python -m src.validate

# Run automated leakage & validation tests
python -m pytest tests/test_validate.py tests/test_leakage.py -v
```

**Recommended Corrections (Not Implemented):**
1. Add `if (out["Dependents"] < 0).any(): raise ValueError(...)` inside `FeatureEngineer.transform` (`src/features.py`) for defense-in-depth outside the API.
2. Document the upstream dataset origin/license in `README.md` once confirmed.
