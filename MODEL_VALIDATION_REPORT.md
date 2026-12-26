# Model Validation, Ratio-Target, Ensemble & Evaluation Audit (`MODEL_VALIDATION_REPORT.md`)

**Scope:** `src/train.py`, `src/modeling.py`, `src/evaluate.py`, `models/model.joblib`, `models/metadata.json`, `reports/metrics.json`, `reports/model_comparison.csv`.

---

## 1. Training Methodology & Split Integrity (`src/train.py`)

| Check | Status | Evidence |
| --- | --- | --- |
| 80:20 split & locked test set | **PASS** | `train_test_split(X_all, y_all, test_size=0.20, random_state=42)` creates `16,000` train / `4,000` test rows. `X_test` / `y_test` are never passed to `run_oof_cv`, `tune_candidate`, `optimize_nonneg_weights`, or `calibrate_conformal_interval`. |
| 5-fold CV & in-fold preprocessing | **PASS** | `KFold(n_splits=5, shuffle=True, random_state=42)`. Inside `run_oof_cv`, `TargetModePipeline.fit` creates a fresh `Pipeline([("prep", build_preprocessor(...)), ("reg", clone(self.estimator))])` per fold so `StandardScaler` never sees validation folds. |
| 9 model families & Optuna tuning | **PASS** | `MedianBaseline`, `Ridge`, `RandomForest`, `ExtraTrees`, `HistGradientBoosting`, `LightGBM`, `XGBoost`, `CatBoost`, and `MLP` benchmarked in both `ratio` and `direct` modes (18 CV runs). Top 3 (`Ridge`, `HistGradientBoosting`, `CatBoost` in `ratio` mode) tuned via 60 seeded Optuna trials each (`TPESampler(seed=42)`). |
| Nested OOF weight selection | **WARNING** | `optimize_nonneg_weights` (SLSQP) fits 3 scalar weights on the same OOF predictions used to select hyperparameters in Optuna. Overfitting risk for 3 bounded parameters on 16,000 rows is negligible, and locked test error (`₹705.54` MAE) is even lower than CV MAE (`₹717.98`). |

---

## 2. Ratio-Target Audit (`TargetModePipeline` in `src/modeling.py`)

- **[PASS] Target construction & back-conversion:** `fit()` sets `y_fit = y_arr / X["Income"]` when `target_mode == "ratio"`; `predict()` returns `raw_pred * X["Income"]`.
- **[PASS] Negative & `> 1` ratios:** Actual `DI / Income` spans `[-0.06238, +0.50650]` (`112` negative rows, `0` rows `> 1.0`). On the test set, `18` rows yield negative `predicted_DI`, all handled smoothly without clipping during `DI` prediction; `0` test rows produce negative `Income - predicted_DI`.
- **[PASS] Ratio vs. direct superiority:** Ratio modeling substantially outperforms direct target prediction on 8/9 families (e.g., `Ridge` CV MAE drops from `₹1,495.72` → `₹718.08`, `R²` rises `0.9525` → `0.9891`; `HistGradientBoosting` drops `₹854.43` → `₹726.17`; `CatBoost` drops `₹819.96` → `₹727.30`).

---

## 3. Ensemble Audit (`WeightedEnsemblePipeline`)

- **[PASS] Verified exact weights in `models/model.joblib` & `metadata.json`:**
  - `Ridge (ratio, alpha=2.5518)`: **`0.893512`** (`89.35%`)
  - `CatBoost (ratio)`: **`3.3358e-17`** (`~0.00%`)
  - `HistGradientBoosting (ratio)`: **`0.106488`** (`10.65%`)
- **[PASS] Blending scale & reproduction:** Each `TargetModePipeline` converts ratio predictions to rupees (`* Income`) before `WeightedEnsemblePipeline.predict` computes $\sum_k w_k \hat{y}_k$. Because multiplication by `Income` is linear and all components use `ratio` mode, blending in rupees is algebraically identical to blending ratios first. Manual blending reproduces `model.joblib.predict(X_test)` with **`max_blend_diff = 0.0`**.
- **[WARNING] Redundant `CatBoost` runtime cost:** Because `3.3358e-17 > 0`, `if w > 0:` in `WeightedEnsemblePipeline.predict` still evaluates `CatBoostRegressor` at inference for at most `2.84e-14` ₹ difference.

---

## 4. Formula Comparison Audit (Locked Test Set, `n = 4,000`)

| Approach | DI R² | DI MAE (₹) | DI RMSE (₹) | DI MedAE (₹) | EF MAE (₹) | EF MAPE | EF MedAPE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Six-Expense-Only Formula** (`known_sum × 6`) | -4.8646 | 21,045.58 | 30,374.41 | 14,977.86 | 126,273.48 | 69.00% | 69.77% |
| **Hand-Coded Rule Formula** (`known + TierRent + 0.2904×Inc`) | 0.9898 | 710.21 | 1,268.86 | 404.37 | 4,261.28 | 2.36% | 2.02% |
| **Final ML `WeightedEnsemble`** | **0.9907** | **705.54** | **1,210.94** | **402.70** | **4,233.26** | **2.36%** | **2.02%** |

- **[PASS] No test leakage in `0.2904`:** `unobs_train_mean_ratio = 0.29044` was computed strictly on `X_train` (`X_test` mean is `0.29019`).
- **[WARNING] Formula depends on forbidden columns:** Both `0.29044` and `EXPECTED_RENT_RATIOS = {0.30, 0.20, 0.15}` require reading forbidden unobserved columns (`Rent`, `Groceries`, `Transport`, `Utilities`, `Healthcare`) during EDA. The ML ensemble learns solely from `(X_11, Disposable_Income)` without accessing those columns, beats the hand-coded rule on `DI R²`, `DI MAE`, `DI RMSE`, `DI MedAE`, and `EF MAE`, and supplies conformal intervals.

---

## 5. Independent Metric Recalculation & Subgroup Breakdown (`n = 4,000`)

All metrics in `reports/metrics.json` were independently verified (`0.0` discrepancy). Note on **`Disposable_Income` MAPE** (`WARNING`): because `33` test rows have negative `Disposable_Income` and others are near zero, `DI` percentage error is ill-conditioned (`11.48%` mean / `6.07%` median over `DI > 0` rows; `8.20%` over `DI > ₹1,000`), whereas `Emergency_Fund` is strictly positive for all 4,000 rows (`EF MAPE = 2.36%`).

### Subgroup Breakdowns (Recalculated on Locked Test Set)

| Subgroup | Count | DI R² | DI MAE (₹) | DI RMSE (₹) | EF MAE (₹) | EF MAPE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Income Q1 (Lowest)** | 800 | 0.9716 | 176.87 | 226.73 | 1,061.22 | 2.33% |
| **Income Q2** | 800 | 0.9547 | 354.54 | 435.19 | 2,127.25 | 2.49% |
| **Income Q3** | 800 | 0.9573 | 514.87 | 639.77 | 3,089.19 | 2.36% |
| **Income Q4** | 800 | 0.9599 | 777.70 | 974.65 | 4,666.18 | 2.33% |
| **Income Q5 (Highest)** | 800 | 0.9864 | 1,703.74 | 2,394.12 | 10,222.44 | 2.29% |
| **Dependents = 0** | 832 | 0.9895 | 698.39 | 1,217.24 | 4,190.35 | 2.58% |
| **Dependents = 1** | 800 | 0.9851 | 646.42 | 1,104.34 | 3,878.54 | 2.21% |
| **Dependents = 2** | 771 | 0.9829 | 742.45 | 1,311.05 | 4,454.69 | 2.37% |
| **Dependents = 3** | 816 | 0.9913 | 719.47 | 1,199.59 | 4,316.80 | 2.30% |
| **Dependents = 4** | 781 | 0.9949 | 722.74 | 1,217.45 | 4,336.43 | 2.33% |
| **City Tier 1** | 1,230 | 0.9773 | 708.63 | 1,210.71 | 4,251.80 | 2.11% |
| **City Tier 2** | 1,996 | 0.9922 | 710.48 | 1,256.16 | 4,262.88 | 2.40% |
| **City Tier 3** | 774 | 0.9927 | 687.90 | 1,086.08 | 4,127.40 | 2.66% |

**Recommended Correction (Not Implemented):** Zero-out ensemble weights below `1e-6` and renormalize before saving `model.joblib` so `CatBoost` is excluded from inference.
