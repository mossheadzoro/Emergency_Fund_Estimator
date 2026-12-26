# Conformal Calibration Audit (`CONFORMAL_CALIBRATION_AUDIT.md`)

**Scope:** `calibrate_conformal_interval` (`src/train.py`), test coverage (`src/evaluate.py`), and production interval mapping (`src/predict.py`).

---

## 1. Calibration Procedure Verification

| Step | Status | Implementation & Empirical Evidence |
| --- | --- | --- |
| Out-of-fold predictions (`selected_oof`) | **PASS** | Computed from 5-fold CV (`KFold(5, shuffle=True, random_state=42)`) on `X_train` (`16,000` rows) using the blended `WeightedEnsemble` OOF predictions. Zero test rows participate. |
| Relative residual score | **PASS** | `rel_residuals = np.abs(y_true - oof_pred) / income`. Across `16,000` train OOF rows, median relative residual is `0.014992` (`1.50%` of Income), max is `0.067207`. |
| Finite-sample conformal quantile | **PASS** | `q_level = min(1.0, ceil((16000 + 1) * 0.80) / 16000) = 0.8000625`; `np.quantile(rel_residuals, q_level, method="higher")` gives **`0.028019972227193015`**. Independent recomputation in our audit matched to **`q80_abs_diff = 0.0`**. |
| Theoretical CV+ nuance | **WARNING** | Standard split conformal requires an untouched calibration fold, whereas `train.py` uses 5-fold OOF residuals (CV-conformal). With `n = 16,000` and stable linear weights, empirical test coverage aligns closely with the `80%` nominal target. |

---

## 2. Transformation into `fund_low` and `fund_high`

- **In `src/evaluate.py`:**
  - `half_width_di = q_80 * Income`
  - `di_low = y_pred - half_width_di`, `di_high = y_pred + half_width_di`
  - `ef_low = max(0, (Income - di_high) * 6)` and `ef_high = max(0, (Income - di_low) * 6)`
- **In `src/predict.py`:**
  - `exp_floor = max(0, entered_expenses_total)`
  - `raw_low_exp = max(exp_floor, raw_monthly_exp - half_width_di)`
  - `raw_high_exp = max(monthly_expenditure, raw_monthly_exp + half_width_di)`
  - `fund_low = raw_low_exp * 6`, `fund_high = max(emergency_fund, raw_high_exp * 6)`
- **[WARNING] Edge-case floor asymmetry:** When `entered_expenses_total` is small (`<= raw_monthly_exp - half_width_di`), `evaluate.py` and `predict.py` agree completely. When an out-of-distribution user enters very high known expenses exceeding `raw_monthly_exp + half_width_di`, `predict.py` clamps both `fund_low` and `fund_high` to `entered_expenses_total * 6`, collapsing the interval width to zero (physically sound, but no longer a symmetric `80%` band).

---

## 3. Separate Coverage Verification on Locked Test Set (`n = 4,000`)

| Coverage Metric | Measured Test Coverage | Target | Status |
| --- | ---: | ---: | --- |
| `Disposable_Income` interval (`[di_low, di_high]`) | **80.425%** (`3,217 / 4,000`) | 80.0% | **PASS** |
| `Emergency_Fund` (`evaluate.py` unfloored bounds) | **80.425%** (`3,217 / 4,000`) | 80.0% | **PASS** |
| `Emergency_Fund` (`predict.py` floored bounds) | **80.425%** (`3,217 / 4,000`) | 80.0% | **PASS** |
| Mean EF interval width (`evaluate.py`) | **₹13,836.07** | — | **PASS** |

*(Note: All three coverages are identical on `X_test` because `0` test rows triggered negative expenditure clamping or the entered-expenses floor.)*

### Conditional Subgroup Coverage Stability (`PASS`)
Relative normalization (`residual / Income`) maintains near-`80%` coverage across a ~1,000× income range and all demographics:
- **Income Quintiles:** `Q1: 81.25%` | `Q2: 77.38%` | `Q3: 80.75%` | `Q4: 80.63%` | `Q5: 82.13%`
- **City Tier:** `Tier_1: 80.08%` | `Tier_2: 80.91%` | `Tier_3: 79.72%`
- **Dependents:** `0: 79.57%` | `1: 82.75%` | `2: 78.34%` | `3: 82.11%` | `4: 79.26%`

**Recommended Correction (Not Implemented):** Document explicitly in `GET /model-info` and the UI that when the entered-expenses floor triggers, `fund_low`/`fund_high` represent physically floored bounds rather than an unconstrained 80% conformal band.
