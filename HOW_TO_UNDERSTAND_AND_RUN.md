# How to Understand & Run — Emergency Fund Analyser

A short, beginner-friendly guide covering the **core idea**, **ML pipeline**, **system architecture**, and **exact run commands**.

---

## 1. The Basic Idea (In Plain English)

When someone plans a **6-month emergency fund**, they need to know how much money their household actually spends each month. Instead of forcing a user to look up all 11 monthly bills, this app asks for **11 easy inputs** and predicts what is left over (`Disposable_Income`).

From that single prediction, it calculates:
- **Monthly Expenditure** = `Income − Predicted_Disposable_Income`
- **6-Month Emergency Fund** = `Monthly_Expenditure × 6`
- **80% Safe Range** = `[fund_low, fund_high]` (a calibrated uncertainty band around the estimate)

### The 11 Inputs vs. 5 Hidden Bills
- **You enter (11 inputs):** `Income`, `Age`, `Dependents`, `Occupation`, `City_Tier`, `Loan_Repayment`, `Insurance`, `Eating_Out`, `Entertainment`, `Education`, `Miscellaneous`.
- **The model estimates the 5 hidden bills automatically (never passed as inputs):** `Rent`, `Groceries`, `Transport`, `Utilities`, `Healthcare` (plus savings columns are blocked so there is **zero data leakage**).

---

## 2. End-to-End Workflow & Pipeline

```text
data.csv (20,000 rows, read-only)
   │
   ▼
[1] src/validate.py   ──▶ Checks SHA-256 checksum, 0 nulls/duplicates, accounting identity
   │
   ▼
[2] src/eda.py        ──▶ Saves distribution & ratio charts to reports/figures/
   │
   ▼
[3] src/features.py   ──▶ Blocks 16 forbidden columns; builds 28 features from the 11 inputs
   │
   ▼
[4] src/train.py      ──▶ 80/20 split → 5-fold CV (9 models × ratio vs direct)
   │                      → Optuna tuning (top 3) → WeightedEnsemble → 80% Conformal q_80
   │                      → Saves ONE unified file: models/model.joblib + models/metadata.json
   ▼
[5] src/evaluate.py   ──▶ Single-pass test check (R² = 0.9907, MAPE = 2.36%, Coverage = 80.43%)
                          + Permutation Importance & SHAP plots
```

### Why the "Ratio Trick" Works
Instead of predicting raw rupees directly, the model predicts the **fraction** `Disposable_Income / Income` and multiplies back by `Income`. Because household expenses scale with income, this cut prediction error in half (e.g., Ridge CV error dropped from `₹1,495.72` direct to `₹718.08` ratio).

### What the Final Model Actually Is
- **Selected Winner (`WeightedEnsemble`):**
  - **89.35% `Ridge` (ratio)** — linear model
  - **10.65% `HistGradientBoosting` (ratio)** — non-linear gradient-boosted trees
- **Safety Guards at Prediction Time (`src/predict.py`):**
  - Clamps negative monthly expenditure to `₹0`.
  - Uses your entered expenses total as a **floor** if your entered bills already exceed the model's estimate (and warns you).
  - Warns if any input is outside the training min–max range.

---

## 3. App Architecture (How Everything Connects)

```text
┌──────────────────────────┐       POST /predict (JSON)       ┌─────────────────────────────┐
│   React + Vite + TS UI   │ ───────────────────────────────▶ │   FastAPI Backend (:8000)   │
│   web/ (port 5173)       │ ◀─────────────────────────────── │   api/main.py + schemas.py  │
│  • 11-field ₹ form       │   Emergency fund + 80% range     │  • Pydantic range checks    │
│  • Months-saved planner  │   + warnings + top drivers       │  • Calls src/predict.py     │
└──────────────────────────┘                                  └──────────────┬──────────────┘
                                                                             │
                                                                             ▼
                                                              ┌─────────────────────────────┐
                                                              │   models/model.joblib       │
                                                              │   (Features + Ensemble)     │
                                                              └─────────────────────────────┘
```

### Folder Map
- `data/` & `data.csv`: Untouched dataset (`SHA-256: bde4924...`).
- `src/`: Validation, EDA, feature engineering, training, evaluation, prediction logic.
- `models/`: Trained `model.joblib` and `metadata.json`.
- `reports/`: Metrics JSON, model comparison CSV, and PNG charts.
- `api/`: FastAPI REST server (`GET /health`, `GET /model-info`, `POST /predict`).
- `web/`: React + TypeScript single-page app with Indian `₹` formatting.
- `tests/`: 28 automated tests covering checksum, leakage, formula, and API.

---

## 4. How to Run (Step-by-Step)

### Option A: Windows PowerShell
Open PowerShell inside the project folder:

```powershell
# 1. Install dependencies (first time only)
python -m pip install -r requirements.txt
cd web; npm install; cd ..

# 2. (Optional) Re-run full data check, EDA, training & evaluation
python -m src.validate
python -m src.eda
python -m src.train
python -m src.evaluate

# 3. Run all 28 tests
python -m pytest -v

# 4. Start the Backend API (Terminal 1)
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# 5. Start the Web App (Terminal 2)
cd web; npm run dev
```
Open **`http://127.0.0.1:5173/`** in your browser (API docs are at **`http://127.0.0.1:8000/docs`**).

### Option B: Linux / macOS / Git Bash (`Makefile`)
```bash
make setup && make train && make test && make run
```

### Option C: Quick Terminal Accuracy Check
```powershell
python -c "import json; print(json.dumps(json.load(open('reports/metrics.json'))['test_metrics'], indent=2))"
```

### Option D: Docker (Single Container on Port 8000)
```bash
docker build -t emergency-fund-analyser .
docker run -p 8000:8000 emergency-fund-analyser
```
Then open **`http://localhost:8000/`**.
