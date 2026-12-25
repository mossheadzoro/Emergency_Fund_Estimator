"""Central configuration, constants, and feature contracts."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
ROOT_DATA_PATH = ROOT_DIR / "data.csv"
DATA_DIR = ROOT_DIR / "data"
DATA_PATH = DATA_DIR / "data.csv"
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics.json"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"

EXPECTED_SHA256 = "bde4924ab4a0a49c5ce66918e5afa35511b49996ea502b9cdbf4b964736ad893"

EXPECTED_ROWS = 20000
EXPECTED_COLS = 27
EXPECTED_NEGATIVE_DI_ROWS = 112

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
CONFORMAL_ALPHA = 0.20
EMERGENCY_FUND_MONTHS = 6

RAW_INPUT_COLUMNS = [
    "Income",
    "Age",
    "Dependents",
    "Occupation",
    "City_Tier",
    "Loan_Repayment",
    "Insurance",
    "Eating_Out",
    "Entertainment",
    "Education",
    "Miscellaneous",
]

EXPENSE_INPUT_COLUMNS = [
    "Loan_Repayment",
    "Insurance",
    "Eating_Out",
    "Entertainment",
    "Education",
    "Miscellaneous",
]

NUMERIC_INPUT_COLUMNS = [
    "Income",
    "Age",
    "Dependents",
    "Loan_Repayment",
    "Insurance",
    "Eating_Out",
    "Entertainment",
    "Education",
    "Miscellaneous",
]

CATEGORICAL_INPUT_COLUMNS = ["Occupation", "City_Tier"]

ALLOWED_OCCUPATIONS = ["Professional", "Retired", "Self_Employed", "Student"]
ALLOWED_CITY_TIERS = ["Tier_1", "Tier_2", "Tier_3"]

TARGET_COLUMN = "Disposable_Income"

ALL_EXPENSE_COLUMNS = [
    "Rent",
    "Loan_Repayment",
    "Insurance",
    "Groceries",
    "Transport",
    "Eating_Out",
    "Entertainment",
    "Utilities",
    "Healthcare",
    "Education",
    "Miscellaneous",
]

FORBIDDEN_COLUMNS = [
    "Rent",
    "Groceries",
    "Transport",
    "Utilities",
    "Healthcare",
    "Desired_Savings_Percentage",
    "Desired_Savings",
    "Disposable_Income",
    "Potential_Savings_Groceries",
    "Potential_Savings_Transport",
    "Potential_Savings_Eating_Out",
    "Potential_Savings_Entertainment",
    "Potential_Savings_Utilities",
    "Potential_Savings_Healthcare",
    "Potential_Savings_Education",
    "Potential_Savings_Miscellaneous",
]

EXPECTED_RENT_RATIOS = {
    "Tier_1": 0.30,
    "Tier_2": 0.20,
    "Tier_3": 0.15,
}
