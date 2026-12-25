"""Exploratory Data Analysis and figure generation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    ALL_EXPENSE_COLUMNS,
    EDA_SUMMARY_PATH,
    FIGURES_DIR,
    NUMERIC_INPUT_COLUMNS,
    REPORTS_DIR,
    TARGET_COLUMN,
)
from src.validate import load_and_validate_data


def run_eda(save_dir: Path = FIGURES_DIR) -> dict:
    """Run EDA on validated data.csv and write figures and JSON summary."""
    df, val_summary = load_and_validate_data()
    save_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="notebook")

    df = df.copy()
    df["DI_Ratio"] = df[TARGET_COLUMN] / df["Income"]
    df["Total_Expenses"] = df[ALL_EXPENSE_COLUMNS].sum(axis=1)

    # 1. Income (log) & Disposable Income distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(np.log10(df["Income"]), bins=45, kde=True, ax=axes[0], color="#2563eb")
    axes[0].set_title("Household Monthly Income (log10 ₹)")
    axes[0].set_xlabel("log10(Income in ₹)")
    axes[0].set_ylabel("Count")

    neg_mask = df[TARGET_COLUMN] < 0
    sns.histplot(df.loc[~neg_mask, TARGET_COLUMN], bins=50, ax=axes[1], color="#059669", label="DI ≥ 0")
    sns.histplot(df.loc[neg_mask, TARGET_COLUMN], bins=15, ax=axes[1], color="#dc2626", label="DI < 0 (112 rows)")
    axes[1].axvline(0, color="#111827", linestyle="--", linewidth=1.2)
    axes[1].set_title("Disposable Income Distribution (₹)")
    axes[1].set_xlabel("Disposable Income (₹)")
    axes[1].set_xlim(-15000, df[TARGET_COLUMN].quantile(0.99))
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(save_dir / "eda_income_and_disposable.png", dpi=150)
    plt.close(fig)

    # 2. Fixed Rent & Narrow Expense Ratio Bands by City_Tier
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    tier_order = ["Tier_1", "Tier_2", "Tier_3"]
    rent_ratios = pd.DataFrame({
        "City_Tier": df["City_Tier"],
        "Rent / Income": df["Rent"] / df["Income"],
    })
    sns.stripplot(data=rent_ratios, x="City_Tier", y="Rent / Income", order=tier_order, ax=axes[0], jitter=0.15, alpha=0.4, color="#7c3aed")
    axes[0].set_title("Rent / Income Fixed by City Tier (0.30, 0.20, 0.15)")
    axes[0].set_ylim(0.10, 0.35)

    unobs = pd.DataFrame({
        col: df[col] / df["Income"] for col in ["Groceries", "Transport", "Utilities", "Healthcare"]
    }).melt(var_name="Expense", value_name="Ratio_to_Income")
    sns.boxplot(data=unobs, x="Expense", y="Ratio_to_Income", ax=axes[1], color="#0ea5e9")
    axes[1].set_title("Unobserved Expense Ratios (Narrow Rule-Generated Bands)")
    axes[1].set_ylabel("Expense / Income")
    plt.tight_layout()
    fig.savefig(save_dir / "eda_expense_ratios_by_tier.png", dpi=150)
    plt.close(fig)

    # 3. Disposable Income / Income by City Tier & Occupation
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=df, x="City_Tier", y="DI_Ratio", hue="City_Tier", order=tier_order, ax=axes[0], palette="Set2", legend=False)
    axes[0].axhline(0, color="#dc2626", linestyle="--", linewidth=1)
    axes[0].set_title("Disposable Income / Income by City Tier")
    axes[0].set_ylabel("DI / Income")

    sns.boxplot(data=df, x="Occupation", y="DI_Ratio", hue="Occupation", ax=axes[1], palette="Set3", legend=False)
    axes[1].axhline(0, color="#dc2626", linestyle="--", linewidth=1)
    axes[1].set_title("Disposable Income / Income by Occupation")
    axes[1].set_ylabel("DI / Income")
    plt.tight_layout()
    fig.savefig(save_dir / "eda_disposable_ratio_by_group.png", dpi=150)
    plt.close(fig)

    # 4. Correlation heatmap for allowed numeric inputs + target
    corr_cols = NUMERIC_INPUT_COLUMNS + [TARGET_COLUMN, "DI_Ratio"]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, square=True, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Matrix: Allowed Numeric Inputs & Target")
    plt.tight_layout()
    fig.savefig(save_dir / "eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    eda_summary = {
        "validation": val_summary,
        "occupation_counts": df["Occupation"].value_counts().to_dict(),
        "city_tier_counts": df["City_Tier"].value_counts().to_dict(),
        "dependents_counts": {str(k): int(v) for k, v in df["Dependents"].value_counts().sort_index().items()},
        "age_range": [int(df["Age"].min()), int(df["Age"].max())],
        "negative_di_by_tier": df.loc[neg_mask, "City_Tier"].value_counts().to_dict(),
        "negative_di_with_loan": int((df.loc[neg_mask, "Loan_Repayment"] > 0).sum()),
        "di_ratio_stats": {
            "min": float(df["DI_Ratio"].min()),
            "q05": float(df["DI_Ratio"].quantile(0.05)),
            "median": float(df["DI_Ratio"].median()),
            "mean": float(df["DI_Ratio"].mean()),
            "q95": float(df["DI_Ratio"].quantile(0.95)),
            "max": float(df["DI_Ratio"].max()),
        },
        "figures": [
            "eda_income_and_disposable.png",
            "eda_expense_ratios_by_tier.png",
            "eda_disposable_ratio_by_group.png",
            "eda_correlation_heatmap.png",
        ],
    }

    with EDA_SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    return eda_summary


if __name__ == "__main__":
    summary = run_eda()
    print(json.dumps({k: v for k, v in summary.items() if k != "validation"}, indent=2))
