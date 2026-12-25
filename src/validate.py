"""Dataset integrity, SHA-256 verification, and domain fact checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ALL_EXPENSE_COLUMNS,
    ALLOWED_CITY_TIERS,
    ALLOWED_OCCUPATIONS,
    DATA_PATH,
    EXPECTED_COLS,
    EXPECTED_NEGATIVE_DI_ROWS,
    EXPECTED_RENT_RATIOS,
    EXPECTED_ROWS,
    EXPECTED_SHA256,
    FORBIDDEN_COLUMNS,
    RAW_INPUT_COLUMNS,
    ROOT_DATA_PATH,
    TARGET_COLUMN,
)


def compute_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def verify_checksum(path: Path = DATA_PATH, expected: str = EXPECTED_SHA256) -> str:
    """Verify file exists and matches the expected SHA-256 digest; fail loudly otherwise."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file missing: {path}")
    actual = compute_sha256(path)
    if actual != expected.lower():
        raise RuntimeError(
            f"SHA-256 mismatch for {path}: expected {expected.lower()}, got {actual}"
        )
    return actual


def verify_all_data_checksums() -> str:
    """Verify both data/data.csv and root data.csv (when present) match EXPECTED_SHA256."""
    digest = verify_checksum(DATA_PATH, EXPECTED_SHA256)
    if ROOT_DATA_PATH.exists():
        verify_checksum(ROOT_DATA_PATH, EXPECTED_SHA256)
    return digest


def load_and_validate_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verify checksum, load dataset read-only, and assert all verified dataset facts."""
    digest = verify_checksum(path, EXPECTED_SHA256)
    if ROOT_DATA_PATH.exists() and path.resolve() != ROOT_DATA_PATH.resolve():
        verify_checksum(ROOT_DATA_PATH, EXPECTED_SHA256)

    df = pd.read_csv(path)

    if df.shape != (EXPECTED_ROWS, EXPECTED_COLS):
        raise ValueError(
            f"Unexpected shape {df.shape}, expected {(EXPECTED_ROWS, EXPECTED_COLS)}"
        )

    expected_cols = set(RAW_INPUT_COLUMNS + FORBIDDEN_COLUMNS)
    actual_cols = set(df.columns)
    if actual_cols != expected_cols:
        raise ValueError(
            f"Column mismatch. Missing: {expected_cols - actual_cols}, Extra: {actual_cols - expected_cols}"
        )

    null_count = int(df.isna().sum().sum())
    if null_count != 0:
        raise ValueError(f"Expected 0 missing values, found {null_count}")

    dup_count = int(df.duplicated().sum())
    if dup_count != 0:
        raise ValueError(f"Expected 0 duplicate rows, found {dup_count}")

    occupations = sorted(df["Occupation"].unique().tolist())
    if occupations != sorted(ALLOWED_OCCUPATIONS):
        raise ValueError(f"Unexpected Occupation values: {occupations}")

    tiers = sorted(df["City_Tier"].unique().tolist())
    if tiers != sorted(ALLOWED_CITY_TIERS):
        raise ValueError(f"Unexpected City_Tier values: {tiers}")

    # Accounting identity: Disposable_Income = Income - sum(11 expenses)
    computed_di = df["Income"] - df[ALL_EXPENSE_COLUMNS].sum(axis=1)
    max_di_diff = float(np.max(np.abs(df[TARGET_COLUMN] - computed_di)))
    if max_di_diff > 1e-6:
        raise ValueError(
            f"Accounting identity violated: max |DI - (Income - sum_expenses)| = {max_di_diff}"
        )

    # Fixed Rent / Income ratio by City_Tier
    rent_ratio_summary: dict[str, dict[str, float]] = {}
    for tier, expected_ratio in EXPECTED_RENT_RATIOS.items():
        mask = df["City_Tier"] == tier
        ratios = df.loc[mask, "Rent"] / df.loc[mask, "Income"]
        max_err = float(np.max(np.abs(ratios - expected_ratio)))
        if max_err > 1e-9:
            raise ValueError(
                f"Rent/Income mismatch for {tier}: expected {expected_ratio}, max_err={max_err}"
            )
        rent_ratio_summary[tier] = {
            "expected": expected_ratio,
            "mean": float(ratios.mean()),
            "max_abs_error": max_err,
        }

    neg_di_count = int((df[TARGET_COLUMN] < 0).sum())
    if neg_di_count != EXPECTED_NEGATIVE_DI_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_NEGATIVE_DI_ROWS} negative Disposable_Income rows, found {neg_di_count}"
        )

    # Narrow ratio bands check for unobserved expense columns
    unobserved_ratios = {}
    for col in ["Groceries", "Transport", "Utilities", "Healthcare"]:
        r = df[col] / df["Income"]
        unobserved_ratios[col] = {
            "min": float(r.min()),
            "q25": float(r.quantile(0.25)),
            "median": float(r.median()),
            "q75": float(r.quantile(0.75)),
            "max": float(r.max()),
            "std": float(r.std()),
        }

    summary: dict[str, Any] = {
        "sha256": digest,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": null_count,
        "duplicate_rows": dup_count,
        "occupations": occupations,
        "city_tiers": tiers,
        "max_accounting_identity_diff": max_di_diff,
        "rent_ratios_by_tier": rent_ratio_summary,
        "negative_disposable_income_rows": neg_di_count,
        "income_stats": {
            "min": float(df["Income"].min()),
            "median": float(df["Income"].median()),
            "mean": float(df["Income"].mean()),
            "max": float(df["Income"].max()),
            "skewness": float(df["Income"].skew()),
        },
        "disposable_income_stats": {
            "min": float(df[TARGET_COLUMN].min()),
            "median": float(df[TARGET_COLUMN].median()),
            "mean": float(df[TARGET_COLUMN].mean()),
            "max": float(df[TARGET_COLUMN].max()),
        },
        "unobserved_expense_ratios": unobserved_ratios,
    }
    return df, summary


if __name__ == "__main__":
    _, report = load_and_validate_data()
    print(json.dumps(report, indent=2))
