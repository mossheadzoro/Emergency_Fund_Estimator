"""Single-pass locked test evaluation, subgroup breakdown, permutation importance, and SHAP."""

from __future__ import annotations

import json
import os
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

from src.config import (
    EMERGENCY_FUND_MONTHS,
    FIGURES_DIR,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.features import select_allowed_inputs
from src.modeling import TargetModePipeline, WeightedEnsemblePipeline, compute_regression_metrics
from src.validate import load_and_validate_data, verify_all_data_checksums


def _subgroup_metrics(df_eval: pd.DataFrame, group_col: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for val, sub in df_eval.groupby(group_col, observed=False):
        m = compute_regression_metrics(
            y_true_di=sub["y_true"].to_numpy(dtype=float),
            y_pred_di=sub["y_pred"].to_numpy(dtype=float),
            income=sub["Income"].to_numpy(dtype=float),
        )
        m["count"] = int(len(sub))
        out[str(val)] = m
    return out


def _compute_shap_values(model, X_sample: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute SHAP values on transformed engineered features (in DI/Income ratio space or ₹)."""
    if isinstance(model, WeightedEnsemblePipeline):
        weights = np.asarray(model.weights_, dtype=float)
        # Use first non-zero tree estimator's preprocessor (all tree candidates share identical feature order)
        ref_est = model.fitted_estimators_[0][1]
        X_trans = ref_est.transform_features(X_sample)
        feat_names = ref_est.get_feature_names_out()
        shap_sum = np.zeros_like(X_trans, dtype=float)
        for w, (_, est) in zip(weights, model.fitted_estimators_):
            if w <= 0:
                continue
            reg = est.pipeline_.named_steps["reg"]
            est_trans = est.transform_features(X_sample)
            try:
                if isinstance(reg, Ridge):
                    explainer = shap.LinearExplainer(reg, est_trans)
                    sv = np.asarray(explainer.shap_values(est_trans), dtype=float)
                else:
                    explainer = shap.TreeExplainer(reg)
                    sv = np.asarray(explainer.shap_values(est_trans), dtype=float)
            except Exception:
                bg = shap.sample(est_trans, min(100, len(est_trans)), random_state=RANDOM_STATE)
                explainer = shap.KernelExplainer(reg.predict, bg)
                sv = np.asarray(explainer.shap_values(est_trans), dtype=float)
            shap_sum += w * sv
        return shap_sum, X_trans, feat_names

    if isinstance(model, TargetModePipeline):
        X_trans = model.transform_features(X_sample)
        feat_names = model.get_feature_names_out()
        reg = model.pipeline_.named_steps["reg"]
        try:
            if isinstance(reg, Ridge):
                explainer = shap.LinearExplainer(reg, X_trans)
                sv = np.asarray(explainer.shap_values(X_trans), dtype=float)
            else:
                explainer = shap.TreeExplainer(reg)
                sv = np.asarray(explainer.shap_values(X_trans), dtype=float)
        except Exception:
            bg = shap.sample(X_trans, min(100, len(X_trans)), random_state=RANDOM_STATE)
            explainer = shap.KernelExplainer(reg.predict, bg)
            sv = np.asarray(explainer.shap_values(X_trans), dtype=float)
        return sv, X_trans, feat_names

    raise TypeError(f"Unsupported model type for SHAP: {type(model)}")


def evaluate_once() -> dict[str, Any]:
    """Evaluate the saved model ONCE on the locked 20% test set."""
    sha_before = verify_all_data_checksums()
    df, _ = load_and_validate_data()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    model = joblib.load(MODEL_PATH)

    X_all = select_allowed_inputs(df)
    y_all = df[TARGET_COLUMN].astype(float)
    _, X_test, _, y_test = train_test_split(
        X_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    y_pred = model.predict(X_test)
    income_test = X_test["Income"].to_numpy(dtype=float)
    y_true_arr = y_test.to_numpy(dtype=float)

    test_metrics = compute_regression_metrics(
        y_true_di=y_true_arr,
        y_pred_di=y_pred,
        income=income_test,
    )

    # Sanity check against leakage
    if test_metrics["di_r2"] > 0.995:
        raise RuntimeError(
            f"Suspiciously near-perfect R²={test_metrics['di_r2']:.6f} (>0.995); investigate potential leakage!"
        )

    # Conformal 80% prediction interval coverage on test set
    q_80 = float(metadata["conformal_q80"])
    half_width_di = q_80 * income_test
    di_low = y_pred - half_width_di
    di_high = y_pred + half_width_di
    di_coverage = float(np.mean((y_true_arr >= di_low) & (y_true_arr <= di_high)))

    ef_true = (income_test - y_true_arr) * EMERGENCY_FUND_MONTHS
    ef_low = np.maximum(0.0, income_test - di_high) * EMERGENCY_FUND_MONTHS
    ef_high = np.maximum(0.0, income_test - di_low) * EMERGENCY_FUND_MONTHS
    ef_coverage = float(np.mean((ef_true >= ef_low) & (ef_true <= ef_high)))
    mean_interval_width_ef = float(np.mean(ef_high - ef_low))

    # Subgroup breakdowns
    eval_df = X_test.copy()
    eval_df["y_true"] = y_true_arr
    eval_df["y_pred"] = y_pred
    eval_df["income_quintile"] = pd.qcut(
        eval_df["Income"], q=5, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4", "Q5 (Highest)"]
    )

    breakdowns = {
        "by_city_tier": _subgroup_metrics(eval_df, "City_Tier"),
        "by_occupation": _subgroup_metrics(eval_df, "Occupation"),
        "by_income_quintile": _subgroup_metrics(eval_df, "income_quintile"),
    }

    # Permutation importance on raw 11 inputs (measuring impact on Disposable_Income MAE)
    perm = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": list(X_test.columns),
            "importance_mae_increase": perm.importances_mean,
            "std": perm.importances_std,
        }
    ).sort_values("importance_mae_increase", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    perm_sorted = perm_df.sort_values("importance_mae_increase", ascending=True)
    ax.barh(perm_sorted["feature"], perm_sorted["importance_mae_increase"], xerr=perm_sorted["std"], color="#2563eb")
    ax.set_title("Permutation Importance (11 Raw Inputs — Increase in DI MAE in ₹)")
    ax.set_xlabel("MAE Increase when Permuted (₹)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "permutation_importance.png", dpi=150)
    plt.close(fig)

    # SHAP on a deterministic 1,000-row sample of X_test
    shap_sample = X_test.sample(n=min(1000, len(X_test)), random_state=RANDOM_STATE)
    sv, X_trans, feat_names = _compute_shap_values(model, shap_sample)
    mean_abs_shap = np.mean(np.abs(sv), axis=0)
    shap_df = pd.DataFrame(
        {"feature": feat_names, "mean_abs_shap": mean_abs_shap}
    ).sort_values("mean_abs_shap", ascending=False)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, X_trans, feature_names=feat_names, max_display=15, show=False)
    plt.title("SHAP Summary Plot (Ratio Target Space)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(9, 6))
    shap_top = shap_df.head(15).iloc[::-1]
    plt.barh(shap_top["feature"], shap_top["mean_abs_shap"], color="#059669")
    plt.title("Top 15 Engineered Features by Mean |SHAP Value|")
    plt.xlabel("Mean |SHAP| (impact on DI / Income ratio)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_bar.png", dpi=150)
    plt.close()

    # Error analysis plot: Predicted vs Actual & Residual vs Income
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_true_arr, y_pred, alpha=0.25, s=12, color="#2563eb")
    lims = [min(y_true_arr.min(), y_pred.min()), max(y_true_arr.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.2)
    axes[0].set_title(f"Test Actual vs Predicted Disposable Income (R²={test_metrics['di_r2']:.4f})")
    axes[0].set_xlabel("Actual Disposable Income (₹)")
    axes[0].set_ylabel("Predicted Disposable Income (₹)")

    tier_mae = {k: v["di_mae"] for k, v in breakdowns["by_city_tier"].items()}
    axes[1].bar(list(tier_mae.keys()), list(tier_mae.values()), color=["#7c3aed", "#0ea5e9", "#10b981"])
    axes[1].set_title("Test Disposable Income MAE by City Tier (₹)")
    axes[1].set_ylabel("MAE (₹)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "test_error_analysis.png", dpi=150)
    plt.close(fig)

    top_factors = [
        {
            "feature": row["feature"],
            "permutation_mae_increase": float(row["importance_mae_increase"]),
        }
        for _, row in perm_df.head(6).iterrows()
    ]
    top_shap_factors = [
        {"feature": row["feature"], "mean_abs_shap": float(row["mean_abs_shap"])}
        for _, row in shap_df.head(8).iterrows()
    ]

    metrics_payload = {
        "selected_model": metadata["selected_model"],
        "cv_metrics": metadata["selected_cv_metrics"],
        "test_metrics": test_metrics,
        "conformal": {
            "alpha": metadata["conformal_alpha"],
            "q_80": q_80,
            "test_di_coverage": di_coverage,
            "test_ef_coverage": ef_coverage,
            "mean_ef_interval_width": mean_interval_width_ef,
        },
        "acceptance_checks": {
            "di_r2_ge_0_975": bool(test_metrics["di_r2"] >= 0.975),
            "ef_mape_le_3_0": bool(test_metrics["ef_mape"] <= 3.0),
            "no_leakage_r2_le_0_995": bool(test_metrics["di_r2"] <= 0.995),
        },
        "subgroups": breakdowns,
        "permutation_importance": perm_df.to_dict(orient="records"),
        "shap_importance": shap_df.to_dict(orient="records"),
        "dataset_sha256": sha_before,
    }

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Update metadata.json with test metrics and top factors for /model-info and UI
    metadata["test_metrics"] = test_metrics
    metadata["test_ef_coverage"] = ef_coverage
    metadata["top_factors"] = top_factors
    metadata["top_shap_factors"] = top_shap_factors
    with METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    verify_all_data_checksums()
    return metrics_payload


if __name__ == "__main__":
    res = evaluate_once()
    print(json.dumps({
        "selected_model": res["selected_model"],
        "test_metrics": res["test_metrics"],
        "conformal": res["conformal"],
        "acceptance_checks": res["acceptance_checks"],
    }, indent=2))
