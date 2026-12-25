"""Model benchmarking (ratio vs direct), Optuna tuning, OOF ensemble, and conformal calibration."""

from __future__ import annotations

import json
import os
import warnings
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

from src.config import (
    COMPARISON_PATH,
    CONFORMAL_ALPHA,
    CV_FOLDS,
    EXPENSE_INPUT_COLUMNS,
    METADATA_PATH,
    MODELS_DIR,
    NUMERIC_INPUT_COLUMNS,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.features import select_allowed_inputs
from src.modeling import TargetModePipeline, WeightedEnsemblePipeline, compute_regression_metrics
from src.validate import load_and_validate_data, verify_all_data_checksums

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)


def get_base_model_specs() -> list[dict[str, Any]]:
    """Return the 9 benchmark model specifications."""
    return [
        {
            "name": "MedianBaseline",
            "scale_numeric": False,
            "factory": lambda: DummyRegressor(strategy="median"),
        },
        {
            "name": "Ridge",
            "scale_numeric": True,
            "factory": lambda: Ridge(alpha=1.0, random_state=RANDOM_STATE),
        },
        {
            "name": "RandomForest",
            "scale_numeric": False,
            "factory": lambda: RandomForestRegressor(
                n_estimators=150, max_depth=16, min_samples_leaf=3, n_jobs=4, random_state=RANDOM_STATE
            ),
        },
        {
            "name": "ExtraTrees",
            "scale_numeric": False,
            "factory": lambda: ExtraTreesRegressor(
                n_estimators=150, max_depth=18, min_samples_leaf=3, n_jobs=4, random_state=RANDOM_STATE
            ),
        },
        {
            "name": "HistGradientBoosting",
            "scale_numeric": False,
            "factory": lambda: HistGradientBoostingRegressor(
                max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=RANDOM_STATE
            ),
        },
        {
            "name": "LightGBM",
            "scale_numeric": False,
            "factory": lambda: LGBMRegressor(
                n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=4, random_state=RANDOM_STATE, verbose=-1
            ),
        },
        {
            "name": "XGBoost",
            "scale_numeric": False,
            "factory": lambda: XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.85,
                colsample_bytree=0.85,
                n_jobs=4,
                random_state=RANDOM_STATE,
                verbosity=0,
            ),
        },
        {
            "name": "CatBoost",
            "scale_numeric": False,
            "factory": lambda: CatBoostRegressor(
                iterations=400,
                learning_rate=0.06,
                depth=6,
                random_seed=RANDOM_STATE,
                verbose=0,
                thread_count=4,
            ),
        },
        {
            "name": "MLP",
            "scale_numeric": True,
            "factory": lambda: MLPRegressor(
                hidden_layer_sizes=(64, 32),
                max_iter=300,
                early_stopping=True,
                random_state=RANDOM_STATE,
            ),
        },
    ]


def run_oof_cv(
    pipeline_factory,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: KFold,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run K-fold CV and return out-of-fold predictions and overall CV metrics."""
    oof_preds = np.zeros(len(X_train), dtype=float)
    for train_idx, val_idx in cv.split(X_train):
        X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr = y_train.iloc[train_idx]
        pipe = pipeline_factory()
        pipe.fit(X_tr, y_tr)
        oof_preds[val_idx] = pipe.predict(X_va)

    metrics = compute_regression_metrics(
        y_true_di=y_train.to_numpy(dtype=float),
        y_pred_di=oof_preds,
        income=X_train["Income"].to_numpy(dtype=float),
    )
    return oof_preds, metrics


def _suggest_estimator(model_name: str, trial: optuna.Trial):
    """Suggest hyperparameters for the top candidate model families."""
    if model_name == "LightGBM":
        return LGBMRegressor(
            n_estimators=trial.suggest_int("n_estimators", 200, 700),
            learning_rate=trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 63),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 60),
            subsample=trial.suggest_float("subsample", 0.7, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.7, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
            n_jobs=4,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    if model_name == "CatBoost":
        return CatBoostRegressor(
            iterations=trial.suggest_int("iterations", 250, 800),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            depth=trial.suggest_int("depth", 4, 8),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 0.5, 10.0, log=True),
            subsample=trial.suggest_float("subsample", 0.7, 1.0),
            random_seed=RANDOM_STATE,
            verbose=0,
            thread_count=4,
        )
    if model_name == "HistGradientBoosting":
        return HistGradientBoostingRegressor(
            max_iter=trial.suggest_int("max_iter", 150, 600),
            learning_rate=trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 15, 63),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 10, 60),
            l2_regularization=trial.suggest_float("l2_regularization", 1e-4, 5.0, log=True),
            random_state=RANDOM_STATE,
        )
    if model_name == "XGBoost":
        return XGBRegressor(
            n_estimators=trial.suggest_int("n_estimators", 200, 700),
            learning_rate=trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 8),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 20),
            subsample=trial.suggest_float("subsample", 0.7, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.7, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
            n_jobs=4,
            random_state=RANDOM_STATE,
            verbosity=0,
        )
    if model_name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=trial.suggest_int("n_estimators", 120, 350),
            max_depth=trial.suggest_int("max_depth", 8, 22),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            max_features=trial.suggest_float("max_features", 0.5, 1.0),
            n_jobs=4,
            random_state=RANDOM_STATE,
        )
    if model_name == "ExtraTrees":
        return ExtraTreesRegressor(
            n_estimators=trial.suggest_int("n_estimators", 120, 350),
            max_depth=trial.suggest_int("max_depth", 8, 24),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            max_features=trial.suggest_float("max_features", 0.5, 1.0),
            n_jobs=4,
            random_state=RANDOM_STATE,
        )
    if model_name == "Ridge":
        return Ridge(
            alpha=trial.suggest_float("alpha", 1e-3, 100.0, log=True),
            random_state=RANDOM_STATE,
        )
    if model_name == "MLP":
        h1 = trial.suggest_int("h1", 32, 128, step=32)
        h2 = trial.suggest_int("h2", 16, 64, step=16)
        return MLPRegressor(
            hidden_layer_sizes=(h1, h2),
            alpha=trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
            learning_rate_init=trial.suggest_float("learning_rate_init", 5e-4, 5e-3, log=True),
            max_iter=300,
            early_stopping=True,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Tuning not configured for {model_name}")


def tune_candidate(
    model_name: str,
    target_mode: str,
    scale_numeric: bool,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: KFold,
    n_trials: int = 60,
) -> tuple[dict[str, Any], np.ndarray, dict[str, float]]:
    """Run seeded Optuna tuning maximizing CV MAE reduction for a single candidate."""
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )

    def objective(trial: optuna.Trial) -> float:
        def factory():
            return TargetModePipeline(
                estimator=_suggest_estimator(model_name, trial),
                target_mode=target_mode,
                scale_numeric=scale_numeric,
            )

        _, metrics = run_oof_cv(factory, X_train, y_train, cv)
        return metrics["di_mae"]

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_trial = optuna.trial.FixedTrial(study.best_params)
    best_est = _suggest_estimator(model_name, best_trial)

    def best_factory():
        return TargetModePipeline(
            estimator=best_est,
            target_mode=target_mode,
            scale_numeric=scale_numeric,
        )

    best_oof, best_metrics = run_oof_cv(best_factory, X_train, y_train, cv)
    return (
        {
            "model": model_name,
            "target_mode": target_mode,
            "scale_numeric": scale_numeric,
            "best_params": study.best_params,
            "estimator": best_est,
        },
        best_oof,
        best_metrics,
    )


def optimize_nonneg_weights(oof_matrix: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Find non-negative weights summing to 1 that minimize MAE on OOF predictions."""
    k = oof_matrix.shape[1]
    init = np.full(k, 1.0 / k)

    def loss(w: np.ndarray) -> float:
        pred = oof_matrix @ w
        return float(np.mean(np.abs(y_true - pred)))

    res = minimize(
        loss,
        init,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.maximum(0.0, res.x)
    w = w / np.sum(w)
    return w


def calibrate_conformal_interval(
    y_true: np.ndarray,
    oof_pred: np.ndarray,
    income: np.ndarray,
    alpha: float = CONFORMAL_ALPHA,
) -> float:
    """Compute finite-sample conformal quantile on relative residuals |y - y_hat| / Income."""
    rel_residuals = np.abs(y_true - oof_pred) / income
    n = len(rel_residuals)
    q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(rel_residuals, q_level, method="higher"))


def train_pipeline(n_trials: int = 60) -> dict[str, Any]:
    """Execute full training, comparison, Optuna tuning, conformal calibration, and artifact saving."""
    sha256_before = verify_all_data_checksums()
    df, _ = load_and_validate_data()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_all = select_allowed_inputs(df)
    y_all = df[TARGET_COLUMN].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    print(f"Train size: {len(X_train)}, Locked test size: {len(X_test)}")

    # 1. Benchmark all 9 models in both ratio and direct target modes
    records = []
    specs = get_base_model_specs()
    for spec in specs:
        for mode in ("ratio", "direct"):
            def factory(s=spec, m=mode):
                return TargetModePipeline(
                    estimator=s["factory"](),
                    target_mode=m,
                    scale_numeric=s["scale_numeric"],
                )

            _, metrics = run_oof_cv(factory, X_train, y_train, cv)
            row = {
                "model": spec["name"],
                "target_mode": mode,
                "stage": "baseline_cv",
                "scale_numeric": spec["scale_numeric"],
                **metrics,
            }
            records.append(row)
            print(
                f"[CV] {spec['name']:20s} ({mode:6s}) | DI MAE={metrics['di_mae']:8.2f} | "
                f"R2={metrics['di_r2']:.5f} | EF MAPE={metrics['ef_mape']:.3f}%"
            )

    comp_df = pd.DataFrame(records).sort_values("di_mae", ascending=True).reset_index(drop=True)

    # 2. Pick top 3 distinct model families (by best CV MAE) for Optuna tuning
    top_candidates = []
    seen_models = set()
    for _, row in comp_df.iterrows():
        if row["model"] == "MedianBaseline":
            continue
        if row["model"] not in seen_models:
            seen_models.add(row["model"])
            top_candidates.append(
                (row["model"], row["target_mode"], bool(row["scale_numeric"]))
            )
        if len(top_candidates) == 3:
            break

    print(f"\nTuning top 3 candidates with Optuna ({n_trials} trials each): {top_candidates}")
    tuned_results = []
    for model_name, target_mode, scale_numeric in top_candidates:
        cfg, oof_preds, metrics = tune_candidate(
            model_name=model_name,
            target_mode=target_mode,
            scale_numeric=scale_numeric,
            X_train=X_train,
            y_train=y_train,
            cv=cv,
            n_trials=n_trials,
        )
        tuned_results.append((cfg, oof_preds, metrics))
        records.append(
            {
                "model": f"{model_name}_Tuned",
                "target_mode": target_mode,
                "stage": "optuna_cv",
                "scale_numeric": scale_numeric,
                **metrics,
            }
        )
        print(
            f"[Tuned] {model_name:18s} ({target_mode}) | DI MAE={metrics['di_mae']:8.2f} | "
            f"R2={metrics['di_r2']:.5f} | EF MAPE={metrics['ef_mape']:.3f}%"
        )

    # Sort tuned results by CV MAE
    tuned_results.sort(key=lambda item: item[2]["di_mae"])
    best_single_cfg, best_single_oof, best_single_metrics = tuned_results[0]

    # 3. Try non-negative weighted ensemble on OOF predictions
    oof_matrix = np.column_stack([item[1] for item in tuned_results])
    weights = optimize_nonneg_weights(oof_matrix, y_train.to_numpy(dtype=float))
    ens_oof = oof_matrix @ weights
    ens_metrics = compute_regression_metrics(
        y_true_di=y_train.to_numpy(dtype=float),
        y_pred_di=ens_oof,
        income=X_train["Income"].to_numpy(dtype=float),
    )
    records.append(
        {
            "model": "WeightedEnsemble",
            "target_mode": "mixed",
            "stage": "ensemble_cv",
            "scale_numeric": False,
            **ens_metrics,
        }
    )
    print(
        f"[Ensemble] weights={[round(float(w), 4) for w in weights]} | "
        f"DI MAE={ens_metrics['di_mae']:8.2f} | R2={ens_metrics['di_r2']:.5f} | "
        f"EF MAPE={ens_metrics['ef_mape']:.3f}%"
    )

    use_ensemble = ens_metrics["di_mae"] < best_single_metrics["di_mae"]
    if use_ensemble:
        selected_name = "WeightedEnsemble"
        selected_oof = ens_oof
        selected_cv_metrics = ens_metrics
        estimators = [
            (
                cfg["model"],
                TargetModePipeline(
                    estimator=cfg["estimator"],
                    target_mode=cfg["target_mode"],
                    scale_numeric=cfg["scale_numeric"],
                ),
            )
            for cfg, _, _ in tuned_results
        ]
        final_model = WeightedEnsemblePipeline(estimators=estimators, weights=weights.tolist())
        final_model.fit(X_train, y_train)
        ensemble_weights = {
            cfg["model"]: float(w) for (cfg, _, _), w in zip(tuned_results, weights)
        }
    else:
        selected_name = f"{best_single_cfg['model']}_Tuned"
        selected_oof = best_single_oof
        selected_cv_metrics = best_single_metrics
        final_model = TargetModePipeline(
            estimator=best_single_cfg["estimator"],
            target_mode=best_single_cfg["target_mode"],
            scale_numeric=best_single_cfg["scale_numeric"],
        )
        final_model.fit(X_train, y_train)
        ensemble_weights = {best_single_cfg["model"]: 1.0}

    # 4. Conformal calibration on OOF relative residuals
    q_80 = calibrate_conformal_interval(
        y_true=y_train.to_numpy(dtype=float),
        oof_pred=selected_oof,
        income=X_train["Income"].to_numpy(dtype=float),
        alpha=CONFORMAL_ALPHA,
    )
    print(f"\nSelected model: {selected_name} | CV MAE=₹{selected_cv_metrics['di_mae']:.2f} | Conformal q_80={q_80:.6f}")

    # Save full comparison CSV
    pd.DataFrame(records).sort_values("di_mae", ascending=True).to_csv(COMPARISON_PATH, index=False)

    # Save unified pipeline artifact
    model_path = MODELS_DIR / "model.joblib"
    joblib.dump(final_model, model_path)

    # Compute training ranges for out-of-range API warnings
    training_ranges = {}
    for col in NUMERIC_INPUT_COLUMNS:
        s = X_train[col]
        training_ranges[col] = {
            "min": float(s.min()),
            "p01": float(s.quantile(0.01)),
            "median": float(s.median()),
            "p99": float(s.quantile(0.99)),
            "max": float(s.max()),
        }

    metadata = {
        "selected_model": selected_name,
        "target_mode": best_single_cfg["target_mode"] if not use_ensemble else "ensemble",
        "used_ensemble": bool(use_ensemble),
        "ensemble_weights": ensemble_weights,
        "tuned_candidates": [
            {
                "model": cfg["model"],
                "target_mode": cfg["target_mode"],
                "best_params": cfg["best_params"],
                "cv_metrics": m,
            }
            for cfg, _, m in tuned_results
        ],
        "selected_cv_metrics": selected_cv_metrics,
        "conformal_alpha": CONFORMAL_ALPHA,
        "conformal_q80": q_80,
        "training_ranges": training_ranges,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "dataset_sha256": sha256_before,
        "known_expense_columns": EXPENSE_INPUT_COLUMNS,
    }
    with METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    sha256_after = verify_all_data_checksums()
    assert sha256_before == sha256_after
    return metadata


if __name__ == "__main__":
    train_pipeline(n_trials=60)
