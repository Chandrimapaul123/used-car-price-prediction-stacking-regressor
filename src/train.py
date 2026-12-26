"""Used Car Price Prediction using Stacking Regressor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

sns.set_theme(style="whitegrid", palette="deep")


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "mape_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100.0), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 5),
    }


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "used_car_market_stacking.csv")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    X = df.drop(columns=["resale_price_lakhs"])
    y = df["resale_price_lakhs"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    base_estimators = [
        ("Ridge", Ridge(alpha=5.0)),
        ("RandomForest", RandomForestRegressor(n_estimators=220, max_depth=18, random_state=42, n_jobs=-1)),
        ("GradientBoosting", GradientBoostingRegressor(n_estimators=250, learning_rate=0.06, max_depth=4, random_state=42)),
        ("XGBoost", XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1)),
    ]

    stacking_model = StackingRegressor(
        estimators=base_estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 3, 20)),
        cv=5,
        n_jobs=-1,
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    comparison_rows = []
    fitted_pipes: dict[str, Pipeline] = {}

    for name, est in base_estimators + [("StackingRegressor", stacking_model)]:
        pipe = Pipeline([("prep", prep), ("model", est)])
        pipe.fit(X_train, y_train)
        fitted_pipes[name] = pipe
        pred = pipe.predict(X_test)
        m = evaluate_regression(y_test.to_numpy(), pred)
        cv_r2 = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1).mean())
        comparison_rows.append({"model": name, **m, "cv_5fold_r2": round(cv_r2, 5)})

    comp_df = pd.DataFrame(comparison_rows).sort_values("rmse")
    comp_df.to_csv(out_dir / "model_comparison.csv", index=False)

    # Extract meta-learner weights
    meta = fitted_pipes["StackingRegressor"].named_steps["model"].final_estimator_
    meta_weights = pd.DataFrame(
        {
            "base_learner": [name for name, _ in base_estimators],
            "meta_weight": np.round(meta.coef_, 4),
        }
    )
    meta_weights.to_csv(out_dir / "meta_learner_weights.csv", index=False)

    # Plot 1: Base Learners vs Stacking Regressor RMSE & Meta-Learner Weights
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=comp_df, x="rmse", y="model", hue="model", legend=False, palette="mako", ax=axes[0])
    axes[0].set_title("Test RMSE: Base Learners vs Stacking Regressor")
    axes[0].set_xlabel("Test RMSE (Lakhs)")
    axes[0].set_ylabel("")

    sns.barplot(data=meta_weights, x="base_learner", y="meta_weight", hue="base_learner", legend=False, palette="rocket", ax=axes[1])
    axes[1].set_title("RidgeCV Meta-Learner Weights Over Base Learners")
    axes[1].set_ylabel("Learned Meta-Weight")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(out_dir / "stacking_comparison_weights.png", dpi=150)
    plt.close(fig)

    # Plot 2: Actual vs Predicted & Residuals
    stack_pred = fitted_pipes["StackingRegressor"].predict(X_test)
    residuals = y_test.to_numpy() - stack_pred
    stack_r2 = comp_df.loc[comp_df["model"] == "StackingRegressor", "r2"].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_test, stack_pred, alpha=0.55, color="#2ca02c", edgecolor="white", linewidth=0.3)
    lims = [min(y_test.min(), stack_pred.min()), max(y_test.max(), stack_pred.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.6)
    axes[0].set_title(f"Stacking Regressor Actual vs Predicted (R² = {stack_r2:.4f})")
    axes[0].set_xlabel("Actual Price (Lakhs)")
    axes[0].set_ylabel("Predicted Price (Lakhs)")

    sns.histplot(residuals, bins=28, kde=True, color="#ff7f0e", ax=axes[1])
    axes[1].axvline(0, color="black", linestyle="--")
    axes[1].set_title("Stacking Regressor Residual Distribution")
    axes[1].set_xlabel("Residual (Lakhs)")
    fig.tight_layout()
    fig.savefig(out_dir / "actual_vs_predicted_residuals.png", dpi=150)
    plt.close(fig)

    results = {
        "dataset_shape": list(df.shape),
        "meta_learner_alpha": round(float(meta.alpha_), 4),
        "meta_weights": meta_weights.to_dict(orient="records"),
        "models": comp_df.to_dict(orient="records"),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Summary:")
    print(comp_df.to_string(index=False))
    return results


if __name__ == "__main__":
    run_pipeline()
