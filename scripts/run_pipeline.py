#!/usr/bin/env python3
"""End-to-end retail sales forecasting pipeline."""

from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd

from src.config import FORECAST_HORIZON, MODELS_DIR, OUTPUTS_DIR, TRAIN_RATIO, VAL_RATIO
from src.data_loader import load_retail_data, save_processed_data
from src.evaluation import compare_models, select_best_model
from src.feature_engineering import build_feature_matrix, count_engineered_features, get_feature_columns
from src.models import run_all_models, time_based_split
from src.visualization import plot_forecast, plot_model_comparison, plot_retail_sales_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retail sales trend forecasting pipeline")
    parser.add_argument("--refresh", action="store_true", help="Re-download data from FRED")
    parser.add_argument("--no-prophet", action="store_true", help="Skip Prophet model")
    return parser.parse_args()


def save_best_model(best_name: str, results: list, output_dir) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for result in results:
        if result.name == best_name and result.model is not None:
            joblib.dump(result.model, output_dir / "best_model.joblib")
            return
    for result in results:
        if result.model is not None:
            joblib.dump(result.model, output_dir / "best_model.joblib")
            return


def main() -> None:
    args = parse_args()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    figures_dir = OUTPUTS_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw = load_retail_data(refresh=args.refresh)
    featured = build_feature_matrix(raw)
    save_processed_data(featured)

    feature_cols = get_feature_columns(featured)
    train, val, test = time_based_split(featured, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO)

    print(f"Observations: {len(featured)} months")
    print(f"Engineered features: {count_engineered_features(featured)}")
    print(f"Train / Val / Test: {len(train)} / {len(val)} / {len(test)}")

    plot_retail_sales_history(raw["retail_sales"], figures_dir / "retail_sales_history.png")

    results = run_all_models(
        train,
        val,
        feature_cols,
        include_prophet=not args.no_prophet,
    )
    val_comparison = compare_models(val["retail_sales"], results)
    val_comparison.to_csv(OUTPUTS_DIR / "validation_model_comparison.csv")

    best_name = select_best_model(val_comparison)
    print("\nValidation performance:")
    print(val_comparison.round(3))
    print(f"\nBest model on validation set: {best_name}")

    plot_model_comparison(
        val_comparison,
        metric="rmse",
        title="Validation RMSE by Model",
        output_path=figures_dir / "validation_rmse_comparison.png",
    )

    train_val = pd.concat([train, val])
    test_results = run_all_models(
        train_val,
        test,
        feature_cols,
        include_prophet=not args.no_prophet,
    )
    test_comparison = compare_models(test["retail_sales"], test_results)
    test_comparison.to_csv(OUTPUTS_DIR / "test_model_comparison.csv")

    print("\nTest performance:")
    print(test_comparison.round(3))

    best_test_result = next(r for r in test_results if r.name == best_name)
    plot_forecast(
        test["retail_sales"],
        best_test_result,
        title=f"Test Set: Actual vs. {best_name}",
        output_path=figures_dir / "test_forecast_best_model.png",
    )

    plot_model_comparison(
        test_comparison,
        metric="rmse",
        title="Test RMSE by Model",
        output_path=figures_dir / "test_rmse_comparison.png",
    )

    save_best_model(best_name, test_results, MODELS_DIR)

    summary = {
        "observations": len(featured),
        "features": count_engineered_features(featured),
        "best_validation_model": best_name,
        "best_test_model": select_best_model(test_comparison),
        "forecast_horizon_months": FORECAST_HORIZON,
        "validation_rmse": val_comparison.loc[best_name, "rmse"],
        "test_rmse": test_comparison.loc[best_name, "rmse"] if best_name in test_comparison.index else None,
    }
    with open(OUTPUTS_DIR / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved figures to {figures_dir}")
    print(f"Forecast horizon documented in project: {FORECAST_HORIZON} months")


if __name__ == "__main__":
    main()
