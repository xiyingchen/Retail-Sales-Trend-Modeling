#!/usr/bin/env python3
"""End-to-end retail sales forecasting pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import FORECAST_HORIZON, OUTPUTS_DIR, TRAIN_RATIO, VAL_RATIO
from src.data_loader import load_retail_data, save_processed_data
from src.evaluation import compare_models, select_best_model
from src.feature_engineering import build_feature_matrix, count_engineered_features, get_feature_columns
from src.models import run_all_models, time_based_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retail sales trend forecasting pipeline")
    parser.add_argument("--refresh", action="store_true", help="Re-download data from FRED")
    parser.add_argument("--no-prophet", action="store_true", help="Skip Prophet model")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_retail_data(refresh=args.refresh)
    featured = build_feature_matrix(raw)
    save_processed_data(featured)

    feature_cols = get_feature_columns(featured)
    train, val, test = time_based_split(featured, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO)

    print(f"Observations: {len(featured)} months")
    print(f"Engineered features: {count_engineered_features(featured)}")
    print(f"Train / Val / Test: {len(train)} / {len(val)} / {len(test)}")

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

    # Retrain on train + validation and evaluate on held-out test set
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
    print(f"Forecast horizon used in project docs: {FORECAST_HORIZON} months")


if __name__ == "__main__":
    main()
