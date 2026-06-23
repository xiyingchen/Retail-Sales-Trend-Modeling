"""Model evaluation metrics and comparison utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .models import ForecastResult


def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: pd.Series, y_pred: pd.Series) -> float:
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate_forecast(
    y_true: pd.Series,
    result: ForecastResult,
) -> dict[str, float | str]:
    aligned_true = y_true.loc[result.predictions.index]
    return {
        "model": result.name,
        "mae": mae(aligned_true, result.predictions),
        "rmse": rmse(aligned_true, result.predictions),
        "mape": mape(aligned_true, result.predictions),
    }


def compare_models(
    y_true: pd.Series,
    results: list[ForecastResult],
) -> pd.DataFrame:
    metrics = [evaluate_forecast(y_true, result) for result in results]
    comparison = pd.DataFrame(metrics).set_index("model").sort_values("rmse")
    return comparison


def select_best_model(comparison: pd.DataFrame, metric: str = "rmse") -> str:
    return str(comparison.sort_values(metric).index[0])
