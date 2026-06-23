"""Forecasting model wrappers and training utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    from prophet import Prophet
except ImportError:  # pragma: no cover
    Prophet = None


@dataclass
class ForecastResult:
    name: str
    predictions: pd.Series
    fitted_values: Optional[pd.Series] = None
    model: Any = None


def time_based_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]
    return train, val, test


def fit_ridge(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target: str = "retail_sales",
) -> ForecastResult:
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]
    )
    model.fit(train[feature_cols], train[target])
    preds = pd.Series(model.predict(val[feature_cols]), index=val.index, name="ridge")
    fitted = pd.Series(model.predict(train[feature_cols]), index=train.index, name="ridge")
    return ForecastResult(name="Ridge Regression", predictions=preds, fitted_values=fitted, model=model)


def fit_random_forest(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target: str = "retail_sales",
) -> ForecastResult:
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train[feature_cols], train[target])
    preds = pd.Series(model.predict(val[feature_cols]), index=val.index, name="random_forest")
    fitted = pd.Series(model.predict(train[feature_cols]), index=train.index, name="random_forest")
    return ForecastResult(name="Random Forest", predictions=preds, fitted_values=fitted, model=model)


def fit_sarima(
    train: pd.DataFrame,
    val: pd.DataFrame,
    target: str = "retail_sales",
    order: tuple[int, int, int] = (1, 1, 1),
    seasonal_order: tuple[int, int, int, int] = (1, 1, 1, 12),
) -> ForecastResult:
    model = SARIMAX(
        train[target],
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted_model = model.fit(disp=False)
    preds = fitted_model.forecast(len(val))
    preds = pd.Series(preds, index=val.index, name="sarima")
    in_sample = fitted_model.fittedvalues
    in_sample = pd.Series(in_sample, index=train.index, name="sarima")
    return ForecastResult(
        name="SARIMA",
        predictions=preds,
        fitted_values=in_sample,
        model=fitted_model,
    )


def fit_prophet(
    train: pd.DataFrame,
    val: pd.DataFrame,
    target: str = "retail_sales",
) -> ForecastResult:
    if Prophet is None:
        raise ImportError("prophet is required for Prophet forecasts")

    train_df = train[[target]].reset_index()
    train_df.columns = ["ds", "y"]

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
    )
    model.fit(train_df)

    future = pd.DataFrame({"ds": val.index})
    forecast = model.predict(future)
    preds = pd.Series(forecast["yhat"].values, index=val.index, name="prophet")

    train_forecast = model.predict(train_df[["ds"]])
    fitted = pd.Series(train_forecast["yhat"].values, index=train.index, name="prophet")

    return ForecastResult(name="Prophet", predictions=preds, fitted_values=fitted, model=model)


def run_all_models(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target: str = "retail_sales",
    include_prophet: bool = True,
) -> list[ForecastResult]:
    results = [
        fit_ridge(train, val, feature_cols, target=target),
        fit_random_forest(train, val, feature_cols, target=target),
        fit_sarima(train, val, target=target),
    ]
    if include_prophet:
        try:
            results.append(fit_prophet(train, val, target=target))
        except ImportError:
            pass
    return results
