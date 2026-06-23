"""Forecasting model wrappers and training utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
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


def _baseline_predictions(
    history: pd.Series,
    val: pd.DataFrame,
    target: str,
    method: str,
) -> pd.Series:
    extended = history.copy()
    preds: list[float] = []

    for date in val.index:
        if method == "last_value":
            preds.append(float(extended.iloc[-1]))
        elif method == "seasonal_naive":
            preds.append(float(extended.iloc[-12]) if len(extended) >= 12 else float(extended.iloc[-1]))
        elif method == "moving_average":
            window = extended.iloc[-12:] if len(extended) >= 12 else extended
            preds.append(float(window.mean()))
        else:
            raise ValueError(f"Unknown baseline method: {method}")

        extended = pd.concat([extended, pd.Series([val.loc[date, target]], index=[date])])

    return pd.Series(preds, index=val.index)


def fit_last_value(
    train: pd.DataFrame,
    val: pd.DataFrame,
    target: str = "retail_sales",
) -> ForecastResult:
    preds = _baseline_predictions(train[target], val, target, method="last_value")
    preds.name = "last_value"
    fitted = train[target].shift(1).dropna()
    fitted.name = "last_value"
    return ForecastResult(name="Last Value", predictions=preds, fitted_values=fitted)


def fit_seasonal_naive(
    train: pd.DataFrame,
    val: pd.DataFrame,
    target: str = "retail_sales",
) -> ForecastResult:
    preds = _baseline_predictions(train[target], val, target, method="seasonal_naive")
    preds.name = "seasonal_naive"
    fitted = train[target].shift(12).dropna()
    fitted.name = "seasonal_naive"
    return ForecastResult(name="Seasonal Naive", predictions=preds, fitted_values=fitted)


def fit_moving_average(
    train: pd.DataFrame,
    val: pd.DataFrame,
    target: str = "retail_sales",
) -> ForecastResult:
    preds = _baseline_predictions(train[target], val, target, method="moving_average")
    preds.name = "moving_average"
    fitted = train[target].shift(1).rolling(12).mean().dropna()
    fitted.name = "moving_average"
    return ForecastResult(name="12-Month Moving Average", predictions=preds, fitted_values=fitted)


def _fit_sklearn_pipeline(
    name: str,
    estimator: Any,
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    series_name: str,
) -> ForecastResult:
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )
    model.fit(train[feature_cols], train[target])
    preds = pd.Series(model.predict(val[feature_cols]), index=val.index, name=series_name)
    fitted = pd.Series(model.predict(train[feature_cols]), index=train.index, name=series_name)
    return ForecastResult(name=name, predictions=preds, fitted_values=fitted, model=model)


def fit_linear_regression(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target: str = "retail_sales",
) -> ForecastResult:
    return _fit_sklearn_pipeline(
        "Linear Regression",
        LinearRegression(),
        train,
        val,
        feature_cols,
        target,
        "linear_regression",
    )


def fit_ridge(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target: str = "retail_sales",
) -> ForecastResult:
    return _fit_sklearn_pipeline(
        "Ridge Regression",
        Ridge(alpha=1.0),
        train,
        val,
        feature_cols,
        target,
        "ridge",
    )


def fit_elastic_net(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target: str = "retail_sales",
) -> ForecastResult:
    return _fit_sklearn_pipeline(
        "Elastic Net",
        ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000),
        train,
        val,
        feature_cols,
        target,
        "elastic_net",
    )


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


def fit_gradient_boosting(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target: str = "retail_sales",
) -> ForecastResult:
    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
    )
    model.fit(train[feature_cols], train[target])
    preds = pd.Series(model.predict(val[feature_cols]), index=val.index, name="gradient_boosting")
    fitted = pd.Series(model.predict(train[feature_cols]), index=train.index, name="gradient_boosting")
    return ForecastResult(name="Gradient Boosting", predictions=preds, fitted_values=fitted, model=model)


def fit_hist_gradient_boosting(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target: str = "retail_sales",
) -> ForecastResult:
    model = HistGradientBoostingRegressor(
        max_depth=6,
        learning_rate=0.05,
        max_iter=300,
        random_state=42,
    )
    model.fit(train[feature_cols], train[target])
    preds = pd.Series(model.predict(val[feature_cols]), index=val.index, name="hist_gbm")
    fitted = pd.Series(model.predict(train[feature_cols]), index=train.index, name="hist_gbm")
    return ForecastResult(name="Hist Gradient Boosting", predictions=preds, fitted_values=fitted, model=model)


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
    in_sample = pd.Series(fitted_model.fittedvalues, index=train.index, name="sarima")
    return ForecastResult(name="SARIMA", predictions=preds, fitted_values=in_sample, model=fitted_model)


def fit_sarimax(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target: str = "retail_sales",
    order: tuple[int, int, int] = (1, 1, 1),
    seasonal_order: tuple[int, int, int, int] = (1, 0, 1, 12),
) -> ForecastResult:
    macro_cols = [col for col in feature_cols if any(
        key in col for key in ("cpi", "unemployment", "fed_funds", "consumer_sentiment", "disposable_income")
    )][:5]

    model = SARIMAX(
        train[target],
        exog=train[macro_cols],
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted_model = model.fit(disp=False)
    preds = fitted_model.forecast(len(val), exog=val[macro_cols])
    preds = pd.Series(preds, index=val.index, name="sarimax")
    in_sample = pd.Series(fitted_model.fittedvalues, index=train.index, name="sarimax")
    return ForecastResult(name="SARIMAX", predictions=preds, fitted_values=in_sample, model=fitted_model)


def fit_holt_winters(
    train: pd.DataFrame,
    val: pd.DataFrame,
    target: str = "retail_sales",
) -> ForecastResult:
    model = ExponentialSmoothing(
        train[target],
        trend="add",
        seasonal="add",
        seasonal_periods=12,
    )
    fitted_model = model.fit(optimized=True)
    preds = fitted_model.forecast(len(val))
    preds = pd.Series(preds, index=val.index, name="holt_winters")
    fitted = pd.Series(fitted_model.fittedvalues, index=train.index, name="holt_winters")
    return ForecastResult(name="Holt-Winters", predictions=preds, fitted_values=fitted, model=fitted_model)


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
    results: list[ForecastResult] = [
        fit_last_value(train, val, target=target),
        fit_seasonal_naive(train, val, target=target),
        fit_moving_average(train, val, target=target),
        fit_linear_regression(train, val, feature_cols, target=target),
        fit_ridge(train, val, feature_cols, target=target),
        fit_elastic_net(train, val, feature_cols, target=target),
        fit_random_forest(train, val, feature_cols, target=target),
        fit_gradient_boosting(train, val, feature_cols, target=target),
        fit_hist_gradient_boosting(train, val, feature_cols, target=target),
        fit_sarima(train, val, target=target),
        fit_sarimax(train, val, feature_cols, target=target),
        fit_holt_winters(train, val, target=target),
    ]

    if include_prophet:
        try:
            results.append(fit_prophet(train, val, target=target))
        except ImportError:
            pass

    return results
