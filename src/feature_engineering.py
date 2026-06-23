"""Feature engineering for retail sales forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["month"] = out.index.month
    out["quarter"] = out.index.quarter
    out["year"] = out.index.year
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    out["quarter_sin"] = np.sin(2 * np.pi * out["quarter"] / 4)
    out["quarter_cos"] = np.cos(2 * np.pi * out["quarter"] / 4)
    return out


def add_lag_features(
    df: pd.DataFrame,
    column: str = "retail_sales",
    lags: tuple[int, ...] = (1, 2, 3, 6, 12, 24),
) -> pd.DataFrame:
    out = df.copy()
    for lag in lags:
        out[f"{column}_lag_{lag}"] = out[column].shift(lag)
    return out


def add_rolling_features(
    df: pd.DataFrame,
    column: str = "retail_sales",
    windows: tuple[int, ...] = (3, 6, 12),
) -> pd.DataFrame:
    """Rolling stats use only past observations (shifted by one period)."""
    out = df.copy()
    for window in windows:
        out[f"{column}_roll_mean_{window}"] = out[column].shift(1).rolling(window).mean()
        out[f"{column}_roll_std_{window}"] = out[column].shift(1).rolling(window).std()
    return out


def add_growth_features(df: pd.DataFrame, column: str = "retail_sales") -> pd.DataFrame:
    """Growth rates are lagged so the target month is not included."""
    out = df.copy()
    out[f"{column}_mom_pct"] = out[column].pct_change(1).shift(1) * 100
    out[f"{column}_yoy_pct"] = out[column].pct_change(12).shift(1) * 100
    out[f"{column}_diff_1"] = out[column].diff(1).shift(1)
    out[f"{column}_diff_12"] = out[column].diff(12).shift(1)
    return out


def add_macro_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    macro_cols = [
        "cpi",
        "unemployment",
        "fed_funds",
        "consumer_sentiment",
        "disposable_income",
        "industrial_production",
        "personal_consumption",
    ]
    for col in macro_cols:
        if col in out.columns:
            out[f"{col}_lag_1"] = out[col].shift(1)
            out[f"{col}_lag_3"] = out[col].shift(3)
            out[f"{col}_yoy_pct"] = out[col].pct_change(12).shift(1) * 100
    return out


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Create the full modeling feature set and drop rows with missing values."""
    featured = add_calendar_features(df)
    featured = add_lag_features(featured)
    featured = add_rolling_features(featured)
    featured = add_growth_features(featured)
    featured = add_macro_features(featured)
    return featured.dropna()


def get_feature_columns(df: pd.DataFrame, target: str = "retail_sales") -> list[str]:
    exclude = {target}
    return [col for col in df.columns if col not in exclude]


def count_engineered_features(df: pd.DataFrame, target: str = "retail_sales") -> int:
    return len(get_feature_columns(df, target=target))
