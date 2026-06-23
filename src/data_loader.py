"""Download and load U.S. retail sales and macroeconomic data from FRED."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import pandas_datareader.data as web

from .config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DEFAULT_END,
    DEFAULT_START,
    MACRO_SERIES,
    TARGET_SERIES,
)


def _fetch_fred_series(series_id: str, start: str, end: Optional[str]) -> pd.Series:
    end_date = end or datetime.today().strftime("%Y-%m-%d")
    series = web.DataReader(series_id, "fred", start, end_date)
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    series.name = series_id
    return series


def download_retail_data(
    start: str = DEFAULT_START,
    end: Optional[str] = DEFAULT_END,
    save: bool = True,
) -> pd.DataFrame:
    """Fetch retail sales target and macroeconomic series from FRED."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    target = _fetch_fred_series(TARGET_SERIES, start, end)
    target.name = "retail_sales"

    frames = [target.to_frame()]
    for label, series_id in MACRO_SERIES.items():
        frames.append(_fetch_fred_series(series_id, start, end).rename(label).to_frame())

    df = pd.concat(frames, axis=1)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index().resample("MS").mean()

    if save:
        output_path = DATA_RAW_DIR / "retail_macro_monthly.csv"
        df.to_csv(output_path)

    return df


def load_retail_data(
    path: Optional[Path] = None,
    refresh: bool = False,
    start: str = DEFAULT_START,
    end: Optional[str] = DEFAULT_END,
) -> pd.DataFrame:
    """Load cached data or download from FRED when needed."""
    path = path or DATA_RAW_DIR / "retail_macro_monthly.csv"

    if refresh or not path.exists():
        return download_retail_data(start=start, end=end, save=True)

    df = pd.read_csv(path, parse_dates=["DATE"], index_col="DATE")
    df.index.name = "date"
    return df.sort_index()


def save_processed_data(df: pd.DataFrame, filename: str = "features.csv") -> Path:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DATA_PROCESSED_DIR / filename
    df.to_csv(output_path)
    return output_path
