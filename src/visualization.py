"""Plotting helpers for model evaluation outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .models import ForecastResult


def plot_model_comparison(
    comparison: pd.DataFrame,
    metric: str,
    title: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = comparison.sort_values(metric)

    fig, ax = plt.subplots(figsize=(10, max(5, len(ordered) * 0.35)))
    ordered[metric].plot(kind="barh", ax=ax, color="#4472c4")
    ax.set_title(title)
    ax.set_xlabel(metric.upper())
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_forecast(
    actual: pd.Series,
    result: ForecastResult,
    title: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 5))
    actual.plot(ax=ax, label="Actual", color="black", linewidth=2)
    result.predictions.plot(ax=ax, label=result.name, linestyle="--", linewidth=2)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Millions of Dollars")
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_retail_sales_history(series: pd.Series, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 5))
    series.plot(ax=ax, color="#1f4e79", linewidth=2)
    ax.set_title("U.S. Retail Sales (Seasonally Adjusted)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Millions of Dollars")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
