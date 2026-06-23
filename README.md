# Retail Sales Trend Modeling

Forecasting pipeline for U.S. retail sales using official Federal Reserve Economic Data (FRED). The project engineers lag, seasonal, and macroeconomic features from 120+ months of monthly data, then compares **13 forecasting models** with a time-based train/validation/test workflow.

## Overview

This repository analyzes and predicts consumer demand trends in U.S. retail and food services sales. The workflow includes:

- Downloading monthly retail sales and macroeconomic indicators from FRED
- Engineering 50+ time-based and macroeconomic features (leakage-safe)
- Comparing baselines, machine learning, and classical time-series models
- Selecting the most reliable model using validation and held-out test performance

**Target series:** [RSAFS](https://fred.stlouisfed.org/series/RSAFS) — Advance Retail Sales: Retail and Food Services, seasonally adjusted

**Macroeconomic inputs:** CPI, unemployment rate, federal funds rate, consumer sentiment, disposable income, industrial production, and personal consumption expenditures

## Project Structure

```
Retail-Sales-Trend-Modeling/
├── notebooks/
│   └── retail_sales_trend_modeling.ipynb
├── scripts/
│   └── run_pipeline.py
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── models.py
│   ├── evaluation.py
│   └── visualization.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── outputs/
│   ├── figures/
│   ├── validation_model_comparison.csv
│   └── test_model_comparison.csv
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

No FRED API key is required. Data is pulled through `pandas-datareader`.

## Usage

### Run the full pipeline

```bash
python scripts/run_pipeline.py
```

Use `--refresh` to re-download data from FRED:

```bash
python scripts/run_pipeline.py --refresh
```

### Explore in Jupyter

```bash
jupyter notebook notebooks/retail_sales_trend_modeling.ipynb
```

## Models Compared

| Category | Model | Description |
|----------|-------|-------------|
| **Baselines** | Last Value | Previous month's sales |
| | Seasonal Naive | Same month in the prior year |
| | 12-Month Moving Average | Trailing 12-month mean |
| **Linear ML** | Linear Regression | OLS on engineered features |
| | Ridge Regression | L2-regularized linear model |
| | Elastic Net | L1/L2-regularized linear model |
| **Tree ML** | Random Forest | Bagged decision trees |
| | Gradient Boosting | Sequential boosted trees |
| | Hist Gradient Boosting | Histogram-based gradient boosting |
| **Time Series** | SARIMA | Seasonal ARIMA on retail sales |
| | SARIMAX | SARIMA with macro exogenous variables |
| | Holt-Winters | Exponential smoothing with trend and seasonality |
| | Prophet | Facebook Prophet decomposition |

## Methodology

### Data

- Monthly observations from January 2005 onward (240+ months)
- Retail sales target plus seven macroeconomic series from FRED
- Features use only information available before the forecast date (no target leakage)

### Feature Engineering

Features include:

- Calendar and seasonal encodings (month, quarter, sine/cosine terms)
- Lagged retail sales (1, 2, 3, 6, 12, 24 months)
- Lagged rolling means and standard deviations (3, 6, 12 months)
- Lagged month-over-month and year-over-year growth rates
- Lagged macroeconomic levels and year-over-year changes

### Evaluation

Data is split chronologically:

- **Train:** 70%
- **Validation:** 15%
- **Test:** 15%

Models are ranked on validation RMSE, MAE, and MAPE. The best-performing approach is retrained on train + validation and evaluated on the held-out test set.

## Outputs

Running the pipeline writes:

- `data/raw/retail_macro_monthly.csv` — downloaded source data
- `data/processed/features.csv` — modeling dataset
- `outputs/validation_model_comparison.csv` — validation metrics
- `outputs/test_model_comparison.csv` — test metrics
- `outputs/figures/` — forecast and model comparison charts
- `outputs/run_summary.json` — run metadata
- `models/best_model.joblib` — serialized best model

## Results Preview

![Retail Sales History](outputs/figures/retail_sales_history.png)

![Validation RMSE](outputs/figures/validation_rmse_comparison.png)

![Test Forecast](outputs/figures/test_forecast_best_model.png)

## Author

**Xiying Chen**

## License

This project is for portfolio and educational use.
