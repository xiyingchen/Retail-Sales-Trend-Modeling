# Retail Sales Trend Modeling

Forecasting pipeline for U.S. retail sales using official Federal Reserve Economic Data (FRED). The project engineers lag, seasonal, and macroeconomic features from 120+ months of monthly data, then compares multiple forecasting models with a time-based train/validation/test workflow.

## Overview

This repository analyzes and predicts consumer demand trends in U.S. retail and food services sales. The workflow includes:

- Downloading monthly retail sales and macroeconomic indicators from FRED
- Engineering 20+ time-based and macroeconomic features
- Comparing Ridge Regression, Random Forest, SARIMA, and Prophet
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
│   └── evaluation.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── outputs/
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

## Methodology

### Data

- Monthly observations from January 2005 onward (240+ months)
- Retail sales target plus seven macroeconomic series from FRED
- Missing values handled through lag/rolling feature construction and row-wise dropping after feature generation

### Feature Engineering

Features include:

- Calendar and seasonal encodings (month, quarter, sine/cosine terms)
- Lagged retail sales (1, 2, 3, 6, 12, 24 months)
- Rolling means and standard deviations (3, 6, 12 months)
- Month-over-month and year-over-year growth rates
- Lagged and year-over-year macroeconomic indicators

### Modeling

Models evaluated:

| Model | Description |
|-------|-------------|
| Ridge Regression | Regularized linear model on engineered features |
| Random Forest | Nonlinear ensemble on engineered features |
| SARIMA | Seasonal time series model on retail sales |
| Prophet | Additive/multiplicative seasonality decomposition |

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

## Author

**Xiying Chen**

## License

This project is for portfolio and educational use.
