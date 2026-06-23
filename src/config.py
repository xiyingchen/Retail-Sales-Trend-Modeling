"""Project configuration and constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Primary target: Advance Retail Sales (seasonally adjusted, millions of dollars)
TARGET_SERIES = "RSAFS"

# Macroeconomic predictors from FRED
MACRO_SERIES = {
    "cpi": "CPIAUCSL",
    "unemployment": "UNRATE",
    "fed_funds": "FEDFUNDS",
    "consumer_sentiment": "UMCSENT",
    "disposable_income": "DSPIC96",
    "industrial_production": "INDPRO",
    "personal_consumption": "PCE",
}

# Default date range (~120+ months minimum; 2005 start gives 240+ months)
DEFAULT_START = "2005-01-01"
DEFAULT_END = None

# Time-based split ratios (train / validation / test)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Forecast horizon for multi-step evaluation
FORECAST_HORIZON = 12
