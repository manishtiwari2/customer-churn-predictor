"""Helper for loading the raw Telco churn dataset."""

from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_PATH


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw Telco customer churn Excel file into a DataFrame."""
    return pd.read_excel(path)
