"""Helper for loading the raw Telco churn dataset."""

from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_PATH
from src.logger import get_logger

logger = get_logger(__name__)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw Telco customer churn Excel file into a DataFrame."""
    logger.info("Loading raw dataset from %s", path)
    df = pd.read_excel(path)
    logger.info("Loaded %d rows, %d columns", *df.shape)
    return df
