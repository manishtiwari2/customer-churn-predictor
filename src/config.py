"""Project-wide paths used across notebooks and scripts."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_PATH: Path = DATA_DIR / "Telco_customer_churn.xlsx"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
CLEANED_DATA_PATH: Path = PROCESSED_DATA_DIR / "cleaned_dataset.csv"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
