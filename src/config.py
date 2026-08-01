"""Project-wide paths used across notebooks and scripts."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_PATH: Path = DATA_DIR / "Telco_customer_churn.xlsx"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
CLEANED_DATA_PATH: Path = PROCESSED_DATA_DIR / "cleaned_dataset.csv"
TRAIN_DATA_PATH: Path = PROCESSED_DATA_DIR / "train.csv"
TEST_DATA_PATH: Path = PROCESSED_DATA_DIR / "test.csv"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

MODELS_DIR: Path = PROJECT_ROOT / "models"
PREPROCESSOR_PATH: Path = MODELS_DIR / "preprocessor.pkl"
PREPROCESSING_ARTIFACTS_PATH: Path = MODELS_DIR / "preprocessing_artifacts.json"

# Shared so that the future model-training phase splits data identically to
# how the fitted preprocessor in PREPROCESSOR_PATH was fit.
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
