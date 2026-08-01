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
BEST_MODEL_PATH: Path = MODELS_DIR / "best_model.pkl"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

MODEL_COMPARISON_PATH: Path = REPORTS_DIR / "model_comparison.csv"

# Shared so that the future model-training phase splits data identically to
# how the fitted preprocessor in PREPROCESSOR_PATH was fit.
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2

# Number of test-set rows sampled for SHAP explanations - TreeExplainer is
# fast, but computing per-row explanations for the full test set is wasted
# cost when a few hundred rows already give a stable global picture.
SHAP_SAMPLE_SIZE: int = 300
