"""Project-wide paths and settings used across notebooks and scripts.

Values below can be overridden via environment variables (or a local
``.env`` file - see ``.env.example`` for every supported variable and its
default) without touching code, e.g. to point ``MODELS_DIR``/``DATA_DIR`` at
a mounted volume in a container, or to tweak the train/test split.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    """Read an environment variable, treating unset *or* blank as "not set".

    ``.env.example`` ships with blank placeholder values (e.g. ``DATA_DIR=``)
    for documentation purposes, so a plain ``os.getenv(name, default)`` would
    wrongly resolve to an empty string if a user copies it to ``.env``
    without filling every value in.
    """
    return os.getenv(name) or default


DATA_DIR: Path = Path(_env("DATA_DIR", str(PROJECT_ROOT / "data")))
RAW_DATA_PATH: Path = DATA_DIR / "Telco_customer_churn.xlsx"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
CLEANED_DATA_PATH: Path = PROCESSED_DATA_DIR / "cleaned_dataset.csv"
TRAIN_DATA_PATH: Path = PROCESSED_DATA_DIR / "train.csv"
TEST_DATA_PATH: Path = PROCESSED_DATA_DIR / "test.csv"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"

MODELS_DIR: Path = Path(_env("MODELS_DIR", str(PROJECT_ROOT / "models")))
PREPROCESSOR_PATH: Path = MODELS_DIR / "preprocessor.pkl"
PREPROCESSING_ARTIFACTS_PATH: Path = MODELS_DIR / "preprocessing_artifacts.json"
BEST_MODEL_PATH: Path = MODELS_DIR / "best_model.pkl"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

MODEL_COMPARISON_PATH: Path = REPORTS_DIR / "model_comparison.csv"

# Shared so that model training (src/train.py) splits data identically to
# how the fitted preprocessor in PREPROCESSOR_PATH was fit.
RANDOM_STATE: int = int(_env("RANDOM_STATE", "42"))
TEST_SIZE: float = float(_env("TEST_SIZE", "0.2"))

# Number of test-set rows sampled for SHAP explanations - TreeExplainer is
# fast, but computing per-row explanations for the full test set is wasted
# cost when a few hundred rows already give a stable global picture.
SHAP_SAMPLE_SIZE: int = int(_env("SHAP_SAMPLE_SIZE", "300"))

# Log level for src.logger.get_logger (e.g. DEBUG, INFO, WARNING, ERROR).
LOG_LEVEL: str = _env("LOG_LEVEL", "INFO")
