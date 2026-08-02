"""Phase 4: reusable inference functions for the customer churn model.

Loads the artifacts already produced by earlier phases -
``models/preprocessor.pkl`` (Phase 2) and ``models/best_model.pkl``
(Phase 3) - and applies the same ``engineer_features`` step used at
training time (``src/feature_engineering.py``) before scoring. No
preprocessing, feature-engineering, or training logic is duplicated here;
this module only orchestrates the existing pieces for online inference.
"""

import json

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import BEST_MODEL_PATH, MODEL_METADATA_PATH
from src.feature_engineering import engineer_features
from src.logger import get_logger
from src.pipeline import load_pipeline

logger = get_logger(__name__)

CHURN_LABELS: dict[int, str] = {0: "No Churn", 1: "Likely Churn"}

# How far a predicted probability must sit from the 0.5 decision boundary to
# count as "High"/"Medium" confidence, e.g. 0.91 is clear-cut, 0.52 is not.
HIGH_CONFIDENCE_MARGIN = 0.25
MEDIUM_CONFIDENCE_MARGIN = 0.10

_model = None
_preprocessor = None


def load_model():
    """Load and cache the trained churn model (Phase 3 artifact).

    Cached at module level so the pickle is deserialized once per process
    regardless of how many predictions the API serves.
    """
    global _model
    if _model is None:
        logger.info("Loading trained model from %s", BEST_MODEL_PATH)
        _model = joblib.load(BEST_MODEL_PATH)
        logger.info("Model loaded: %s", type(_model).__name__)
    return _model


def load_preprocessor() -> Pipeline:
    """Load and cache the fitted preprocessing pipeline (Phase 2 artifact)."""
    global _preprocessor
    if _preprocessor is None:
        _preprocessor = load_pipeline()
    return _preprocessor


def load_model_metadata(path=MODEL_METADATA_PATH) -> dict:
    """Load the Phase 3 model metadata (algorithm, metrics, feature list)."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _prepare_features(records: pd.DataFrame):
    """Engineer features and apply the fitted preprocessor to raw customer rows."""
    engineered = engineer_features(records)
    preprocessor = load_preprocessor()
    return preprocessor.transform(engineered)


def predict(records: pd.DataFrame):
    """Return the predicted 0/1 churn class for each row in ``records``."""
    model = load_model()
    X = _prepare_features(records)
    return model.predict(X)


def predict_probability(records: pd.DataFrame):
    """Return the predicted churn probability (positive class) for each row."""
    model = load_model()
    X = _prepare_features(records)
    return model.predict_proba(X)[:, 1]


def _confidence_label(probability: float) -> str:
    """Bucket a churn probability into a High/Medium/Low confidence label
    based on its distance from the 0.5 decision boundary.
    """
    margin = abs(probability - 0.5)
    if margin >= HIGH_CONFIDENCE_MARGIN:
        return "High"
    if margin >= MEDIUM_CONFIDENCE_MARGIN:
        return "Medium"
    return "Low"


def _build_result(probability: float) -> dict:
    predicted_class = int(probability >= 0.5)
    return {
        "prediction": CHURN_LABELS[predicted_class],
        "predicted_class": predicted_class,
        "probability": round(float(probability), 4),
        "confidence": _confidence_label(probability),
    }


def predict_single(customer: dict) -> dict:
    """Predict churn for a single customer record.

    Args:
        customer: raw feature values for one customer, keyed by column name
            (see reports/data_dictionary.md), covering the same raw fields
            consumed by ``src.feature_engineering.engineer_features``.

    Returns:
        A dict with keys ``prediction``, ``predicted_class``, ``probability``,
        and ``confidence``.
    """
    df = pd.DataFrame([customer])
    probability = predict_probability(df)[0]
    logger.info(
        "Single prediction: probability=%.4f confidence=%s",
        probability,
        _confidence_label(probability),
    )
    return _build_result(probability)


def predict_batch(customers: list[dict]) -> list[dict]:
    """Predict churn for a batch of customer records.

    Args:
        customers: raw feature values for each customer, same schema as
            ``predict_single``.

    Returns:
        A list of result dicts, one per input customer, in the same order.
    """
    df = pd.DataFrame(customers)
    probabilities = predict_probability(df)
    logger.info("Batch prediction: scored %d customers", len(customers))
    return [_build_result(p) for p in probabilities]
