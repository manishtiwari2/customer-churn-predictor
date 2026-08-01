"""Reusable sklearn preprocessing pipeline for the customer churn model.

The fitted pipeline built here is serialized to models/preprocessor.pkl
(see src/split_data.py) and reused, unchanged, by both the future model
training script and the FastAPI inference service - the same transformation
must be applied in both places to avoid train/serve skew.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import PREPROCESSOR_PATH
from src.logger import get_logger

logger = get_logger(__name__)


def _as_plain_object_dtype(X: pd.DataFrame) -> pd.DataFrame:
    """Normalize to numpy's plain 'object' string dtype.

    pandas defaults text columns to its own StringDtype, which
    scikit-learn's OneHotEncoder cannot introspect (it raises a TypeError
    trying to check that dtype for NaNs). Casting here makes the pipeline
    robust to whatever string dtype the caller's DataFrame happens to use.
    """
    return X.astype(object)


def build_preprocessing_pipeline(
    numeric_features: list[str], categorical_features: list[str]
) -> Pipeline:
    """Build an unfit ColumnTransformer-based preprocessing pipeline.

    Numeric features are standardized; categorical features are one-hot
    encoded. Unknown categories seen at inference time are ignored (encoded
    as all zeros) rather than raising, since an unexpected category value
    must not crash the production API. Binary (two-category) columns are
    encoded as a single 0/1 column instead of two redundant dummy columns.

    Args:
        numeric_features: Column names to scale.
        categorical_features: Column names to one-hot encode.

    Returns:
        An unfit sklearn Pipeline wrapping the ColumnTransformer, ready to
        be fit on training data only.
    """
    numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    categorical_transformer = Pipeline(
        steps=[
            ("to_object_dtype", FunctionTransformer(_as_plain_object_dtype)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ]
    )

    logger.info(
        "Built preprocessing pipeline for %d numeric and %d categorical features",
        len(numeric_features),
        len(categorical_features),
    )
    return Pipeline(steps=[("preprocessor", preprocessor)])


def save_pipeline(pipeline: Pipeline, path: Path = PREPROCESSOR_PATH) -> Path:
    """Serialize a fitted pipeline to disk with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    logger.info("Saved fitted preprocessing pipeline to %s", path)
    return path


def load_pipeline(path: Path = PREPROCESSOR_PATH) -> Pipeline:
    """Load a previously fitted preprocessing pipeline from disk."""
    logger.info("Loading preprocessing pipeline from %s", path)
    return joblib.load(path)


def get_feature_names(pipeline: Pipeline) -> list[str]:
    """Return the post-transform column names produced by a fitted pipeline.

    Built by walking each fitted sub-transformer directly (numeric columns
    pass through StandardScaler unchanged; categorical columns are expanded
    by the inner OneHotEncoder) rather than calling the ColumnTransformer's
    own ``get_feature_names_out``, since the ``to_object_dtype``
    FunctionTransformer step ahead of the encoder does not implement it.
    """
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    feature_names: list[str] = []
    for name, transformer, columns in preprocessor.transformers_:
        if transformer == "drop":
            continue
        if name == "categorical":
            onehot: OneHotEncoder = transformer.named_steps["onehot"]
            feature_names.extend(onehot.get_feature_names_out(columns))
        else:
            feature_names.extend(columns)
    return feature_names
