"""Reusable preprocessing utilities for the customer churn dataset.

Functions here operate on the Phase 1 cleaned dataset
(``data/processed/cleaned_dataset.csv``) and are shared by the offline
training pipeline and the online inference API, so this business logic
lives in ``src/`` rather than a notebook.
"""

import json
from pathlib import Path

import pandas as pd

from src.config import CLEANED_DATA_PATH, PREPROCESSING_ARTIFACTS_PATH
from src.logger import get_logger

logger = get_logger(__name__)

TARGET_COLUMN = "Churn"

# Yes/No text values used by the raw target column, mapped to a numeric
# label. Kept as an explicit map (not a generic Yes/No -> 1/0 encoder) so a
# typo or unexpected category raises loudly instead of silently becoming NaN.
TARGET_MAP: dict[str, int] = {"No": 0, "Yes": 1}

# Per-row identifier: unique for every customer, carries no predictive signal.
IDENTIFIER_COLUMNS: list[str] = ["CustomerID"]

# Constant-valued or unused geography columns identified in Phase 1 EDA (see
# reports/eda_summary.md - "Risks"). They are kept in the cleaned dataset for
# descriptive/reporting use, but excluded from the modeling feature set for
# this phase since they either carry zero variance or are high-cardinality
# location fields that would need deliberate grouping to be useful.
NON_PREDICTIVE_COLUMNS: list[str] = [
    "Count",  # always 1 across every row - zero variance
    "Country",  # constant "United States" in this extract
    "State",  # constant "California" in this extract
    "City",  # 1,129 distinct values - unusable without grouping
    "ZipCode",  # fine-grained location id - unusable without grouping
    "LatLong",  # redundant text duplicate of Latitude/Longitude
    "Latitude",  # geography, deferred to a future phase
    "Longitude",  # geography, deferred to a future phase
]

# Columns that must NEVER be used as model features because they leak
# information unavailable at prediction time, or because they are a
# duplicate encoding of the target itself.
LEAKAGE_COLUMNS: list[str] = [
    "ChurnValue",  # exact 0/1 duplicate of the Churn target
    "ChurnScore",  # IBM's own churn-model output - derived from the target
    "CLTV",  # derived business metric, correlated with churn by construction
    "Churn Reason",  # only populated for customers who have already churned
]

LEAKAGE_REASONS: dict[str, str] = {
    "ChurnValue": (
        "Exact numeric (0/1) duplicate of the Churn target column. Including "
        "it as a feature would let a model 'predict' churn by reading the "
        "answer directly."
    ),
    "ChurnScore": (
        "A precomputed churn-risk score produced by IBM's own internal "
        "churn model. It is an output derived from churn behavior, not a "
        "raw customer attribute, and correlates strongly with the target by "
        "construction - training on it would leak the target through a "
        "proxy."
    ),
    "CLTV": (
        "A modeled/derived customer-lifetime-value metric, not a raw "
        "attribute observed at signup. Like ChurnScore, it is an output of "
        "another analytical process and risks leaking target information."
    ),
    "Churn Reason": (
        "Only populated for customers who have already churned (5,174 of "
        "7,043 rows are blank for retained customers). A value in this "
        "column can only exist *after* the churn event, so it can never be "
        "known at prediction time."
    ),
}


def load_cleaned_data(path: Path = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load the Phase 1 cleaned dataset from disk."""
    logger.info("Loading cleaned dataset from %s", path)
    df = pd.read_csv(path)
    logger.info("Loaded %d rows, %d columns", *df.shape)
    return df


def drop_identifier_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop per-row identifier columns (e.g. CustomerID) that carry no
    predictive signal.
    """
    columns_to_drop = [c for c in IDENTIFIER_COLUMNS if c in df.columns]
    logger.info("Dropping identifier columns: %s", columns_to_drop)
    return df.drop(columns=columns_to_drop)


def drop_non_predictive_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop constant-valued and unused geography columns (see
    NON_PREDICTIVE_COLUMNS for the rationale behind each one).
    """
    columns_to_drop = [c for c in NON_PREDICTIVE_COLUMNS if c in df.columns]
    logger.info("Dropping non-predictive columns: %s", columns_to_drop)
    return df.drop(columns=columns_to_drop)


def drop_leakage_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns that would leak target information into the model.

    See LEAKAGE_REASONS for why each individual column is unsafe to use.
    """
    columns_to_drop = [c for c in LEAKAGE_COLUMNS if c in df.columns]
    logger.warning("Dropping leakage columns: %s", columns_to_drop)
    return df.drop(columns=columns_to_drop)


def separate_target(
    df: pd.DataFrame, target_column: str = TARGET_COLUMN
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into a feature matrix X and a binary target y.

    Args:
        df: DataFrame containing the target column.
        target_column: Name of the column holding the "Yes"/"No" churn label.

    Returns:
        A tuple of (X, y), where y is 0/1-encoded via TARGET_MAP and no
        longer present in X.

    Raises:
        ValueError: if any value in the target column is not in TARGET_MAP.
    """
    y = df[target_column].map(TARGET_MAP)
    if y.isnull().any():
        unmapped = df.loc[y.isnull(), target_column].unique().tolist()
        raise ValueError(
            f"Unrecognized values in target column '{target_column}': {unmapped}"
        )
    X = df.drop(columns=[target_column])
    logger.info("Separated target '%s' from %d feature columns", target_column, X.shape[1])
    return X, y.astype(int)


def identify_feature_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split feature columns into numeric and categorical groups by dtype.

    Used to decide which columns the ColumnTransformer in src/pipeline.py
    should scale versus one-hot encode.
    """
    numeric_features = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()
    return numeric_features, categorical_features


def validate_dataset(df: pd.DataFrame) -> dict:
    """Run data-quality checks required before splitting/fitting a pipeline.

    Checks: no missing values, no duplicate column names, no constant
    columns, and no leakage or identifier columns present.

    Returns:
        A small report dict on success.

    Raises:
        ValueError: if any check fails, with all failures listed together.
    """
    issues: list[str] = []

    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        issues.append(f"missing values found: {missing.to_dict()}")

    duplicate_names = df.columns[df.columns.duplicated()].tolist()
    if duplicate_names:
        issues.append(f"duplicate column names: {duplicate_names}")

    constant_columns = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    if constant_columns:
        issues.append(f"constant columns found: {constant_columns}")

    leaked = [c for c in LEAKAGE_COLUMNS if c in df.columns]
    if leaked:
        issues.append(f"leakage columns present: {leaked}")

    identifiers = [c for c in IDENTIFIER_COLUMNS if c in df.columns]
    if identifiers:
        issues.append(f"identifier columns present: {identifiers}")

    if issues:
        message = "Dataset validation failed - " + "; ".join(issues)
        logger.error(message)
        raise ValueError(message)

    logger.info("Dataset validation passed: %d rows, %d columns", *df.shape)
    return {"rows": len(df), "columns": len(df.columns), "checks_passed": True}


def save_preprocessing_artifacts(
    numeric_features: list[str],
    categorical_features: list[str],
    dropped_columns: list[str],
    path: Path = PREPROCESSING_ARTIFACTS_PATH,
) -> Path:
    """Persist the feature-type lists and drop decisions used to build the
    pipeline, so inference code can validate incoming data without
    re-deriving these lists from a live DataFrame.
    """
    artifacts = {
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "dropped_columns": dropped_columns,
        "target_column": TARGET_COLUMN,
        "target_map": TARGET_MAP,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)
    logger.info("Saved preprocessing artifacts to %s", path)
    return path
