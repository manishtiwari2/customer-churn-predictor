"""Phase 2 orchestration: clean -> engineer features -> validate -> split ->
fit and save the preprocessing pipeline.

Running this module end-to-end (``python -m src.split_data``) takes the
Phase 1 cleaned dataset and produces:

- ``data/processed/train.csv`` / ``data/processed/test.csv``
- ``models/preprocessor.pkl`` (fit on the training split only)
- ``models/preprocessing_artifacts.json``

The train/test split happens *before* fitting the ColumnTransformer so that
scaling statistics and one-hot categories are learned only from the
training data, never from the test set.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, TEST_DATA_PATH, TEST_SIZE, TRAIN_DATA_PATH
from src.feature_engineering import engineer_features
from src.logger import get_logger
from src.pipeline import build_preprocessing_pipeline, save_pipeline
from src.preprocessing import (
    IDENTIFIER_COLUMNS,
    LEAKAGE_COLUMNS,
    NON_PREDICTIVE_COLUMNS,
    TARGET_COLUMN,
    drop_identifier_columns,
    drop_leakage_columns,
    drop_non_predictive_columns,
    identify_feature_types,
    load_cleaned_data,
    save_preprocessing_artifacts,
    separate_target,
    validate_dataset,
)

logger = get_logger(__name__)


def split_train_test(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split on the target column.

    Stratifying keeps the ~73.5% / 26.5% Churn class balance identified in
    Phase 1 EDA consistent between the train and test splits.
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_column],
    )
    logger.info(
        "Split dataset into %d train rows and %d test rows", len(train_df), len(test_df)
    )
    return train_df, test_df


def save_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_path: Path = TRAIN_DATA_PATH,
    test_path: Path = TEST_DATA_PATH,
) -> None:
    """Write the train/test splits to data/processed/."""
    train_path.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    logger.info("Saved train split to %s, test split to %s", train_path, test_path)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the full drop + feature-engineering pipeline to a raw cleaned
    DataFrame, leaving the target column intact and un-encoded.
    """
    df = drop_identifier_columns(df)
    df = drop_non_predictive_columns(df)
    df = drop_leakage_columns(df)
    df = engineer_features(df)
    return df


def main() -> None:
    """Run the full Phase 2 data-preparation pipeline end-to-end."""
    df = load_cleaned_data()
    df = prepare_features(df)
    validate_dataset(df)

    train_df, test_df = split_train_test(df)
    save_splits(train_df, test_df)

    X_train, _ = separate_target(train_df)
    numeric_features, categorical_features = identify_feature_types(X_train)

    pipeline = build_preprocessing_pipeline(numeric_features, categorical_features)
    pipeline.fit(X_train)
    save_pipeline(pipeline)

    dropped_columns = IDENTIFIER_COLUMNS + NON_PREDICTIVE_COLUMNS + LEAKAGE_COLUMNS
    save_preprocessing_artifacts(numeric_features, categorical_features, dropped_columns)

    logger.info("Phase 2 data preparation complete.")


if __name__ == "__main__":
    main()
