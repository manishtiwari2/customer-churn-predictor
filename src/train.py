"""Phase 3: model training, tuning, comparison, and persistence.

Reuses the Phase 2 train/test splits (``data/processed/train.csv`` /
``test.csv``) and the already-fitted preprocessing pipeline
(``models/preprocessor.pkl``) - no preprocessing logic is duplicated here.

Running this module end-to-end (``python -m src.train``) trains four
baseline models, tunes XGBoost, compares all candidates on the held-out test
set, and persists the best model plus its evaluation report, feature
importance plot, and SHAP explanations.
"""

import json
import platform
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    BEST_MODEL_PATH,
    FIGURES_DIR,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    RANDOM_STATE,
    SHAP_SAMPLE_SIZE,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from src.evaluate import (
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_precision_recall_curve,
    plot_roc_curve,
)
from src.explain import plot_shap_bar, plot_shap_summary
from src.logger import get_logger
from src.pipeline import get_feature_names, load_pipeline
from src.preprocessing import separate_target

logger = get_logger(__name__)

# XGBoost trains on all 5 CPU-bound folds sequentially by default; running
# folds in parallel keeps RandomizedSearchCV fast on this small (~5.6k row)
# dataset without needing GPU support.
N_JOBS = -1


def load_train_test_arrays() -> tuple[np.ndarray, pd.Series, np.ndarray, pd.Series, list[str]]:
    """Load the Phase 2 train/test splits and apply the fitted preprocessor.

    Returns:
        A tuple (X_train, y_train, X_test, y_test, feature_names).
    """
    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    X_train_raw, y_train = separate_target(train_df)
    X_test_raw, y_test = separate_target(test_df)

    pipeline = load_pipeline()
    X_train = pipeline.transform(X_train_raw)
    X_test = pipeline.transform(X_test_raw)
    feature_names = get_feature_names(pipeline)

    logger.info(
        "Loaded %d train rows, %d test rows, %d features",
        X_train.shape[0],
        X_test.shape[0],
        len(feature_names),
    )
    return X_train, y_train, X_test, y_test, feature_names


def train_logistic_regression(X_train: np.ndarray, y_train: pd.Series) -> LogisticRegression:
    """Train a logistic regression baseline.

    ``class_weight="balanced"`` compensates for the ~73.5% / 26.5% churn
    class imbalance found in Phase 1 EDA without resampling the data.
    """
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    logger.info("Trained LogisticRegression")
    return model


def train_decision_tree(X_train: np.ndarray, y_train: pd.Series) -> DecisionTreeClassifier:
    """Train a decision tree baseline.

    Depth and leaf-size are capped to keep the tree from memorizing
    individual training rows on this ~5.6k row dataset.
    """
    model = DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    logger.info("Trained DecisionTreeClassifier")
    return model


def train_random_forest(X_train: np.ndarray, y_train: pd.Series) -> RandomForestClassifier:
    """Train a random forest baseline.

    A moderate tree count with capped depth and a minimum leaf size trades a
    little variance reduction for resistance to overfitting on individual
    trees.
    """
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )
    model.fit(X_train, y_train)
    logger.info("Trained RandomForestClassifier")
    return model


def train_xgboost(X_train: np.ndarray, y_train: pd.Series) -> XGBClassifier:
    """Train an XGBoost baseline with untuned, conservative defaults.

    Subsampling rows/columns per tree and a moderate learning rate guard
    against overfitting before any hyperparameter search is run (see
    ``tune_xgboost``).
    """
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )
    model.fit(X_train, y_train)
    logger.info("Trained XGBClassifier (baseline)")
    return model


def tune_xgboost(X_train: np.ndarray, y_train: pd.Series) -> XGBClassifier:
    """Tune XGBoost via 5-fold RandomizedSearchCV, optimizing ROC-AUC.

    Only XGBoost is tuned (per project scope) since it is the strongest
    baseline candidate for gradient-boosted trees on tabular data. The
    search space and iteration count are kept small deliberately so the
    search finishes in a few minutes on this dataset's size.
    """
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    base_model = XGBClassifier(
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )

    param_distributions = {
        "n_estimators": randint(100, 400),
        "max_depth": randint(3, 7),
        "learning_rate": uniform(0.01, 0.19),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.6, 0.4),
        "min_child_weight": randint(1, 6),
        "gamma": uniform(0.0, 0.3),
    }

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=25,
        scoring="roc_auc",
        cv=5,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        refit=True,
    )
    search.fit(X_train, y_train)
    logger.info(
        "Tuned XGBoost: best CV ROC-AUC=%.4f, params=%s",
        search.best_score_,
        search.best_params_,
    )
    return search.best_estimator_


def compare_models(
    models: dict[str, object], X_test: np.ndarray, y_test: pd.Series
) -> pd.DataFrame:
    """Evaluate each fitted model on the test set and return a comparison table."""
    rows = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics = compute_classification_metrics(y_test, y_pred, y_proba)
        rows.append({"model": name, **metrics})
    comparison = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    logger.info("Model comparison:\n%s", comparison.to_string(index=False))
    return comparison


def save_comparison(comparison: pd.DataFrame, path=MODEL_COMPARISON_PATH) -> None:
    """Write the model comparison table to reports/model_comparison.csv."""
    path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(path, index=False)
    logger.info("Saved model comparison to %s", path)


def save_best_model(model: object, path=BEST_MODEL_PATH) -> None:
    """Serialize the selected best model to models/best_model.pkl."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Saved best model to %s", path)


def save_model_metadata(
    model_name: str,
    model: object,
    metrics: dict,
    feature_names: list[str],
    path=MODEL_METADATA_PATH,
) -> None:
    """Persist metadata describing the selected best model for reproducibility."""
    metadata = {
        "algorithm": model_name,
        "parameters": {
            k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
            for k, v in model.get_params().items()
        },
        "train_date": datetime.now(UTC).isoformat(),
        "evaluation_metrics": metrics,
        "selected_features": feature_names,
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
        "python_version": platform.python_version(),
        "random_state": RANDOM_STATE,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved model metadata to %s", path)


def main() -> None:
    """Run the full Phase 3 training, tuning, comparison, and persistence pipeline."""
    X_train, y_train, X_test, y_test, feature_names = load_train_test_arrays()

    models = {
        "LogisticRegression": train_logistic_regression(X_train, y_train),
        "DecisionTree": train_decision_tree(X_train, y_train),
        "RandomForest": train_random_forest(X_train, y_train),
        "XGBoost": train_xgboost(X_train, y_train),
        "XGBoost (tuned)": tune_xgboost(X_train, y_train),
    }

    comparison = compare_models(models, X_test, y_test)
    save_comparison(comparison)

    # ROC-AUC is threshold-independent and robust to the ~73.5%/26.5% class
    # imbalance identified in Phase 1 EDA, unlike accuracy which a
    # majority-class-only model can inflate. It is therefore the selection
    # criterion, per project scope.
    best_model_name = comparison.iloc[0]["model"]
    best_model = models[best_model_name]
    best_metrics = comparison.iloc[0].drop("model").to_dict()
    logger.info("Selected best model: %s (ROC-AUC=%.4f)", best_model_name, best_metrics["roc_auc"])

    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    plot_confusion_matrix(y_test, y_pred, best_model_name, FIGURES_DIR / "confusion_matrix.png")
    plot_roc_curve(y_test, y_proba, best_model_name, FIGURES_DIR / "roc_curve.png")
    plot_precision_recall_curve(
        y_test, y_proba, best_model_name, FIGURES_DIR / "precision_recall_curve.png"
    )

    # Feature importance and SHAP are computed on the tuned XGBoost model
    # specifically (Tasks 5-6 of this phase), regardless of which model wins
    # the ROC-AUC comparison, since XGBoost is the model this phase tunes.
    tuned_xgb = models["XGBoost (tuned)"]
    plot_feature_importance(
        tuned_xgb, feature_names, FIGURES_DIR / "xgboost_feature_importance.png"
    )

    shap_sample_size = min(SHAP_SAMPLE_SIZE, X_test.shape[0])
    rng = np.random.RandomState(RANDOM_STATE)
    sample_idx = rng.choice(X_test.shape[0], size=shap_sample_size, replace=False)
    X_shap_sample = X_test[sample_idx]

    plot_shap_summary(tuned_xgb, X_shap_sample, feature_names, FIGURES_DIR / "shap_summary.png")
    plot_shap_bar(tuned_xgb, X_shap_sample, feature_names, FIGURES_DIR / "shap_bar.png")

    save_best_model(best_model)
    save_model_metadata(best_model_name, best_model, best_metrics, feature_names)

    logger.info("Phase 3 model training and evaluation complete.")


if __name__ == "__main__":
    main()
