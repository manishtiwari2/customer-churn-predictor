"""Reusable evaluation utilities for the customer churn models.

Metric and plotting functions here are shared by the Phase 3 training
pipeline (``src/train.py``) and the model-training notebook, so a model's
evaluation is computed identically whether it runs as a script or inline in
a notebook cell.
"""

import sys
from pathlib import Path

import matplotlib

# Force a non-interactive backend for plain script runs, where the default
# TkAgg backend can be unusable (e.g. no Tcl/Tk install). Skip this when
# running inside a Jupyter kernel so the notebook's own inline backend
# (set via `%matplotlib inline`) is left in place for on-screen display.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import FIGURES_DIR
from src.logger import get_logger

logger = get_logger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
) -> dict[str, float]:
    """Compute accuracy, precision, recall, F1, and ROC-AUC as a flat dict."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }
    logger.info("Computed classification metrics: %s", metrics)
    return metrics


def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return the 2x2 confusion matrix as a numpy array."""
    return confusion_matrix(y_true, y_pred)


def get_classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return sklearn's per-class precision/recall/F1 report as a dict."""
    return classification_report(y_true, y_pred, output_dict=True, zero_division=0)


def _save_current_figure(save_path: Path | None) -> Path | None:
    if save_path is None:
        return None
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    logger.info("Saved figure to %s", save_path)
    return save_path


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_path: Path | None = FIGURES_DIR / "confusion_matrix.png",
) -> Path | None:
    """Plot and optionally save a confusion matrix for a fitted model's predictions."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(
        confusion_matrix=get_confusion_matrix(y_true, y_pred),
        display_labels=["No Churn", "Churn"],
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {model_name}")
    fig.tight_layout()
    return _save_current_figure(save_path)


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str,
    save_path: Path | None = FIGURES_DIR / "roc_curve.png",
) -> Path | None:
    """Plot and optionally save an ROC curve for a fitted model's probabilities."""
    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(y_true, y_proba, name=model_name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_title(f"ROC Curve - {model_name}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _save_current_figure(save_path)


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str,
    save_path: Path | None = FIGURES_DIR / "precision_recall_curve.png",
) -> Path | None:
    """Plot and optionally save a Precision-Recall curve for a fitted model."""
    fig, ax = plt.subplots(figsize=(5, 5))
    PrecisionRecallDisplay.from_predictions(y_true, y_proba, name=model_name, ax=ax)
    ax.set_title(f"Precision-Recall Curve - {model_name}")
    fig.tight_layout()
    return _save_current_figure(save_path)


def plot_feature_importance(
    model,
    feature_names: list[str],
    save_path: Path | None = FIGURES_DIR / "feature_importance.png",
    top_n: int = 20,
) -> Path | None:
    """Plot and optionally save the top-N feature importances of a tree model.

    Expects any estimator exposing ``feature_importances_`` (XGBoost,
    RandomForest, DecisionTree).
    """
    importances = pd.Series(model.feature_importances_, index=feature_names)
    top_importances = importances.sort_values(ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.3)))
    top_importances.sort_values().plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {len(top_importances)} Feature Importances")
    fig.tight_layout()
    return _save_current_figure(save_path)
