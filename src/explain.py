"""SHAP explainability for the tuned XGBoost churn model.

Uses ``shap.TreeExplainer``, which computes exact Shapley values directly
from the tree structure (no per-row model re-evaluation needed), so a
summary/bar plot over a few hundred sampled rows is cheap even though SHAP
values are computed per row under the hood.
"""

import sys
from pathlib import Path

import matplotlib

# See src/evaluate.py for why this is skipped under a Jupyter kernel.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap

from src.config import FIGURES_DIR
from src.logger import get_logger

logger = get_logger(__name__)


def compute_shap_values(model, X_sample: np.ndarray) -> np.ndarray:
    """Compute SHAP values for a sample of rows using a tree explainer."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    logger.info("Computed SHAP values for %d sampled rows", X_sample.shape[0])
    return shap_values


def plot_shap_summary(
    model,
    X_sample: np.ndarray,
    feature_names: list[str],
    save_path: Path = FIGURES_DIR / "shap_summary.png",
) -> Path:
    """Plot and save a SHAP beeswarm summary plot (feature impact and direction)."""
    shap_values = compute_shap_values(model, X_sample)

    fig = plt.figure(figsize=(9, 7))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
    fig = plt.gcf()
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    logger.info("Saved SHAP summary plot to %s", save_path)
    return save_path


def plot_shap_bar(
    model,
    X_sample: np.ndarray,
    feature_names: list[str],
    save_path: Path = FIGURES_DIR / "shap_bar.png",
) -> Path:
    """Plot and save a SHAP mean(|value|) bar plot (global feature ranking)."""
    shap_values = compute_shap_values(model, X_sample)

    fig = plt.figure(figsize=(9, 7))
    shap.summary_plot(
        shap_values, X_sample, feature_names=feature_names, plot_type="bar", show=False
    )
    fig = plt.gcf()
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    logger.info("Saved SHAP bar plot to %s", save_path)
    return save_path
