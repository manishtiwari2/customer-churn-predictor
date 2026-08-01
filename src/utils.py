"""Small, reusable helper functions shared across the EDA notebook."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import chi2_contingency

from src.config import FIGURES_DIR

# Maps the raw, spaced-out Excel column names to clean, code-friendly names.
COLUMN_RENAME_MAP: dict[str, str] = {
    "Senior Citizen": "SeniorCitizen",
    "Tenure Months": "tenure",
    "Phone Service": "PhoneService",
    "Multiple Lines": "MultipleLines",
    "Internet Service": "InternetService",
    "Online Security": "OnlineSecurity",
    "Online Backup": "OnlineBackup",
    "Device Protection": "DeviceProtection",
    "Tech Support": "TechSupport",
    "Streaming TV": "StreamingTV",
    "Streaming Movies": "StreamingMovies",
    "Paperless Billing": "PaperlessBilling",
    "Payment Method": "PaymentMethod",
    "Monthly Charges": "MonthlyCharges",
    "Total Charges": "TotalCharges",
    "Churn Label": "Churn",
    "Churn Value": "ChurnValue",
    "Churn Score": "ChurnScore",
    "Zip Code": "ZipCode",
    "Lat Long": "LatLong",
}


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Rename spaced raw column names to clean, code-friendly names.

    This only renames columns. It does not drop, encode, or transform any data.
    """
    return df.rename(columns=COLUMN_RENAME_MAP)


def save_figure(fig: plt.Figure, filename: str) -> Path:
    """Save a matplotlib figure into reports/figures/ and return its path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = FIGURES_DIR / filename
    fig.savefig(output_path, bbox_inches="tight", dpi=150)
    return output_path


def cramers_v(column_a: pd.Series, column_b: pd.Series) -> float:
    """Compute Cramer's V, a measure of association between two categorical columns.

    Cramer's V ranges from 0 (no association) to 1 (perfect association),
    which makes it comparable across different pairs of categorical columns.
    """
    contingency_table = pd.crosstab(column_a, column_b)
    chi2_stat = chi2_contingency(contingency_table)[0]
    n_observations = contingency_table.sum().sum()
    min_dimension = min(contingency_table.shape) - 1
    return float((chi2_stat / (n_observations * min_dimension)) ** 0.5)
