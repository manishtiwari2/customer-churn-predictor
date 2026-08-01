"""Business-driven feature engineering for the customer churn dataset.

Every feature added here has a documented business motivation and expected
direction of effect on churn - see reports/feature_engineering.md for the
full write-up. Functions are pure (they return a new DataFrame) and are
individually callable, so they can be reused by both the training pipeline
and the inference API.
"""

import numpy as np
import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)

# 24 months (a "Two year" contract) is the longest commitment offered, so it
# is a natural boundary between a short-term and a long-term customer.
LONG_TERM_TENURE_THRESHOLD_MONTHS = 24

# Bin edges (in months) and labels for TenureGroup. -1 as the first edge
# ensures a tenure of exactly 0 falls into the "New" bucket.
TENURE_GROUP_BINS = [-1, 12, 24, 48, 72]
TENURE_GROUP_LABELS = [
    "New (0-12mo)",
    "Established (13-24mo)",
    "Loyal (25-48mo)",
    "Veteran (49-72mo)",
]

# Number of additional months of billing assumed when projecting a forward
# lifetime value, roughly one more billing quarter-plus-some of "typical"
# continued tenure.
LTV_PROJECTION_MONTHS = 12

AUTOMATIC_PAYMENT_METHODS = ["Bank transfer (automatic)", "Credit card (automatic)"]

YES_NO_MAP: dict[str, int] = {"Yes": 1, "No": 0}

# The six Yes/No/"No internet service" add-on columns, partitioned into
# three business-meaningful pairs (see reports/feature_engineering.md).
SECURITY_ADDON_COLUMNS = ["OnlineSecurity", "DeviceProtection"]
SUPPORT_ADDON_COLUMNS = ["TechSupport", "OnlineBackup"]
STREAMING_ADDON_COLUMNS = ["StreamingTV", "StreamingMovies"]


def _count_yes(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Count how many of the given Yes/No columns equal 'Yes' for each row."""
    return sum((df[column] == "Yes").astype(int) for column in columns)


def add_average_monthly_spend(df: pd.DataFrame) -> pd.DataFrame:
    """AverageMonthlySpend = TotalCharges / tenure.

    Falls back to the current MonthlyCharges for brand-new customers
    (tenure == 0) to avoid a divide-by-zero, since their realized total is
    not yet a meaningful average. Expected to correlate negatively with
    churn, similar to tenure and TotalCharges.
    """
    df = df.copy()
    safe_tenure = df["tenure"].astype(float).replace(0, np.nan)
    df["AverageMonthlySpend"] = (df["TotalCharges"] / safe_tenure).fillna(
        df["MonthlyCharges"]
    )
    return df


def add_tenure_group(df: pd.DataFrame) -> pd.DataFrame:
    """TenureGroup buckets raw tenure months into four lifecycle stages.

    A categorical bucket lets a downstream one-hot-encoded model capture a
    non-linear tenure effect (e.g. a steep drop-off after the first year)
    that a single linear tenure coefficient could miss.
    """
    df = df.copy()
    # Cast away from pandas' "category" dtype to a plain string: downstream
    # OneHotEncoder (see src/pipeline.py) does not handle Categorical input.
    df["TenureGroup"] = pd.cut(
        df["tenure"], bins=TENURE_GROUP_BINS, labels=TENURE_GROUP_LABELS
    ).astype(str)
    return df


def add_is_long_term_customer(df: pd.DataFrame) -> pd.DataFrame:
    """IsLongTermCustomer = 1 if tenure >= 24 months, else 0.

    EDA found churn risk is heavily concentrated in a customer's first year;
    this flag gives the model an explicit, simple long-term/short-term split
    at the two-year contract boundary. Expected to correlate negatively with
    churn.
    """
    df = df.copy()
    df["IsLongTermCustomer"] = (
        df["tenure"] >= LONG_TERM_TENURE_THRESHOLD_MONTHS
    ).astype(int)
    return df


def add_auto_payment(df: pd.DataFrame) -> pd.DataFrame:
    """AutoPayment = 1 if PaymentMethod is bank transfer or credit card
    (automatic), else 0.

    EDA found manual payment methods (electronic/mailed check) associate
    with higher churn than automatic ones - being on autopay both signals
    lower payment friction and passively keeps a customer enrolled. Expected
    to correlate negatively with churn.
    """
    df = df.copy()
    df["AutoPayment"] = df["PaymentMethod"].isin(AUTOMATIC_PAYMENT_METHODS).astype(int)
    return df


def add_streaming_services_count(df: pd.DataFrame) -> pd.DataFrame:
    """StreamingServicesCount = number of entertainment add-ons subscribed
    (StreamingTV, StreamingMovies), range 0-2.

    A simple engagement proxy: customers who have bought into more optional
    entertainment add-ons are more invested in the service bundle. Expected
    direction is uncertain a priori (more add-ons could mean more engagement
    *or* a bigger bill to be price-sensitive about) so this is included for
    the model to weigh rather than asserted here.
    """
    df = df.copy()
    df["StreamingServicesCount"] = _count_yes(df, STREAMING_ADDON_COLUMNS)
    return df


def add_support_services_count(df: pd.DataFrame) -> pd.DataFrame:
    """SupportServicesCount = number of assistance add-ons subscribed
    (TechSupport, OnlineBackup), range 0-2.

    EDA found customers without tech support churn more; bundling it with
    OnlineBackup captures general "gets help when something goes wrong"
    coverage. Expected to correlate negatively with churn.
    """
    df = df.copy()
    df["SupportServicesCount"] = _count_yes(df, SUPPORT_ADDON_COLUMNS)
    return df


def add_security_services_count(df: pd.DataFrame) -> pd.DataFrame:
    """SecurityServicesCount = number of protective add-ons subscribed
    (OnlineSecurity, DeviceProtection), range 0-2.

    EDA found OnlineSecurity is one of the strongest categorical predictors
    of retention; pairing it with DeviceProtection captures a customer's
    overall "protected" posture. Expected to correlate negatively with
    churn.
    """
    df = df.copy()
    df["SecurityServicesCount"] = _count_yes(df, SECURITY_ADDON_COLUMNS)
    return df


def add_has_dependents(df: pd.DataFrame) -> pd.DataFrame:
    """HasDependents: 0/1 numeric encoding of the Dependents column.

    A plain numeric flag is easier to combine into interaction features (and
    to inspect directly) than the raw "Yes"/"No" text. EDA found customers
    without dependents churn somewhat more, so this is expected to
    correlate negatively with churn.
    """
    df = df.copy()
    df["HasDependents"] = df["Dependents"].map(YES_NO_MAP)
    return df


def add_has_partner(df: pd.DataFrame) -> pd.DataFrame:
    """HasPartner: 0/1 numeric encoding of the Partner column.

    Same rationale as HasDependents. EDA found customers without a partner
    churn somewhat more, so this is expected to correlate negatively with
    churn.
    """
    df = df.copy()
    df["HasPartner"] = df["Partner"].map(YES_NO_MAP)
    return df


def add_paperless_and_electronic_check(df: pd.DataFrame) -> pd.DataFrame:
    """PaperlessAndElectronicCheck = 1 if the customer uses paperless
    billing *and* pays by electronic check, else 0.

    EDA flagged electronic check as the highest-churn payment method; this
    interaction isolates the specific combination of a fully digital,
    non-automatic billing relationship, which carries more churn signal
    than either column alone. Expected to correlate positively with churn.
    """
    df = df.copy()
    df["PaperlessAndElectronicCheck"] = (
        (df["PaperlessBilling"] == "Yes") & (df["PaymentMethod"] == "Electronic check")
    ).astype(int)
    return df


def add_monthly_charge_per_tenure(df: pd.DataFrame) -> pd.DataFrame:
    """MonthlyChargePerTenure = MonthlyCharges / (tenure + 1).

    A high value flags customers paying a large bill relative to how long
    they've been around - i.e. new, expensive-plan customers who have not
    yet had time to see the value of the service. The "+1" avoids a
    divide-by-zero for tenure == 0 without needing a separate fallback.
    Expected to correlate positively with churn.
    """
    df = df.copy()
    df["MonthlyChargePerTenure"] = df["MonthlyCharges"] / (df["tenure"] + 1)
    return df


def add_lifetime_value_approx(df: pd.DataFrame) -> pd.DataFrame:
    """LifetimeValueApprox = MonthlyCharges * (tenure + LTV_PROJECTION_MONTHS).

    Unlike TotalCharges (a backward-looking realized total), this projects
    forward by assuming the current billing rate continues for
    LTV_PROJECTION_MONTHS more months - a simple proxy for "how much revenue
    is at stake if this customer churns now." Not asserted to correlate in
    either direction with churn; included as a business-value signal for the
    model to weigh.
    """
    df = df.copy()
    df["LifetimeValueApprox"] = df["MonthlyCharges"] * (
        df["tenure"] + LTV_PROJECTION_MONTHS
    )
    return df


FEATURE_ENGINEERING_STEPS = [
    add_average_monthly_spend,
    add_tenure_group,
    add_is_long_term_customer,
    add_auto_payment,
    add_streaming_services_count,
    add_support_services_count,
    add_security_services_count,
    add_has_dependents,
    add_has_partner,
    add_paperless_and_electronic_check,
    add_monthly_charge_per_tenure,
    add_lifetime_value_approx,
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply every engineered feature in sequence and return the enriched
    DataFrame. See reports/feature_engineering.md for the full rationale
    behind each one.
    """
    logger.info("Engineering %d new features", len(FEATURE_ENGINEERING_STEPS))
    for step in FEATURE_ENGINEERING_STEPS:
        df = step(df)
    return df
