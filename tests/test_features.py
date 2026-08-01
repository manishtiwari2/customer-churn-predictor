"""Tests for src/preprocessing.py and src/feature_engineering.py.

These are unit tests over small, in-memory DataFrames (not the full
dataset) so they run fast and pin down the exact behavior of each reusable
function, independent of the real cleaned_dataset.csv.
"""

import pandas as pd
import pytest

from src.feature_engineering import (
    add_auto_payment,
    add_average_monthly_spend,
    add_has_dependents,
    add_has_partner,
    add_is_long_term_customer,
    add_lifetime_value_approx,
    add_monthly_charge_per_tenure,
    add_paperless_and_electronic_check,
    add_security_services_count,
    add_streaming_services_count,
    add_support_services_count,
    add_tenure_group,
    engineer_features,
)
from src.preprocessing import (
    IDENTIFIER_COLUMNS,
    LEAKAGE_COLUMNS,
    NON_PREDICTIVE_COLUMNS,
    drop_identifier_columns,
    drop_leakage_columns,
    drop_non_predictive_columns,
    identify_feature_types,
    separate_target,
    validate_dataset,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "CustomerID": ["0001-AAA", "0002-BBB", "0003-CCC"],
            "Count": [1, 1, 1],
            "Country": ["United States"] * 3,
            "State": ["California"] * 3,
            "City": ["LA", "SF", "SD"],
            "ZipCode": [90001, 94101, 92101],
            "LatLong": ["1,1", "2,2", "3,3"],
            "Latitude": [1.0, 2.0, 3.0],
            "Longitude": [1.0, 2.0, 3.0],
            "tenure": [0, 12, 30],
            "MonthlyCharges": [50.0, 60.0, 70.0],
            "TotalCharges": [0.0, 720.0, 2100.0],
            "Partner": ["No", "Yes", "Yes"],
            "Dependents": ["No", "No", "Yes"],
            "PaperlessBilling": ["Yes", "No", "Yes"],
            "PaymentMethod": [
                "Electronic check",
                "Bank transfer (automatic)",
                "Mailed check",
            ],
            "OnlineSecurity": ["No", "Yes", "Yes"],
            "DeviceProtection": ["No", "No", "Yes"],
            "TechSupport": ["No", "Yes", "No"],
            "OnlineBackup": ["No", "Yes", "Yes"],
            "StreamingTV": ["No", "Yes", "Yes"],
            "StreamingMovies": ["No", "No", "Yes"],
            "ChurnValue": [1, 0, 0],
            "ChurnScore": [80, 20, 10],
            "CLTV": [3000, 4000, 5000],
            "Churn Reason": ["Competitor made better offer", None, None],
            "Churn": ["Yes", "No", "No"],
        }
    )


def test_drop_identifier_columns_removes_customer_id(sample_df):
    result = drop_identifier_columns(sample_df)
    for column in IDENTIFIER_COLUMNS:
        assert column not in result.columns


def test_drop_non_predictive_columns_removes_constant_and_geo_columns(sample_df):
    result = drop_non_predictive_columns(sample_df)
    for column in NON_PREDICTIVE_COLUMNS:
        assert column not in result.columns


def test_drop_leakage_columns_removes_all_leakage_columns(sample_df):
    result = drop_leakage_columns(sample_df)
    for column in LEAKAGE_COLUMNS:
        assert column not in result.columns


def test_separate_target_encodes_yes_no_to_1_0(sample_df):
    X, y = separate_target(sample_df)
    assert "Churn" not in X.columns
    assert y.tolist() == [1, 0, 0]


def test_separate_target_raises_on_unrecognized_value(sample_df):
    sample_df.loc[0, "Churn"] = "Maybe"
    with pytest.raises(ValueError):
        separate_target(sample_df)


def test_identify_feature_types_splits_numeric_and_categorical(sample_df):
    X, _ = separate_target(sample_df)
    numeric_features, categorical_features = identify_feature_types(X)
    assert "tenure" in numeric_features
    assert "MonthlyCharges" in numeric_features
    assert "PaymentMethod" in categorical_features
    assert "PaymentMethod" not in numeric_features


def test_validate_dataset_passes_on_clean_data(sample_df):
    df = drop_identifier_columns(sample_df)
    df = drop_non_predictive_columns(df)
    df = drop_leakage_columns(df)
    report = validate_dataset(df)
    assert report["checks_passed"] is True


def test_validate_dataset_raises_on_leakage_column_present(sample_df):
    df = drop_identifier_columns(sample_df)
    df = drop_non_predictive_columns(df)
    with pytest.raises(ValueError, match="leakage"):
        validate_dataset(df)


def test_validate_dataset_raises_on_missing_values(sample_df):
    df = drop_identifier_columns(sample_df)
    df = drop_non_predictive_columns(df)
    df = drop_leakage_columns(df)
    df.loc[0, "MonthlyCharges"] = None
    with pytest.raises(ValueError, match="missing"):
        validate_dataset(df)


def test_average_monthly_spend_falls_back_for_zero_tenure(sample_df):
    result = add_average_monthly_spend(sample_df)
    # Row 0 has tenure == 0, so AverageMonthlySpend should fall back to
    # MonthlyCharges rather than dividing by zero.
    assert result.loc[0, "AverageMonthlySpend"] == sample_df.loc[0, "MonthlyCharges"]
    # Row 1: TotalCharges / tenure = 720 / 12 = 60.
    assert result.loc[1, "AverageMonthlySpend"] == pytest.approx(60.0)
    assert result["AverageMonthlySpend"].dtype.kind == "f"


def test_tenure_group_buckets_are_not_categorical_dtype(sample_df):
    result = add_tenure_group(sample_df)
    # Must not be pandas' "category" dtype - see the comment in
    # add_tenure_group for why (OneHotEncoder cannot introspect it).
    assert not isinstance(result["TenureGroup"].dtype, pd.CategoricalDtype)
    assert result.loc[0, "TenureGroup"] == "New (0-12mo)"
    assert result.loc[2, "TenureGroup"] == "Loyal (25-48mo)"


def test_is_long_term_customer_threshold(sample_df):
    result = add_is_long_term_customer(sample_df)
    assert result["IsLongTermCustomer"].tolist() == [0, 0, 1]


def test_auto_payment_flags_automatic_methods_only(sample_df):
    result = add_auto_payment(sample_df)
    assert result["AutoPayment"].tolist() == [0, 1, 0]


def test_streaming_support_security_counts(sample_df):
    result = add_streaming_services_count(sample_df)
    result = add_support_services_count(result)
    result = add_security_services_count(result)
    assert result["StreamingServicesCount"].tolist() == [0, 1, 2]
    assert result["SupportServicesCount"].tolist() == [0, 2, 1]
    assert result["SecurityServicesCount"].tolist() == [0, 1, 2]


def test_has_dependents_and_has_partner_are_binary(sample_df):
    result = add_has_dependents(sample_df)
    result = add_has_partner(result)
    assert result["HasDependents"].tolist() == [0, 0, 1]
    assert result["HasPartner"].tolist() == [0, 1, 1]


def test_paperless_and_electronic_check_interaction(sample_df):
    result = add_paperless_and_electronic_check(sample_df)
    # Only row 0 is both PaperlessBilling == Yes and PaymentMethod == Electronic check.
    assert result["PaperlessAndElectronicCheck"].tolist() == [1, 0, 0]


def test_monthly_charge_per_tenure_avoids_divide_by_zero(sample_df):
    result = add_monthly_charge_per_tenure(sample_df)
    assert result.loc[0, "MonthlyChargePerTenure"] == pytest.approx(50.0 / 1)


def test_lifetime_value_approx_projects_forward(sample_df):
    result = add_lifetime_value_approx(sample_df)
    assert result.loc[1, "LifetimeValueApprox"] == pytest.approx(60.0 * (12 + 12))


def test_engineer_features_adds_all_expected_columns(sample_df):
    result = engineer_features(sample_df)
    expected_new_columns = {
        "AverageMonthlySpend",
        "TenureGroup",
        "IsLongTermCustomer",
        "AutoPayment",
        "StreamingServicesCount",
        "SupportServicesCount",
        "SecurityServicesCount",
        "HasDependents",
        "HasPartner",
        "PaperlessAndElectronicCheck",
        "MonthlyChargePerTenure",
        "LifetimeValueApprox",
    }
    assert expected_new_columns.issubset(result.columns)
    # Only the newly engineered columns are asserted null-free here - the
    # fixture's "Churn Reason" column is expected to contain nulls for
    # retained customers (see reports/data_dictionary.md).
    assert not result[list(expected_new_columns)].isnull().any().any()
