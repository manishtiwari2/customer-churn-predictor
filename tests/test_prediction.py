"""Tests for src/predict.py.

Confidence-labeling and result-shaping helpers are tested directly with
hand-picked probabilities; predict_single/predict_batch/load_model_metadata
are exercised against the real artifacts in models/ (like test_api.py) since
they are thin orchestration over the fitted pipeline, not something to mock.
"""

import pytest

from src.predict import (
    _build_result,
    _confidence_label,
    load_model_metadata,
    predict_batch,
    predict_single,
)


@pytest.fixture
def valid_customer() -> dict:
    return {
        "Gender": "Male",
        "SeniorCitizen": "No",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": 53.85,
        "TotalCharges": 108.15,
    }


@pytest.mark.parametrize(
    "probability,expected",
    [
        (0.95, "High"),
        (0.05, "High"),
        (0.75, "High"),
        (0.65, "Medium"),
        (0.35, "Medium"),
        (0.55, "Low"),
        (0.5, "Low"),
    ],
)
def test_confidence_label_buckets_by_distance_from_decision_boundary(probability, expected):
    assert _confidence_label(probability) == expected


def test_build_result_predicts_churn_class_at_or_above_half():
    result = _build_result(0.5)
    assert result["predicted_class"] == 1
    assert result["prediction"] == "Likely Churn"


def test_build_result_predicts_no_churn_class_below_half():
    result = _build_result(0.4999)
    assert result["predicted_class"] == 0
    assert result["prediction"] == "No Churn"


def test_build_result_rounds_probability_to_four_decimals():
    result = _build_result(1 / 3)
    assert result["probability"] == pytest.approx(0.3333)


def test_load_model_metadata_returns_expected_keys():
    metadata = load_model_metadata()
    assert "algorithm" in metadata
    assert "evaluation_metrics" in metadata
    assert "selected_features" in metadata
    assert "roc_auc" in metadata["evaluation_metrics"]


def test_predict_single_returns_expected_response_shape(valid_customer):
    result = predict_single(valid_customer)

    assert result["prediction"] in {"Likely Churn", "No Churn"}
    assert result["predicted_class"] in {0, 1}
    assert 0.0 <= result["probability"] <= 1.0
    assert result["confidence"] in {"High", "Medium", "Low"}


def test_predict_batch_returns_one_result_per_customer(valid_customer):
    other_customer = dict(valid_customer, Contract="Two year", tenure=60, MonthlyCharges=20.0)

    results = predict_batch([valid_customer, other_customer])

    assert len(results) == 2
    for result in results:
        assert result["prediction"] in {"Likely Churn", "No Churn"}
