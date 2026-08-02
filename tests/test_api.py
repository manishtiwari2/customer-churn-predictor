"""Tests for the Phase 4 FastAPI inference service (api/app.py).

Uses FastAPI's TestClient against the real trained artifacts in models/
(best_model.pkl, preprocessor.pkl) rather than mocking src.predict, so these
tests exercise the full request -> feature engineering -> preprocessing ->
model -> response path exactly as it runs in production.
"""

import pytest
from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)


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


def test_root_returns_service_info():
    response = client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["message"] == "Customer Churn Prediction API"
    assert body["docs_url"] == "/docs"
    assert body["app_url"] == "/app"


def test_app_serves_frontend_html():
    response = client.get("/app")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Customer Churn Predictor" in response.text


def test_static_assets_are_served():
    response = client.get("/static/styles.css")
    assert response.status_code == 200

    response = client.get("/static/app.js")
    assert response.status_code == 200


def test_health_reports_artifacts_loaded():
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["preprocessor_loaded"] is True


def test_model_info_returns_metadata():
    response = client.get("/model-info")

    assert response.status_code == 200
    body = response.json()
    assert body["algorithm"]
    assert "roc_auc" in body["evaluation_metrics"]
    assert body["feature_count"] > 0


def test_swagger_docs_available():
    response = client.get("/docs")
    assert response.status_code == 200

    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    assert "/predict" in openapi.json()["paths"]


def test_predict_returns_expected_response_shape(valid_customer):
    response = client.post("/predict", json=valid_customer)

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in {"Likely Churn", "No Churn"}
    assert body["predicted_class"] in {0, 1}
    assert 0.0 <= body["probability"] <= 1.0
    assert body["confidence"] in {"High", "Medium", "Low"}


def test_predict_batch_returns_one_result_per_customer(valid_customer):
    other_customer = dict(valid_customer, Contract="Two year", tenure=60, MonthlyCharges=20.0)

    response = client.post("/predict/batch", json={"customers": [valid_customer, other_customer]})

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 2
    for result in results:
        assert result["prediction"] in {"Likely Churn", "No Churn"}


def test_predict_rejects_missing_required_field(valid_customer):
    incomplete = dict(valid_customer)
    del incomplete["tenure"]

    response = client.post("/predict", json=incomplete)

    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "Validation failed"
    assert any(err["loc"][-1] == "tenure" for err in body["detail"])


def test_predict_rejects_invalid_categorical_value(valid_customer):
    invalid = dict(valid_customer, Gender="Other")

    response = client.post("/predict", json=invalid)

    assert response.status_code == 422
    body = response.json()
    assert any(err["loc"][-1] == "Gender" for err in body["detail"])


def test_predict_rejects_wrong_data_type(valid_customer):
    invalid = dict(valid_customer, tenure="not-a-number")

    response = client.post("/predict", json=invalid)

    assert response.status_code == 422


def test_predict_rejects_empty_request_body():
    response = client.post("/predict", json={})

    assert response.status_code == 422
    body = response.json()
    assert len(body["detail"]) > 0


def test_predict_batch_rejects_empty_customer_list():
    response = client.post("/predict/batch", json={"customers": []})

    assert response.status_code == 422


def test_predict_batch_rejects_missing_customers_key():
    response = client.post("/predict/batch", json={})

    assert response.status_code == 422
