"""Pydantic request/response models for the customer churn prediction API.

Field names and allowed categorical values mirror the raw customer schema
documented in ``reports/data_dictionary.md`` (post identifier/leakage-column
drop) - the same raw fields ``src.feature_engineering.engineer_features``
expects, so no column mapping is duplicated here.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
MultipleLinesValue = Literal["Yes", "No", "No phone service"]
InternetServiceValue = Literal["DSL", "Fiber optic", "No"]
AddOnValue = Literal["Yes", "No", "No internet service"]
ContractValue = Literal["Month-to-month", "One year", "Two year"]
PaymentMethodValue = Literal[
    "Bank transfer (automatic)",
    "Credit card (automatic)",
    "Electronic check",
    "Mailed check",
]


class CustomerFeatures(BaseModel):
    """Raw per-customer input required for a churn prediction."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "Gender": "Female",
                "SeniorCitizen": "No",
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 70.7,
                "TotalCharges": 848.4,
            }
        },
    )

    Gender: Literal["Male", "Female"]
    SeniorCitizen: YesNo
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=72, description="Months the customer has been with the company")
    PhoneService: YesNo
    MultipleLines: MultipleLinesValue
    InternetService: InternetServiceValue
    OnlineSecurity: AddOnValue
    OnlineBackup: AddOnValue
    DeviceProtection: AddOnValue
    TechSupport: AddOnValue
    StreamingTV: AddOnValue
    StreamingMovies: AddOnValue
    Contract: ContractValue
    PaperlessBilling: YesNo
    PaymentMethod: PaymentMethodValue
    MonthlyCharges: float = Field(ge=0, description="Current monthly bill amount")
    TotalCharges: float = Field(ge=0, description="Total amount billed to date")


class BatchPredictionRequest(BaseModel):
    """A batch of customer records to score in one request."""

    customers: list[CustomerFeatures] = Field(
        min_length=1, description="At least one customer is required"
    )


class PredictionResponse(BaseModel):
    """A single churn prediction result."""

    prediction: str = Field(description="Human-readable predicted class label")
    predicted_class: int = Field(description="0 = No Churn, 1 = Likely Churn")
    probability: float = Field(description="Predicted probability of churn (0-1)")
    confidence: str = Field(description="High/Medium/Low - distance from the 0.5 decision boundary")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "prediction": "Likely Churn",
                "predicted_class": 1,
                "probability": 0.91,
                "confidence": "High",
            }
        }
    )


class BatchPredictionResponse(BaseModel):
    """Prediction results for a batch request, in input order."""

    results: list[PredictionResponse]


class RootResponse(BaseModel):
    """Basic service information returned by the root endpoint."""

    message: str
    docs_url: str
    health_url: str


class HealthResponse(BaseModel):
    """Service health and artifact-loading status."""

    status: str
    model_loaded: bool
    preprocessor_loaded: bool


class ModelInfoResponse(BaseModel):
    """Metadata describing the currently loaded trained model."""

    algorithm: str
    train_date: str
    evaluation_metrics: dict[str, float]
    feature_count: int
    sklearn_version: str
    xgboost_version: str


class ErrorResponse(BaseModel):
    """Structured error payload returned on validation or server errors."""

    error: str
    detail: object = None
