"""API route definitions for the customer churn prediction service.

Request/response wiring and HTTP-level error translation only - all
inference logic is delegated to ``src/predict.py`` and no model or
preprocessing code is duplicated here.
"""

from fastapi import APIRouter, HTTPException

from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerFeatures,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    RootResponse,
)
from src.logger import get_logger
from src.predict import (
    load_model,
    load_model_metadata,
    load_preprocessor,
    predict_batch,
    predict_single,
)

logger = get_logger(__name__)

router = APIRouter()


@router.get("/", response_model=RootResponse, tags=["General"])
def read_root() -> RootResponse:
    """Basic service info and pointers to docs/health endpoints."""
    return RootResponse(
        message="Customer Churn Prediction API",
        docs_url="/docs",
        health_url="/health",
        app_url="/app",
    )


@router.get("/health", response_model=HealthResponse, tags=["General"])
def health_check() -> HealthResponse:
    """Report whether the model and preprocessing pipeline are loaded."""
    try:
        load_model()
        model_loaded = True
    except Exception:
        logger.error("Health check: model failed to load", exc_info=True)
        model_loaded = False

    try:
        load_preprocessor()
        preprocessor_loaded = True
    except Exception:
        logger.error("Health check: preprocessor failed to load", exc_info=True)
        preprocessor_loaded = False

    status = "ok" if (model_loaded and preprocessor_loaded) else "unhealthy"
    return HealthResponse(
        status=status, model_loaded=model_loaded, preprocessor_loaded=preprocessor_loaded
    )


@router.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_customer(customer: CustomerFeatures) -> PredictionResponse:
    """Predict churn for a single customer."""
    logger.info("Received /predict request")
    try:
        result = predict_single(customer.model_dump())
    except Exception as exc:
        logger.error("Prediction failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Prediction failed") from exc
    logger.info(
        "Prediction succeeded: %s (confidence=%s)", result["prediction"], result["confidence"]
    )
    return PredictionResponse(**result)


@router.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_customers_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predict churn for a batch of customers in one request."""
    logger.info("Received /predict/batch request for %d customers", len(payload.customers))
    try:
        records = [customer.model_dump() for customer in payload.customers]
        results = predict_batch(records)
    except Exception as exc:
        logger.error("Batch prediction failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Batch prediction failed") from exc
    logger.info("Batch prediction succeeded for %d customers", len(results))
    return BatchPredictionResponse(results=[PredictionResponse(**r) for r in results])


@router.get("/model-info", response_model=ModelInfoResponse, tags=["General"])
def model_info() -> ModelInfoResponse:
    """Return metadata describing the currently loaded trained model."""
    try:
        metadata = load_model_metadata()
    except FileNotFoundError as exc:
        logger.error("Model metadata file not found: %s", exc)
        raise HTTPException(status_code=500, detail="Model metadata unavailable") from exc
    return ModelInfoResponse(
        algorithm=metadata["algorithm"],
        train_date=metadata["train_date"],
        evaluation_metrics=metadata["evaluation_metrics"],
        feature_count=len(metadata["selected_features"]),
        sklearn_version=metadata["sklearn_version"],
        xgboost_version=metadata["xgboost_version"],
    )
