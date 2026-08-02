"""FastAPI application entrypoint for the customer churn prediction service.

Wires together the router defined in ``api/routes.py``. All inference logic
lives in ``src/predict.py`` and preprocessing/feature-engineering logic lives
in ``src/``; no business logic is duplicated here.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.routes import router
from src.config import FRONTEND_DIR
from src.logger import get_logger
from src.predict import load_model, load_preprocessor

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Customer Churn Prediction API")
    load_model()
    load_preprocessor()
    logger.info("Model and preprocessing pipeline loaded - ready to serve requests")
    yield
    logger.info("Shutting down Customer Churn Prediction API")


app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "Serves churn predictions from the trained Phase 3 model "
        "(see reports/model_card.md for full model documentation)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR / "static")), name="static")


@app.get("/app", include_in_schema=False)
def serve_frontend() -> FileResponse:
    """Serve the demo web UI (frontend/index.html) that calls /predict."""
    return FileResponse(FRONTEND_DIR / "index.html")


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return a structured 422 response for invalid/missing/malformed input."""
    logger.warning("Validation error on %s: %s", request.url.path, exc.errors())
    return JSONResponse(
        status_code=422,
        content={"error": "Validation failed", "detail": exc.errors()},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler so an unexpected error returns structured JSON, not a raw trace."""
    logger.error("Unhandled error on %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )
