# Phase 4 production image: serves churn predictions from the artifacts
# already trained offline (models/best_model.pkl, models/preprocessor.pkl).
# No training, EDA, or notebook code is included in this image.
FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Dependencies first so this layer is cached across code-only changes.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Only the code and artifacts the API actually needs at runtime.
COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/
COPY frontend/ ./frontend/

EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
