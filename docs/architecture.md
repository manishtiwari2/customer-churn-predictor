# Architecture

This document visualizes how data flows through the project, from the raw
dataset to a served prediction, and which module owns each stage.

## End-to-end pipeline

```mermaid
flowchart TD
    A["Dataset<br/>data/Telco_customer_churn.xlsx"] --> B["Preprocessing<br/>src/preprocessing.py"]
    B --> C["Feature Engineering<br/>src/feature_engineering.py"]
    C --> D["Training<br/>src/train.py"]
    D --> E["Saved Pipeline<br/>models/preprocessor.pkl, models/best_model.pkl"]
    E --> F["FastAPI<br/>api/app.py, api/routes.py"]
    F --> G["Client<br/>HTTP / JSON"]
```

- **Dataset** — the raw IBM Telco Customer Churn extract
  (`data/Telco_customer_churn.xlsx`), loaded by `src/data_loader.py`.
- **Preprocessing** (`src/preprocessing.py`) — drops identifier, non-predictive,
  and leakage columns; separates the target; validates the dataset. See
  [`reports/data_dictionary.md`](../reports/data_dictionary.md).
- **Feature Engineering** (`src/feature_engineering.py`) — adds 12
  business-driven features (e.g. `TenureGroup`, `AutoPayment`,
  `MonthlyChargePerTenure`). See
  [`reports/feature_engineering.md`](../reports/feature_engineering.md).
- **Training** (`src/train.py`) — fits five candidate models, tunes XGBoost,
  compares all candidates by ROC-AUC, and computes evaluation plots + SHAP
  explanations (`src/evaluate.py`, `src/explain.py`). See
  [`reports/model_evaluation.md`](../reports/model_evaluation.md).
- **Saved Pipeline** — the fitted `ColumnTransformer`
  (`models/preprocessor.pkl`) and the selected model (`models/best_model.pkl`)
  are serialized once, offline, and never refit inside the API.
- **FastAPI** (`api/`) — loads both artifacts once at startup and reuses
  `src/feature_engineering.engineer_features` unchanged to score incoming
  requests. See [`reports/model_card.md`](../reports/model_card.md).
- **Client** — any HTTP client (curl, PowerShell, `requests`, a browser
  hitting `/docs`). See [`api_examples.md`](api_examples.md).

## Request lifecycle (inside the API)

```mermaid
sequenceDiagram
    participant Client
    participant FastAPI as FastAPI (api/routes.py)
    participant Predict as src/predict.py
    participant Features as src/feature_engineering.py
    participant Pipeline as Preprocessor (cached)
    participant Model as Model (cached)

    Client->>FastAPI: POST /predict {customer JSON}
    FastAPI->>FastAPI: Validate against CustomerFeatures schema
    FastAPI->>Predict: predict_single(customer)
    Predict->>Features: engineer_features(df)
    Features-->>Predict: enriched DataFrame (+12 columns)
    Predict->>Pipeline: transform(enriched)
    Pipeline-->>Predict: scaled + one-hot encoded array
    Predict->>Model: predict_proba(X)
    Model-->>Predict: churn probability
    Predict-->>FastAPI: {prediction, probability, confidence}
    FastAPI-->>Client: 200 OK (JSON)
```

The model and preprocessor are loaded once during the FastAPI `lifespan`
startup hook (`api/app.py`) and cached at module level
(`src/predict.py:_model`, `_preprocessor`) — every subsequent request reuses
the already-deserialized objects instead of reading from disk again.

## Module ownership

| Layer | Module(s) | Responsibility |
|---|---|---|
| Config | `src/config.py` | Paths, env-driven settings (see `.env.example`) |
| Logging | `src/logger.py` | Shared logger factory |
| Data loading | `src/data_loader.py` | Raw Excel ingestion |
| EDA helpers | `src/utils.py` | Column renaming, figure saving, Cramer's V |
| Preprocessing | `src/preprocessing.py` | Column drops, target split, validation |
| Feature engineering | `src/feature_engineering.py` | 12 engineered features |
| Pipeline | `src/pipeline.py` | `ColumnTransformer` build/fit/save/load |
| Orchestration | `src/split_data.py` | Phase 2 end-to-end script |
| Training | `src/train.py` | Model training, tuning, comparison, persistence |
| Evaluation | `src/evaluate.py` | Metrics + plots |
| Explainability | `src/explain.py` | SHAP summary/bar plots |
| Inference | `src/predict.py` | Load artifacts, engineer + transform + predict |
| API | `api/app.py`, `api/routes.py`, `api/schemas.py` | HTTP layer only — no duplicated business logic |
