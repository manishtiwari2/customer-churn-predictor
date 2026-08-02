# Customer Churn Predictor

An end-to-end machine learning project that predicts telecom customer churn:
exploratory data analysis → feature engineering → model training/evaluation →
a production FastAPI inference service, built in four phases on the IBM
Telco Customer Churn dataset.

The trained model reaches **0.855 ROC-AUC** / **0.81 recall** on a held-out
test set. See [`reports/model_card.md`](reports/model_card.md) for the full
model documentation (intended use, limitations, fairness, monitoring).

## Architecture

```
Raw Excel data
      │
      ▼
Phase 1 - EDA (notebooks/01_eda.ipynb, reports/eda_summary.md)
      │
      ▼
Phase 2 - Preprocessing & Feature Engineering
  src/preprocessing.py, src/feature_engineering.py, src/pipeline.py, src/split_data.py
      │  → data/processed/{train,test}.csv
      │  → models/preprocessor.pkl, models/preprocessing_artifacts.json
      ▼
Phase 3 - Model Training & Evaluation
  src/train.py, src/evaluate.py, src/explain.py
      │  → models/best_model.pkl, models/model_metadata.json
      │  → reports/model_comparison.csv, reports/figures/*.png
      ▼
Phase 4 - Production API  (this phase)
  src/predict.py  →  api/schemas.py, api/routes.py, api/app.py
      │
      ▼
   FastAPI service (Docker/uvicorn) - GET/POST JSON over HTTP
```

The API loads the two artifacts produced by Phases 2-3
(`models/preprocessor.pkl`, `models/best_model.pkl`) and reuses the exact
same feature-engineering functions used at training time
(`src/feature_engineering.py`) — no preprocessing, training, or notebook
logic is duplicated in `api/`.

## Folder Structure

```
customer-churn-predictor/
├── api/                    # Phase 4: FastAPI service
│   ├── app.py               #   app instance, lifespan startup, error handlers
│   ├── routes.py            #   endpoint definitions
│   └── schemas.py           #   Pydantic request/response models
├── src/                     # Reusable pipeline code (Phases 2-4)
│   ├── config.py            #   shared paths/constants
│   ├── logger.py            #   shared logging setup
│   ├── data_loader.py        #   raw Excel loader (Phase 1)
│   ├── utils.py              #   EDA helpers (Phase 1)
│   ├── preprocessing.py      #   column drops, target split, validation (Phase 2)
│   ├── feature_engineering.py#   12 engineered features (Phase 2)
│   ├── pipeline.py           #   sklearn ColumnTransformer build/save/load (Phase 2)
│   ├── split_data.py         #   Phase 2 orchestration script
│   ├── train.py              #   model training/tuning/comparison (Phase 3)
│   ├── evaluate.py           #   metrics + evaluation plots (Phase 3)
│   ├── explain.py            #   SHAP explanations (Phase 3)
│   └── predict.py            #   inference functions (Phase 4)
├── models/                  # Serialized artifacts (git-tracked)
│   ├── preprocessor.pkl
│   ├── best_model.pkl
│   ├── model_metadata.json
│   └── preprocessing_artifacts.json
├── data/                    # Raw + processed datasets
├── notebooks/               # Phase 1-3 exploratory notebooks
├── reports/                 # Write-ups, figures, model card
│   ├── model_card.md
│   ├── eda_summary.md / feature_engineering.md / model_evaluation.md
│   └── figures/
├── tests/                   # pytest suite (unit + API)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt         # full dev/notebook environment
├── requirements-api.txt     # minimal runtime deps for the Docker image
└── README.md
```

## Installation

Requires Python 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

## Running Locally

Start the API with uvicorn (uses the artifacts already committed in `models/`
— no training step is required):

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

Then open:

- Swagger UI: <http://localhost:8000/docs>
- ReDoc: <http://localhost:8000/redoc>
- Health check: <http://localhost:8000/health>

## Running with Docker

```bash
docker build -t churn-api .
docker run --rm -p 8000:8000 churn-api
```

or with Docker Compose:

```bash
docker compose up --build
```

The image installs only `requirements-api.txt` (FastAPI, pandas, scikit-learn,
xgboost, etc.) — not the full notebook/EDA/plotting dev stack — to keep the
image small.

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Service info |
| GET | `/health` | Health check + artifact-loaded status |
| POST | `/predict` | Predict churn for a single customer |
| POST | `/predict/batch` | Predict churn for a batch of customers |
| GET | `/model-info` | Metadata for the currently loaded model |

### Example Request

`POST /predict`

```json
{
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
  "TotalCharges": 848.4
}
```

### Example Response

```json
{
  "prediction": "Likely Churn",
  "predicted_class": 1,
  "probability": 0.91,
  "confidence": "High"
}
```

`POST /predict/batch` accepts `{"customers": [ ... ]}` (a list of the same
object shape) and returns `{"results": [ ... ]}`, one prediction per input
customer in the same order.

## Model Performance Summary

Selected model: **Random Forest** (`n_estimators=200`, `max_depth=8`,
`class_weight="balanced"`), chosen by test-set ROC-AUC over four other
candidates.

| Metric | Value |
|---|---|
| Accuracy | 0.763 |
| Precision | 0.535 |
| Recall | 0.810 |
| F1 | 0.645 |
| ROC-AUC | 0.855 |

Full comparison, strengths/limitations, fairness considerations, and
monitoring/retraining guidance: [`reports/model_card.md`](reports/model_card.md).

## Project Screenshots

_Placeholder — add screenshots of the Swagger UI (`/docs`) and a sample
`/predict` request/response here._

## Future Improvements

- Threshold tuning against the precision-recall curve for a business-chosen
  cutoff, instead of the default 0.5.
- Probability calibration check (reliability curve) before using scores for
  risk-tiered outreach.
- Broader hyperparameter search for Random Forest, given how close it
  finished to tuned XGBoost.
- Regional/geographic features from the currently-deferred
  `City`/`ZipCode`/`Latitude`/`Longitude` columns.
- Automated drift monitoring on `OneHotEncoder`'s unknown-category rate and
  the live prediction-probability distribution.
- Authentication/rate-limiting on the API before exposing it beyond an
  internal network.
