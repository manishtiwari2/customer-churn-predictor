# Customer Churn Predictor

An end-to-end machine learning project that predicts telecom customer churn:
exploratory data analysis → feature engineering → model training/evaluation →
a production FastAPI inference service, built on the IBM Telco Customer
Churn dataset.

The trained model reaches **0.855 ROC-AUC** / **0.81 recall** on a held-out
test set. See [`reports/model_card.md`](reports/model_card.md) for the full
model documentation (intended use, limitations, fairness, monitoring).

## Architecture

```mermaid
flowchart LR
    A[Dataset] --> B[Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Training]
    D --> E[Saved Pipeline]
    E --> F[FastAPI]
    F --> G[Client]
```

The API loads the two artifacts produced by preprocessing and training
(`models/preprocessor.pkl`, `models/best_model.pkl`) and reuses the exact
same feature-engineering functions used at training time
(`src/feature_engineering.py`) — no preprocessing, training, or notebook
logic is duplicated in `api/`.

Full sequence diagram and module ownership table:
[`docs/architecture.md`](docs/architecture.md).

## Folder Structure

```
customer-churn-predictor/
├── api/                       # FastAPI service
│   ├── app.py                  #   app instance, lifespan startup, error handlers
│   ├── routes.py                #   endpoint definitions
│   └── schemas.py                #   Pydantic request/response models
├── src/                       # Reusable pipeline code
│   ├── config.py                #   paths + env-driven settings (see .env.example)
│   ├── logger.py                 #   shared logging setup
│   ├── data_loader.py             #   raw Excel loader
│   ├── utils.py                    #   EDA helpers
│   ├── preprocessing.py             #   column drops, target split, validation
│   ├── feature_engineering.py        #   12 engineered features
│   ├── pipeline.py                    #   sklearn ColumnTransformer build/save/load
│   ├── split_data.py                   #   preprocessing orchestration script
│   ├── train.py                         #   model training/tuning/comparison
│   ├── evaluate.py                       #   metrics + evaluation plots
│   ├── explain.py                         #   SHAP explanations
│   └── predict.py                          #   inference functions
├── models/                    # Serialized artifacts (git-tracked)
│   ├── preprocessor.pkl
│   ├── best_model.pkl
│   ├── model_metadata.json
│   └── preprocessing_artifacts.json
├── frontend/                  # Static demo UI, served at /app
│   ├── index.html
│   └── static/                #   styles.css, app.js
├── data/                      # Raw + processed datasets
├── notebooks/                 # EDA / feature-engineering / model-training notebooks
├── reports/                   # Write-ups, figures, model card
│   ├── model_card.md
│   ├── eda_summary.md / feature_engineering.md / model_evaluation.md
│   └── figures/
├── docs/                      # Architecture diagrams + API examples
│   ├── architecture.md
│   └── api_examples.md
├── tests/                     # pytest suite (unit + API)
├── .github/workflows/ci.yml   # Lint + test CI pipeline
├── .pre-commit-config.yaml    # Ruff/Black/hygiene hooks
├── pyproject.toml             # Ruff + Black + pytest configuration
├── Dockerfile
├── docker-compose.yml
├── .env.example               # Documented, optional environment variables
├── requirements.txt           # Full dev/notebook environment
├── requirements-dev.txt       # + lint/format/pre-commit/test tooling
├── requirements-api.txt       # Minimal runtime deps for the Docker image
└── README.md
```

## Installation

Requires Python 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements-dev.txt
```

`requirements-dev.txt` pulls in `requirements.txt` (the full pipeline/notebook
stack) plus linting, formatting, and test tooling. If you only need to run
the pipeline/notebooks without contributing code, `pip install -r
requirements.txt` is enough.

Optionally copy `.env.example` to `.env` and adjust any values (paths, log
level, random seed) — every variable is optional and documented in the file
itself; see also [`src/config.py`](src/config.py).

```bash
cp .env.example .env
```

## Running Locally

Start the API with uvicorn (uses the artifacts already committed in `models/`
— no training step is required):

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

Then open:

- Web UI: <http://localhost:8000/app>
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
etc.) — not the full notebook/EDA/plotting dev stack — to keep the image
small.

## Development

```bash
pip install -r requirements-dev.txt
pre-commit install     # run hooks automatically on every commit
```

| Command | Purpose |
|---|---|
| `ruff check src api tests` | Lint |
| `black src api tests` | Format |
| `pytest` | Run the test suite |
| `pre-commit run --all-files` | Run every hook (lint, format, hygiene checks) on demand |

CI (`.github/workflows/ci.yml`) runs Ruff, a Black format check, and the full
test suite on every push/PR to `main`.

## Web UI

A small static frontend (`frontend/`) is served at `/app`: a form covering
every `CustomerFeatures` field, a "Load example" button, and a result panel
showing the prediction, churn probability, and confidence. It calls the same
`/predict` endpoint documented below — no separate backend.

<p align="center">
  <img src="docs/screenshots/app_ui.png" alt="Customer Churn Predictor web UI form" width="420">
  <img src="docs/screenshots/app_prediction.png" alt="Web UI showing a churn prediction result" width="420">
</p>

<p align="center">
  <img src="docs/screenshots/swagger_ui.png" alt="Swagger UI at /docs" width="860">
</p>

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Service info |
| GET | `/app` | Web UI |
| GET | `/health` | Health check + artifact-loaded status |
| POST | `/predict` | Predict churn for a single customer |
| POST | `/predict/batch` | Predict churn for a batch of customers |
| GET | `/model-info` | Metadata for the currently loaded model |

Full curl / PowerShell / Python request+response examples, including error
responses: [`docs/api_examples.md`](docs/api_examples.md).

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
  "probability": 0.7782,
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

## License

MIT — see [`LICENSE`](LICENSE).

## Acknowledgements

- Dataset: IBM's [Telco Customer Churn](https://www.ibm.com/support/pages/sample-data-telco-customer-churn)
  sample dataset.
- Built with [scikit-learn](https://scikit-learn.org/), [XGBoost](https://xgboost.readthedocs.io/),
  [SHAP](https://shap.readthedocs.io/), [FastAPI](https://fastapi.tiangolo.com/),
  and [pandas](https://pandas.pydata.org/).
