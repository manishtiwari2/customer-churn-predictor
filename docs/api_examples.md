# API Examples

Examples assume the API is running locally on `http://localhost:8000` (see
[Running Locally](../README.md#running-locally) / [Running with
Docker](../README.md#running-with-docker) in the README).

## GET /

**curl**

```bash
curl http://localhost:8000/
```

**PowerShell**

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/"
```

**Python (requests)**

```python
import requests

response = requests.get("http://localhost:8000/")
print(response.json())
```

**Expected response** — `200 OK`

```json
{
  "message": "Customer Churn Prediction API",
  "docs_url": "/docs",
  "health_url": "/health"
}
```

## GET /health

**curl**

```bash
curl http://localhost:8000/health
```

**PowerShell**

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/health"
```

**Python (requests)**

```python
import requests

response = requests.get("http://localhost:8000/health")
print(response.json())
```

**Expected response** — `200 OK`

```json
{
  "status": "ok",
  "model_loaded": true,
  "preprocessor_loaded": true
}
```

If either artifact failed to load, `status` is `"unhealthy"` and the
corresponding `*_loaded` flag is `false` (still `200 OK` — check the body,
not just the status code).

## POST /predict

**curl**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

**PowerShell**

```powershell
$customer = @{
    Gender            = "Female"
    SeniorCitizen     = "No"
    Partner           = "Yes"
    Dependents        = "No"
    tenure            = 12
    PhoneService      = "Yes"
    MultipleLines     = "No"
    InternetService   = "Fiber optic"
    OnlineSecurity    = "No"
    OnlineBackup      = "Yes"
    DeviceProtection  = "No"
    TechSupport       = "No"
    StreamingTV       = "Yes"
    StreamingMovies   = "No"
    Contract          = "Month-to-month"
    PaperlessBilling  = "Yes"
    PaymentMethod     = "Electronic check"
    MonthlyCharges    = 70.7
    TotalCharges      = 848.4
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:8000/predict" `
  -Method Post -ContentType "application/json" -Body $customer
```

**Python (requests)**

```python
import requests

customer = {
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

response = requests.post("http://localhost:8000/predict", json=customer)
print(response.status_code, response.json())
```

**Expected response** — `200 OK`

```json
{
  "prediction": "Likely Churn",
  "predicted_class": 1,
  "probability": 0.7782,
  "confidence": "High"
}
```

### Error response — missing/invalid field (`422 Unprocessable Entity`)

Omitting `tenure` (or sending an out-of-range/invalid-type value):

```json
{
  "error": "Validation failed",
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "tenure"],
      "msg": "Field required",
      "input": { "...": "..." }
    }
  ]
}
```

The same shape is returned for an invalid categorical value (e.g.
`"Gender": "Other"`) or wrong type (e.g. `"tenure": "not-a-number"`) — check
`detail[].loc` for which field failed.

### Error response — server-side failure (`500 Internal Server Error`)

Returned only for an unexpected failure downstream of validation (e.g. a
corrupted model artifact):

```json
{
  "error": "Internal server error",
  "detail": "<exception message>"
}
```

## POST /predict/batch

**curl**

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "customers": [
      { "Gender": "Female", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "No", "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 70.7, "TotalCharges": 848.4 },
      { "Gender": "Male", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No", "tenure": 60, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No", "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 20.0, "TotalCharges": 1200.0 }
    ]
  }'
```

**PowerShell**

```powershell
$batch = @{
    customers = @(
        @{ Gender = "Female"; SeniorCitizen = "No"; Partner = "Yes"; Dependents = "No"; tenure = 12; PhoneService = "Yes"; MultipleLines = "No"; InternetService = "Fiber optic"; OnlineSecurity = "No"; OnlineBackup = "Yes"; DeviceProtection = "No"; TechSupport = "No"; StreamingTV = "Yes"; StreamingMovies = "No"; Contract = "Month-to-month"; PaperlessBilling = "Yes"; PaymentMethod = "Electronic check"; MonthlyCharges = 70.7; TotalCharges = 848.4 },
        @{ Gender = "Male"; SeniorCitizen = "No"; Partner = "No"; Dependents = "No"; tenure = 60; PhoneService = "Yes"; MultipleLines = "No"; InternetService = "DSL"; OnlineSecurity = "Yes"; OnlineBackup = "Yes"; DeviceProtection = "Yes"; TechSupport = "Yes"; StreamingTV = "No"; StreamingMovies = "No"; Contract = "Two year"; PaperlessBilling = "No"; PaymentMethod = "Bank transfer (automatic)"; MonthlyCharges = 20.0; TotalCharges = 1200.0 }
    )
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Uri "http://localhost:8000/predict/batch" `
  -Method Post -ContentType "application/json" -Body $batch
```

**Python (requests)**

```python
import requests

batch = {
    "customers": [
        {"Gender": "Female", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "No",
         "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
         "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "Yes",
         "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
         "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
         "PaymentMethod": "Electronic check", "MonthlyCharges": 70.7, "TotalCharges": 848.4},
        {"Gender": "Male", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
         "tenure": 60, "PhoneService": "Yes", "MultipleLines": "No",
         "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
         "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
         "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
         "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 20.0,
         "TotalCharges": 1200.0},
    ]
}

response = requests.post("http://localhost:8000/predict/batch", json=batch)
print(response.status_code, response.json())
```

**Expected response** — `200 OK`

```json
{
  "results": [
    { "prediction": "Likely Churn", "predicted_class": 1, "probability": 0.7782, "confidence": "High" },
    { "prediction": "No Churn", "predicted_class": 0, "probability": 0.0763, "confidence": "High" }
  ]
}
```

### Error response — empty batch (`422 Unprocessable Entity`)

```json
{
  "error": "Validation failed",
  "detail": [
    {
      "type": "too_short",
      "loc": ["body", "customers"],
      "msg": "List should have at least 1 item after validation, not 0"
    }
  ]
}
```

## GET /model-info

**curl**

```bash
curl http://localhost:8000/model-info
```

**PowerShell**

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/model-info"
```

**Python (requests)**

```python
import requests

response = requests.get("http://localhost:8000/model-info")
print(response.json())
```

**Expected response** — `200 OK`

```json
{
  "algorithm": "RandomForest",
  "train_date": "2026-08-01T14:50:50.938142+00:00",
  "evaluation_metrics": {
    "accuracy": 0.7629524485450674,
    "precision": 0.5353356890459364,
    "recall": 0.8101604278074866,
    "f1": 0.6446808510638298,
    "roc_auc": 0.8554044279108217
  },
  "feature_count": 55,
  "sklearn_version": "1.9.0",
  "xgboost_version": "3.3.0"
}
```

### Error response — metadata file missing (`500 Internal Server Error`)

```json
{
  "error": "Model metadata unavailable"
}
```

## Interactive docs

Swagger UI (`/docs`) and ReDoc (`/redoc`) are generated automatically from
`api/schemas.py` and let you try every endpoint from the browser without
writing any of the above by hand.
