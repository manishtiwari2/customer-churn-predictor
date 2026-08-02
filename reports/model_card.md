# Model Card — Customer Churn Predictor

**Version:** 1.0.0 (Phase 4 production API)
**Model artifact:** [`models/best_model.pkl`](../models/best_model.pkl)
**Preprocessor artifact:** [`models/preprocessor.pkl`](../models/preprocessor.pkl)
**Metadata:** [`models/model_metadata.json`](../models/model_metadata.json)
**Related reports:** [`eda_summary.md`](eda_summary.md), [`feature_engineering.md`](feature_engineering.md), [`model_evaluation.md`](model_evaluation.md)

## 1. Model Overview

A binary classifier that predicts whether a telecom customer will churn
(cancel their service). The selected model is a **Random Forest**
(`n_estimators=200`, `max_depth=8`, `min_samples_leaf=10`,
`class_weight="balanced"`, `random_state=42`), chosen from five candidates
(Logistic Regression, Decision Tree, Random Forest, XGBoost baseline,
tuned XGBoost) by test-set ROC-AUC. It was a near-statistical tie with tuned
XGBoost (0.8554 vs. 0.8546) — see [`model_evaluation.md`](model_evaluation.md)
§7 for the full comparison.

## 2. Intended Use

- **Primary use case:** rank existing customers by estimated churn risk so a
  retention/customer-success team can prioritize proactive outreach (e.g.
  discount offers, service check-ins) toward the highest-risk accounts.
- **Intended users:** internal retention/CRM tooling and analysts, via the
  Phase 4 REST API (`api/app.py`).
- **Out of scope:** this model must **not** be used for any decision that
  materially affects a customer's price, service access, or eligibility
  (e.g. automatically denying a discount, throttling service) without human
  review — it is a prioritization aid, not an automated decision system.
- **Not validated for:** customer bases outside this dataset's profile
  (single-country, single-state telecom subscribers as of the training
  snapshot). Applying it to a different market or product line without
  re-validation is not supported.

## 3. Dataset

- Source: IBM's extended Telco Customer Churn dataset, 7,043 customers, 33
  raw columns (see [`data_dictionary.md`](data_dictionary.md)).
- Target: `Churn` (`Yes`/`No`), ~26.5% positive class — a moderate
  imbalance (see [`eda_summary.md`](eda_summary.md)).
- Split: 80/20 stratified train/test (`random_state=42`), 5,634 train rows /
  1,409 test rows, both preserving the original class balance.

## 4. Preprocessing

Reused unchanged from Phase 2 (`src/preprocessing.py`, `src/pipeline.py`):

- Drops the customer identifier, constant/unused geography columns, and four
  leakage columns (`ChurnValue`, `ChurnScore`, `CLTV`, `Churn Reason`) before
  any modeling — see §9 below.
- Numeric features: `StandardScaler`.
- Categorical features: `OneHotEncoder(handle_unknown="ignore",
  drop="if_binary")` — an unseen category at inference time is encoded as
  all-zeros instead of raising, so the API does not crash on an unexpected
  but plausible input.
- The `ColumnTransformer` was fit once on the training split only, then
  serialized to `models/preprocessor.pkl` and loaded — never refit — by both
  training (`src/train.py`) and inference (`src/predict.py`).

## 5. Feature Engineering

Twelve engineered features were added on top of the raw schema (full
rationale in [`feature_engineering.md`](feature_engineering.md)):
`AverageMonthlySpend`, `TenureGroup`, `IsLongTermCustomer`, `AutoPayment`,
`StreamingServicesCount`, `SupportServicesCount`, `SecurityServicesCount`,
`HasDependents`, `HasPartner`, `PaperlessAndElectronicCheck`,
`MonthlyChargePerTenure`, `LifetimeValueApprox`. After encoding, the model
consumes 55 columns (14 numeric + 41 one-hot categorical).

## 6. Algorithms Considered

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest (selected)** | 0.763 | 0.535 | 0.810 | 0.645 | **0.855** |
| XGBoost (tuned) | 0.752 | 0.521 | 0.813 | 0.635 | 0.855 |
| Logistic Regression | 0.752 | 0.521 | 0.781 | 0.625 | 0.853 |
| XGBoost (baseline) | 0.759 | 0.531 | 0.773 | 0.630 | 0.847 |
| Decision Tree | 0.728 | 0.493 | 0.848 | 0.623 | 0.839 |

Only XGBoost was hyperparameter-tuned (5-fold `RandomizedSearchCV`,
`scoring="roc_auc"`, 25 iterations), per project scope. Full details in
[`model_evaluation.md`](model_evaluation.md).

## 7. Evaluation Metrics (held-out test set, selected model)

| Metric | Value |
|---|---|
| Accuracy | 0.7630 |
| Precision | 0.5353 |
| Recall | 0.8102 |
| F1 | 0.6447 |
| ROC-AUC | 0.8554 |

ROC-AUC was the selection criterion (threshold-independent, robust to the
73.5%/26.5% class imbalance) rather than accuracy, since a model that always
predicts "No churn" would already score ~73.5% accuracy without any real
skill.

## 8. Strengths

- **Recall-oriented**: catches ~81% of customers who actually churn — the
  group a retention program cares most about identifying.
- **Strong ranking ability**: ROC-AUC of 0.855 means the model reliably
  scores churners higher than non-churners across most decision thresholds.
- **Explainable and domain-consistent**: top SHAP drivers
  (`Contract_Month-to-month`, `MonthlyChargePerTenure`, `HasDependents`,
  `OnlineSecurity_No`, `TechSupport_No`) match the churn drivers identified
  independently in Phase 1 EDA, indicating genuine learned signal rather
  than spurious correlation.

## 9. Limitations

- **Modest precision (0.535)**: more than 4 in 10 customers flagged as
  "at risk" will not actually churn. Any retention action triggered by a
  positive prediction (e.g. a discount offer) carries a real false-positive
  cost and should be sized accordingly.
- **Near-tie with tuned XGBoost**: the 0.0008 ROC-AUC gap between the top two
  models is within noise for a ~1,400-row test set; the model choice should
  not be read as a strong preference.
- **Weaker on long-tenure churners**: the model is more confident about new,
  month-to-month, no-add-on customers than long-tenured customers who churn
  unexpectedly (e.g. after a price increase or service outage).
- **No probability calibration check performed**: predicted probabilities
  have not been verified against a reliability curve; treat `probability` as
  a ranking signal, not a literal likelihood, until calibration is checked.
- **Snapshot in time**: trained on a single historical extract; customer
  behavior, pricing, and competitive dynamics will drift, degrading accuracy
  over time without retraining (see §12).

## 10. Ethical Considerations & Fairness Risks

- **Demographic inputs**: `Gender` and `SeniorCitizen` are used as model
  features. EDA found `Gender` has almost no association with churn, so its
  practical influence is expected to be minimal, but it has not been
  formally audited for disparate-impact by gender or age group.
- **No race, ethnicity, disability, or income data is present** in this
  dataset, but `MonthlyCharges`/`InternetService`/`PaymentMethod` can
  correlate with socioeconomic status. A retention action informed by this
  model (e.g. targeted discounts) should be reviewed to ensure it doesn't
  systematically under- or over-serve any customer segment.
- **Recommendation**: before using model output to drive differentiated
  customer treatment (pricing, offers), run a fairness audit stratifying
  predictions and error rates by `Gender`, `SeniorCitizen`, `Partner`, and
  `Dependents`.
- **Human-in-the-loop**: given the 0.535 precision, predictions should
  inform human-reviewed outreach, not fully automated customer-facing
  actions.

## 11. Data Leakage Discussion

Four columns were identified and excluded from the feature set during
Phase 1/2 specifically because they leak target information
(`src.preprocessing.LEAKAGE_COLUMNS`, `LEAKAGE_REASONS`):

- `ChurnValue` — an exact 0/1 duplicate of the target.
- `ChurnScore` — IBM's own internal churn-model output, not a raw attribute;
  correlates with churn by construction.
- `CLTV` — a derived, modeled business metric correlated with churn.
- `Churn Reason` — only populated **after** a customer has already churned,
  so it could never be known at prediction time.

All four are dropped before feature engineering and are validated as absent
by `src.preprocessing.validate_dataset` before training. The inference path
(`src/predict.py`) never receives these columns as input — the API's
`CustomerFeatures` schema only accepts raw, pre-churn-outcome fields.

## 12. Monitoring Recommendations

- **Prediction distribution drift**: track the rolling mean/percentiles of
  `probability` in production; a sustained shift suggests the input
  population has drifted from the training distribution.
- **Unknown categories**: `OneHotEncoder(handle_unknown="ignore")` silently
  zero-encodes any category value not seen in training (e.g. a new
  `PaymentMethod`). Log and alert on these occurrences rather than letting
  them pass silently, since they indicate the schema has changed upstream.
- **Outcome tracking**: when ground-truth churn/no-churn outcomes become
  available, periodically recompute ROC-AUC/precision/recall on live traffic
  and compare against the 0.855/0.535/0.810 test-set baseline.
- **Latency/error rate**: monitor `/health`, request latency, and 4xx/5xx
  rates on the API (structured logs are emitted for every request — see
  `src/logger.py`).

## 13. Retraining Recommendations

- **Trigger-based**: retrain if monitored ROC-AUC drops meaningfully below
  0.85 on a sample of recent, labeled outcomes, or if unknown-category
  occurrences become frequent.
- **Cadence-based**: absent a monitored trigger, revisit the model at least
  quarterly given typical telecom pricing/plan changes.
- **Process**: retraining should re-run the full Phase 2 → Phase 3 pipeline
  (`src/split_data.py` then `src/train.py`) on a refreshed extract, not
  patch `best_model.pkl` in place, so the preprocessor and model stay fit on
  the same data and the metadata/reports stay reproducible.
- **Do not retrain inside the API.** The production service (Phase 4) only
  loads and serves the artifacts trained offline; no training or notebook
  logic runs in `api/` or `src/predict.py`.
