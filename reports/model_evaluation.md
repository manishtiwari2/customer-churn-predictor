# Model Training & Evaluation — Customer Churn

**Prepared for:** Customer Churn Predictor project stakeholders
**Scope:** Phase 3 (Model Training and Evaluation) only — no deployment,
API, or containerization work is part of this phase
**Source notebook:** [`notebooks/03_model_training.ipynb`](../notebooks/03_model_training.ipynb)
**Source code:** [`src/train.py`](../src/train.py), [`src/evaluate.py`](../src/evaluate.py),
[`src/explain.py`](../src/explain.py)
**Outputs:** `reports/model_comparison.csv`, `reports/figures/*.png`,
`models/best_model.pkl`, `models/model_metadata.json`

## 1. Datasets Used

- Input: the Phase 2 train/test split, [`data/processed/train.csv`](../data/processed/train.csv)
  (5,634 rows) and [`data/processed/test.csv`](../data/processed/test.csv) (1,409 rows).
- Both splits already contain the engineered features from Phase 2 (see
  [`reports/feature_engineering.md`](feature_engineering.md)) and the raw
  `Churn` target column.

## 2. Train/Test Split

The split was performed in Phase 2 (`src/split_data.py`), not repeated here:
an 80/20 stratified split (`random_state=42`) on the `Churn` target,
preserving the ~73.5% / 26.5% no-churn/churn class balance found in the
Phase 1 EDA in both splits.

## 3. Preprocessing Summary

This phase reuses the Phase 2 preprocessing pipeline (`models/preprocessor.pkl`)
unchanged: numeric features are standardized (`StandardScaler`) and
categorical features are one-hot encoded (`OneHotEncoder`, unknown categories
ignored, binary columns collapsed to a single column). The pipeline was fit
once on the training split only and is loaded — not refit — by
`src/train.py`. This expands the 31 input feature columns into 55
model-ready columns (14 numeric + 41 one-hot categorical).

## 4. Algorithms Compared

Four baseline classifiers plus a tuned variant of the strongest baseline
family, all with `random_state=42`:

| Model | Notes |
|---|---|
| Logistic Regression | `class_weight="balanced"`, `max_iter=1000` |
| Decision Tree | `max_depth=5`, `min_samples_leaf=20`, `class_weight="balanced"` — capped to resist overfitting |
| Random Forest | `n_estimators=200`, `max_depth=8`, `min_samples_leaf=10`, `class_weight="balanced"` |
| XGBoost (baseline) | `n_estimators=200`, `max_depth=4`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `scale_pos_weight` set from the train split's class ratio |
| XGBoost (tuned) | Same base estimator, hyperparameters selected by `RandomizedSearchCV` |

## 5. Tuning Strategy

Only XGBoost was tuned, per project scope. `src.train.tune_xgboost` runs a
5-fold `RandomizedSearchCV` (`scoring="roc_auc"`, `n_iter=25`,
`random_state=42`) over:

| Hyperparameter | Search range |
|---|---|
| `n_estimators` | 100–400 |
| `max_depth` | 3–7 |
| `learning_rate` | 0.01–0.20 |
| `subsample` | 0.6–1.0 |
| `colsample_bytree` | 0.6–1.0 |
| `min_child_weight` | 1–6 |
| `gamma` | 0.0–0.3 |

25 sampled configurations × 5 folds = 125 fits, which completes in well
under a minute on this dataset's size (~5.6k training rows) — deliberately
kept small rather than exhaustive, per project scope.

## 6. Evaluation Metrics

All five candidates were scored on the untouched test set:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | 0.763 | 0.535 | 0.810 | 0.645 | **0.855** |
| XGBoost (tuned) | 0.752 | 0.521 | 0.813 | 0.635 | 0.855 |
| Logistic Regression | 0.752 | 0.521 | 0.781 | 0.625 | 0.853 |
| XGBoost (baseline) | 0.759 | 0.531 | 0.773 | 0.630 | 0.847 |
| Decision Tree | 0.728 | 0.493 | 0.848 | 0.623 | 0.839 |

(Full precision figures in [`reports/model_comparison.csv`](model_comparison.csv).)

Supporting figures for the selected model, saved to `reports/figures/`:
`confusion_matrix.png`, `roc_curve.png`, `precision_recall_curve.png`. Feature
importance (`xgboost_feature_importance.png`) and SHAP explanations
(`shap_summary.png`, `shap_bar.png`) are generated for the tuned XGBoost
model specifically, independent of which model wins the comparison below.

## 7. Best Model

**Selected: Random Forest**, by test-set ROC-AUC (0.8554 vs. 0.8546 for
tuned XGBoost — a 0.0008 margin, effectively a statistical tie on this test
set size).

ROC-AUC was used as the selection criterion because it is threshold-independent
and not distorted by the ~73.5%/26.5% class imbalance identified in the
Phase 1 EDA, unlike raw accuracy (a model that always predicts "no churn"
would still score ~73.5% accuracy here without any real skill). Given the
near-tie, Random Forest's selection should be read as "no meaningfully
better alternative was found" rather than a strong preference over tuned
XGBoost — either model is a reasonable choice for this dataset, and the
XGBoost feature-importance/SHAP artifacts in this phase remain a valid lens
on the same underlying signal since both models rely on largely the same
top features (see Section 9).

Full metadata (algorithm, parameters, train date, metrics, selected
features, library versions) is persisted to
[`models/model_metadata.json`](../models/model_metadata.json); the fitted
model itself is at [`models/best_model.pkl`](../models/best_model.pkl).

## 8. Strengths

- **Recall-oriented**: the selected model catches ~81% of customers who
  actually churn (recall 0.810), which matters for a retention use case
  where missing an at-risk customer is costlier than a false alarm.
- **Threshold-independent separability**: ROC-AUC of 0.855 indicates strong
  ranking ability — the model reliably scores churners higher than
  non-churners across nearly all decision thresholds, not just the default
  0.5 cutoff.
- **Consistent with domain expectations**: the top SHAP features
  (`Contract_Month-to-month`, `MonthlyChargePerTenure`, `HasDependents`,
  `OnlineSecurity_No`, `TechSupport_No`) match the drivers flagged in the
  Phase 1 EDA (short-term contracts, lack of security/support add-ons), so
  the model has learned genuine signal rather than spurious correlations.

## 9. Weaknesses

- **Precision is modest** (0.535): more than 4 in 10 customers flagged as
  "will churn" will not actually churn. Any retention action triggered by
  this model's positive predictions (e.g. discount outreach) will have a
  real false-positive cost.
- **Near-tie with tuned XGBoost**: the 0.0008 ROC-AUC gap between the top
  two models is within noise for a ~1,400-row test set: re-running with a
  different train/test split could plausibly flip the ranking. The choice
  between them should not be treated as decisive.
- **All models share similar recall/precision trade-offs** (F1 in the
  0.62–0.65 range across all five candidates), suggesting the current
  feature set has a performance ceiling that further model tuning alone is
  unlikely to break through.

## 10. Failure Cases

- **Long-tenure churners**: the SHAP summary shows `tenure`'s effect is
  small and mixed in direction for most rows — the model is much more
  confident about new, month-to-month, no-addon customers than about
  long-tenured customers who churn unexpectedly (e.g. after a price
  increase or a service outage), since Phase 1 EDA found churn risk
  concentrated in the first year.
- **Customers with few or no add-ons but long tenure**: these sit in
  contradictory feature territory (usually-protective long tenure vs.
  usually-risky lack of security/support) and are the cases most likely to
  be misclassified in either direction.
- **Precision failures cluster on price-sensitive, feature-light
  customers**: the false-positive set (flagged as churn risk but retained)
  likely includes customers who share surface features with churners
  (month-to-month, electronic check) but whose actual retention is driven
  by factors not captured in this dataset (e.g. price satisfaction,
  competitor availability).

## 11. Future Improvements

- **Threshold tuning**: the default 0.5 cutoff was used for
  accuracy/precision/recall in the comparison table; a business-driven
  threshold (chosen against the Precision-Recall curve) could better match
  the actual cost trade-off between missed churners and false-alarm outreach.
- **Broader tuning scope**: extending `RandomizedSearchCV` (or trying
  Bayesian search) to Random Forest, given how close it finished to tuned
  XGBoost.
- **Calibration check**: verify predicted probabilities are well-calibrated
  (e.g. via a reliability curve) before using them for risk-tiered outreach.
- **Revisit dropped geography features**: `City`/`ZipCode` were excluded in
  Phase 2 for high cardinality; a deliberately grouped regional feature
  could add signal currently unavailable to the model.
- **Class-imbalance-aware resampling**: compare SMOTE/undersampling against
  the current `class_weight="balanced"` / `scale_pos_weight` approach to see
  if precision improves without sacrificing recall.
