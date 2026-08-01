# Feature Engineering & Preprocessing — Customer Churn

**Prepared for:** Customer Churn Predictor project stakeholders
**Scope:** Phase 2 (Data Preprocessing and Feature Engineering) only — no
model was trained or evaluated in this phase
**Source notebook:** [`notebooks/02_feature_engineering.ipynb`](../notebooks/02_feature_engineering.ipynb)
**Source code:** [`src/preprocessing.py`](../src/preprocessing.py),
[`src/feature_engineering.py`](../src/feature_engineering.py),
[`src/pipeline.py`](../src/pipeline.py), [`src/split_data.py`](../src/split_data.py)
**Input:** [`data/processed/cleaned_dataset.csv`](../data/processed/cleaned_dataset.csv) (Phase 1 output, 7,043 rows × 33 columns)
**Outputs:** `data/processed/train.csv`, `data/processed/test.csv`,
`models/preprocessor.pkl`, `models/preprocessing_artifacts.json`

## 1. Original Features (input to this phase)

The full 33-column schema is catalogued in
[`reports/data_dictionary.md`](data_dictionary.md). It groups into:

| Group | Columns |
|---|---|
| Identifier | `CustomerID` |
| Constant / unused geography | `Count`, `Country`, `State`, `City`, `ZipCode`, `LatLong`, `Latitude`, `Longitude` |
| Demographics (binary) | `SeniorCitizen`, `Partner`, `Dependents` |
| Demographics (categorical) | `Gender` |
| Account / tenure (numeric) | `tenure`, `MonthlyCharges`, `TotalCharges` |
| Account (binary) | `PaperlessBilling` |
| Account (categorical) | `Contract`, `PaymentMethod` |
| Services (binary) | `PhoneService` |
| Services (categorical, 3-level) | `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Target | `Churn` |
| Target-adjacent / leakage | `ChurnValue`, `ChurnScore`, `CLTV`, `Churn Reason` |

## 2. Dropped Features

### 2a. Identifier columns

| Column | Reason |
|---|---|
| `CustomerID` | Unique per row; a primary key carries no generalizable pattern a model could learn from. |

### 2b. Constant / unused geography columns

| Column | Reason |
|---|---|
| `Count` | Always `1` — zero variance, no information. |
| `Country` | Constant `"United States"` in this extract. |
| `State` | Constant `"California"` in this extract. |
| `City` | 1,129 distinct values — too high-cardinality to one-hot encode directly; would need deliberate regional grouping, deferred to a future phase. |
| `ZipCode` | Same high-cardinality issue as `City`. |
| `LatLong` | Redundant text duplicate of `Latitude`/`Longitude`. |
| `Latitude`, `Longitude` | Raw coordinates carry no meaning to a non-geographic model without engineered distance/region features; deferred. |

These decisions were flagged explicitly as open questions in the Phase 1
EDA summary's *Recommendations* section and are resolved here: all eight
are dropped from the modeling feature set for this phase.

### 2c. Leakage columns — must never be used as model features

| Column | Why it must never be used |
|---|---|
| `ChurnValue` | Exact numeric (0/1) duplicate of the `Churn` target. Using it as a feature would let a model "predict" churn by reading the answer directly — not leakage in the classic sense, but a duplicate target that must be excluded from `X`. |
| `ChurnScore` | A precomputed churn-risk score produced by IBM's own internal churn model. It is the **output** of another churn model, not a raw customer attribute observed independently of churn — training on it would leak target information through a proxy, producing misleadingly good metrics that would not hold up in production. |
| `CLTV` | A modeled/derived customer-lifetime-value metric, not a raw attribute recorded at signup. Like `ChurnScore`, it is the output of another analytical process built using outcome information, so it carries the same leakage risk. |
| `Churn Reason` | Only populated for the 1,869 customers who have already churned (5,174 retained-customer rows are blank). A value in this column can only exist **after** the churn event has happened, so it can never be known at the moment a prediction is needed. |

These four columns are dropped by `src.preprocessing.drop_leakage_columns`
and their rationale is also encoded in code as
`src.preprocessing.LEAKAGE_REASONS`, so the "why" travels with the code, not
just this document.

## 3. Engineered Features

Six of the original Yes/No/"No internet service" add-on columns
(`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`,
`StreamingTV`, `StreamingMovies`) were partitioned into three
business-meaningful pairs used by the count features below:

- **Security** = `OnlineSecurity` + `DeviceProtection` — "am I protected?"
- **Support** = `TechSupport` + `OnlineBackup` — "do I get help when something goes wrong?"
- **Streaming** = `StreamingTV` + `StreamingMovies` — optional entertainment add-ons

| Feature | Definition | Business motivation | Expected effect on churn |
|---|---|---|---|
| `AverageMonthlySpend` | `TotalCharges / tenure`, falling back to `MonthlyCharges` when `tenure == 0` (new customers have no realized average yet) | A smoothed view of spend that isn't distorted by a single month's bill | Negative — mirrors `tenure`/`TotalCharges`, longer-realized relationships churn less |
| `TenureGroup` | `tenure` bucketed into `New (0-12mo)`, `Established (13-24mo)`, `Loyal (25-48mo)`, `Veteran (49-72mo)` | EDA found churn risk concentrated in the first year; a categorical bucket lets a one-hot-encoded model capture this non-linear drop-off, which a single linear `tenure` coefficient could miss | New bucket positive, later buckets increasingly negative |
| `IsLongTermCustomer` | `1` if `tenure >= 24` months (the "Two year" contract boundary), else `0` | A simple, explicit long-term/short-term split at the longest contract length offered | Negative |
| `AutoPayment` | `1` if `PaymentMethod` is `"Bank transfer (automatic)"` or `"Credit card (automatic)"`, else `0` | EDA found manual payment methods associate with higher churn; autopay both signals lower payment friction and passively keeps a customer enrolled | Negative |
| `StreamingServicesCount` | Count of `Yes` among `{StreamingTV, StreamingMovies}` (0–2) | Engagement proxy for optional entertainment add-ons | Direction not asserted a priori — more add-ons could mean deeper engagement *or* a bigger, more price-sensitive bill; left for the model to weigh |
| `SupportServicesCount` | Count of `Yes` among `{TechSupport, OnlineBackup}` (0–2) | EDA found customers without tech support churn more; bundling with backup captures general "gets help when something breaks" coverage | Negative |
| `SecurityServicesCount` | Count of `Yes` among `{OnlineSecurity, DeviceProtection}` (0–2) | EDA found `OnlineSecurity` is one of the strongest categorical predictors of retention; pairing with `DeviceProtection` captures overall "protected" posture | Negative |
| `HasDependents` | 0/1 numeric encoding of `Dependents` | A plain numeric flag is easier to inspect/combine into interactions than raw `"Yes"`/`"No"` text | Negative (EDA: customers without dependents churn somewhat more) |
| `HasPartner` | 0/1 numeric encoding of `Partner` | Same rationale as `HasDependents` | Negative (EDA: customers without a partner churn somewhat more) |
| `PaperlessAndElectronicCheck` | `1` if `PaperlessBilling == "Yes"` **and** `PaymentMethod == "Electronic check"`, else `0` | EDA flagged electronic check as the highest-churn payment method; this interaction isolates the specific combination of a fully digital, non-automatic billing relationship, which carries more signal than either column alone | Positive |
| `MonthlyChargePerTenure` | `MonthlyCharges / (tenure + 1)` | Flags customers paying a large bill relative to how long they've been a customer — i.e. new, expensive-plan customers who haven't yet had time to see the service's value | Positive |
| `LifetimeValueApprox` | `MonthlyCharges * (tenure + 12)` | Unlike `TotalCharges` (a backward-looking realized total), this projects forward by assuming the current billing rate continues for 12 more months — a simple proxy for "how much revenue is at stake if this customer churns now" | Direction not asserted; included as a business-value signal, not a pure churn predictor |

All twelve features are implemented as small, independently testable,
pure functions in `src/feature_engineering.py` (see
`tests/test_features.py`), composed by a single `engineer_features()`
entry point.

## 4. Feature Type Summary (post feature engineering)

`src.preprocessing.identify_feature_types` splits the final feature set by
dtype for the `ColumnTransformer` in `src/pipeline.py`:

- **Numeric (14, scaled with `StandardScaler`):** `tenure`, `MonthlyCharges`,
  `TotalCharges`, `AverageMonthlySpend`, `IsLongTermCustomer`, `AutoPayment`,
  `StreamingServicesCount`, `SupportServicesCount`, `SecurityServicesCount`,
  `HasDependents`, `HasPartner`, `PaperlessAndElectronicCheck`,
  `MonthlyChargePerTenure`, `LifetimeValueApprox`
- **Categorical (17, one-hot encoded):** `Gender`, `SeniorCitizen`,
  `Partner`, `Dependents`, `PhoneService`, `MultipleLines`,
  `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`,
  `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`,
  `PaperlessBilling`, `PaymentMethod`, `TenureGroup`

Note that several already-binary Yes/No columns (`SeniorCitizen`,
`Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`) are still
routed through `OneHotEncoder(drop="if_binary")` rather than a manual 0/1
map, alongside true multi-category columns. This keeps a single, uniform,
reusable encoding path for every categorical column (fewer special cases to
keep in sync between training and inference), while `drop="if_binary"`
still avoids emitting a redundant second dummy column for the true binary
ones.

## 5. Preprocessing Pipeline

`src/pipeline.py` builds a single `sklearn.pipeline.Pipeline` wrapping a
`ColumnTransformer`:

- Numeric branch: `StandardScaler`
- Categorical branch: cast to plain string dtype (see §7 risk below), then
  `OneHotEncoder(handle_unknown="ignore", drop="if_binary")`

`handle_unknown="ignore"` means a category value never seen during
training (e.g. a new `PaymentMethod` introduced after deployment) is
encoded as all-zeros at inference time instead of raising an error — a
production API must not crash on an unexpected but plausible input.

The fitted pipeline is serialized with `joblib` to
`models/preprocessor.pkl` and is meant to be loaded, unchanged, by both the
future model-training script and the FastAPI inference service, so the
exact same transformation is applied in both places.

## 6. Train/Test Split

`src/split_data.py` performs a single stratified split via
`sklearn.model_selection.train_test_split`:

- `test_size = 0.2`, `random_state = 42` (both defined once in
  `src/config.py` so a future model-training phase can reuse the same
  constants and get a compatible split)
- `stratify` on the `Churn` column, to preserve the ~73.5% / 26.5% class
  balance identified in Phase 1 EDA across both splits

The split happens **before** the `ColumnTransformer` is fit, and the
transformer is fit on the training split only — fitting on the full
dataset (or on train+test combined) would leak test-set scaling statistics
and one-hot categories into the training process.

Result: 5,634 training rows / 1,409 test rows, both preserving the
original class balance (train: 73.46% / 26.54%; test: 73.46% / 26.54%).

## 7. Validation

`src.preprocessing.validate_dataset` is run on the full engineered dataset
before splitting, and checks:

- **No missing values** — passes; the only source column with nulls
  (`Churn Reason`) was already dropped as a leakage column before this
  check runs.
- **Correct dtypes** — enforced structurally by `identify_feature_types`
  splitting numeric vs. categorical columns, and by the `ColumnTransformer`
  itself failing loudly on an unscalable/unencodable dtype.
- **No leakage columns** — asserted directly against
  `LEAKAGE_COLUMNS`.
- **No duplicate columns** — checked against `df.columns.duplicated()`.
- **No constant columns** — checked via `nunique(dropna=False) <= 1`;
  passes because the constant columns (`Count`, `Country`, `State`) were
  already dropped as non-predictive before this check runs.
- **Target untouched** — `separate_target` maps `Churn` through an
  explicit `{"No": 0, "Yes": 1}` dictionary and raises on any unrecognized
  value, rather than silently coercing anything unexpected to `NaN`.

## 8. Potential Risks

- **`AverageMonthlySpend`'s zero-tenure fallback is an approximation.**
  Using `MonthlyCharges` for brand-new customers is a reasonable proxy, but
  it means this feature is not a pure function of realized spend for that
  subgroup (11 rows in the full dataset have `tenure == 0`).
- **`TenureGroup` bin edges are a modeling choice, not a discovered
  pattern.** The four buckets follow contract-length boundaries (12/24/48
  months) for interpretability; a future phase could revisit these with
  data-driven binning (e.g. decision-tree splits) if it improves model
  performance.
- **Geography and high-cardinality columns are deferred, not deleted.**
  `City`, `ZipCode`, `Latitude`, `Longitude` remain in
  `cleaned_dataset.csv` and could hold real signal (e.g. regional
  competition) if aggregated deliberately in a later phase.
- **`handle_unknown="ignore"` trades safety for silence.** An entirely new
  category at inference time won't crash the API, but it also won't be
  distinguished from "no information" (all-zero encoding) — worth
  monitoring for drift once the model is in production.
- **Pandas/scikit-learn dtype interop.** pandas defaults text columns to
  its own `StringDtype`, which the installed scikit-learn version's
  `OneHotEncoder` cannot introspect directly (it raises a `TypeError`
  checking that dtype for NaNs). `src.pipeline` guards against this with an
  explicit cast to plain object dtype inside the categorical branch, so the
  pipeline works regardless of which string dtype the caller's DataFrame
  uses — but it's a version-interop detail worth knowing if either library
  is upgraded.

## 9. Next Steps

This concludes Phase 2. No model was trained or evaluated. Phase 3 (Model
Training and Evaluation) will consume `data/processed/train.csv` /
`test.csv` and `models/preprocessor.pkl` directly via
`src.pipeline.load_pipeline`, without needing to re-derive any of the
feature engineering or column-type logic above.
