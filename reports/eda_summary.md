# Exploratory Data Analysis Summary — Customer Churn

**Prepared for:** Customer Churn Predictor project stakeholders
**Scope:** Phase 1 (Exploratory Data Analysis) only — no modeling was performed
**Source notebook:** [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb)
**Full column reference:** [`reports/data_dictionary.md`](data_dictionary.md)

## Dataset Overview

The dataset covers **7,043 customers** of a telecom provider, with **33
columns** describing customer demographics, account details, subscribed
services, and churn outcome. Each row represents one unique customer; there
are no duplicate records.

The source file (`data/Telco_customer_churn.xlsx`) is the extended IBM Telco
Customer Churn dataset. It goes beyond the commonly-referenced 21-column
version by including geography fields and three additional columns —
`ChurnScore`, `CLTV`, and `Churn Reason` — that come from IBM's own internal
churn-scoring exercise rather than being raw customer attributes. These are
discussed under **Risks** below.

## Data Quality Findings

Overall, data quality is high. A structured review found:

- **No duplicate rows.**
- **No inconsistent category labels** — every categorical column (contract
  type, payment method, service add-ons, etc.) uses a clean, consistent set
  of values.
- **One data type issue:** `TotalCharges` was stored as text instead of a
  number, because 11 rows contained a blank string instead of a numeric
  value.
- **Three columns carry zero variance:** `Country`, `State`, and `Count`
  each take exactly one value across all 7,043 customers, so they cannot
  explain any difference between customers. They were kept in the cleaned
  dataset (removing them is a feature-selection decision for the next
  phase) but were excluded from further analysis in this notebook.

## Missing Value Analysis

Only one column has missing values: `Churn Reason`, with 5,174 missing
entries out of 7,043. This is not a data quality defect — we confirmed that
every missing value belongs to a customer who did **not** churn.
`Churn Reason` can only logically exist for customers who have already left,
so a blank value for a retained customer is the expected, correct state.

The 11 blank strings in `TotalCharges` were a separate issue, addressed under
Data Quality above. Investigation showed all 11 affected customers have
`tenure == 0` — they are brand-new customers who had not yet completed a
first billing cycle when the data was recorded. We converted the column to
numeric and filled these 11 values with `0`, since that is the value implied
by zero tenure rather than a guess. We chose imputation over dropping these
rows because the cause was fully understood and the fix directly follows
from another column's value, unlike a genuinely unexplained gap.

## Distribution Insights

- **Tenure** is bimodal: a large group of customers is brand new (near 0
  months) and another large group has stayed for 70+ months, with fewer
  customers in between.
- **Monthly charges** range from about \$18 to \$119, with a visible cluster
  of low-paying customers around \$20 (consistent with phone-only customers
  who have no internet add-ons).
- **Total charges** are right-skewed, as expected from being roughly
  `tenure × MonthlyCharges` — most customers cluster at the low end, with a
  long tail of long-tenured, high-total customers.
- **Senior citizens** make up only about 16% of the customer base (used here
  in place of an `Age` column, which this dataset does not provide).
- Across the categorical columns reviewed (contract, payment method,
  internet service, add-ons), no unexpected or invalid categories were
  found — every distribution looked like a plausible telecom customer base.

## Target Distribution

`Churn` splits **73.5% No / 26.5% Yes** — a moderate class imbalance (roughly
3-to-1), though not as extreme as many fraud or anomaly-detection problems.

This imbalance matters for the modeling phase: a model that always predicts
"No churn" would already score 73.5% accuracy while catching zero actual
churners, which is precisely the group the business cares most about
identifying. **Accuracy alone will not be a sufficient evaluation metric.**
Metrics such as recall, precision, F1-score, and ROC-AUC — which specifically
measure how well churners are identified — should be used once modeling
begins.

## Correlation Findings

**Numeric columns:** `tenure` and `TotalCharges` are strongly correlated
(0.83), which follows directly from `TotalCharges` accumulating over time.
`tenure` has a moderate negative correlation with churn (-0.35, using the
provided 0/1 `ChurnValue` column) — longer-tenured customers churn less.
`MonthlyCharges` has a smaller positive correlation with churn (0.19).

**Categorical columns:** Pearson correlation is not valid for nominal
categories such as `Contract` or `PaymentMethod`, since there is no
meaningful numeric distance between category labels. Cramér's V (paired with
a Chi-square test of independence for significance) is the appropriate tool
here, and was computed for each key categorical column against `Churn`.
Ranked by strength of association: **`Contract`** shows the strongest
relationship with churn, followed by **`TechSupport`**, **`OnlineSecurity`**,
and **`InternetService`**. `Gender`, as expected, shows almost no
association.

As a targeted check, `ChurnScore` was found to correlate very strongly with
the actual churn outcome — direct evidence that it was derived from churn
information itself, reinforcing the leakage concern raised below.

## Business Insights

- **Contract type is the single clearest churn driver identified.** Churn
  falls sharply as commitment length increases: month-to-month customers
  churn far more than one-year customers, who churn more than two-year
  customers.
- **The first year of a customer's lifecycle is the highest-risk period.**
  Median tenure among churned customers is only about 10 months, versus 38
  months for retained customers.
- **Fiber optic and higher monthly bills track with higher churn.** Fiber
  optic customers, and customers with above-average monthly charges, churn
  more than DSL or lower-paying customers — consistent with a
  price-vs-perceived-value gap.
- **Support and security add-ons correlate with retention.** Customers
  without tech support or online security churn substantially more than
  customers who have these add-ons.
- **Payment friction matters.** Customers paying by electronic check churn
  more than customers on automatic payment methods, which keep them
  passively enrolled.
- **Household structure plays a role.** Customers without a partner or
  without dependents churn more than those with either — single-person
  households appear more willing to switch providers.

## Risks

- **Leakage columns must be excluded from modeling.** `ChurnScore` and
  `CLTV` are IBM's own derived/modeled outputs, not raw customer attributes,
  and `Churn Reason` is only known for customers who have already churned.
  Using any of the three as a model input would let a future model see
  information it could never have in advance, producing misleadingly good
  results that would not hold up in production.
- **Class imbalance risk.** Without care during model training and
  evaluation (Phase 3), a model could optimize for the majority "No churn"
  class and miss the churners the business actually wants to catch.
- **Constant columns carry no risk but also no value.** `Country`, `State`,
  and `Count` should not be relied on for any segmentation, since they do
  not vary in this extract.
- **Geography fields are high-cardinality and largely unexplored.** `City`,
  `ZipCode`, `Latitude`, and `Longitude` were catalogued but not deeply
  analyzed in this phase; any future use of them should be deliberate
  (e.g. regional aggregation) rather than direct.

## Recommendations

1. Carry `Contract`, `tenure`, `InternetService`, `TechSupport`,
   `OnlineSecurity`, `PaymentMethod`, and `MonthlyCharges` forward as
   priority candidate features for Phase 2 feature engineering — they show
   the clearest, most explainable relationships with churn.
2. Exclude `ChurnScore`, `CLTV`, and `Churn Reason` from the model feature
   set entirely; retain them only for descriptive/business reporting.
3. Explicitly decide, at the start of Phase 2, whether to drop the
   zero-variance columns (`Country`, `State`, `Count`) and how (if at all)
   to make use of the geography fields.
4. Plan for class imbalance in Phase 3 model evaluation (e.g. stratified
   splits, and metrics beyond accuracy).
5. From a business-action standpoint, the data suggests two concrete,
   low-risk retention levers worth testing independent of any model:
   incentivizing longer contracts, and proactively offering tech
   support/online security to at-risk segments (new, month-to-month, fiber
   optic customers).

## Next Steps

This concludes Phase 1. The next phase (Phase 2 — Feature Engineering,
outside the scope of this report) will use these findings to prepare
`data/processed/cleaned_dataset.csv` for modeling: encoding categorical
variables, scaling numeric variables, and engineering any new features,
followed by Phase 3 model training and evaluation.
