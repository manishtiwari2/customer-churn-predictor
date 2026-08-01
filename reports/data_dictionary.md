# Data Dictionary — Telco Customer Churn Dataset

**Source file:** `data/Telco_customer_churn.xlsx`
**Rows:** 7,043 customers
**Raw columns:** 33
**Grain:** one row = one customer

## A note on this dataset's schema

This file is the *extended* IBM Telco Customer Churn dataset. It is a superset
of the more commonly seen 21-column "Kaggle" version: it adds geography
columns (city, zip code, latitude/longitude), a duplicate target encoding, and
three columns that come from IBM's own internal churn-scoring exercise
(`Churn Score`, `CLTV`, `Churn Reason`). Those three are called out below
because they carry **data leakage risk** for any future modeling phase — they
are explored here for context only.

The table below uses the **clean column name** (used throughout the notebook,
after `standardize_column_names()` in [src/utils.py](../src/utils.py) renames
the raw spaced columns) alongside the original raw column name from the
Excel file.

## Customer identifiers and geography

| Clean name | Raw column | Data type | Description | Business meaning | Possible values |
|---|---|---|---|---|---|
| `CustomerID` | `CustomerID` | string | Unique ID assigned to each customer. | Primary key. Not a predictive signal — used only to identify a row. | Format `####-XXXXX`, e.g. `3668-QPYBK` |
| `Count` | `Count` | integer | A constant helper column IBM includes for building Tableau dashboards (it always equals 1, letting a `SUM` act as a row count). | No business meaning on its own; carries zero information for analysis. | Always `1` |
| `Country` | `Country` | string | Country of the customer. | Constant in this extract — every customer is in the same country. | Always `"United States"` |
| `State` | `State` | string | State of the customer. | Constant in this extract. | Always `"California"` |
| `City` | `City` | string | City of the customer. | Describes where customers are concentrated; too high-cardinality to use directly as a categorical feature without grouping. | 1,129 distinct California cities |
| `ZipCode` | `Zip Code` | integer | US ZIP code of the customer's address. | Fine-grained location identifier. | 5-digit ZIP codes |
| `LatLong` | `Lat Long` | string | Combined `"latitude, longitude"` text string. | Redundant with the separate `Latitude`/`Longitude` columns; kept only because it exists in the raw source. | e.g. `"33.964131, -118.272783"` |
| `Latitude` | `Latitude` | float | Latitude coordinate of the customer's address. | Could support geographic/mapping analysis later; not used as a direct model feature in this phase. | Decimal degrees |
| `Longitude` | `Longitude` | float | Longitude coordinate of the customer's address. | Same as above. | Decimal degrees |

## Demographics

| Clean name | Raw column | Data type | Description | Business meaning | Possible values |
|---|---|---|---|---|---|
| `Gender` | `Gender` | string | Customer's gender as recorded by the company. | Basic demographic segment. | `Male`, `Female` |
| `SeniorCitizen` | `Senior Citizen` | string | Whether the customer is a senior citizen. | Age-related segment; this dataset does not provide exact age, so this is the closest proxy (see Task 4). | `Yes`, `No` |
| `Partner` | `Partner` | string | Whether the customer has a partner/spouse. | Household-structure indicator; households with partners may share cost burden, affecting churn risk. | `Yes`, `No` |
| `Dependents` | `Dependents` | string | Whether the customer has dependents (e.g. children). | Another household-structure indicator, often correlated with contract length preference. | `Yes`, `No` |

## Account and tenure

| Clean name | Raw column | Data type | Description | Business meaning | Possible values |
|---|---|---|---|---|---|
| `tenure` | `Tenure Months` | integer | Number of months the customer has been with the company. | One of the strongest expected churn predictors — newer customers tend to churn more. | `0` to `72` |
| `Contract` | `Contract` | string | Type of contract the customer is on. | Contract length is a classic churn driver: month-to-month customers can leave any time, long-term contracts lock customers in. | `Month-to-month`, `One year`, `Two year` |
| `PaperlessBilling` | `Paperless Billing` | string | Whether the customer uses paperless billing. | Weak proxy for digital engagement / customer segment. | `Yes`, `No` |
| `PaymentMethod` | `Payment Method` | string | How the customer pays their bill. | Payment friction (e.g. manual checks vs. automatic payment) is known to correlate with churn. | `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)` |
| `MonthlyCharges` | `Monthly Charges` | float | The customer's current monthly bill amount. | Reflects how much service the customer has bought; higher bills can increase price sensitivity. | Continuous, roughly `$18` to `$119` |
| `TotalCharges` | `Total Charges` | float (stored as text in the raw file) | Total amount billed to the customer over their entire tenure. | Roughly `tenure × MonthlyCharges`; useful as a sanity check and a size-of-relationship signal. | Continuous; **11 rows contain blank strings** — see Task 3 for the investigation and fix. |

## Services subscribed

| Clean name | Raw column | Data type | Description | Business meaning | Possible values |
|---|---|---|---|---|---|
| `PhoneService` | `Phone Service` | string | Whether the customer has phone service. | Core service line. | `Yes`, `No` |
| `MultipleLines` | `Multiple Lines` | string | Whether the customer has multiple phone lines. | Only meaningful when `PhoneService` is `Yes`; the third category exists to encode that dependency explicitly. | `Yes`, `No`, `No phone service` |
| `InternetService` | `Internet Service` | string | Type of internet service the customer has. | Fiber optic customers pay more and, in this dataset, churn more — a key finding to investigate. | `DSL`, `Fiber optic`, `No` |
| `OnlineSecurity` | `Online Security` | string | Whether the customer has an online security add-on. | Add-on service; presence often signals a more "locked-in", satisfied customer. | `Yes`, `No`, `No internet service` |
| `OnlineBackup` | `Online Backup` | string | Whether the customer has an online backup add-on. | Add-on service. | `Yes`, `No`, `No internet service` |
| `DeviceProtection` | `Device Protection` | string | Whether the customer has a device protection add-on. | Add-on service. | `Yes`, `No`, `No internet service` |
| `TechSupport` | `Tech Support` | string | Whether the customer has a tech support add-on. | Customers without tech support may churn more after a bad experience with no help available. | `Yes`, `No`, `No internet service` |
| `StreamingTV` | `Streaming TV` | string | Whether the customer has streaming TV. | Add-on entertainment service. | `Yes`, `No`, `No internet service` |
| `StreamingMovies` | `Streaming Movies` | string | Whether the customer has streaming movies. | Add-on entertainment service. | `Yes`, `No`, `No internet service` |

For all six add-on columns above, `"No internet service"` is not missing data —
it is a valid, informative category meaning the customer cannot have the
add-on because they have no internet plan at all.

## Target and target-adjacent columns

| Clean name | Raw column | Data type | Description | Business meaning | Possible values |
|---|---|---|---|---|---|
| `Churn` | `Churn Label` | string | **The prediction target.** Whether the customer left the company. | This is what a future model will try to predict. | `Yes`, `No` |
| `ChurnValue` | `Churn Value` | integer | A 0/1 numeric encoding of `Churn`, already provided in the raw file. | Exactly redundant with `Churn` (`No` → `0`, `Yes` → `1`); kept for traceability, not used as a separate feature. | `0`, `1` |
| `ChurnScore` | `Churn Score` | integer | IBM's own precomputed churn-risk score for each customer. | **Leakage risk.** This is the output of someone else's churn model, not a raw customer attribute. It correlates strongly with `Churn` by construction. Must **not** be used as an input feature in Phase 3 modeling. | `0` to `100` |
| `CLTV` | `CLTV` | integer | Customer Lifetime Value, a derived business metric. | A modeled/derived output (not a raw attribute), similar in spirit to `ChurnScore`. Useful for business framing (e.g. "are we losing high-CLTV customers?") but should be treated with the same caution as a feature. | Continuous business-value units |
| `Churn Reason` | `Churn Reason` | string | The stated reason a customer churned. | **Severe leakage.** This can only be known *after* a customer has already left — it is only populated for the 1,869 churned customers (`5,174` non-churned rows are blank). Valuable for descriptive/retrospective analysis, never usable as a predictive feature. | Free-text categories, e.g. `"Competitor made better offer"`, `"Moved"`, blank for retained customers |

## Naming convention used in the notebook

The raw Excel file uses spaced column names (e.g. `"Tenure Months"`). The
notebook renames these to clean, code-friendly names (e.g. `tenure`) using
`standardize_column_names()` in [src/utils.py](../src/utils.py) before any
analysis. This is a pure renaming step — no values are changed, encoded, or
dropped.
