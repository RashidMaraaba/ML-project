# Data Dictionary — IBM Telco Customer Churn

- **Source:** IBM, https://github.com/IBM/telco-customer-churn-on-icp4d (`data/Telco-Customer-Churn.csv`). Local copy: `data/telco_churn.csv` (unchanged).
- **Size:** 7,043 customers (rows) × 21 columns = 1 ID + 19 input features + 1 target.
- **Unit of observation:** one customer of a fictional telecom company, one snapshot in time.
- **Target:** `Churn` = the customer left **within the last month**. Yes = 1,869 (26.5%), No = 5,174 (73.5%).
- **Missing values:** only `TotalCharges`, 11 blanks (0.16%), all for customers with `tenure = 0`. They are imputed inside the pipeline.
- **Timing / leakage:** every feature describes the customer's demographics, account, subscribed services or billing,
  all of which the company knows *before* the churn decision is made. No column is recorded after the churn event
  (no cancellation date or reason, no final bill, no retention-contact flag). Caveat: for churned customers, `tenure` and
  `TotalCharges` are the values at the time they left (single snapshot).

| # | Column | Type | Values / range | Meaning | Used as |
|---|--------|------|----------------|---------|---------|
| 1 | customerID | text (ID) | unique, e.g. `7590-VHVEG` | Customer identifier | **Dropped** (no meaning) |
| 2 | gender | categorical | Female, Male | Customer gender | Feature |
| 3 | SeniorCitizen | binary (0/1) | 0, 1 | 1 = customer is 65 or older | Feature (kept as 0/1) |
| 4 | Partner | categorical | Yes, No | Has a partner | Feature |
| 5 | Dependents | categorical | Yes, No | Has dependents (children, etc.) | Feature |
| 6 | tenure | numeric (int) | 0 – 72 | Months the customer has been with the company | Feature |
| 7 | PhoneService | categorical | Yes, No | Has phone service | Feature |
| 8 | MultipleLines | categorical | Yes, No, No phone service | Has more than one phone line | Feature |
| 9 | InternetService | categorical | DSL, Fiber optic, No | Type of internet service | Feature |
| 10 | OnlineSecurity | categorical | Yes, No, No internet service | Online security add-on | Feature |
| 11 | OnlineBackup | categorical | Yes, No, No internet service | Online backup add-on | Feature |
| 12 | DeviceProtection | categorical | Yes, No, No internet service | Device protection add-on | Feature |
| 13 | TechSupport | categorical | Yes, No, No internet service | Technical support add-on | Feature |
| 14 | StreamingTV | categorical | Yes, No, No internet service | Streams TV | Feature |
| 15 | StreamingMovies | categorical | Yes, No, No internet service | Streams movies | Feature |
| 16 | Contract | categorical | Month-to-month, One year, Two year | Contract term | Feature |
| 17 | PaperlessBilling | categorical | Yes, No | Receives paperless bills | Feature |
| 18 | PaymentMethod | categorical | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) | How the customer pays | Feature |
| 19 | MonthlyCharges | numeric (float) | 18.25 – 118.75 | Current monthly bill | Feature |
| 20 | TotalCharges | numeric (stored as **text**) | 18.80 – 8,684.80; 11 blanks | Total amount billed so far (≈ tenure × MonthlyCharges) | Feature (converted to number) |
| 21 | Churn | categorical → binary | Yes → 1, No → 0 | Customer left within the last month | **Target** |

## Notes on the features
- **Redundant levels:** "No internet service" in the 6 internet add-on columns is fully determined by `InternetService = No`;
  "No phone service" in `MultipleLines` is fully determined by `PhoneService = No`.
- **Derived feature:** `TotalCharges` correlates 0.9996 with `tenure × MonthlyCharges` and 0.83 with `tenure` (training split).
- **Weak features (training split):** `gender` (univariate AUC 0.501) and `PhoneService` (0.506) carry almost no signal alone.
- **Strongest single features:** `Contract` (0.740), `tenure` (0.735), `OnlineSecurity` (0.708), `TechSupport` (0.705).
- Full tables: `reports/tables/eda_*.csv`. Analysis: `notebooks/01_eda.ipynb`.
