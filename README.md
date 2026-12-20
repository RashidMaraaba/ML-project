# Customer Churn Decision-Support System

Data Mining & Machine Learning semester project — An-Najah National University, Computer Engineering.

**Goal:** help a telecom retention team decide which customers should receive a retention offer, by predicting
whether a customer will churn. Errors are not equal: missing a churner (false negative) is assumed to cost
5× more than giving an offer to a loyal customer (false positive). The decision threshold is chosen to minimise
this expected cost on validation data, not to maximise accuracy.

## Dataset
- IBM Telco Customer Churn — 7,043 customers, 19 input features, binary target `Churn` (~26.5% positive).
- Source: https://github.com/IBM/telco-customer-churn-on-icp4d (`data/Telco-Customer-Churn.csv`)
- Local copy: `data/telco_churn.csv`. Column descriptions: `DATA_DICTIONARY.md`.

## Setup (Windows, PowerShell, Python 3.12)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Project structure
```
data/            dataset + fixed test-split indices
notebooks/       EDA
src/             config, data loading/split, preprocessing, KNN from scratch, models
experiments/     E1–E5 controlled experiments + final_eval.py (only script that uses the test set)
app/             Streamlit app
models/          saved final pipeline
reports/         generated figures and tables
report/          technical report
```

## How to run
_Filled in as each phase is completed._

## Reproducibility
All randomness uses `RANDOM_STATE = 42` from `src/config.py`. Library versions are pinned in `requirements.txt`.

## Other documents
`EXPERIMENT_LOG.md` (all trials, including unsuccessful ones) · `AI_DISCLOSURE.md` · `CONTRIBUTIONS.md`
