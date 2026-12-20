# Customer Churn Decision-Support System

Data Mining & Machine Learning semester project — An-Najah National University, Computer Engineering.

**Goal:** help a telecom retention team decide which customers should receive a retention offer, by predicting
whether a customer will churn. Errors are not equal: missing a churner (false negative) is assumed to cost
5× more than giving an offer to a loyal customer (false positive). The decision threshold is chosen to minimise
this expected cost on validation data, not to maximise accuracy.

## Problem framing
| | |
|---|---|
| **Intended user** | Telecom customer-retention team |
| **Decision** | Give this customer a retention offer (discount / contract upgrade) — yes or no |
| **Positive class** | `Churn = 1` (customer will leave) |
| **False negative** | Churner not contacted → customer and future revenue lost. Assumed cost **5** |
| **False positive** | Offer given to a customer who would have stayed → cost of the offer. Assumed cost **1** |
| **Decision rule** | Offer if model score ≥ threshold; threshold minimises expected cost on out-of-fold validation predictions |
| **Sensitivity** | The 1 : 5 cost ratio is an assumption; the threshold is also re-chosen for FN cost = 3 and 10 (E4) |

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
```powershell
.venv\Scripts\Activate.ps1
python -m src.data                      # creates / checks the fixed train-test split
jupyter notebook notebooks/01_eda.ipynb # EDA (figures -> reports/figures, tables -> reports/tables)
python -m experiments.baseline          # preprocessing check + Dummy baselines (5-fold CV)
python -m experiments.knn_verify        # KNN from scratch: hand example + verification vs sklearn (~2 min)
python -m experiments.knn_verify --quick   # only the hand example (~3 s)
python -m experiments.compare_models    # 6 classifiers + baseline, 5-fold CV (~1 min)
python -m experiments.e1_scaling        # E1 raw vs scaled (~2 min)
python -m experiments.e2_feature_selection   # E2 mutual information / PCA (~1.5 min)
python -m experiments.e3_tuning         # E3 validation curves + grid search (~3 min)
python -m experiments.e4_threshold      # E4 metrics, cost-based threshold, sensitivity, calibration (~30 s)
python -m experiments.e5_robustness     # E5 missing values / noise / shift + subgroup failure cases (~20 s)
python -m experiments.e5b_lr_regularization   # E5b why the weakly regularized LR is fragile
python -m experiments.select_final      # fixes the final model + threshold (training data only)
python -m experiments.final_eval        # THE ONLY script that uses the test set (run once)
streamlit run app/app.py                # the decision-support app (http://localhost:8501)
python report/build_report.py           # rebuilds report/report.docx from reports/tables + reports/figures
```

## Reproducibility
All randomness uses `RANDOM_STATE = 42` from `src/config.py`. Library versions are pinned in `requirements.txt`.

## Other documents
`report/report.docx`: the technical report (open in Word and Save As PDF) · `EXPERIMENT_LOG.md` (all trials, including unsuccessful ones) · `AI_DISCLOSURE.md` · `CONTRIBUTIONS.md`
