# Customer Churn Decision-Support System
Authors: Rashid Maraaba (12219793), Ibraheem Mahmoud (12218948)

**Technical report (PDF): [report/report.pdf](report/report.pdf)** · Word source: [report/report.docx](report/report.docx)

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

## Setup from scratch (Windows, PowerShell)
1. Install **Python 3.12** (python.org installer; tick "Add python.exe to PATH" or use the `py` launcher).
2. Get the code: `git clone https://github.com/RashidMaraaba/ML-project.git` (or unzip the submission), then
   open PowerShell **in the project folder**. All commands below are run from this folder.
3. Create the environment and install the pinned libraries:
```powershell
py -3.12 -m venv .venv            # or: python -m venv .venv  (if python 3.12 is on PATH)
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If PowerShell refuses to run `Activate.ps1`, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.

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
The dataset, the fixed split and all result tables/figures are already in the repository, so each command can also be run on its own. To rebuild everything, run them in this order (with the environment activated):
```powershell
.venv\Scripts\Activate.ps1
python -m src.data                      # creates / checks the fixed train-test split
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb   # EDA (figures -> reports/figures, tables -> reports/tables)
#   (or open it interactively: jupyter notebook notebooks/01_eda.ipynb)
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
python -m experiments.final_eval        # THE ONLY script that uses the test set; also saves models/final_model.joblib (~1 min)
streamlit run app/app.py                # the decision-support app (http://localhost:8501)
python report/build_report.py           # rebuilds report/report.docx from reports/tables + reports/figures
```

## Reproducibility
Re-running `final_eval` does not change any decision (model, threshold and features were fixed on training data before it was first run); it reproduces the same test numbers (test cost 0.4244). This was checked on a fresh clone with a new virtual environment. If `models/final_model.joblib` is missing, the app retrains the final pipeline on the training split at start-up.
All randomness uses `RANDOM_STATE = 42` from `src/config.py`. Library versions are pinned in `requirements.txt`.

## Other documents
`report/report.pdf`: the technical report (generated as `report/report.docx` by `report/build_report.py`) · `EXPERIMENT_LOG.md` (all trials, including unsuccessful ones) · `AI_DISCLOSURE.md` · `CONTRIBUTIONS.md`
