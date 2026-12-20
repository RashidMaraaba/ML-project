# CLAUDE.md — Data Mining & Machine Learning Semester Project

## Who you are working with
- Student: Rashid (computer engineering). Talks in Levantine Arabic mixed with English technical terms.
- **Always reply to him in Levantine Arabic**, keep technical terms in English. Code, comments, report and README in English.
- He will face an **individual live defense (20/100)**: the instructor changes something (K, tree depth, a removed feature, the threshold), asks him to predict the effect, edit the code, run it and explain. He may also be asked to trace a prediction by hand.
  → Code must be **simple and readable**, no clever abstractions. Explain every step to him in Arabic before/after you do it, and keep `NOTES.md` updated (see below).
- Work **phase by phase** (see Plan). At the end of each phase: run it, show the results, explain in Arabic, update NOTES.md + EXPERIMENT_LOG.md, then commit. Do not jump ahead without telling him.

## The brief (full text: docs/project_brief.pdf — read it first)
Build a reproducible **decision-support system for a real binary classification problem**. Define the decision, the cost of errors and the intended user. High accuracy alone is NOT acceptable.

Mandatory:
1. Documented real dataset, ≥2,000 records, ≥10 meaningful features. Investigate missing values, outliers, class imbalance, leakage.
2. Fixed **stratified holdout test set**. Fit preprocessing and feature selection **only on training folds** (use sklearn `Pipeline` + `ColumnTransformer`). Test set untouched until final evaluation.
3. Compare **≥5 classifiers** from: KNN, Naive Bayes, Decision Tree, Random Forest, Logistic Regression, SVM — against a baseline (`DummyClassifier`).
4. **KNN from scratch in NumPy** (chosen over the tree), verified against `sklearn.neighbors.KNeighborsClassifier` on the same inputs (same predictions / same neighbor indices). Support majority vote and distance-weighted vote (w = 1/d²), as in the course slides.
5. **Streamlit** app: input an unseen customer → prediction + confidence score. State limitations; do NOT present uncalibrated scores as reliable probabilities (either calibrate with `CalibratedClassifierCV` and show a reliability curve, or label the score as "model score, not a calibrated probability").

Controlled experiments (each = script + table + plot + short interpretation):
- **E1** Raw vs scaled features for distance-based models (KNN, SVM). Explain the difference.
- **E2** All features vs selected subset (e.g. mutual information / RF importance, fitted inside CV) or PCA. Report method + performance change.
- **E3** Hyperparameter tuning with CV; show **underfitting and overfitting** with train vs validation curves (e.g. K for KNN, max_depth for the tree).
- **E4** Precision, recall, F1, ROC-AUC, confusion matrices, PR + ROC curves. **Choose the decision threshold on validation data (out-of-fold predictions) using the cost of errors** — never on the test set.
- **E5** Robustness on **copies** of evaluation data: injected missing values, Gaussian noise on numeric features, distribution shift (e.g. scale MonthlyCharges, or shift contract mix). Report failure cases and limitations.

Deliverables: dataset/source link, data dictionary, preprocessing pipeline, reproducible code (requirements.txt, fixed seeds), **technical report 6–10 pages** (problem, methods, experiment tables, plots, error analysis, model selection, limitations), working app, **experiment log including unsuccessful trials**, Git history, individual contribution statement, **AI-use disclosure**.

Rubric: data understanding 10, preprocessing/leakage 10, model implementation 20, experiments 20, interpretation/error analysis 10, code/reproducibility 5, app 5, individual defense 20.

## Dataset (already downloaded)
- `data/telco_churn.csv` — IBM Telco Customer Churn, 7,043 rows, 21 columns.
- Source: https://github.com/IBM/telco-customer-churn-on-icp4d (data/Telco-Customer-Churn.csv)
- Target: `Churn` (Yes=1 / No=0), ~26.5% positive → imbalanced, use stratification.
- Known issues: `customerID` is an ID → drop. `TotalCharges` is a string with ~11 blank values (customers with tenure 0) → convert to numeric, handle as missing inside the pipeline. `SeniorCitizen` is 0/1 numeric. `TotalCharges ≈ tenure × MonthlyCharges` (correlated, discuss). Check for leakage and say clearly in the report that no column is recorded after the churn event.

## Problem framing (confirm with Rashid before Phase 1 ends)
- User: telecom retention team. Decision: whether to give a customer a retention offer.
- Cost assumption (document as assumption, test sensitivity): FN (missed churner, lost customer) cost = 5, FP (offer given to a loyal customer) cost = 1. Threshold minimizes expected cost on validation.

## Environment (Windows)
- PowerShell in VS Code. Python 3.12.
- `python -m venv .venv` → `.venv\Scripts\Activate.ps1` → `pip install -r requirements.txt`
- Libraries: numpy, pandas, scikit-learn, matplotlib, seaborn, streamlit, joblib, jupyter. Pin versions in requirements.txt.
- `RANDOM_STATE = 42` everywhere (one place: `src/config.py`).

## Project structure
```
data/telco_churn.csv
docs/project_brief.pdf
notebooks/01_eda.ipynb          # EDA: missing, outliers, imbalance, correlations, leakage check
src/config.py                   # paths, seed, feature lists, cost values
src/data.py                     # load + clean + fixed stratified split (save test indices to data/split_indices.json)
src/preprocessing.py            # ColumnTransformer (impute, one-hot, scale)
src/knn_scratch.py              # NumPy KNN + verification against sklearn
src/models.py                   # the 5+ classifiers + Dummy baseline
experiments/e1_scaling.py ... e5_robustness.py
experiments/final_eval.py       # the ONLY script that touches the test set
app/app.py                      # Streamlit
models/                         # saved final pipeline (joblib)
reports/figures/, reports/tables/
report/report.md                # technical report draft (converted to docx/pdf at the end)
README.md, requirements.txt, .gitignore
DATA_DICTIONARY.md, EXPERIMENT_LOG.md, NOTES.md, AI_DISCLOSURE.md, CONTRIBUTIONS.md
```

## Plan (phases)
0. Setup: venv, requirements.txt, .gitignore (.venv, __pycache__, models/*.joblib optional), README, git init + first commit, connect to Rashid's GitHub repo (he does the login).
1. EDA notebook + DATA_DICTIONARY.md + problem framing.
2. data.py / preprocessing.py / split + baseline (Dummy) with CV.
3. knn_scratch.py + verification test (+ tiny hand-traceable example, like the slide example x=5, K=1..5).
4. Five models with CV (StratifiedKFold, 5 folds) → comparison table.
5. Experiments E1–E5.
6. final_eval.py on test set (once) + error analysis (look at misclassified customers).
7. Streamlit app.
8. Report (6–10 pages), EXPERIMENT_LOG cleanup, AI_DISCLOSURE, CONTRIBUTIONS.

## Rules
- Never fit anything on test data. Never pick a threshold, feature set or hyperparameter using test data.
- Every number in the report must come from a script output saved under reports/tables or reports/figures.
- Log **every** trial in EXPERIMENT_LOG.md including failed / worse ones (date, what changed, result, conclusion).
- Commit after each phase with a clear message. Small, meaningful commits (the Git history is graded).
- Do not invent results. If something fails, say so and log it.
- `CONTRIBUTIONS.md`: write only what Rashid tells you each person actually did. Do not make up contributions for the teammate — ask Rashid.
- `AI_DISCLOSURE.md`: state honestly that Claude (Anthropic) assisted with code and writing, and that the student reviewed, ran and can explain every part.

## NOTES.md (in Arabic, for the defense)
For each phase add: what we did and why, the key code lines explained, and a **"إذا الدكتور غيّر..." section**: predicted effect of changing K, max_depth, removing a strong feature (e.g. Contract, tenure), changing the threshold, removing scaling — and how to run it (exact file + line + command). Include one fully hand-worked KNN trace on 5–6 training points.
