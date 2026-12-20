# Experiment Log

Every trial is recorded here, including failed or worse ones.
Format: date · what changed · result · conclusion.

| Date | Phase | What was tried / changed | Result | Conclusion |
|------|-------|--------------------------|--------|------------|
| 2026-12-20 | 0 | Created venv with the `python` on PATH | It was MSYS2 Python (`C:\msys64\ucrt64\bin\python.exe`); the venv had a Linux layout (`bin/` instead of `Scripts/`) | Removed it; the project needs the official Windows Python 3.12 so scikit-learn wheels install with pip |
| 2026-12-20 | 0 | Installed official Python 3.12.10 (per-user, not on PATH), created `.venv` from it, installed and pinned libraries | All imports work; dataset loads: 7,043 × 21, Churn No 73.5% / Yes 26.5%; 19 features listed in `src/config.py` | Environment ready and reproducible |
| 2026-12-20 | 1 | Problem framing confirmed with Rashid: retention team, offer yes/no, FN = 5, FP = 1. Added sensitivity values FN ∈ {3, 5, 10} to config | — | Sensitivity will be run in E4 on out-of-fold predictions |
| 2026-12-20 | 1 | Fixed stratified 80/20 split created early (moved from Phase 2) so EDA relationships use train only | train 5,634 / test 1,409, both 26.5% churn; re-running gives identical indices | EDA has no test-set peeking |
| 2026-12-20 | 1 | EDA (`notebooks/01_eda.ipynb`) | 11 blank TotalCharges = the 11 tenure-0 customers; 0 IQR outliers; 22 feature-identical rows with different IDs (kept); TotalCharges vs tenure×MonthlyCharges corr 0.9996; best univariate AUC 0.740 (Contract) | No leakage found; impute TotalCharges in pipeline; no outlier removal; test dropping TotalCharges / weak features in E2 |
| 2026-12-20 | 1 | First draft of the EDA text claimed best univariate AUC "about 0.75–0.8" before seeing the output | Actual value 0.740 | Corrected the text; rule kept: write conclusions only after reading the output |
