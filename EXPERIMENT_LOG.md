# Experiment Log

Every trial is recorded here, including failed or worse ones.
Format: date · what changed · result · conclusion.

| Date | Phase | What was tried / changed | Result | Conclusion |
|------|-------|--------------------------|--------|------------|
| 2026-12-20 | 0 | Created venv with the `python` on PATH | It was MSYS2 Python (`C:\msys64\ucrt64\bin\python.exe`); the venv had a Linux layout (`bin/` instead of `Scripts/`) | Removed it; the project needs the official Windows Python 3.12 so scikit-learn wheels install with pip |
| 2026-12-20 | 0 | Installed official Python 3.12.10 (per-user, not on PATH), created `.venv` from it, installed and pinned libraries | All imports work; dataset loads: 7,043 × 21, Churn No 73.5% / Yes 26.5%; 19 features listed in `src/config.py` | Environment ready and reproducible |
