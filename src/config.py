"""Project-wide settings. Every script imports from here, so there is ONE place to change things."""
from pathlib import Path

# ---- Reproducibility ----
RANDOM_STATE = 42          # used for the split, CV folds and every model with randomness
TEST_SIZE = 0.20           # 20% stratified holdout test set
N_FOLDS = 5                # StratifiedKFold folds for cross-validation

# ---- Paths ----
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telco_churn.csv"
SPLIT_PATH = ROOT / "data" / "split_indices.json"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
TABLES_DIR = ROOT / "reports" / "tables"

# ---- Columns ----
ID_COL = "customerID"      # identifier, not a feature -> dropped
TARGET = "Churn"           # Yes -> 1, No -> 0

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_NUMERIC_FEATURES = ["SeniorCitizen"]   # already 0/1
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]

# Features to leave out of the model (e.g. ["Contract"] to test removing a strong feature).
# Empty list = use all 19 features.
DROP_FEATURES = []

# ---- Cost of errors (ASSUMPTION, sensitivity is tested later) ----
COST_FN = 5   # missed churner -> customer lost
COST_FP = 1   # retention offer given to a customer who would have stayed
# Sensitivity analysis (E4): the threshold is re-chosen for each FN cost, with COST_FP = 1
COST_FN_SENSITIVITY = [3, 5, 10]
