"""Phase 2: preprocessing check + Dummy baselines with 5-fold stratified CV (training set only).

Run from the project root:   python -m experiments.baseline
Output: reports/tables/baseline_cv.csv
"""
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src import config, data
from src.evaluation import metrics_at_threshold, oof_scores, results_table
from src.preprocessing import make_preprocessor

X_train, X_test, y_train, y_test = data.load_train_test()
del X_test, y_test   # the test set is NOT used here

# ---------- 1. What does the preprocessor produce? ----------
pre = make_preprocessor(scale=True)
Xt = pre.fit_transform(X_train)
names = pre.get_feature_names_out()
print(f"Input: {X_train.shape[1]} columns  ->  after preprocessing: {Xt.shape[1]} columns")
print("numeric + binary:", list(names[:4]))
print("first one-hot columns:", list(names[4:10]), "...")
print("missing values after preprocessing:", int((Xt != Xt).sum()))
print("TotalCharges median used for imputation (all train rows): %.2f"
      % pre.named_transformers_["num"].named_steps["impute"].statistics_[2])
print()

# ---------- 2. Dummy baselines = simple business rules ----------
baselines = {
    "Never offer (most_frequent)": DummyClassifier(strategy="most_frequent"),
    "Offer everyone (constant=1)": DummyClassifier(strategy="constant", constant=1),
    "Random (stratified)": DummyClassifier(strategy="stratified", random_state=config.RANDOM_STATE),
}

rows = []
for name, clf in baselines.items():
    model = Pipeline([("pre", make_preprocessor(scale=True)), ("clf", clf)])
    scores = oof_scores(model, X_train, y_train)          # 5-fold out-of-fold
    row = {"model": name}
    row.update(metrics_at_threshold(y_train, scores, threshold=0.5))
    rows.append(row)

table = results_table(rows)
table.to_csv(config.TABLES_DIR / "baseline_cv.csv", index=False)
print(f"5-fold CV on the training set (n = {len(y_train)}), cost FN = {config.COST_FN}, FP = {config.COST_FP}")
print(table[["model", "accuracy", "precision", "recall", "f1", "roc_auc",
             "TP", "FP", "FN", "TN", "cost_per_customer"]].to_string(index=False))
