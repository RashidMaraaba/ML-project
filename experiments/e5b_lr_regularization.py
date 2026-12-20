"""E5b (follow-up to E5): why is Logistic Regression fragile, and can regularization fix it?

E5 showed the tuned LR (alpha = 0.001, almost no penalty) breaks when MonthlyCharges is scaled
or the numeric columns get noisy. Its coefficients show why: MonthlyCharges = -2.59 while
InternetService_Fiber optic = +1.59. MonthlyCharges is almost a sum of the service prices, so the
model learned two large weights that cancel each other. Changing ONE of them breaks the balance.

Here each LR variant gets its own threshold (chosen on its CLEAN out-of-fold scores, as in E4),
and is then evaluated on damaged copies of the validation folds (same damage as in E5).
Variants: alpha 0.001 (E3 tuned), 1 (default), 10 (strong), and alpha 0.001 without MonthlyCharges.
Random Forest is included as the reference.

Run from the project root:   python -m experiments.e5b_lr_regularization
Outputs: reports/tables/e5b_lr_regularization.csv, e5b_lr_coefficients.csv
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src import config, data
from src.evaluation import best_threshold, cross_val_with_oof, get_cv, metrics_at_threshold
from src.models import get_tuned_classifiers, make_pipeline
from src.perturb import add_missing, add_noise, scale_monthly

pd.set_option("display.width", 200)

X_train, X_test, y_train, y_test = data.load_train_test()
del X_test, y_test   # the test set is NOT used here
y = y_train.to_numpy()

VARIANTS = {
    "LR alpha=0.001 (E3)": (lambda: LogisticRegression(max_iter=1000, alpha=0.001), None),
    "LR alpha=1": (lambda: LogisticRegression(max_iter=1000, alpha=1), None),
    "LR alpha=10": (lambda: LogisticRegression(max_iter=1000, alpha=10), None),
    "LR alpha=0.001, no MonthlyCharges": (lambda: LogisticRegression(max_iter=1000, alpha=0.001),
                                          ["MonthlyCharges"]),
    "Random Forest (E3)": (lambda: get_tuned_classifiers()["Random Forest"], None),
}

# ---- coefficients of the LR variants (fitted on the whole training set, for explanation only) ----
coefs = {}
for name, (make_clf, drop) in VARIANTS.items():
    if name.startswith("LR"):
        p = make_pipeline(make_clf(), drop_features=drop).fit(X_train, y_train)
        coefs[name] = pd.Series(p.named_steps["clf"].coef_[0], p.named_steps["pre"].get_feature_names_out())
coef_table = pd.DataFrame(coefs).round(3)
coef_table.to_csv(config.TABLES_DIR / "e5b_lr_coefficients.csv")
print(coef_table.loc[["tenure", "MonthlyCharges", "TotalCharges", "InternetService_Fiber optic",
                      "InternetService_No", "StreamingTV_Yes", "Contract_Month-to-month"]].to_string())
print("largest |coefficient|:", coef_table.abs().max().to_dict())
print()

# ---- 1. threshold per variant from its clean OOF scores ----
thresholds = {}
for name, (make_clf, drop) in VARIANTS.items():
    oof, _ = cross_val_with_oof(make_pipeline(make_clf(), drop_features=drop), X_train, y_train)
    thresholds[name], _ = best_threshold(y, oof)

# ---- 2. clean + damaged validation folds ----
SCENARIOS = [("clean", None), ("missing 30%", 0.3), ("noise sigma=1.0", 1.0), ("MonthlyCharges x1.3", 1.3)]
collected = {}
for fold, (fit_idx, val_idx) in enumerate(get_cv().split(X_train, y_train)):
    X_fit, y_fit = X_train.iloc[fit_idx], y_train.iloc[fit_idx]
    X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]
    col_std = X_fit[config.NUMERIC_FEATURES].astype(float).std()
    for name, (make_clf, drop) in VARIANTS.items():
        model = make_pipeline(make_clf(), drop_features=drop).fit(X_fit, y_fit)
        for scenario, value in SCENARIOS:
            rng = np.random.default_rng(config.RANDOM_STATE + fold)    # same damage as E5
            Xp = X_val
            if scenario.startswith("missing"):
                Xp = add_missing(X_val, value, rng)
            elif scenario.startswith("noise"):
                Xp = add_noise(X_val, value, rng, col_std)
            elif scenario.startswith("MonthlyCharges"):
                Xp = scale_monthly(X_val, value)
            collected.setdefault((name, scenario), []).append((y_val.to_numpy(), model.predict_proba(Xp)[:, 1]))

rows = []
for (name, scenario), parts in collected.items():
    yt = np.concatenate([p[0] for p in parts])
    s = np.concatenate([p[1] for p in parts])
    m = metrics_at_threshold(yt, s, thresholds[name])
    rows.append({"variant": name, "scenario": scenario, "threshold": thresholds[name],
                 "roc_auc": roc_auc_score(yt, s), "cost": m["cost_per_customer"], "recall": m["recall"]})
table = pd.DataFrame(rows).round(4)
table.to_csv(config.TABLES_DIR / "e5b_lr_regularization.csv", index=False)
print(table.pivot(index="variant", columns="scenario", values="cost")[[s for s, _ in SCENARIOS]].to_string())
print()
print(table.to_string(index=False))
