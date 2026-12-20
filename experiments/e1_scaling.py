"""E1: raw vs standard-scaled numeric features (training set, 5-fold CV).

Distance-based models (KNN, SVM-RBF) are compared with and without StandardScaler on the
3 numeric columns. Logistic Regression and Random Forest are run as controls (RF splits on one
feature at a time, so scaling should not change it).
The one-hot columns are 0/1 in both settings; only tenure, MonthlyCharges, TotalCharges change.

Also measured: how much each feature group contributes to the squared Euclidean distance
between two random customers (average of (a_j - b_j)^2 over pairs = 2 * variance of column j).

Run from the project root:   python -m experiments.e1_scaling
Outputs: reports/tables/e1_scaling.csv, e1_distance_share.csv, reports/figures/e1_scaling.png
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

from src import config, data, plotting
from src.evaluation import cross_val_with_oof, metrics_at_threshold
from src.models import make_pipeline, sklearn_knn
from src.preprocessing import make_preprocessor

pd.set_option("display.width", 200)

X_train, X_test, y_train, y_test = data.load_train_test()
del X_test, y_test   # the test set is NOT used here

# ---------- Part 1: who dominates the distance? ----------
rows = []
for scale in [False, True]:
    pre = make_preprocessor(scale=scale).fit(X_train)
    Xt = pre.transform(X_train)
    names = pre.get_feature_names_out()
    contrib = 2 * Xt.var(axis=0)                       # expected (a_j - b_j)^2 for a random pair
    share = 100 * contrib / contrib.sum()
    for col in config.NUMERIC_FEATURES:
        rows.append({"setting": "scaled" if scale else "raw", "feature": col,
                     "std": Xt[:, list(names).index(col)].std(),
                     "share_of_distance_%": share[list(names).index(col)]})
    numeric_mask = np.isin(names, config.NUMERIC_FEATURES)
    rows.append({"setting": "scaled" if scale else "raw", "feature": "all 42 other columns (one-hot + SeniorCitizen)",
                 "std": np.nan, "share_of_distance_%": share[~numeric_mask].sum()})
share_table = pd.DataFrame(rows).round(4)
share_table.to_csv(config.TABLES_DIR / "e1_distance_share.csv", index=False)
print("Share of the squared Euclidean distance between two random customers:")
print(share_table.to_string(index=False))
print()

# ---------- Part 2: CV performance raw vs scaled ----------
models = {
    "KNN (K=5)": lambda: sklearn_knn(k=5),
    "KNN (K=25)": lambda: sklearn_knn(k=25),
    "SVM (RBF)": lambda: CalibratedClassifierCV(SVC(kernel="rbf", random_state=config.RANDOM_STATE),
                                                method="sigmoid", ensemble=False),
    "Logistic Regression (control)": lambda: LogisticRegression(max_iter=5000),
    "Random Forest (control)": lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                              random_state=config.RANDOM_STATE),
}

rows = []
for name, make_clf in models.items():
    for scale in [False, True]:
        start = time.time()
        oof, folds = cross_val_with_oof(make_pipeline(make_clf(), scale=scale), X_train, y_train)
        m = metrics_at_threshold(y_train, oof, 0.5)
        rows.append({"model": name, "features": "scaled" if scale else "raw",
                     "roc_auc": folds["val_roc_auc"].mean(), "roc_auc_std": folds["val_roc_auc"].std(),
                     "pr_auc": folds["val_pr_auc"].mean(), "recall@0.5": m["recall"],
                     "precision@0.5": m["precision"], "cost@0.5": m["cost_per_customer"],
                     "seconds": time.time() - start})
        print(f"{name:30s} {rows[-1]['features']:7s} ROC-AUC {rows[-1]['roc_auc']:.4f} "
              f"({rows[-1]['seconds']:.1f} s)")

table = pd.DataFrame(rows).round(4)
table.to_csv(config.TABLES_DIR / "e1_scaling.csv", index=False)
print()
print(table.to_string(index=False))

# ---------- Figure ----------
plotting.setup()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.5, 1]})

names = list(models)
y = np.arange(len(names))[::-1]
h = 0.36
for i, (setting, color) in enumerate([("raw", plotting.COLORS[1]), ("scaled", plotting.COLORS[0])]):
    vals = table[table["features"] == setting].set_index("model").loc[names, "roc_auc"]
    pos = y + (h / 2 + 0.02 if i == 0 else -h / 2 - 0.02)
    ax1.barh(pos, vals, height=h, color=color, label=setting)
    for p, v in zip(pos, vals):
        ax1.text(v + 0.004, p, f"{v:.3f}", va="center", fontsize=8, color=plotting.INK)
ax1.set_yticks(y, names)
ax1.set_xlim(0.5, 0.9)
ax1.set_xlabel("ROC-AUC (5-fold CV, higher is better)")
ax1.set_title("Raw vs scaled numeric features")
ax1.legend(loc="upper right")
ax1.grid(axis="y", visible=False)

# share of distance: stacked horizontal bar per setting
groups = config.NUMERIC_FEATURES + ["all 42 other columns (one-hot + SeniorCitizen)"]
labels = ["tenure", "MonthlyCharges", "TotalCharges", "42 one-hot / binary columns"]
colors = [plotting.COLORS[2], plotting.COLORS[3], plotting.COLORS[4], "#c2c2c2"]
for row_i, setting in enumerate(["scaled", "raw"]):
    left = 0
    shares = share_table[share_table["setting"] == setting].set_index("feature").loc[groups,
                                                                                   "share_of_distance_%"]
    for g, lab, col, s in zip(groups, labels, colors, shares):
        ax2.barh(row_i, s, left=left, height=0.5, color=col, edgecolor="white", linewidth=2,
                 label=lab if row_i == 0 else None)
        if s > 6:
            ax2.text(left + s / 2, row_i, f"{s:.0f}%", ha="center", va="center", fontsize=8,
                     color="#0b0b0b" if col == plotting.COLORS[3] else "white")
        left += s
ax2.set_yticks([0, 1], ["scaled", "raw"])
ax2.set_xlim(0, 100)
ax2.set_xlabel("share of squared distance between two random customers (%)")
ax2.set_title("Who decides the KNN distance?")
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
ax2.grid(visible=False)

fig.suptitle("E1 - effect of feature scaling (training set, 5-fold CV)", x=0.01, ha="left",
             fontsize=12, color=plotting.INK)
fig.tight_layout()
plotting.save(fig, "e1_scaling.png", config.FIGURES_DIR)
