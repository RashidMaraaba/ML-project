"""E2: all features vs a selected subset (mutual information) vs PCA (training set, 5-fold CV).

Selection and PCA are steps INSIDE the Pipeline, so in every CV fold they are fitted on the
4 training folds only:   preprocess -> [SelectKBest(mutual_info) | PCA] -> classifier
Models: Logistic Regression (best in Phase 4) and KNN K=25 (distance-based, sklearn_knn).

Run from the project root:   python -m experiments.e2_feature_selection
Outputs: reports/tables/e2_feature_selection.csv, e2_selected_features.csv,
         reports/figures/e2_feature_selection.png
"""
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import config, data, plotting
from src.evaluation import cross_val_with_oof, get_cv, metrics_at_threshold
from src.models import sklearn_knn
from src.preprocessing import make_preprocessor

pd.set_option("display.width", 200)

X_train, X_test, y_train, y_test = data.load_train_test()
del X_test, y_test   # the test set is NOT used here

# mutual_info_classif uses random noise internally -> fix its seed
mi_score = partial(mutual_info_classif, random_state=config.RANDOM_STATE)

MODELS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
    "KNN (K=25)": lambda: sklearn_knn(k=25),
}
K_SELECT = [5, 10, 15, 20, 30]
N_PCA = [2, 5, 10, 20, 30]


def build(method, n, make_clf):
    steps = [("pre", make_preprocessor(drop_features=["TotalCharges"] if method == "drop TotalCharges"
                                       else None))]
    if method == "mutual information":
        steps.append(("select", SelectKBest(mi_score, k=n)))
    elif method == "PCA":
        steps.append(("pca", PCA(n_components=n, random_state=config.RANDOM_STATE)))
    steps.append(("clf", make_clf()))
    return Pipeline(steps)


settings = [("all features", 45)] + [("drop TotalCharges", 44)] \
    + [("mutual information", k) for k in K_SELECT] + [("PCA", n) for n in N_PCA]

rows = []
for model_name, make_clf in MODELS.items():
    for method, n in settings:
        oof, folds = cross_val_with_oof(build(method, n, make_clf), X_train, y_train)
        m = metrics_at_threshold(y_train, oof, 0.5)
        rows.append({"model": model_name, "method": method, "n_features": n,
                     "roc_auc": folds["val_roc_auc"].mean(), "roc_auc_std": folds["val_roc_auc"].std(),
                     "pr_auc": folds["val_pr_auc"].mean(), "cost@0.5": m["cost_per_customer"]})
        print(f"{model_name:20s} {method:20s} n={n:2d}  ROC-AUC {rows[-1]['roc_auc']:.4f}")

table = pd.DataFrame(rows).round(4)
table.to_csv(config.TABLES_DIR / "e2_feature_selection.csv", index=False)
print()
print(table.to_string(index=False))

# ---------- Which columns does mutual information keep (k=10)? Fitted per fold, train folds only ----------
print()
counts = {}
for fit_idx, _ in get_cv().split(X_train, y_train):
    pipe = Pipeline([("pre", make_preprocessor()), ("select", SelectKBest(mi_score, k=10))])
    pipe.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])
    names = pipe.named_steps["pre"].get_feature_names_out()[pipe.named_steps["select"].get_support()]
    for name in names:
        counts[name] = counts.get(name, 0) + 1
chosen = pd.Series(counts, name="folds_selected_out_of_5").sort_values(ascending=False)
chosen.to_csv(config.TABLES_DIR / "e2_selected_features.csv", index_label="column")
print("Columns kept by SelectKBest(mutual information, k=10) in each of the 5 folds:")
print(chosen.to_string())

# ---------- Figure: ROC-AUC vs number of features, one panel per model ----------
plotting.setup()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, model_name in zip(axes, MODELS):
    t = table[table["model"] == model_name]
    all_auc = t.loc[t["method"] == "all features", "roc_auc"].iloc[0]
    ax.axhline(all_auc, color=plotting.INK_2, ls="--", lw=1)
    ax.text(31, all_auc + 0.003, f"all 45 columns = {all_auc:.3f}", fontsize=8, color=plotting.INK_2,
            ha="right")
    for method, color, marker in [("mutual information", plotting.COLORS[0], "o"),
                                  ("PCA", plotting.COLORS[1], "s")]:
        s = t[t["method"] == method]
        ax.plot(s["n_features"], s["roc_auc"], color=color, marker=marker, markersize=6, label=method)
    ax.set_title(model_name)
    ax.set_xlabel("number of columns kept / PCA components")
    ax.set_xticks([2, 5, 10, 15, 20, 30])
axes[0].set_ylabel("ROC-AUC (5-fold CV)")
axes[0].legend(loc="lower right")
fig.suptitle("E2 - feature selection (mutual information) and PCA, fitted inside each CV fold",
             x=0.01, ha="left", fontsize=12, color=plotting.INK)
fig.tight_layout()
plotting.save(fig, "e2_feature_selection.png", config.FIGURES_DIR)
