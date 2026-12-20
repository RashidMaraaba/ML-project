"""E3: hyperparameter tuning with cross-validation + underfitting / overfitting curves.

Part 1 - validation curves (train vs validation ROC-AUC, 5-fold CV):
         KNN: K = 1 ... 301 (majority vote)      Decision Tree: max_depth = 1 ... 25
Part 2 - GridSearchCV (5-fold, ROC-AUC) for all six classifiers; best parameters saved to
         reports/tables/e3_best_params.json and used by E4 / E5 / final evaluation.

Note: the best CV score of a grid search is slightly optimistic, because the same folds pick
the parameters and measure them. The unbiased estimate comes from the untouched test set (Phase 6).

Run from the project root:   python -m experiments.e3_tuning
Outputs: reports/tables/e3_validation_curves.csv, e3_grid_search.csv, e3_best_params.json,
         reports/figures/e3_validation_curves.png
"""
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

from src import config, data, plotting
from src.evaluation import cross_val_with_oof, get_cv
from src.models import get_classifiers, make_pipeline, sklearn_knn

pd.set_option("display.width", 220)

X_train, X_test, y_train, y_test = data.load_train_test()
del X_test, y_test   # the test set is NOT used here

# ======================= Part 1: validation curves =======================
K_VALUES = [1, 3, 5, 7, 11, 15, 21, 31, 41, 51, 75, 101, 151, 201, 301]
DEPTHS = list(range(1, 16)) + [20, 25]

rows = []
for k in K_VALUES:
    _, folds = cross_val_with_oof(make_pipeline(sklearn_knn(k=k)), X_train, y_train)
    rows.append({"model": "KNN", "param": "K", "value": k,
                 "train_roc_auc": folds["train_roc_auc"].mean(), "val_roc_auc": folds["val_roc_auc"].mean(),
                 "val_std": folds["val_roc_auc"].std()})
for depth in DEPTHS:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=config.RANDOM_STATE)
    _, folds = cross_val_with_oof(make_pipeline(tree), X_train, y_train)
    rows.append({"model": "Decision Tree", "param": "max_depth", "value": depth,
                 "train_roc_auc": folds["train_roc_auc"].mean(), "val_roc_auc": folds["val_roc_auc"].mean(),
                 "val_std": folds["val_roc_auc"].std()})
curves = pd.DataFrame(rows).round(4)
curves["gap"] = (curves["train_roc_auc"] - curves["val_roc_auc"]).round(4)
curves.to_csv(config.TABLES_DIR / "e3_validation_curves.csv", index=False)
print(curves.to_string(index=False))

# Figure: one panel per model, train and validation lines
plotting.setup()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, model, xlabel, logx in [(axes[0], "KNN", "K (number of neighbours, log scale)", True),
                                (axes[1], "Decision Tree", "max_depth", False)]:
    c = curves[curves["model"] == model]
    best = c.loc[c["val_roc_auc"].idxmax()]
    ax.plot(c["value"], c["train_roc_auc"], color=plotting.COLORS[1], marker="o", markersize=5,
            label="training folds")
    ax.plot(c["value"], c["val_roc_auc"], color=plotting.COLORS[0], marker="o", markersize=5,
            label="validation fold")
    ax.fill_between(c["value"], c["val_roc_auc"] - c["val_std"], c["val_roc_auc"] + c["val_std"],
                    color=plotting.COLORS[0], alpha=0.12, linewidth=0)
    ax.axvline(best["value"], color=plotting.INK_2, ls="--", lw=1)
    ax.annotate(f"best = {best['value']:g}\nval {best['val_roc_auc']:.3f}",
                xy=(best["value"], best["val_roc_auc"]), xytext=(8, -38), textcoords="offset points",
                fontsize=8, color=plotting.INK)
    if logx:
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("ROC-AUC (mean of 5 folds)")
    ax.set_ylim(0.6, 1.01)
    if model == "KNN":
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.1))   # empty area under the curves
    else:
        ax.legend(loc="center right")
axes[0].set_title("KNN: small K overfits, large K over-smooths")
axes[0].text(1.1, 0.615, "overfitting", fontsize=8, color=plotting.INK_2)
axes[0].text(200, 0.615, "slight underfitting", fontsize=8, color=plotting.INK_2, ha="center")
axes[1].set_title("Decision Tree: shallow underfits, deep overfits")
axes[1].text(0.5, 0.615, "underfitting", fontsize=8, color=plotting.INK_2)
axes[1].text(21, 0.615, "overfitting", fontsize=8, color=plotting.INK_2, ha="center")
fig.suptitle("E3 - training vs validation ROC-AUC (5-fold CV, band = ±1 std)", x=0.01, ha="left",
             fontsize=12, color=plotting.INK)
fig.tight_layout()
plotting.save(fig, "e3_validation_curves.png", config.FIGURES_DIR)

# ======================= Part 2: grid search for all six models =======================
# Grids were widened after a first run where several best values sat on the edge of the grid
# (see EXPERIMENT_LOG.md).
GRIDS = {
    "KNN": {"clf__n_neighbors": [25, 51, 75, 101, 151, 201], "clf__weights": ["uniform", "distance"]},
    "Naive Bayes": {"clf__var_smoothing": [1e-9, 1e-3, 1e-2, 1e-1, 0.3, 1.0, 3.0, 10.0]},
    "Decision Tree": {"clf__max_depth": [4, 6, 8, 10, 12], "clf__min_samples_leaf": [20, 50, 100, 200]},
    "Random Forest": {"clf__max_depth": [None, 10], "clf__min_samples_leaf": [5, 20, 50, 100]},
    # alpha = 1/C = strength of the L2 penalty (C is deprecated in scikit-learn 1.10)
    "Logistic Regression": {"clf__alpha": [0.001, 0.01, 0.1, 1, 10, 100]},
    "SVM (RBF)": {"clf__estimator__C": [0.03, 0.1, 0.3, 1], "clf__estimator__gamma": [0.003, 0.01, 0.03]},
}
defaults = get_classifiers()
default_names = {"KNN": "KNN (K=5)", "Naive Bayes": "Naive Bayes", "Decision Tree": "Decision Tree",
                 "Random Forest": "Random Forest", "Logistic Regression": "Logistic Regression",
                 "SVM (RBF)": "SVM (RBF)"}

rows, best_params = [], {}
for name, grid in GRIDS.items():
    start = time.time()
    if name == "KNN":
        # The 1/d^2 vote is a function inside sklearn_knn(weights="distance"), so instead of putting
        # "weights" in the grid we run one search per vote type and keep the better one.
        k_grid = {"clf__n_neighbors": grid["clf__n_neighbors"]}
        results = []
        for vote in grid["clf__weights"]:
            gs = GridSearchCV(make_pipeline(sklearn_knn(weights=vote)), k_grid, cv=get_cv(),
                              scoring="roc_auc", return_train_score=True, n_jobs=-1)
            gs.fit(X_train, y_train)
            results.append((gs.best_score_, vote, gs))
        score, vote, gs = max(results, key=lambda r: r[0])
        params = {"n_neighbors": gs.best_params_["clf__n_neighbors"], "weights": vote}
    else:
        gs = GridSearchCV(make_pipeline(defaults[default_names[name]]), grid, cv=get_cv(), scoring="roc_auc",
                          return_train_score=True, n_jobs=-1)
        gs.fit(X_train, y_train)
        params = {k.split("__")[-1]: v for k, v in gs.best_params_.items()}
    rows.append({"model": name, "best_params": json.dumps(params), "val_roc_auc": gs.best_score_,
                 "val_std": gs.cv_results_["std_test_score"][gs.best_index_],
                 "train_roc_auc": gs.cv_results_["mean_train_score"][gs.best_index_],
                 "n_combinations": len(gs.cv_results_["params"]) * (2 if name == "KNN" else 1),
                 "seconds": time.time() - start})
    best_params[name] = params
    print(f"{name:20s} {json.dumps(params):55s} val ROC-AUC {gs.best_score_:.4f}  "
          f"({time.time() - start:.0f} s)")

grid_table = pd.DataFrame(rows).round(4)
default_auc = pd.read_csv(config.TABLES_DIR / "model_comparison_cv.csv").set_index("model")["roc_auc"]
grid_table["default_val_roc_auc"] = [default_auc[default_names[m]] for m in grid_table["model"]]
grid_table = grid_table.sort_values("val_roc_auc", ascending=False)
grid_table.to_csv(config.TABLES_DIR / "e3_grid_search.csv", index=False)
with open(config.TABLES_DIR / "e3_best_params.json", "w") as f:
    json.dump(best_params, f, indent=2)
print()
print(grid_table.to_string(index=False))
