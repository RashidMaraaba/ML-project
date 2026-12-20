"""Phase 4: compare 6 classifiers + the best baseline with 5-fold stratified CV (training set only).

All models use the same preprocessing Pipeline and the same 5 folds. KNN here is OUR KNNScratch.
Label metrics (precision, recall, F1, cost) use the default threshold 0.5; the cost-based
threshold is chosen later in E4. ROC-AUC / PR-AUC do not depend on a threshold.

Run from the project root:   python -m experiments.compare_models
Outputs: reports/tables/model_comparison_cv.csv, reports/figures/model_comparison_cv.png
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, data, plotting
from src.evaluation import cross_val_with_oof, metrics_at_threshold
from src.models import get_classifiers, make_pipeline

pd.set_option("display.width", 220)

X_train, X_test, y_train, y_test = data.load_train_test()
del X_test, y_test   # the test set is NOT used here

rows = []
for name, clf in get_classifiers(use_scratch_knn=True).items():
    start = time.time()
    oof, folds = cross_val_with_oof(make_pipeline(clf), X_train, y_train)
    seconds = time.time() - start

    m = metrics_at_threshold(y_train, oof, threshold=0.5)     # pooled out-of-fold predictions
    rows.append({
        "model": name,
        "roc_auc": folds["val_roc_auc"].mean(), "roc_auc_std": folds["val_roc_auc"].std(),
        "pr_auc": folds["val_pr_auc"].mean(),
        "train_roc_auc": folds["train_roc_auc"].mean(),
        "precision@0.5": m["precision"], "recall@0.5": m["recall"], "f1@0.5": m["f1"],
        "accuracy@0.5": m["accuracy"],
        "TP": m["TP"], "FP": m["FP"], "FN": m["FN"], "TN": m["TN"],
        "cost@0.5": m["cost_per_customer"],
        "seconds": seconds,
    })
    print(f"{name:28s} ROC-AUC {rows[-1]['roc_auc']:.4f}  cost@0.5 {m['cost_per_customer']:.4f}"
          f"  ({seconds:.1f} s)")

table = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).round(4)
table.to_csv(config.TABLES_DIR / "model_comparison_cv.csv", index=False)
print()
print(f"5-fold CV on the training set (n = {len(y_train)}); cost FN = {config.COST_FN}, FP = {config.COST_FP}")
print(table.drop(columns=["TN"]).to_string(index=False))

# ---------------- Figure: ROC-AUC and cost per customer, one panel each ----------------
plotting.setup()
models = table[table["model"] != "Baseline: offer everyone"].iloc[::-1]   # best at the top
baseline_cost = table.loc[table["model"] == "Baseline: offer everyone", "cost@0.5"].iloc[0]
y_pos = np.arange(len(models))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
ax1.barh(y_pos, models["roc_auc"], xerr=models["roc_auc_std"], height=0.55,
         color=plotting.COLORS[0], error_kw={"ecolor": plotting.INK_2, "lw": 1, "capsize": 3})
for y, v, sd in zip(y_pos, models["roc_auc"], models["roc_auc_std"]):
    ax1.text(v + sd + 0.008, y, f"{v:.3f}", va="center", fontsize=9, color=plotting.INK)
ax1.axvline(0.5, color=plotting.INK_2, ls="--", lw=1)
ax1.text(0.505, -0.85, "random = 0.5", fontsize=8, color=plotting.INK_2)
ax1.set_ylim(-1.1, len(models) - 0.5)
ax1.set_xlim(0.45, 0.92)
ax1.set_yticks(y_pos, models["model"])
ax1.set_xlabel("ROC-AUC (mean ± std over 5 folds, higher is better)")
ax1.set_title("Ranking quality")
ax1.grid(axis="y", visible=False)

ax2.barh(y_pos, models["cost@0.5"], height=0.55, color=plotting.COLORS[0])
for y, v in zip(y_pos, models["cost@0.5"]):
    ax2.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=9, color=plotting.INK)
ax2.axvline(baseline_cost, color=plotting.INK_2, ls="--", lw=1)
ax2.text(baseline_cost + 0.01, -0.85, f"offer everyone = {baseline_cost:.3f}",
         fontsize=8, color=plotting.INK_2)
ax2.set_xlim(0, max(models["cost@0.5"].max(), baseline_cost) * 1.25)
ax2.set_xlabel(f"cost per customer at threshold 0.5 (FN = {config.COST_FN}, FP = {config.COST_FP}; lower is better)")
ax2.set_title("Decision cost before threshold tuning")
ax2.grid(axis="y", visible=False)

fig.suptitle("Phase 4 - classifiers, 5-fold stratified CV on the training set", x=0.01, ha="left",
             fontsize=12, color=plotting.INK)
fig.tight_layout()
plotting.save(fig, "model_comparison_cv.png", config.FIGURES_DIR)
