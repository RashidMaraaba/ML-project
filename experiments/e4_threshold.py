"""E4: metrics, curves and a COST-BASED decision threshold, chosen on validation data only.

For the six tuned models (E3) we compute 5-fold out-of-fold (OOF) scores on the training set:
every customer's score comes from a model that did not see that customer. On these OOF scores:
  - precision, recall, F1, ROC-AUC, PR-AUC, confusion matrices
  - for every threshold 0.01 ... 0.99 the cost per customer = (5*FN + 1*FP) / n  -> lowest = chosen
  - sensitivity: the same for FN cost 3 and 10 (theory for calibrated scores: t = 1 / (1 + C_FN))
  - reliability (calibration) curves: can the score be read as a probability?
The model with the lowest cost at its own chosen threshold becomes the final model.
The test set is NOT used.

Run from the project root:   python -m experiments.e4_threshold
Outputs (reports/tables): e4_oof_scores.csv, e4_thresholds.csv, e4_sensitivity.csv, e4_final_choice.json
        (reports/figures): e4_curves.png, e4_confusion.png, e4_sensitivity.png, e4_calibration.png
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from src import config, data, plotting
from src.evaluation import (best_threshold, cost_curve, cost_per_customer, cross_val_with_oof,
                            get_cv, metrics_at_threshold)
from src.models import get_tuned_classifiers, make_pipeline

pd.set_option("display.width", 220)

X_train, X_test, y_train, y_test = data.load_train_test()
del X_test, y_test   # the test set is NOT used here
y = y_train.to_numpy()

# ---------------- 1. Out-of-fold scores for the six tuned models ----------------
models = get_tuned_classifiers()
oof = {}
for name, clf in models.items():
    oof[name], _ = cross_val_with_oof(make_pipeline(clf), X_train, y_train)
    print(f"OOF scores ready: {name}")
pd.DataFrame(oof, index=X_train.index).assign(Churn=y).to_csv(config.TABLES_DIR / "e4_oof_scores.csv")
fold_val_idx = [val for _, val in get_cv().split(X_train, y_train)]

# ---------------- 2. Metrics at 0.5 and at the cost-optimal threshold ----------------
rows = []
for name, s in oof.items():
    t, cost = best_threshold(y, s)
    m05 = metrics_at_threshold(y, s, 0.5)
    mt = metrics_at_threshold(y, s, t)
    fold_costs = [cost_per_customer(y[idx], (s[idx] >= t).astype(int)) for idx in fold_val_idx]
    rows.append({
        "model": name, "roc_auc": mt["roc_auc"], "pr_auc": mt["pr_auc"],
        "cost@0.5": m05["cost_per_customer"], "recall@0.5": m05["recall"],
        "precision@0.5": m05["precision"], "f1@0.5": m05["f1"],
        "threshold": t, "cost@t": cost, "cost@t_fold_std": np.std(fold_costs),
        "recall@t": mt["recall"], "precision@t": mt["precision"], "f1@t": mt["f1"],
        "accuracy@t": mt["accuracy"], "TP@t": mt["TP"], "FP@t": mt["FP"], "FN@t": mt["FN"], "TN@t": mt["TN"],
        "offers_%@t": 100 * (mt["TP"] + mt["FP"]) / len(y),
    })
table = pd.DataFrame(rows).sort_values("cost@t").round(4)
table.to_csv(config.TABLES_DIR / "e4_thresholds.csv", index=False)
print()
print(f"Cost FN = {config.COST_FN}, FP = {config.COST_FP}. Baseline 'offer everyone' = "
      f"{cost_per_customer(y, np.ones_like(y)):.4f} per customer")
print(table.to_string(index=False))

# ---------------- 3. Sensitivity to the FN cost ----------------
rows = []
for cost_fn in config.COST_FN_SENSITIVITY:
    everyone = cost_per_customer(y, np.ones_like(y), cost_fn=cost_fn)
    for name, s in oof.items():
        t, cost = best_threshold(y, s, cost_fn=cost_fn)
        m = metrics_at_threshold(y, s, t)
        rows.append({"cost_fn": cost_fn, "model": name, "theory_threshold": round(1 / (1 + cost_fn), 3),
                     "chosen_threshold": t, "cost": cost, "offer_everyone_cost": everyone,
                     "recall": m["recall"], "precision": m["precision"],
                     "offers_%": 100 * (m["TP"] + m["FP"]) / len(y)})
sens = pd.DataFrame(rows).round(4)
sens.to_csv(config.TABLES_DIR / "e4_sensitivity.csv", index=False)
print()
print(sens.to_string(index=False))

# ---------------- 4. Candidates (no automatic final choice) ----------------
# The lowest cost alone is not enough: if two models differ by less than the fold-to-fold std,
# the difference is noise. The final model is chosen after E5 (robustness), using calibration,
# stability and simplicity as tie-breakers - see EXPERIMENT_LOG.md.
best = table.iloc[0]
margin = best["cost@t_fold_std"]
candidates = table[table["cost@t"] <= best["cost@t"] + margin][["model", "threshold", "cost@t", "cost@t_fold_std"]]
with open(config.TABLES_DIR / "e3_best_params.json") as f:
    all_params = json.load(f)
cand_json = [{"model": r["model"], "params": all_params[r["model"]], "threshold": float(r["threshold"]),
              "cv_cost_per_customer": float(r["cost@t"]), "fold_std": float(r["cost@t_fold_std"])}
             for _, r in candidates.iterrows()]
with open(config.TABLES_DIR / "e4_candidates.json", "w") as f:
    json.dump({"cost_fn": config.COST_FN, "cost_fp": config.COST_FP,
               "rule": "cost within one fold-std of the lowest cost",
               "chosen_on": "5-fold out-of-fold scores of the training set (test set not used)",
               "candidates": cand_json}, f, indent=2)
print()
print(f"Lowest cost {best['cost@t']:.4f} ({best['model']}), fold std {margin:.4f}.")
print("Models within one fold-std of the lowest cost:")
print(candidates.to_string(index=False))

# ---------------- Figures ----------------
plotting.setup()
color = {name: plotting.COLORS[i] for i, name in enumerate(models)}     # fixed colour per model

# (a) ROC, PR and cost-vs-threshold
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.3))
for name, s in oof.items():
    fpr, tpr, _ = roc_curve(y, s)
    ax1.plot(fpr, tpr, color=color[name], lw=1.6, label=f"{name} ({table.set_index('model').loc[name, 'roc_auc']:.3f})")
    prec, rec, _ = precision_recall_curve(y, s)
    ax2.plot(rec, prec, color=color[name], lw=1.6, label=f"{name} ({table.set_index('model').loc[name, 'pr_auc']:.3f})")
    c = cost_curve(y, s)
    ax3.plot(c["threshold"], c["cost"], color=color[name], lw=1.6, label=name)
    r = table.set_index("model").loc[name]
    ax3.plot(r["threshold"], r["cost@t"], "o", color=color[name], markersize=7,
             markeredgecolor="white", markeredgewidth=1.5)
ax1.plot([0, 1], [0, 1], color=plotting.INK_2, ls="--", lw=1)
ax1.set(xlabel="false positive rate", ylabel="true positive rate (recall)", title="ROC curves (ROC-AUC)")
ax1.legend(loc="lower right", fontsize=8)
ax2.axhline(y.mean(), color=plotting.INK_2, ls="--", lw=1)
ax2.text(0.02, y.mean() + 0.015, f"no-skill = {y.mean():.3f}", fontsize=8, color=plotting.INK_2)
ax2.set(xlabel="recall", ylabel="precision", title="Precision-recall curves (PR-AUC)", ylim=(0, 1.02))
ax2.legend(loc="upper right", fontsize=8)
everyone = cost_per_customer(y, np.ones_like(y))
ax3.axhline(everyone, color=plotting.INK_2, ls="--", lw=1)
ax3.text(0.6, everyone + 0.02, f"offer everyone = {everyone:.3f}", fontsize=8, color=plotting.INK_2)
ax3.axvline(1 / (1 + config.COST_FN), color=plotting.INK_2, ls=":", lw=1)
ax3.text(1 / (1 + config.COST_FN) + 0.01, 1.25, "theory 1/6", fontsize=8, color=plotting.INK_2)
ax3.set(xlabel="decision threshold", ylabel=f"cost per customer (FN={config.COST_FN}, FP={config.COST_FP})",
        title="Cost vs threshold (dot = chosen)", ylim=(0.3, 1.4))
fig.suptitle("E4 - out-of-fold predictions on the training set (5-fold CV)", x=0.01, ha="left",
             fontsize=12, color=plotting.INK)
fig.tight_layout()
plotting.save(fig, "e4_curves.png", config.FIGURES_DIR)

# (b) confusion matrices of the two cheapest models: threshold 0.5 vs chosen threshold
def draw_confusion(ax, model_name, t):
    m = metrics_at_threshold(y, oof[model_name], t)
    cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=len(y))
    for i in range(2):
        for j in range(2):
            label = [["TN", "FP"], ["FN", "TP"]][i][j]
            ax.text(j, i, f"{label}\n{cm[i, j]}", ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > len(y) / 2 else plotting.INK)
    ax.set_xticks([0, 1], ["predicted: stays", "predicted: churns"])
    ax.set_yticks([0, 1], ["actual: stays", "actual: churns"])
    ax.grid(False)
    ax.set_title(f"{model_name}, threshold {t:.2f}\nrecall {m['recall']:.2f}, precision "
                 f"{m['precision']:.2f}, cost {m['cost_per_customer']:.3f}", fontsize=10)


top2 = table.iloc[:2]
fig, axes = plt.subplots(2, 2, figsize=(9, 7.6))
for row, (_, r) in enumerate(top2.iterrows()):
    draw_confusion(axes[row, 0], r["model"], 0.5)
    draw_confusion(axes[row, 1], r["model"], r["threshold"])
fig.suptitle(f"E4 - confusion matrices, threshold 0.5 vs cost-chosen (out-of-fold, n = {len(y)})",
             x=0.01, ha="left", fontsize=12, color=plotting.INK)
fig.tight_layout()
plotting.save(fig, "e4_confusion.png", config.FIGURES_DIR)

# (c) sensitivity: chosen threshold and recall vs FN cost
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
for name in models:
    d = sens[sens["model"] == name]
    ax1.plot(d["cost_fn"], d["chosen_threshold"], color=color[name], marker="o", markersize=6, label=name)
    ax2.plot(d["cost_fn"], d["recall"], color=color[name], marker="o", markersize=6, label=name)
fns = np.array(config.COST_FN_SENSITIVITY)
ax1.plot(fns, 1 / (1 + fns), color=plotting.INK, ls="--", lw=1.5, label="theory 1/(1+C_FN)")
ax1.set(xlabel="cost of a false negative (FP = 1)", ylabel="chosen threshold",
        title="Higher FN cost -> lower threshold", xticks=fns)
ax1.legend(handles=ax1.get_lines()[-1:], fontsize=8, loc="upper right")   # theory line only
ax2.legend(fontsize=8, loc="lower right")                                 # one legend for the models
ax2.set(xlabel="cost of a false negative (FP = 1)", ylabel="recall at chosen threshold",
        title="... -> more churners caught", xticks=fns)
fig.suptitle("E4 - sensitivity of the decision threshold to the cost assumption", x=0.01, ha="left",
             fontsize=12, color=plotting.INK)
fig.tight_layout()
plotting.save(fig, "e4_sensitivity.png", config.FIGURES_DIR)

# (d) reliability curves
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot([0, 1], [0, 1], color=plotting.INK_2, ls="--", lw=1, label="perfectly calibrated")
for name, s in oof.items():
    frac_pos, mean_score = calibration_curve(y, s, n_bins=10, strategy="quantile")
    ax.plot(mean_score, frac_pos, color=color[name], marker="o", markersize=5, lw=1.6, label=name)
ax.set(xlabel="mean model score in bin", ylabel="observed churn rate in bin",
       title="E4 - reliability curves (out-of-fold, 10 quantile bins)", xlim=(0, 1), ylim=(0, 1))
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
plotting.save(fig, "e4_calibration.png", config.FIGURES_DIR)
