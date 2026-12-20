"""Phase 6: the ONLY script that uses the test set.

The final model and threshold were fixed on training data only (experiments/select_final.py ->
reports/tables/final_model.json). Here we:
  1. fit the final pipeline on the whole training set and save it (models/final_model.joblib)
  2. score the untouched test set ONCE with the fixed threshold
  3. report metrics + bootstrap 95% intervals, baselines, the CV estimate, calibration
  4. error analysis: profile of missed churners (FN) and wasted offers (FP), the most confident
     errors with their top reasons, and results per customer subgroup
Nothing printed here may be used to change the model, the features or the threshold.

Run from the project root:   python -m experiments.final_eval
Outputs: reports/tables/final_test_*.csv / .json, reports/figures/final_test_*.png, models/final_model.joblib
"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve

from src import config, data, plotting
from src.evaluation import cost_per_customer, metrics_at_threshold
from src.explain import contributions, top_reasons
from src.models import make_final_pipeline

pd.set_option("display.width", 220)

with open(config.TABLES_DIR / "final_model.json") as f:
    final = json.load(f)
T = final["threshold"]

X_train, X_test, y_train, y_test = data.load_train_test()
ids = data.load_raw()["customerID"]
y = y_test.to_numpy()

# ---------------- 1. fit on the whole training set, save ----------------
model = make_final_pipeline().fit(X_train, y_train)
config.MODELS_DIR.mkdir(exist_ok=True)
joblib.dump(model, config.MODELS_DIR / "final_model.joblib")

# ---------------- 2. score the test set once ----------------
s = model.predict_proba(X_test)[:, 1]
pred = (s >= T).astype(int)

# ---------------- 3. metrics ----------------
rows = []
m = metrics_at_threshold(y, s, T)
rows.append({"rule": f"final model, threshold {T} (fixed on CV)", **m})
rows.append({"rule": "final model, threshold 0.5 (for comparison only)", **metrics_at_threshold(y, s, 0.5)})
rows.append({"rule": "baseline: offer everyone", **metrics_at_threshold(y, np.ones_like(s), 0.5)})
rows.append({"rule": "baseline: never offer", **metrics_at_threshold(y, np.zeros_like(s), 0.5)})
metrics = pd.DataFrame(rows).round(4)
metrics.to_csv(config.TABLES_DIR / "final_test_metrics.csv", index=False)

# bootstrap 95% intervals (re-sample test customers with replacement)
rng = np.random.default_rng(config.RANDOM_STATE)
boot = {"cost": [], "roc_auc": [], "recall": [], "precision": []}
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    b = metrics_at_threshold(y[i], s[i], T)
    for k in boot:
        boot[k].append(b["cost_per_customer"] if k == "cost" else b[k])
ci = {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] for k, v in boot.items()}

# other FN costs: the thresholds chosen on CV for FN = 3 and 10
sens = []
for c_fn, t_c in final["threshold_for_other_fn_costs"].items():
    c_fn = int(c_fn)
    p = (s >= t_c).astype(int)
    mm = metrics_at_threshold(y, s, t_c)
    sens.append({"cost_fn": c_fn, "threshold": t_c, "cost": cost_per_customer(y, p, cost_fn=c_fn),
                 "offer_everyone_cost": cost_per_customer(y, np.ones_like(y), cost_fn=c_fn),
                 "recall": mm["recall"], "precision": mm["precision"]})
sens = pd.DataFrame(sens).round(4)

summary = {
    "n_test": int(len(y)), "test_churn_rate": round(float(y.mean()), 4), "threshold": T,
    "test_cost_per_customer": round(m["cost_per_customer"], 4), "cost_95ci": ci["cost"],
    "cv_cost_per_customer": final["cv_cost_per_customer"],
    "test_roc_auc": round(m["roc_auc"], 4), "roc_auc_95ci": ci["roc_auc"], "cv_roc_auc": final["cv_roc_auc"],
    "test_recall": round(m["recall"], 4), "recall_95ci": ci["recall"], "cv_recall": final["cv_recall"],
    "test_precision": round(m["precision"], 4), "precision_95ci": ci["precision"],
    "test_brier": round(brier_score_loss(y, s), 4), "cv_brier": final["cv_brier"],
    "offers_share": round(float(pred.mean()), 4),
}
with open(config.TABLES_DIR / "final_test_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("=" * 80)
print(f"TEST SET (n = {len(y)}, churn rate {y.mean():.3f}) - final model, threshold {T}")
print("=" * 80)
print(metrics.drop(columns=["threshold"]).to_string(index=False))
print()
print(json.dumps(summary, indent=2))
print()
print("Other FN costs (thresholds fixed on CV):")
print(sens.to_string(index=False))

# ---------------- 4. error analysis ----------------
test = X_test.copy()
test["customerID"] = ids.loc[X_test.index]
test["churn"] = y
test["score"] = s.round(4)
test["outcome"] = np.select([(pred == 1) & (y == 1), (pred == 1) & (y == 0), (pred == 0) & (y == 1)],
                            ["TP", "FP", "FN"], "TN")

# (a) profile of each outcome group
profile = test.groupby("outcome").agg(
    n=("churn", "size"), mean_score=("score", "mean"), tenure_median=("tenure", "median"),
    monthly_median=("MonthlyCharges", "median"),
    month_to_month_pct=("Contract", lambda c: 100 * (c == "Month-to-month").mean()),
    two_year_pct=("Contract", lambda c: 100 * (c == "Two year").mean()),
    fiber_pct=("InternetService", lambda c: 100 * (c == "Fiber optic").mean()),
    no_internet_pct=("InternetService", lambda c: 100 * (c == "No").mean()),
    electronic_check_pct=("PaymentMethod", lambda c: 100 * (c == "Electronic check").mean()),
    senior_pct=("SeniorCitizen", lambda c: 100 * c.mean()),
).round(2).loc[["TP", "FN", "FP", "TN"]]
profile.to_csv(config.TABLES_DIR / "final_test_error_profile.csv")
print()
print("Profile of each outcome group:")
print(profile.to_string())

# (b) the most confident errors with their top reasons
contrib = contributions(model, X_test, X_train)
err_rows = []
worst_fn = test[test["outcome"] == "FN"].nsmallest(8, "score")       # churners the model was sure about
worst_fp = test[test["outcome"] == "FP"].nlargest(8, "score")        # loyal customers it was sure about
for kind, group in [("FN (missed churner)", worst_fn), ("FP (unneeded offer)", worst_fp)]:
    for idx, r in group.iterrows():
        up, down = top_reasons(contrib.loc[idx])
        err_rows.append({"error": kind, "customerID": r["customerID"], "score": r["score"],
                         "tenure": r["tenure"], "Contract": r["Contract"], "InternetService": r["InternetService"],
                         "MonthlyCharges": r["MonthlyCharges"], "PaymentMethod": r["PaymentMethod"],
                         "pushes_up": ", ".join(f"{k} {v:+.2f}" for k, v in up.items() if v > 0),
                         "pushes_down": ", ".join(f"{k} {v:+.2f}" for k, v in down.items() if v < 0)})
errors = pd.DataFrame(err_rows)
errors.to_csv(config.TABLES_DIR / "final_test_errors.csv", index=False)
print()
print("Most confident errors (contributions are log-odds vs an average customer):")
print(errors.to_string(index=False))

# (c) subgroups
groups = {
    "all customers": np.ones(len(test), bool),
    "new (tenure <= 6)": (test["tenure"] <= 6).to_numpy(),
    "long (tenure > 48)": (test["tenure"] > 48).to_numpy(),
    "month-to-month": (test["Contract"] == "Month-to-month").to_numpy(),
    "one-year contract": (test["Contract"] == "One year").to_numpy(),
    "two-year contract": (test["Contract"] == "Two year").to_numpy(),
    "fiber optic": (test["InternetService"] == "Fiber optic").to_numpy(),
    "no internet": (test["InternetService"] == "No").to_numpy(),
    "senior citizen": (test["SeniorCitizen"] == 1).to_numpy(),
}
sub_rows = []
for g, mask in groups.items():
    yt, st = y[mask], s[mask]
    mm = metrics_at_threshold(yt, st, T)
    sub_rows.append({"subgroup": g, "n": int(mask.sum()), "churn_rate": yt.mean(),
                     "roc_auc": roc_auc_score(yt, st) if 0 < yt.mean() < 1 else np.nan,
                     "recall": mm["recall"], "precision": mm["precision"],
                     "offers_%": 100 * (mm["TP"] + mm["FP"]) / len(yt), "FN": mm["FN"], "FP": mm["FP"],
                     "cost": mm["cost_per_customer"],
                     "offer_everyone_cost": cost_per_customer(yt, np.ones_like(yt))})
subgroups = pd.DataFrame(sub_rows).round(4)
subgroups.to_csv(config.TABLES_DIR / "final_test_subgroups.csv", index=False)
print()
print(subgroups.to_string(index=False))

test.drop(columns=[c for c in X_test.columns if c not in ["tenure", "Contract", "MonthlyCharges"]]) \
    .to_csv(config.TABLES_DIR / "final_test_predictions.csv")

# ---------------- figures ----------------
plotting.setup()
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.4))
fpr, tpr, _ = roc_curve(y, s)
ax1.plot(fpr, tpr, color=plotting.COLORS[0], label=f"final LR (ROC-AUC {m['roc_auc']:.3f})")
ax1.plot([0, 1], [0, 1], color=plotting.INK_2, ls="--", lw=1)
op_fpr = m["FP"] / (m["FP"] + m["TN"])
ax1.plot(op_fpr, m["recall"], "o", color=plotting.COLORS[1], markersize=8, label=f"threshold {T}")
ax1.set(xlabel="false positive rate", ylabel="true positive rate (recall)", title="ROC curve (test)")
ax1.legend(loc="lower right")
prec, rec, _ = precision_recall_curve(y, s)
ax2.plot(rec, prec, color=plotting.COLORS[0], label=f"final LR (PR-AUC {m['pr_auc']:.3f})")
ax2.axhline(y.mean(), color=plotting.INK_2, ls="--", lw=1)
ax2.text(0.02, y.mean() + 0.015, f"no-skill = {y.mean():.3f}", fontsize=8, color=plotting.INK_2)
ax2.plot(m["recall"], m["precision"], "o", color=plotting.COLORS[1], markersize=8, label=f"threshold {T}")
ax2.set(xlabel="recall", ylabel="precision", title="Precision-recall curve (test)", ylim=(0, 1.02))
ax2.legend(loc="upper right")
frac_pos, mean_score = calibration_curve(y, s, n_bins=10, strategy="quantile")
ax3.plot([0, 1], [0, 1], color=plotting.INK_2, ls="--", lw=1, label="perfectly calibrated")
ax3.plot(mean_score, frac_pos, color=plotting.COLORS[0], marker="o", markersize=6,
         label=f"final LR (Brier {summary['test_brier']:.3f})")
ax3.set(xlabel="mean model score in bin", ylabel="observed churn rate in bin", xlim=(0, 1), ylim=(0, 1),
        title="Reliability curve (test, 10 bins)")
ax3.legend(loc="upper left")
fig.suptitle(f"Final evaluation on the untouched test set (n = {len(y)})", x=0.01, ha="left",
             fontsize=12, color=plotting.INK)
fig.tight_layout()
plotting.save(fig, "final_test_curves.png", config.FIGURES_DIR)

fig, ax = plt.subplots(figsize=(4.8, 4.2))
cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
ax.imshow(cm, cmap="Blues", vmin=0, vmax=len(y))
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{[['TN', 'FP'], ['FN', 'TP']][i][j]}\n{cm[i, j]}", ha="center", va="center",
                fontsize=12, color="white" if cm[i, j] > len(y) / 2 else plotting.INK)
ax.set_xticks([0, 1], ["no offer", "offer"])
ax.set_yticks([0, 1], ["actual: stays", "actual: churns"])
ax.grid(False)
ax.set_title(f"Test set, threshold {T}\nrecall {m['recall']:.2f}, precision {m['precision']:.2f}, "
             f"cost {m['cost_per_customer']:.3f}", fontsize=10)
fig.tight_layout()
plotting.save(fig, "final_test_confusion.png", config.FIGURES_DIR)
