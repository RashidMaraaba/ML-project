"""E5: robustness to missing values, noise and distribution shift, on COPIES of evaluation data.

The test set stays untouched (Phase 6). Evaluation data here = the validation fold of each of the
5 CV folds: the model is trained on the 4 clean training folds, then scored on the clean
validation fold and on damaged copies of it. The decision threshold stays FIXED at the value
chosen in E4 (in real use nobody would re-tune it when the data silently changes).

Perturbations (each applied to a copy of the validation fold):
  missing values : a share p of ALL cells set to NaN (numeric -> imputed median,
                   categorical -> unknown category -> all one-hot columns 0); also tenure only
  noise          : Gaussian noise N(0, (sigma * column std)^2) on tenure, MonthlyCharges, TotalCharges
  price shift    : MonthlyCharges multiplied by 1.1 / 1.2 / 1.3 (TotalCharges unchanged)
  contract shift : validation fold re-sampled so that month-to-month customers are 20% / 55% / 80%
Failure cases    : clean out-of-fold results per customer subgroup (from E4 scores).

Run from the project root:   python -m experiments.e5_robustness
Outputs: reports/tables/e5_robustness.csv, e5_subgroups.csv, reports/figures/e5_robustness.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import config, data, plotting
from src.evaluation import cost_per_customer, get_cv, metrics_at_threshold
from src.models import get_tuned_classifiers, make_pipeline
from src.perturb import add_missing, add_noise, contract_shift, scale_monthly

pd.set_option("display.width", 220)

X_train, X_test, y_train, y_test = data.load_train_test()
del X_test, y_test   # the test set is NOT used here

MODELS = ["Logistic Regression", "Random Forest", "KNN"]
tuned = get_tuned_classifiers()
thresholds = pd.read_csv(config.TABLES_DIR / "e4_thresholds.csv").set_index("model")["threshold"]
SCENARIOS = [("clean", "-", None)] \
    + [("missing (all columns)", f"{int(p * 100)}%", p) for p in [0.1, 0.3, 0.5]] \
    + [("missing (tenure only)", "100%", 1.0)] \
    + [("noise on numeric", f"sigma={s}", s) for s in [0.1, 0.25, 0.5, 1.0]] \
    + [("MonthlyCharges x", f"x{f}", f) for f in [1.1, 1.2, 1.3]] \
    + [("contract shift", f"M-t-M {int(m * 100)}%", m) for m in [0.2, 0.55, 0.8]]

# collected[(model, scenario, level)] = list of (y_true, scores) per fold
collected = {}
for fold, (fit_idx, val_idx) in enumerate(get_cv().split(X_train, y_train)):
    X_fit, y_fit = X_train.iloc[fit_idx], y_train.iloc[fit_idx]
    X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]
    col_std = X_fit[config.NUMERIC_FEATURES].astype(float).std()             # noise size from the training folds
    fitted = {m: make_pipeline(tuned[m]).fit(X_fit, y_fit) for m in MODELS}

    for scenario, level, value in SCENARIOS:
        rng = np.random.default_rng(config.RANDOM_STATE + fold)   # same damage for every model
        Xp, yp = X_val, y_val
        if scenario == "missing (all columns)":
            Xp = add_missing(X_val, value, rng)
        elif scenario == "missing (tenure only)":
            Xp = add_missing(X_val, value, rng, columns=["tenure"])
        elif scenario == "noise on numeric":
            Xp = add_noise(X_val, value, rng, col_std)
        elif scenario == "MonthlyCharges x":
            Xp = scale_monthly(X_val, value)
        elif scenario == "contract shift":
            Xp, yp = contract_shift(X_val, y_val, value, rng)
        for m in MODELS:
            s = fitted[m].predict_proba(Xp)[:, 1]
            collected.setdefault((m, scenario, level), []).append((yp.to_numpy(), s))
    print(f"fold {fold + 1} done")

rows = []
for (m, scenario, level), parts in collected.items():
    yt = np.concatenate([p[0] for p in parts])
    s = np.concatenate([p[1] for p in parts])
    r = metrics_at_threshold(yt, s, thresholds[m])
    rows.append({"model": m, "scenario": scenario, "level": level, "threshold": thresholds[m],
                 "roc_auc": roc_auc_score(yt, s), "cost": r["cost_per_customer"],
                 "offer_everyone_cost": cost_per_customer(yt, np.ones_like(yt)),
                 "recall": r["recall"], "precision": r["precision"],
                 "offers_%": 100 * (r["TP"] + r["FP"]) / len(yt), "churn_rate": yt.mean()})
table = pd.DataFrame(rows).round(4)
clean = table[table["scenario"] == "clean"].set_index("model")
table["cost_change_vs_clean"] = (table["cost"] - table["model"].map(clean["cost"])).round(4)
table["auc_change_vs_clean"] = (table["roc_auc"] - table["model"].map(clean["roc_auc"])).round(4)
table.to_csv(config.TABLES_DIR / "e5_robustness.csv", index=False)
print()
print(table.to_string(index=False))

# ---------------- failure cases: subgroups, clean out-of-fold scores from E4 ----------------
oof = pd.read_csv(config.TABLES_DIR / "e4_oof_scores.csv", index_col=0)
Xo = X_train.loc[oof.index]
groups = {
    "all customers": np.ones(len(Xo), bool),
    "new (tenure <= 6)": (Xo["tenure"] <= 6).to_numpy(),
    "long (tenure > 48)": (Xo["tenure"] > 48).to_numpy(),
    "month-to-month": (Xo["Contract"] == "Month-to-month").to_numpy(),
    "two-year contract": (Xo["Contract"] == "Two year").to_numpy(),
    "fiber optic": (Xo["InternetService"] == "Fiber optic").to_numpy(),
    "no internet": (Xo["InternetService"] == "No").to_numpy(),
    "senior citizen": (Xo["SeniorCitizen"] == 1).to_numpy(),
}
rows = []
for gname, mask in groups.items():
    yt = oof.loc[mask, "Churn"].to_numpy()
    for m in MODELS:
        s = oof.loc[mask, m].to_numpy()
        r = metrics_at_threshold(yt, s, thresholds[m])
        rows.append({"subgroup": gname, "model": m, "n": int(mask.sum()), "churn_rate": yt.mean(),
                     "roc_auc": roc_auc_score(yt, s) if 0 < yt.mean() < 1 else np.nan,
                     "recall": r["recall"], "precision": r["precision"],
                     "offers_%": 100 * (r["TP"] + r["FP"]) / len(yt), "cost": r["cost_per_customer"],
                     "offer_everyone_cost": cost_per_customer(yt, np.ones_like(yt)),
                     "never_offer_cost": cost_per_customer(yt, np.zeros_like(yt))})
sub = pd.DataFrame(rows).round(4)
sub.to_csv(config.TABLES_DIR / "e5_subgroups.csv", index=False)
print()
print(sub.to_string(index=False))

# ---------------- Figure: cost per scenario, one panel per perturbation type ----------------
plotting.setup()
color = {"Logistic Regression": plotting.COLORS[4], "Random Forest": plotting.COLORS[3], "KNN": plotting.COLORS[0]}
panels = [("missing (all columns)", ["0%", "10%", "30%", "50%"], "share of cells set to missing"),
          ("noise on numeric", ["0", "0.1", "0.25", "0.5", "1.0"], "noise sigma (x column std)"),
          ("MonthlyCharges x", ["x1.0", "x1.1", "x1.2", "x1.3"], "MonthlyCharges multiplied by"),
          ("contract shift", ["M-t-M 20%", "M-t-M 55%", "M-t-M 80%"], "share of month-to-month customers")]
fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
for ax, (scenario, xlabels, xlabel) in zip(axes, panels):
    for m in MODELS:
        c = table[(table["model"] == m) & (table["scenario"] == scenario)]["cost"].tolist()
        if scenario != "contract shift":
            c = [clean.loc[m, "cost"]] + c          # level 0 = clean
        label = "Logistic Regression (alpha=0.001, E3)" if m == "Logistic Regression" else m
        ax.plot(range(len(c)), c, color=color[m], marker="o", markersize=6, label=label)
    if scenario == "contract shift":
        base = table[(table["model"] == MODELS[0]) & (table["scenario"] == scenario)]["offer_everyone_cost"]
        ax.plot(range(len(base)), base, color=plotting.INK_2, ls="--", lw=1, label="offer everyone")
    else:
        ax.axhline(clean["offer_everyone_cost"].iloc[0], color=plotting.INK_2, ls="--", lw=1,
                   label="offer everyone")
    ax.set_xticks(range(len(xlabels)), xlabels)
    ax.set_xlabel(xlabel)
    ax.set_title(scenario.replace(" x", " scaled"))
axes[0].set_ylabel(f"cost per customer at the E4 threshold (FN={config.COST_FN}, FP={config.COST_FP})")
axes[0].legend(fontsize=8, loc="upper left")
fig.suptitle("E5 - robustness on damaged copies of the validation folds (threshold fixed from E4)",
             x=0.01, ha="left", fontsize=12, color=plotting.INK)
fig.tight_layout()
plotting.save(fig, "e5_robustness.png", config.FIGURES_DIR)
