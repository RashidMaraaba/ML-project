"""Fix the final model (decision taken with Rashid after E4 + E5b) and its threshold.

Final model: Logistic Regression with alpha = 10 (strong L2 penalty).
Why (see EXPERIMENT_LOG.md):
  - same cost as the best model on clean validation data (E4 / E5b: 0.425 vs RF 0.424, within noise)
  - robust to missing values, noise and price changes, unlike the weakly regularized LR (E5b)
  - well calibrated, so its score can be shown as an estimated probability in the app
  - simple and explainable: one coefficient per column

Everything here uses the training set only (5-fold out-of-fold scores). The test set is not used.

Run from the project root:   python -m experiments.select_final
Outputs: reports/tables/final_model.json, final_coefficients.csv, reports/figures/final_calibration.png
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src import config, data, plotting
from src.evaluation import best_threshold, cross_val_with_oof, metrics_at_threshold
from src.models import FINAL_PARAMS, make_final_pipeline

X_train, X_test, y_train, y_test = data.load_train_test()
del X_test, y_test   # the test set is NOT used here
y = y_train.to_numpy()

# ---- out-of-fold scores -> threshold (cost FN=5, FP=1) and sensitivity thresholds ----
oof, folds = cross_val_with_oof(make_final_pipeline(), X_train, y_train)
t, cost = best_threshold(y, oof)
m = metrics_at_threshold(y, oof, t)
sensitivity = {str(c): best_threshold(y, oof, cost_fn=c)[0] for c in config.COST_FN_SENSITIVITY}

final = {
    "model": "Logistic Regression",
    "params": FINAL_PARAMS,
    "threshold": t,
    "cost_fn": config.COST_FN, "cost_fp": config.COST_FP,
    "threshold_for_other_fn_costs": sensitivity,
    "cv_cost_per_customer": round(cost, 4),
    "cv_roc_auc": round(roc_auc_score(y, oof), 4),
    "cv_pr_auc": round(average_precision_score(y, oof), 4),
    "cv_recall": round(m["recall"], 4), "cv_precision": round(m["precision"], 4),
    "cv_brier": round(brier_score_loss(y, oof), 4),
    "chosen_on": "5-fold out-of-fold scores of the training set (test set not used)",
}
with open(config.TABLES_DIR / "final_model.json", "w") as f:
    json.dump(final, f, indent=2)
print(json.dumps(final, indent=2))

# ---- coefficients of the model fitted on the whole training set (for explanation) ----
pipe = make_final_pipeline().fit(X_train, y_train)
coef = pd.DataFrame({"column": pipe.named_steps["pre"].get_feature_names_out(),
                     "coefficient": pipe.named_steps["clf"].coef_[0]})
coef["odds_multiplier"] = np.exp(coef["coefficient"])
coef = coef.reindex(coef["coefficient"].abs().sort_values(ascending=False).index).round(4)
coef.to_csv(config.TABLES_DIR / "final_coefficients.csv", index=False)
print()
print("intercept:", round(float(pipe.named_steps["clf"].intercept_[0]), 4))
print(coef.head(12).to_string(index=False))

# ---- reliability curve of the final model ----
plotting.setup()
frac_pos, mean_score = calibration_curve(y, oof, n_bins=10, strategy="quantile")
fig, ax = plt.subplots(figsize=(5.2, 4.8))
ax.plot([0, 1], [0, 1], color=plotting.INK_2, ls="--", lw=1, label="perfectly calibrated")
ax.plot(mean_score, frac_pos, color=plotting.COLORS[0], marker="o", markersize=6,
        label=f"final LR (Brier {final['cv_brier']:.3f})")
ax.axvline(t, color=plotting.INK_2, ls=":", lw=1)
ax.text(t + 0.01, 0.92, f"threshold {t:.2f}", fontsize=8, color=plotting.INK_2)
ax.set(xlabel="mean model score in bin", ylabel="observed churn rate in bin", xlim=(0, 1), ylim=(0, 1),
       title="Final model - reliability curve (out-of-fold, 10 bins)")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
plotting.save(fig, "final_calibration.png", config.FIGURES_DIR)
print("max |observed - predicted| over the 10 bins:", round(float(np.abs(frac_pos - mean_score).max()), 3))
