"""Cross-validation and the cost of errors. Used by every experiment."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, make_scorer, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from src import config


def get_cv():
    """The same 5 stratified folds for every model (fixed seed) -> fair comparison."""
    return StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


def cost_per_customer(y_true, y_pred, cost_fn=config.COST_FN, cost_fp=config.COST_FP):
    """Average cost of the decisions:  (cost_fn * FN + cost_fp * FP) / number of customers."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return (cost_fn * fn + cost_fp * fp) / len(y_true)


SCORING = {
    "accuracy": "accuracy",
    # zero_division=0: a model that never predicts churn gets precision 0 instead of a warning
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def cv_scores(model, X, y, return_train_score=False):
    """Mean and std of each metric over the 5 folds (threshold 0.5 for the label metrics)."""
    res = cross_validate(model, X, y, cv=get_cv(), scoring=SCORING,
                         return_train_score=return_train_score, error_score="raise")
    row = {}
    for name in SCORING:
        row[name] = float(res[f"test_{name}"].mean())
        row[name + "_std"] = float(res[f"test_{name}"].std())
        if return_train_score:
            row["train_" + name] = float(res[f"train_{name}"].mean())
    return row


def oof_scores(model, X, y):
    """Out-of-fold score for every training customer: each score comes from a model that did NOT
    see that customer. Used to choose the threshold (E4) without touching the test set."""
    return cross_val_predict(model, X, y, cv=get_cv(), method="predict_proba")[:, 1]


def cross_val_with_oof(model, X, y):
    """One pass over the 5 folds. For each fold: fit on 4 folds, score the 5th (validation) AND the
    4 training folds (to see overfitting). Returns
      oof        : out-of-fold score for every row of X
      fold_table : one row per fold with train/validation ROC-AUC and PR-AUC
    """
    oof = np.zeros(len(y))
    rows = []
    for fold, (fit_idx, val_idx) in enumerate(get_cv().split(X, y), start=1):
        model.fit(X.iloc[fit_idx], y.iloc[fit_idx])
        s_val = model.predict_proba(X.iloc[val_idx])[:, 1]
        s_fit = model.predict_proba(X.iloc[fit_idx])[:, 1]
        oof[val_idx] = s_val
        rows.append({
            "fold": fold,
            "train_roc_auc": roc_auc_score(y.iloc[fit_idx], s_fit),
            "val_roc_auc": roc_auc_score(y.iloc[val_idx], s_val),
            "train_pr_auc": average_precision_score(y.iloc[fit_idx], s_fit),
            "val_pr_auc": average_precision_score(y.iloc[val_idx], s_val),
        })
    return oof, pd.DataFrame(rows)


def metrics_at_threshold(y_true, scores, threshold):
    """All metrics for one threshold: predict churn (1) if score >= threshold."""
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores) if len(np.unique(scores)) > 1 else 0.5,
        "pr_auc": average_precision_score(y_true, scores),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "cost_per_customer": cost_per_customer(y_true, y_pred),
    }


THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)     # 0.01, 0.02, ..., 0.99


def cost_curve(y_true, scores, cost_fn=config.COST_FN, cost_fp=config.COST_FP):
    """Cost per customer for every threshold in THRESHOLDS."""
    rows = []
    for t in THRESHOLDS:
        y_pred = (np.asarray(scores) >= t).astype(int)
        rows.append({"threshold": t, "cost": cost_per_customer(y_true, y_pred, cost_fn, cost_fp)})
    return pd.DataFrame(rows)


def best_threshold(y_true, scores, cost_fn=config.COST_FN, cost_fp=config.COST_FP):
    """Threshold with the lowest cost (on validation / out-of-fold scores, NEVER on test data).
    If several thresholds give the same lowest cost, the first (lowest) one is kept."""
    curve = cost_curve(y_true, scores, cost_fn, cost_fp)
    best = curve.loc[curve["cost"].idxmin()]
    return float(best["threshold"]), float(best["cost"])


def results_table(rows):
    """List of dicts -> rounded DataFrame."""
    return pd.DataFrame(rows).round(4)
