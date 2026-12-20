"""Explain a Logistic Regression prediction: how much each input feature pushes the score up or down.

For LR the log-odds are   z = intercept + sum_j coef_j * x_j   (x = preprocessed columns).
Writing x_j = mean_j + (x_j - mean_j), where mean_j is the average training customer:
    z = [intercept + sum_j coef_j * mean_j]  +  sum_j coef_j * (x_j - mean_j)
         (= the average customer, "base")         (= contribution of column j)
One-hot columns of the same original feature (e.g. the 3 Contract columns) are added together,
so every original feature (Contract, tenure, ...) gets one contribution.
Positive = raises the churn score compared with an average customer; negative = lowers it.
"""
import numpy as np
import pandas as pd

from src import config

ALL_FEATURES = config.NUMERIC_FEATURES + config.BINARY_NUMERIC_FEATURES + config.CATEGORICAL_FEATURES


def original_feature(column):
    """'Contract_Two year' -> 'Contract', 'tenure' -> 'tenure'."""
    for f in ALL_FEATURES:
        if column == f or column.startswith(f + "_"):
            return f
    return column


def contributions(pipe, X_rows, X_reference):
    """DataFrame (rows = customers, columns = original features) of log-odds contributions,
    plus 'base' (the average customer's log-odds) and 'z' (the customer's log-odds)."""
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    names = pre.get_feature_names_out()
    mean = pre.transform(X_reference).mean(axis=0)
    Xt = pre.transform(X_rows)
    per_column = (Xt - mean) * clf.coef_[0]
    out = pd.DataFrame(per_column, columns=names, index=X_rows.index)
    out = out.T.groupby([original_feature(c) for c in names]).sum().T     # one value per feature
    out["base"] = clf.intercept_[0] + float(np.dot(clf.coef_[0], mean))
    out["z"] = out["base"] + out.drop(columns="base").sum(axis=1)
    return out


def top_reasons(contrib_row, n=3):
    """The n features that push this customer's score up the most, and down the most."""
    c = contrib_row.drop(["base", "z"]).sort_values()
    return c.tail(n)[::-1], c.head(n)
