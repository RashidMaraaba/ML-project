"""Ways to damage a COPY of evaluation data (used by the robustness experiments E5 / E5b).
Every function returns a new DataFrame; the original is never changed."""
import numpy as np

from src import config

NUM = config.NUMERIC_FEATURES


def as_float(X):
    X = X.copy()
    X[NUM] = X[NUM].astype(float)      # int columns (tenure) cannot hold NaN or noise
    return X


def add_missing(X, share, rng, columns=None):
    """Set a share of the cells of each column (default: all columns) to NaN."""
    X = as_float(X)
    columns = columns or list(X.columns)
    for col in columns:
        mask = rng.random(len(X)) < share
        X.loc[mask, col] = np.nan
    return X


def add_noise(X, sigma, rng, col_std):
    """Gaussian noise N(0, (sigma * training std)^2) on the numeric columns, clipped at 0."""
    X = as_float(X)
    for col in NUM:
        X[col] = (X[col] + rng.normal(0, sigma * col_std[col], len(X))).clip(lower=0)
    return X


def scale_monthly(X, factor):
    """Price change: MonthlyCharges multiplied by factor (TotalCharges unchanged)."""
    X = as_float(X)
    X["MonthlyCharges"] = X["MonthlyCharges"] * factor
    return X


def contract_shift(X, y, mtm_share, rng):
    """Re-sample (with replacement, same size) so that month-to-month customers make up mtm_share."""
    is_mtm = (X["Contract"] == "Month-to-month").to_numpy()
    n = len(X)
    n_mtm = int(round(mtm_share * n))
    idx = np.concatenate([rng.choice(np.where(is_mtm)[0], n_mtm, replace=True),
                          rng.choice(np.where(~is_mtm)[0], n - n_mtm, replace=True)])
    return X.iloc[idx], y.iloc[idx]
