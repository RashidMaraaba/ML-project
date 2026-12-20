"""Load and clean the Telco dataset, and create the FIXED stratified train/test split.

The test row indices are saved to data/split_indices.json the first time, and re-used every
time after that, so every script sees exactly the same test set.
"""
import json

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_raw():
    """Read the CSV exactly as downloaded."""
    return pd.read_csv(config.DATA_PATH)


def clean(df):
    """Minimal cleaning that does NOT learn anything from the data (so it is safe before the split).

    - TotalCharges is text; 11 rows contain a blank " " (customers with tenure 0).
      errors="coerce" turns the blanks into NaN. They are imputed later INSIDE the pipeline.
    - Churn: "Yes" -> 1, "No" -> 0.
    - customerID is only an identifier -> dropped.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df[config.TARGET] = (df[config.TARGET] == "Yes").astype(int)
    df = df.drop(columns=[config.ID_COL])
    return df


def get_split_indices(df):
    """Return (train_idx, test_idx). Create and save them once; afterwards always load the saved file."""
    if config.SPLIT_PATH.exists():
        with open(config.SPLIT_PATH) as f:
            saved = json.load(f)
        return saved["train"], saved["test"]

    train_idx, test_idx = train_test_split(
        df.index.to_list(),
        test_size=config.TEST_SIZE,
        stratify=df[config.TARGET],          # keep ~26.5% churn in both parts
        random_state=config.RANDOM_STATE,
    )
    with open(config.SPLIT_PATH, "w") as f:
        json.dump({"train": sorted(train_idx), "test": sorted(test_idx)}, f)
    return sorted(train_idx), sorted(test_idx)


def load_train_test():
    """Main entry point: X_train, X_test, y_train, y_test (pandas)."""
    df = clean(load_raw())
    train_idx, test_idx = get_split_indices(df)
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return X.loc[train_idx], X.loc[test_idx], y.loc[train_idx], y.loc[test_idx]


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_train_test()
    print("train:", X_train.shape, "churn rate = %.3f" % y_train.mean())
    print("test: ", X_test.shape, "churn rate = %.3f" % y_test.mean())
