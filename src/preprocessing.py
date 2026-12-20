"""Preprocessing as a ColumnTransformer.

It is always placed INSIDE a Pipeline together with the model, so during cross-validation
the imputer medians, the scaler mean/std and the one-hot categories are learned from the
training folds only, and simply applied to the validation fold (no leakage).
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def make_preprocessor(scale=True, drop_features=None):
    """Build the ColumnTransformer.

    scale          : True  -> StandardScaler on the numeric columns (needed by KNN / SVM / LR)
                     False -> numeric columns left in their raw units (used in experiment E1)
    drop_features  : list of columns to leave out; default = config.DROP_FEATURES
    """
    if drop_features is None:
        drop_features = config.DROP_FEATURES

    numeric = [c for c in config.NUMERIC_FEATURES if c not in drop_features]
    binary = [c for c in config.BINARY_NUMERIC_FEATURES if c not in drop_features]
    categorical = [c for c in config.CATEGORICAL_FEATURES if c not in drop_features]

    # Numeric: fill the missing TotalCharges with the median (of the training fold), then scale.
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)

    # Categorical: one 0/1 column per category. handle_unknown="ignore" -> a category never seen
    # in training becomes all zeros instead of crashing (matters for the app and robustness tests).
    categorical_pipe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    transformers = []
    if numeric:
        transformers.append(("num", numeric_pipe, numeric))
    if binary:
        # SeniorCitizen is already 0/1, so it is not scaled. The imputer only matters if a value is
        # missing (never in the dataset; found in E5: a passthrough let NaN reach the model and crash it).
        transformers.append(("bin", SimpleImputer(strategy="most_frequent"), binary))
    if categorical:
        transformers.append(("cat", categorical_pipe, categorical))

    # remainder="drop": any column not listed above (e.g. a dropped feature) is ignored.
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
