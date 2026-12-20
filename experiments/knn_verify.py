"""Phase 3: verify KNNScratch against sklearn.neighbors.KNeighborsClassifier.

Part A: tiny 1-D example (6 training points, query x = 5, K = 1..5) that can be traced by hand.
Part B: real data (training set only). Same preprocessed inputs given to both implementations;
        compare neighbour indices, distances, scores and predicted labels.
Part C: full Pipeline + 5-fold CV: out-of-fold scores of both must be identical.

Run from the project root:
    python -m experiments.knn_verify            # all parts (~2 min)
    python -m experiments.knn_verify --quick    # Part A only (hand example, < 1 s)
Outputs: reports/tables/knn_hand_example.csv, knn_verification.csv, knn_verification_cv.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src import config, data
from src.evaluation import get_cv, oof_scores
from src.knn_scratch import KNNScratch
from src.models import sklearn_knn
from src.preprocessing import make_preprocessor

pd.set_option("display.width", 200)


def part_a():
    """Hand-traceable example. Change X_toy / y_toy / x_query / range(1, 6) to try other cases."""
    print("=" * 70)
    print("PART A - hand example: 6 training points (1 feature), query x = 5")
    X_toy = np.array([[1.0], [2.0], [4.0], [6.5], [8.5], [9.0]])
    y_toy = np.array([0, 0, 1, 0, 1, 1])
    x_query = np.array([[5.0]])

    d = np.abs(X_toy[:, 0] - x_query[0, 0])
    order = np.argsort(d, kind="stable")
    trace = pd.DataFrame({"point": order, "x": X_toy[order, 0], "class": y_toy[order],
                          "distance": d[order], "weight_1/d2": 1 / d[order] ** 2})
    print(trace.round(4).to_string(index=False))

    rows = []
    for k in range(1, 6):
        for weights in ["uniform", "distance"]:
            mine = KNNScratch(k=k, weights=weights).fit(X_toy, y_toy)
            ref = sklearn_knn(k, weights).fit(X_toy, y_toy)
            p_mine = mine.predict_proba(x_query)[0]
            p_ref = ref.predict_proba(x_query)[0]
            rows.append({"K": k, "vote": weights,
                         "score_class0": p_mine[0], "score_class1": p_mine[1],
                         "prediction": int(mine.predict(x_query)[0]),
                         "sklearn_prediction": int(ref.predict(x_query)[0]),
                         "same_scores": bool(np.allclose(p_mine, p_ref))})
    hand = pd.DataFrame(rows).round(4)
    hand.to_csv(config.TABLES_DIR / "knn_hand_example.csv", index=False)
    print()
    print(hand.to_string(index=False))


def part_b(X_train, y_train):
    print()
    print("=" * 70)
    print("PART B - real data: fit preprocessing on 4 folds of the training set, query the 5th fold")
    fit_idx, val_idx = next(get_cv().split(X_train, y_train))     # first CV fold
    pre = make_preprocessor(scale=True).fit(X_train.iloc[fit_idx])
    X_fit = pre.transform(X_train.iloc[fit_idx])
    X_val = pre.transform(X_train.iloc[val_idx])
    y_fit = y_train.iloc[fit_idx].to_numpy()
    print(f"reference points: {X_fit.shape}, query points: {X_val.shape}")
    dup = pd.DataFrame(X_fit).duplicated(keep=False)
    print(f"reference points that have an identical twin (source of distance ties): {dup.sum()}")

    rows = []
    for k in [1, 3, 5, 11, 25, 51]:
        for weights in ["uniform", "distance"]:
            mine = KNNScratch(k=k, weights=weights).fit(X_fit, y_fit)
            ref = sklearn_knn(k, weights).fit(X_fit, y_fit)

            d_mine, i_mine = mine.kneighbors(X_val)
            d_ref, i_ref = ref.kneighbors(X_val)
            same_order = (i_mine == i_ref).all(axis=1)
            # A row with different indices is only acceptable if it is a tie (same distances)
            ties_only = np.allclose(d_mine[~same_order], d_ref[~same_order], atol=1e-6)

            p_mine = mine.predict_proba(X_val)[:, 1]
            p_ref = ref.predict_proba(X_val)[:, 1]
            # Vote check: give OUR voting code the neighbours sklearn found -> scores must be identical
            p_vote = mine.scores_from_neighbours(d_ref, i_ref)[:, 1]
            rows.append({
                "K": k, "vote": weights,
                "same_neighbours_%": 100 * same_order.mean(),
                "n_rows_differ": int((~same_order).sum()),
                "differing_rows_are_ties": bool(ties_only),
                "max_distance_diff": np.abs(d_mine - d_ref).max(),
                "same_prediction_%": 100 * (mine.predict(X_val) == ref.predict(X_val)).mean(),
                "max_score_diff": np.abs(p_mine - p_ref).max(),
                "vote_check_max_diff": np.abs(p_vote - p_ref).max(),
            })
    verify = pd.DataFrame(rows)
    verify.to_csv(config.TABLES_DIR / "knn_verification.csv", index=False)
    print(verify.to_string(index=False))


def part_c(X_train, y_train):
    print()
    print("=" * 70)
    print("PART C - full Pipeline, 5-fold out-of-fold scores on the whole training set")
    rows = []
    for k, weights in [(5, "uniform"), (15, "distance")]:
        s_mine = oof_scores(Pipeline([("pre", make_preprocessor()), ("knn", KNNScratch(k, weights))]),
                            X_train, y_train)
        s_ref = oof_scores(Pipeline([("pre", make_preprocessor()), ("knn", sklearn_knn(k, weights))]),
                           X_train, y_train)
        rows.append({"K": k, "vote": weights,
                     "roc_auc_scratch": roc_auc_score(y_train, s_mine),
                     "roc_auc_sklearn": roc_auc_score(y_train, s_ref),
                     "max_score_diff": np.abs(s_mine - s_ref).max(),
                     "same_label_at_0.5_%": 100 * ((s_mine >= 0.5) == (s_ref >= 0.5)).mean()})
    cv_table = pd.DataFrame(rows)
    cv_table.to_csv(config.TABLES_DIR / "knn_verification_cv.csv", index=False)
    print(cv_table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="run only Part A (hand example)")
    args = parser.parse_args()

    part_a()
    if not args.quick:
        X_train, X_test, y_train, y_test = data.load_train_test()
        del X_test, y_test   # the test set is not used
        part_b(X_train, y_train)
        part_c(X_train, y_train)
