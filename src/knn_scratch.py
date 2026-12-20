"""K-Nearest Neighbours written from scratch with NumPy (course-slide version).

Algorithm for one new customer x:
  1. distance to every training point:  d_i = sqrt( sum_j (x_j - x_ij)^2 )      (Euclidean)
  2. take the K training points with the smallest distance
  3. vote:
       weights="uniform"  -> every neighbour has 1 vote                 (majority vote)
       weights="distance" -> neighbour i has w_i = 1 / d_i^2 votes      (closer = stronger)
  4. score for class c = (votes for c) / (total votes)   -> predict_proba
     predicted class    = class with the highest score  (tie -> the smaller label, 0)

Inherits BaseEstimator/ClassifierMixin only so it can be put inside an sklearn Pipeline
and used with cross-validation exactly like sklearn's KNeighborsClassifier.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class KNNScratch(ClassifierMixin, BaseEstimator):

    def __init__(self, k=5, weights="uniform"):
        self.k = k
        self.weights = weights

    def fit(self, X, y):
        # KNN has no training step: it just memorises the training data ("lazy learner").
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y)
        self.classes_ = np.unique(self.y_train_)          # [0, 1]
        return self

    def kneighbors(self, X):
        """For every row of X: distances and indices of its K nearest training points (closest first)."""
        X = np.asarray(X, dtype=float)
        all_dist = np.empty((len(X), self.k))
        all_idx = np.empty((len(X), self.k), dtype=int)
        for row, x in enumerate(X):
            # Step 1: Euclidean distance from x to every training point
            d = np.sqrt(((self.X_train_ - x) ** 2).sum(axis=1))
            # Step 2: indices of the K smallest distances ("stable" keeps the lower index first on ties)
            nearest = np.argsort(d, kind="stable")[: self.k]
            all_dist[row] = d[nearest]
            all_idx[row] = nearest
        return all_dist, all_idx

    def _vote_weights(self, dist):
        """Step 3: one weight per neighbour."""
        if self.weights == "uniform":
            return np.ones_like(dist)
        if self.weights == "distance":
            w = np.zeros_like(dist)
            for row in range(len(dist)):
                if np.any(dist[row] == 0):
                    # 1/0 is infinite: an identical training point decides alone
                    # (all neighbours at distance 0 share the vote equally)
                    w[row] = (dist[row] == 0).astype(float)
                else:
                    w[row] = 1.0 / dist[row] ** 2
            return w
        raise ValueError("weights must be 'uniform' or 'distance'")

    def predict_proba(self, X):
        """Step 4: share of the (weighted) votes for each class. Columns follow self.classes_."""
        dist, idx = self.kneighbors(X)
        return self.scores_from_neighbours(dist, idx)

    def scores_from_neighbours(self, dist, idx):
        """Steps 3-4 only, for neighbours that were already found (also used in the verification)."""
        w = self._vote_weights(dist)
        neighbour_labels = self.y_train_[idx]                 # shape (n_rows, K)
        proba = np.zeros((len(dist), len(self.classes_)))
        for c, label in enumerate(self.classes_):
            proba[:, c] = (w * (neighbour_labels == label)).sum(axis=1)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        # argmax returns the FIRST maximum -> on a tie (e.g. 2 vs 2 with K=4) class 0 wins
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def inverse_square_weights(dist):
    """The same 1/d^2 rule as a function, to give sklearn's KNeighborsClassifier(weights=...)
    (sklearn's built-in weights="distance" uses 1/d, not 1/d^2). See src/models.sklearn_knn."""
    dist = np.asarray(dist, dtype=float)
    w = np.zeros_like(dist)
    for row in range(len(dist)):
        if np.any(dist[row] == 0):
            w[row] = (dist[row] == 0).astype(float)
        else:
            w[row] = 1.0 / dist[row] ** 2
    return w
