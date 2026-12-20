"""The classifiers compared in the project, each wrapped in a Pipeline with the preprocessing.

Phase 4 uses (mostly) library default hyperparameters on purpose: tuning is done in E3,
so this table shows where each model starts.
"""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.knn_scratch import KNNScratch, inverse_square_weights
from src.preprocessing import make_preprocessor


def sklearn_knn(k=5, weights="uniform"):
    """sklearn KNN that behaves exactly like KNNScratch(k, weights) (verified in Phase 3).
    Used in experiments E1-E5 because it is much faster than the Python loop in KNNScratch.
    weights="distance" -> 1/d^2 like the course slides (sklearn's own "distance" would be 1/d)."""
    w = "uniform" if weights == "uniform" else inverse_square_weights
    return KNeighborsClassifier(n_neighbors=k, weights=w, algorithm="brute", metric="euclidean")


def get_classifiers(use_scratch_knn=False):
    """name -> unfitted classifier (without preprocessing)."""
    knn = KNNScratch(k=5, weights="uniform") if use_scratch_knn else sklearn_knn(k=5)
    return {
        "Baseline: offer everyone": DummyClassifier(strategy="constant", constant=1),
        "KNN (K=5)": knn,
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=config.RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=config.RANDOM_STATE,
                                                n_jobs=-1),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        # probability=True: SVC learns a score -> probability mapping (Platt scaling, internal CV)
        "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=config.RANDOM_STATE),
    }


def make_pipeline(classifier, scale=True, drop_features=None):
    """Preprocessing + classifier in ONE object, so CV refits the preprocessing on each training fold."""
    return Pipeline([("pre", make_preprocessor(scale=scale, drop_features=drop_features)),
                     ("clf", classifier)])
