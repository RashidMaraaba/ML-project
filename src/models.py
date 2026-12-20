"""The classifiers compared in the project, each wrapped in a Pipeline with the preprocessing.

Phase 4 uses (mostly) library default hyperparameters on purpose: tuning is done in E3,
so this table shows where each model starts.
"""
import json

from sklearn.calibration import CalibratedClassifierCV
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
        # SVC alone gives a distance to the margin, not a probability. CalibratedClassifierCV maps
        # that distance to a 0-1 score with a sigmoid (Platt scaling) learned on internal CV folds.
        # (SVC(probability=True) does the same but is deprecated since scikit-learn 1.9.)
        "SVM (RBF)": CalibratedClassifierCV(SVC(kernel="rbf", random_state=config.RANDOM_STATE),
                                            method="sigmoid", ensemble=False),
    }


def get_tuned_classifiers():
    """The six classifiers with the hyperparameters chosen in E3 (reports/tables/e3_best_params.json)."""
    with open(config.TABLES_DIR / "e3_best_params.json") as f:
        p = json.load(f)
    seed = config.RANDOM_STATE
    return {
        "KNN": sklearn_knn(k=p["KNN"]["n_neighbors"], weights=p["KNN"]["weights"]),
        "Naive Bayes": GaussianNB(**p["Naive Bayes"]),
        "Decision Tree": DecisionTreeClassifier(random_state=seed, **p["Decision Tree"]),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1,
                                                **p["Random Forest"]),
        "Logistic Regression": LogisticRegression(max_iter=1000, **p["Logistic Regression"]),
        "SVM (RBF)": CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed, **p["SVM (RBF)"]),
                                            method="sigmoid", ensemble=False),
    }


# Final model, chosen with Rashid after E4 + E5b (see experiments/select_final.py).
# alpha = 1/C = strength of the L2 penalty; 10 keeps the coefficients small and the model robust.
FINAL_PARAMS = {"alpha": 10, "max_iter": 1000}


def make_final_pipeline():
    return make_pipeline(LogisticRegression(**FINAL_PARAMS))


def make_pipeline(classifier, scale=True, drop_features=None):
    """Preprocessing + classifier in ONE object, so CV refits the preprocessing on each training fold."""
    return Pipeline([("pre", make_preprocessor(scale=scale, drop_features=drop_features)),
                     ("clf", classifier)])
