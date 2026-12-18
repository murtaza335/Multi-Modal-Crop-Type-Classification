"""Model factories. Each returns a fresh, unfitted estimator so every fold trains from scratch."""

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier

from crop.config import SEED

N_TREES = 300


def baseline() -> BaseEstimator:
    return DummyClassifier(strategy="most_frequent")


def random_forest() -> BaseEstimator:
    """Handles missing months (NaN) natively; class weights counter the dominance of wheat/rice."""
    return RandomForestClassifier(
        n_estimators=N_TREES, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED
    )


MODELS = {"baseline": baseline, "rf": random_forest}
