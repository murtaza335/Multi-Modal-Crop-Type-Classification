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


BOOST_ROUNDS = 60


def xgboost() -> BaseEstimator:
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=BOOST_ROUNDS,
        learning_rate=0.1,
        max_depth=5,
        tree_method="hist",
        max_bin=64,
        colsample_bytree=0.5,
        random_state=SEED,
        n_jobs=6,
    )


def lightgbm() -> BaseEstimator:
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=BOOST_ROUNDS,
        learning_rate=0.1,
        max_depth=5,
        max_bin=63,
        colsample_bytree=0.5,
        random_state=SEED,
        n_jobs=6,
        verbosity=-1,
        force_col_wise=True,
    )


def catboost() -> BaseEstimator:
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=BOOST_ROUNDS,
        learning_rate=0.1,
        depth=5,
        border_count=63,
        rsm=0.5,
        random_seed=SEED,
        thread_count=6,
        verbose=False,
        allow_writing_files=False,
    )


BOOSTERS = {"xgboost": xgboost, "lightgbm": lightgbm, "catboost": catboost}
MODELS = {"baseline": baseline, "rf": random_forest, **BOOSTERS}


def build(name: str, params: dict | None = None) -> BaseEstimator:
    """A fresh model with the project defaults, overridden by `params` (e.g. tuned settings)."""
    model = MODELS[name]()
    if params:
        model.set_params(**params)
    return model
