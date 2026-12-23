"""Rare-class merging (decided inside each training fold) and the project's metrics."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_recall_fscore_support

OTHER = "other"


def fold_min_points(min_points: int, n_train: int, n_full: int) -> float:
    """The 300-point rule scaled to the training rows: 300 per full season, proportionally less per fold."""
    return min_points * n_train / n_full


def kept_classes(train_labels: pd.Series, threshold: float) -> set[str]:
    """Classes with at least `threshold` training rows. The 'other' class itself is always kept."""
    counts = train_labels.value_counts()
    return set(counts[counts >= threshold].index) | {OTHER}


def merge_rare(labels: pd.Series, kept: set[str]) -> pd.Series:
    """Labels outside `kept` become 'other' (applies to train and test alike, using the train-fit set)."""
    return labels.where(labels.isin(kept), OTHER)


def score(y_true: pd.Series, y_pred: np.ndarray, classes: list[str]) -> dict:
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def per_class_f1(y_true: pd.Series, y_pred: np.ndarray, classes: list[str]) -> pd.DataFrame:
    f1 = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    support = y_true.value_counts().reindex(classes).fillna(0).astype(int)
    return pd.DataFrame({"class": classes, "f1": f1, "support": support.to_numpy()})


def per_class_scores(y_true: pd.Series, y_pred: np.ndarray, classes: list[str]) -> pd.DataFrame:
    """F1, precision, recall and support per class (precision shows over-calling of rare classes)."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    return pd.DataFrame(
        {"class": classes, "f1": f1, "precision": precision, "recall": recall, "support": support}
    )
