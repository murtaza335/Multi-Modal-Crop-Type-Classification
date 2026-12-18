"""Run one model through one fold scheme and collect metrics. Everything fitted stays inside the fold."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from crop.config import SEED
from crop.cv import split_rows
from crop.evaluation import fold_min_points, kept_classes, merge_rare, per_class_scores, score

OVERSAMPLING_MULTIPLIER = 2


def run_scheme(
    table: pd.DataFrame,
    columns: list[str],
    folds: np.ndarray,
    make_model: Callable,
    min_points: int,
    n_full: int,
    *,
    oversample_class: str | None = None,
) -> dict:
    """Train a fresh model per fold on its training rows, score on the held-out rows.

    The rare-class merge is decided from real training rows before any oversampling. Returns per-fold
    metrics, per-class scores per fold, and the pooled confusion matrix over all held-out predictions.
    """
    features = table[columns]
    fold_scores, class_scores, true_all, pred_all = [], [], [], []
    for number, train, test in split_rows(folds):
        y_train_raw, y_test_raw = table.label.iloc[train], table.label.iloc[test]
        kept = kept_classes(y_train_raw, fold_min_points(min_points, len(train), n_full))
        y_train, y_test = merge_rare(y_train_raw, kept), merge_rare(y_test_raw, kept)

        fit_rows = np.arange(len(train))
        if oversample_class is not None and oversample_class in kept:
            candidates = np.flatnonzero(y_train.to_numpy() == oversample_class)
            rng = np.random.default_rng(SEED + number)
            copies = rng.choice(
                candidates, size=len(candidates) * (OVERSAMPLING_MULTIPLIER - 1), replace=True
            )
            fit_rows = np.concatenate((fit_rows, copies))

        model = make_model()
        model.fit(features.iloc[train[fit_rows]], y_train.iloc[fit_rows])
        predicted = model.predict(features.iloc[test])

        classes = sorted(set(y_test) | set(predicted))
        fold_scores.append(
            {
                "fold": number,
                "n_train": len(train),
                "n_test": len(test),
                "n_copies": len(fit_rows) - len(train),
                **score(y_test, predicted, classes),
            }
        )
        class_scores.append(per_class_scores(y_test, predicted, classes).assign(fold=number))
        true_all.append(y_test)
        pred_all.append(pd.Series(predicted, index=y_test.index))

    truth, guess = pd.concat(true_all), pd.concat(pred_all)
    names = sorted(set(truth) | set(guess))
    matrix = pd.DataFrame(confusion_matrix(truth, guess, labels=names), index=names, columns=names)
    return {"folds": pd.DataFrame(fold_scores), "classes": pd.concat(class_scores), "confusion": matrix}
