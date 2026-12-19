"""Run one model through one fold scheme and collect metrics. Everything fitted stays inside the fold."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from crop.cv import split_rows
from crop.evaluation import fold_min_points, kept_classes, merge_rare, per_class_f1, score


def run_scheme(
    table: pd.DataFrame,
    columns: list[str],
    folds: np.ndarray,
    make_model: Callable,
    min_points: int,
    n_full: int,
    *,
    balanced_boosting: bool = False,
) -> dict:
    """Train a fresh model per fold on its training rows, score on the held-out rows.

    The rare-class merge is decided from the training rows only. Returns per-fold metrics, per-class F1
    per fold, and the pooled confusion matrix over all held-out predictions.
    """
    features = table[columns]
    fold_scores, class_scores, true_all, pred_all = [], [], [], []
    for number, train, test in split_rows(folds):
        y_train_raw, y_test_raw = table.label.iloc[train], table.label.iloc[test]
        kept = kept_classes(y_train_raw, fold_min_points(min_points, len(train), n_full))
        y_train, y_test = merge_rare(y_train_raw, kept), merge_rare(y_test_raw, kept)

        model = make_model()
        if balanced_boosting:
            # XGBoost requires contiguous integer classes. CatBoost returns a column vector.
            encoder = LabelEncoder()
            encoded = encoder.fit_transform(y_train)
            weights = compute_sample_weight("balanced", encoded)
            model.fit(features.iloc[train], encoded, sample_weight=weights)
            codes = np.asarray(model.predict(features.iloc[test])).reshape(-1)
            predicted = encoder.inverse_transform(codes.astype(int))
        else:
            model.fit(features.iloc[train], y_train)
            predicted = model.predict(features.iloc[test])

        classes = sorted(set(y_test) | set(predicted))
        fold_scores.append(
            {"fold": number, "n_train": len(train), "n_test": len(test), **score(y_test, predicted, classes)}
        )
        class_scores.append(per_class_f1(y_test, predicted, classes).assign(fold=number))
        true_all.append(y_test)
        pred_all.append(pd.Series(predicted, index=y_test.index))

    truth, guess = pd.concat(true_all), pd.concat(pred_all)
    names = sorted(set(truth) | set(guess))
    matrix = pd.DataFrame(confusion_matrix(truth, guess, labels=names), index=names, columns=names)
    return {"folds": pd.DataFrame(fold_scores), "classes": pd.concat(class_scores), "confusion": matrix}
