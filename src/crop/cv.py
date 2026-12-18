"""Cross-validation folds: whole districts held out (headline) and random points (leakage comparison).

Folds are assigned once with a fixed seed and reused for every model, so models are compared on
identical held-out data. Only point_id, district and label are used to build them; no features.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from crop.config import N_FOLDS, SEED

SCHEMES = ["district", "random"]


def district_folds(table: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """Fold number per row; every district sits in exactly one fold, crops spread as evenly as possible."""
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return _to_fold_numbers(splitter.split(table, table.label, groups=table.district), len(table))


def random_folds(table: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """Fold number per row from an ordinary stratified shuffle (districts are shared across folds)."""
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return _to_fold_numbers(splitter.split(table, table.label), len(table))


def _to_fold_numbers(splits, n_rows: int) -> np.ndarray:
    folds = np.full(n_rows, -1)
    for number, (_, test_index) in enumerate(splits):
        folds[test_index] = number
    return folds


def make_folds(table: pd.DataFrame) -> pd.DataFrame:
    """point_id with one fold column per scheme: `district_fold` and `random_fold`."""
    return pd.DataFrame(
        {
            "point_id": table.point_id.to_numpy(),
            "district_fold": district_folds(table),
            "random_fold": random_folds(table),
        }
    )


def split_rows(folds: np.ndarray):
    """Yield (fold number, train positions, test positions) for each fold."""
    for number in sorted(set(folds)):
        yield number, np.flatnonzero(folds != number), np.flatnonzero(folds == number)
