"""SMOTE oversampling of rare classes. Call it on the training rows of one fold only."""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from crop.config import SEED
from crop.evaluation import OTHER


def smote_rows(
    features: pd.DataFrame,
    labels: pd.Series,
    target: int,
    *,
    k_neighbors: int = 5,
    seed: int = SEED,
    skip: str = OTHER,
) -> tuple[pd.DataFrame, pd.Series]:
    """Raise every class with fewer than `target` rows to `target` rows with synthetic points.

    Real rows are returned unchanged (missing months stay NaN). SMOTE itself cannot handle NaN, so the
    neighbour search runs on median-imputed, standardised values fitted on these rows only. Each synthetic
    row then takes the missing-month pattern of a random real row of its class, so a tree cannot separate
    real from synthetic just by "has no gaps". The catch-all `skip` class is never oversampled.
    """
    counts = labels.value_counts()
    strategy = {c: target for c, n in counts.items() if n < target and c != skip}
    if not strategy:
        return features, labels

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(imputer.fit_transform(features))
    k = min(k_neighbors, int(counts[list(strategy)].min()) - 1)
    resampled, new_labels = SMOTE(
        sampling_strategy=strategy, k_neighbors=k, random_state=seed
    ).fit_resample(scaled, labels.to_numpy())

    n_real = len(features)
    synthetic = pd.DataFrame(
        scaler.inverse_transform(resampled[n_real:]), columns=features.columns
    )
    synthetic_labels = pd.Series(new_labels[n_real:], name=labels.name)

    rng = np.random.default_rng(seed)
    real_missing = features.isna().to_numpy()
    real_labels = labels.to_numpy()
    for cls in strategy:
        rows = np.flatnonzero(synthetic_labels.to_numpy() == cls)
        donors = rng.choice(np.flatnonzero(real_labels == cls), size=len(rows))
        synthetic.iloc[rows] = synthetic.iloc[rows].mask(real_missing[donors])

    return (
        pd.concat([features, synthetic], ignore_index=True),
        pd.concat([labels.reset_index(drop=True), synthetic_labels], ignore_index=True),
    )
