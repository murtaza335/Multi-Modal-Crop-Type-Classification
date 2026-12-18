import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from crop.cv import district_folds, make_folds, random_folds, split_rows
from crop.evaluation import OTHER, fold_min_points, kept_classes, merge_rare, score
from crop.experiment import run_scheme
from crop.models import baseline


def make_table(n_districts: int = 20, per_district: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    district = np.repeat([f"d{i}" for i in range(n_districts)], per_district)
    label = rng.choice(["Wheat", "Rice", "Cotton"], size=len(district), p=[0.5, 0.3, 0.2])
    return pd.DataFrame(
        {
            "point_id": [f"p{i}" for i in range(len(district))],
            "district": district,
            "label": label,
            "x": rng.normal(size=len(district)),
        }
    )


def test_district_folds_keep_districts_whole():
    table = make_table()
    folds = district_folds(table)
    assert set(folds) == {0, 1, 2, 3, 4}
    assert (pd.Series(folds).groupby(table.district.to_numpy()).nunique() == 1).all()


def test_random_folds_share_districts_and_cover_every_row():
    table = make_table()
    folds = random_folds(table)
    assert (folds >= 0).all()
    assert (pd.Series(folds).groupby(table.district.to_numpy()).nunique() > 1).any()


def test_folds_are_reproducible():
    table = make_table()
    assert make_folds(table).equals(make_folds(table))


def test_split_rows_never_overlaps():
    folds = district_folds(make_table())
    for _, train, test in split_rows(folds):
        assert not set(train) & set(test)
        assert len(train) + len(test) == len(folds)


def test_rare_classes_use_training_labels_only():
    train = pd.Series(["Wheat"] * 10 + ["Rice"] * 2)
    kept = kept_classes(train, threshold=5)
    assert kept == {"Wheat", OTHER}
    merged = merge_rare(pd.Series(["Wheat", "Rice", "Sesame"]), kept)
    assert merged.tolist() == ["Wheat", OTHER, OTHER]


def test_threshold_scales_with_training_rows():
    assert fold_min_points(300, 800, 1000) == 240
    assert fold_min_points(300, 1000, 1000) == 300


def test_baseline_cv_runs_and_gets_zero_macro_f1_on_majority_guess():
    table = make_table()
    folds = district_folds(table)
    result = run_scheme(table, ["x"], folds, baseline, min_points=1, n_full=len(table))
    assert len(result["folds"]) == 5
    assert result["folds"].macro_f1.max() < 0.5
    assert result["confusion"].to_numpy().sum() == len(table)


def test_oversampling_uses_only_retained_training_rows():
    table = pd.DataFrame({"label": ["Wheat", "Wheat", "Millet", "Wheat", "Millet", "Millet"]})
    table["x"] = table.index
    folds = np.array([0, 0, 0, 1, 1, 1])
    fits = []

    class RecordingClassifier(DummyClassifier):
        def fit(self, X, y, sample_weight=None):
            fits.append((X.x.tolist(), y.tolist()))
            return super().fit(X, y, sample_weight=sample_weight)

    result = run_scheme(
        table, ["x"], folds, RecordingClassifier, min_points=3, n_full=6, oversample_class="Millet"
    )
    features, labels = fits[0]
    assert features[:3] == [3, 4, 5]
    assert len(features[3:]) == 2 and set(features[3:]) <= {4, 5}
    assert labels == [OTHER, "Millet", "Millet", "Millet", "Millet"]
    assert fits[1] == ([0, 1, 2], ["Wheat", "Wheat", OTHER])
    assert result["folds"].n_copies.tolist() == [2, 0]
    assert result["confusion"].to_numpy().sum() == len(table)


def test_score_reports_kappa_zero_for_constant_guess():
    y = pd.Series(["a", "b", "a", "b"])
    out = score(y, np.array(["a"] * 4), ["a", "b"])
    assert out["kappa"] == 0 and out["accuracy"] == 0.5
