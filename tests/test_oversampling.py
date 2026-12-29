import numpy as np
import pandas as pd

from crop.oversampling import smote_rows


def _table(seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    sizes = {"wheat": 200, "rare": 12, "other": 8}
    labels = pd.Series(np.repeat(list(sizes), list(sizes.values())), name="label")
    x = pd.DataFrame(rng.normal(size=(len(labels), 4)), columns=list("abcd"))
    x.loc[labels == "rare", "a"] += 5
    x.iloc[::7, 1] = np.nan
    return x, labels


def test_reaches_target_and_skips_other():
    x, y = _table()
    x2, y2 = smote_rows(x, y, target=50)
    counts = y2.value_counts()
    assert counts["rare"] == 50
    assert counts["wheat"] == 200
    assert counts["other"] == 8
    assert len(x2) == len(y2)


def test_real_rows_unchanged_and_input_not_mutated():
    x, y = _table()
    before = x.copy()
    x2, _ = smote_rows(x, y, target=50)
    pd.testing.assert_frame_equal(x, before)
    pd.testing.assert_frame_equal(x2.iloc[: len(x)].reset_index(drop=True), x.reset_index(drop=True))


def test_synthetic_rows_keep_gaps_and_stay_near_class():
    x, y = _table()
    x2, y2 = smote_rows(x, y, target=50)
    synthetic = x2.iloc[len(x) :]
    assert len(synthetic) == 38
    assert synthetic.b.isna().any()
    assert synthetic.a.mean() > 3  # built from the rare class, not from wheat


def test_nothing_to_do_when_all_classes_large_enough():
    x, y = _table()
    x2, y2 = smote_rows(x, y, target=5)
    assert x2 is x and y2 is y
