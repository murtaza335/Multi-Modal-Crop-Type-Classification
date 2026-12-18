import numpy as np
import pandas as pd

from crop.dataset import META_COLUMNS
from crop.gee_features import feature_names
from crop.temporal import STATS, add_band_stats, band_stats, model_input_names, stat_names

NAN = np.nan


def test_rising_series():
    out = band_stats(np.array([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]))
    assert out["max"][0] == 5 and out["min"][0] == 0 and out["mean"][0] == 2.5
    assert out["amp"][0] == 5 and out["slope"][0] == 1.0
    assert np.isclose(out["std"][0], np.std([0, 1, 2, 3, 4, 5]))


def test_missing_months_are_skipped():
    out = band_stats(np.array([[1.0, NAN, 3.0, NAN, 5.0, NAN]]))
    assert out["mean"][0] == 3.0 and out["max"][0] == 5 and out["min"][0] == 1
    assert np.isclose(out["slope"][0], 1.0 / 1.0 * 1.0)  # values 1,3,5 at months 0,2,4: +1 per month


def test_too_few_months_gives_nan_not_zero():
    out = band_stats(np.array([[NAN] * 6, [NAN, NAN, 2.0, NAN, NAN, NAN]]))
    assert all(np.isnan(out[stat][0]) for stat in STATS)
    assert out["mean"][1] == 2.0 and out["amp"][1] == 0.0 and np.isnan(out["slope"][1])


def test_rows_are_independent():
    both = band_stats(np.array([[0.0, 1, 2, 3, 4, 5], [5.0, 4, 3, 2, 1, 0]]))
    assert both["slope"].tolist() == [1.0, -1.0]


def test_add_band_stats_columns():
    season = "Kharif"
    table = pd.DataFrame(1.0, index=range(3), columns=[*META_COLUMNS, *feature_names(season)])
    out = add_band_stats(table, season)
    assert list(out.columns[-len(stat_names(season)) :]) == stat_names(season)
    assert len(model_input_names(season)) == 97 + 16 * 6
    assert (out["s2_ndvi_amp"] == 0).all() and (out["s2_ndvi_slope"] == 0).all()
    assert len(table.columns) + len(stat_names(season)) == len(out.columns)
