import numpy as np
import pandas as pd
import pytest

from crop.dataset import META_COLUMNS, build_season_table, missing_by_month, without_features
from crop.gee_features import feature_names


def make_labels() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "point_id": ["a", "b", "c", "d"],
            "season": ["Kharif", "Kharif", "Kharif", "Rabi"],
            "province": "Punjab",
            "district": ["Multan", "Multan", "Okara", "Okara"],
            "survey_date": pd.Timestamp("2023-08-19"),
            "lat": 30.0,
            "lon": 71.0,
            "land_class": "cropland",
            "crop": "Rice",
            "label": "Rice",
            "stage_raw": "Peak Growth",
        }
    )


def make_features() -> pd.DataFrame:
    names = feature_names("Kharif")
    table = pd.DataFrame(1.0, index=[0, 1], columns=names)
    table.insert(0, "point_id", ["a", "stale"])
    table.insert(1, "orbit_pass", "DESCENDING")
    table.loc[0, "s2_ndvi_m06"] = np.nan  # a cloudy month for point a
    return table


def test_join_keeps_every_label_row_and_attaches_the_right_features() -> None:
    table = build_season_table(make_labels(), make_features(), "Kharif")
    assert table.point_id.tolist() == ["a", "b", "c"]  # the Rabi row is not here
    assert table.loc[0, "orbit_pass"] == "DESCENDING"
    assert table.loc[0, "s2_ndvi_m07"] == 1.0
    assert table.loc[1, feature_names("Kharif")].isna().all()  # b has no feature file


def test_columns_are_metadata_then_exactly_the_season_features() -> None:
    table = build_season_table(make_labels(), make_features(), "Kharif")
    assert list(table.columns) == [*META_COLUMNS, *feature_names("Kharif")]
    assert "stage_raw" not in table.columns  # growth stage is never a feature
    inputs = set(feature_names("Kharif"))
    assert not inputs & {"lat", "lon", "district", "orbit_pass", "label"}


def test_points_without_features_are_listed() -> None:
    table = build_season_table(make_labels(), make_features(), "Kharif")
    assert without_features(table).point_id.tolist() == ["b", "c"]


def test_missing_share_is_counted_only_among_points_that_have_features() -> None:
    features = make_features()
    features.loc[1, "point_id"] = "b"
    table = build_season_table(make_labels(), features, "Kharif")
    report = missing_by_month(table, "Kharif").set_index("month")
    assert report.loc["m06", "points"] == 2
    assert report.loc["m06", "s2_missing_share"] == 0.5
    assert report.loc["m07", "s2_missing_share"] == 0.0


def test_a_repeated_feature_row_is_an_error() -> None:
    features = pd.concat([make_features().iloc[[0]], make_features().iloc[[0]]], ignore_index=True)
    with pytest.raises(pd.errors.MergeError):
        build_season_table(make_labels(), features, "Kharif")
