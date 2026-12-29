import numpy as np
import pandas as pd
import pytest

from crop import feature_sets
from crop.compare import (
    bootstrap_draws,
    holm,
    kappa_from_confusion,
    macro_f1_from_confusion,
    paired,
    verdict,
)
from crop.gee_features import month_windows
from crop.runs import district_subsample, sample_configs
from crop.temporal import band_stats, bands, model_input_names


def season_table(season: str, n: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tags = [tag for tag, _, _ in month_windows(season)]
    data = {f"{band}_{tag}": rng.normal(size=n) for band in bands(season) for tag in tags}
    survey = "2023-03-02" if season == "Rabi" else rng.choice(["2023-08-10", "2023-09-20"], size=n)
    return pd.DataFrame({"point_id": [f"p{i}" for i in range(n)], "survey_date": survey, **data})


def test_series_sets_split_the_original_columns_by_sensor():
    for season in ("Rabi", "Kharif"):
        fused = feature_sets.columns(season, "fused", "series")
        s1, s2 = (feature_sets.columns(season, s, "series") for s in ("s1", "s2"))
        assert fused == model_input_names(season)  # same 193 columns, same order
        assert len(fused) == 193 and not set(s1) & set(s2) and set(s1) | set(s2) == set(fused)
        assert "s2_ndvi_buffer_std" in s2 and all(c.startswith("s1_") for c in s1)


@pytest.mark.parametrize("temporal", ["series", "month", "single", "first1", "first3"])
def test_no_metadata_in_any_feature_set(temporal):
    for sensors in feature_sets.SENSORS:
        for name in feature_sets.columns("Kharif", sensors, temporal):
            assert name.startswith(("s1_", "s2_"))
            for word in ("lat", "lon", "district", "orbit", "days", "nclear", "stage"):
                assert word not in name


def test_single_date_sets_have_one_value_per_band():
    assert len(feature_sets.columns("Rabi", "fused", "single")) == 16
    assert len(feature_sets.columns("Rabi", "s1", "single")) == 3


def test_survey_month_picks_each_points_own_month():
    table = season_table("Kharif")
    out = feature_sets.add_derived(table, "Kharif", "month")
    august = pd.to_datetime(table.survey_date).dt.month == 8
    np.testing.assert_array_equal(out.loc[august, "s2_ndvi_svm"], table.loc[august, "s2_ndvi_m08"])
    np.testing.assert_array_equal(out.loc[~august, "s1_vh_svm"], table.loc[~august, "s1_vh_m09"])


def test_survey_month_outside_the_season_is_an_error():
    table = season_table("Rabi").assign(survey_date="2023-07-01")
    with pytest.raises(ValueError):
        feature_sets.add_derived(table, "Rabi", "month")


def test_first_k_statistics_match_band_stats_on_the_first_months():
    table = season_table("Rabi")
    table.loc[3, "s2_ndvi_m12"] = np.nan
    out = feature_sets.add_derived(table, "Rabi", "first3")
    expected = band_stats(table[["s2_ndvi_m11", "s2_ndvi_m12", "s2_ndvi_m01"]].to_numpy())
    np.testing.assert_allclose(out.s2_ndvi_f3_slope, expected["slope"])
    names = feature_sets.columns("Rabi", "fused", "first3")
    assert "s2_ndvi_m02" not in names and "s2_ndvi_m01" in names and "s2_ndvi_max" not in names


def predictions(seed: int, accuracy: float, n_districts: int = 12, per: int = 50) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    truth = rng.choice(["a", "b", "c"], size=n_districts * per)
    wrong = rng.random(len(truth)) > accuracy
    guess = np.where(wrong, rng.choice(["a", "b", "c"], size=len(truth)), truth)
    return pd.DataFrame(
        {
            "point_id": [f"p{i}" for i in range(len(truth))],
            "district": np.repeat([f"d{i}" for i in range(n_districts)], per),
            "fold": np.repeat(np.arange(n_districts) % 3, per),
            "y_true": truth,
            "y_pred": guess,
        }
    )


def test_identical_runs_give_zero_delta_and_zero_width_interval():
    a = predictions(0, 0.7)
    result = paired(a, a.copy(), n_boot=200)
    assert result["macro_f1_delta"] == 0
    assert result["macro_f1_ci_low"] == result["macro_f1_ci_high"] == 0
    assert result["mcnemar_p"] == 1.0


def test_better_run_gets_positive_supported_delta():
    a, b = predictions(0, 0.9), predictions(0, 0.5)
    b["y_pred"] = predictions(1, 0.5).y_pred.where(np.random.default_rng(2).random(len(b)) < 1, "a")
    b["y_true"] = a.y_true
    result = paired(a, b, n_boot=300)
    assert result["macro_f1_delta"] > 0.1 and result["macro_f1_ci_low"] > 0
    assert verdict(result["macro_f1_delta"], result["macro_f1_p"]) == "supported"


def test_bootstrap_is_deterministic_and_draws_whole_districts():
    first, second = bootstrap_draws(10, 50), bootstrap_draws(10, 50)
    np.testing.assert_array_equal(first, second)
    assert (first.sum(axis=1) == 10).all()


def test_classes_merged_in_only_one_run_become_other_in_both():
    a = predictions(0, 0.8)
    b = a.copy()
    rare = a.y_true == "c"
    b.loc[rare.to_numpy() & (np.arange(len(a)) % 2 == 0), "y_true"] = "other"
    result = paired(a, b, n_boot=50)
    assert result["merged_for_comparison"] == "c"
    assert result["macro_f1_delta"] == 0


def test_paired_refuses_runs_with_different_truth():
    a = predictions(0, 0.7)
    b = a.assign(y_true=np.roll(a.y_true.to_numpy(), 1))
    with pytest.raises(ValueError):
        paired(a, b, n_boot=10)


def test_confusion_metrics_match_sklearn():
    from sklearn.metrics import cohen_kappa_score, f1_score

    p = predictions(3, 0.6)
    classes = ["a", "b", "c"]
    matrix = pd.crosstab(p.y_true, p.y_pred).reindex(index=classes, columns=classes, fill_value=0).to_numpy()
    assert macro_f1_from_confusion(matrix) == pytest.approx(f1_score(p.y_true, p.y_pred, average="macro"))
    assert kappa_from_confusion(matrix) == pytest.approx(cohen_kappa_score(p.y_true, p.y_pred))


def test_holm_adjusts_in_step_down_order():
    adjusted = holm(pd.Series([0.01, 0.04, 0.03], index=["x", "y", "z"]))
    assert adjusted.tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_tuning_helpers_are_reproducible_and_keep_every_district():
    assert sample_configs("lightgbm", 5) == sample_configs("lightgbm", 5)
    assert len({str(c) for c in sample_configs("rf", 8)}) == 8
    districts = pd.Series(np.repeat(["a", "b", "c"], [100, 10, 1]))
    rows = district_subsample(districts, 0.3)
    assert set(districts.iloc[rows]) == {"a", "b", "c"} and len(rows) == 30 + 3 + 1


def test_gpu_device_only_changes_xgboost_and_catboost():
    from crop.models import build, effective_device

    assert build("xgboost", {}, "cuda").get_params()["device"] == "cuda"
    cat = build("catboost", {"rsm": 0.5}, "cuda").get_params()
    assert cat["task_type"] == "GPU" and cat.get("rsm") is None
    assert effective_device("rf", "cuda") == "cpu" and effective_device("lightgbm", "cuda") == "cpu"
    assert build("xgboost", {}, "cpu").get_params().get("device") in (None, "cpu")


def test_catboost_gpu_search_space_has_no_column_sampling():
    from crop.runs import search_space

    assert "rsm" in search_space("catboost", "cpu")
    assert "rsm" not in search_space("catboost", "cuda")
    assert all("rsm" not in config for config in sample_configs("catboost", 6, device="cuda"))
