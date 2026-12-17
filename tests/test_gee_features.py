import pandas as pd

from crop.config import FEATURES
from crop.gee_features import chunks, feature_names, month_windows, output_path, slug


def test_rabi_months_run_november_to_april_across_the_new_year() -> None:
    windows = month_windows("Rabi")
    assert [tag for tag, _, _ in windows] == ["m11", "m12", "m01", "m02", "m03", "m04"]
    assert windows[0][1:] == ("2022-11-01", "2022-12-01")
    assert windows[-1][1:] == ("2023-04-01", "2023-05-01")


def test_kharif_months_run_may_to_october() -> None:
    windows = month_windows("Kharif")
    assert [tag for tag, _, _ in windows] == ["m05", "m06", "m07", "m08", "m09", "m10"]
    assert windows[-1][1:] == ("2023-10-01", "2023-11-01")


def test_feature_names_follow_the_naming_rule_and_are_unique() -> None:
    names = feature_names("Kharif")
    assert len(names) == len(set(names)) == 13 * 6 + 3 * 6 + 1
    assert "s2_ndvi_m07" in names
    assert "s1_vh_m07" in names
    assert "s1_vh_vv_m10" in names
    assert "s2_ndvi_m11" not in names  # Rabi month


def test_output_path_uses_a_safe_district_name() -> None:
    assert slug("Dera Ghazi Khan") == "dera_ghazi_khan"
    assert output_path("dev", "Rabi", "D.I. Khan") == FEATURES / "dev" / "Rabi" / "d_i_khan.csv"


def test_chunks_cover_every_row_once() -> None:
    frame = pd.DataFrame({"point_id": [f"p{i}" for i in range(7)]})
    parts = list(chunks(frame, 3))
    assert [len(part) for part in parts] == [3, 3, 1]
    assert pd.concat(parts).point_id.tolist() == frame.point_id.tolist()
