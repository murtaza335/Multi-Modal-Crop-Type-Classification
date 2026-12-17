import pandas as pd
import pytest

from crop.cleaning import (
    EXCLUDE_ORDER,
    build_labels,
    clean_survey_text,
    load_label_map,
    map_descriptions,
    parse_survey_date,
    season_from_id,
    standardize_land,
    stratified_sample,
)

LABEL_MAP = pd.DataFrame(
    {
        "canonical_name": ["Maize", "Maize", "Wheat", "Mixed / intercrop", "Residues", "Orchard"],
        "status": ["ok", "ok", "ok", "mixed", "exclude", "ok"],
    },
    index=pd.Index(
        ["Maize", "Maize (Corn)", "Wheat", "Mix Dates Wheat", "Cotton Stalk Residues", "Mango"],
        name="raw_description",
    ),
)


def survey_rows(rows: list[dict]) -> pd.DataFrame:
    base = {
        "ID": "3-324-20-2-19082023-1-1",
        "Season": "Kharif",
        "Province": "Punjab",
        "District": "Multan",
        "Latitude": 30.0,
        "Longitude": 71.0,
        "Land": "Cropland",
        "Description": "Maize",
        "Stage": None,
    }
    return pd.DataFrame([{**base, **row} for row in rows])


def test_clean_survey_text_trims_whitespace_and_preserves_missing_values() -> None:
    raw = pd.DataFrame(
        {
            "Description": ["  Maize (Corn)\t", "Barseem"],
            "Stage": ["Peak Growth ", None],
        }
    )
    expected = pd.DataFrame(
        {"description": ["Maize (Corn)", "Barseem"], "stage_raw": ["Peak Growth", None]},
        dtype="string",
    )

    pd.testing.assert_frame_equal(clean_survey_text(raw), expected)


def test_parse_survey_date_reads_the_ddmmyyyy_part_not_a_month_first_guess() -> None:
    assert parse_survey_date("3-324-20-2-19082023-1-2") == pd.Timestamp("2023-08-19")
    assert parse_survey_date("3-309-9-1-08032023-1-307") == pd.Timestamp("2023-03-08")


def test_parse_survey_date_reads_timestamp_ids_and_rejects_bad_ids() -> None:
    assert parse_survey_date("2023-03-03T12:46:51.565") == pd.Timestamp("2023-03-03")
    assert pd.isna(parse_survey_date("3-324-20-2-31022023-1-2"))  # no 31 February
    assert pd.isna(parse_survey_date("3-324-20"))


def test_season_from_id() -> None:
    assert season_from_id("3-324-20-1-19082023-1-2") == "Rabi"
    assert season_from_id("3-324-20-2-19082023-1-2") == "Kharif"
    assert season_from_id("2023-03-03T12:46:51.565") is None


def test_standardize_land_merges_variants_and_rejects_unknown_values() -> None:
    cleaned = standardize_land(pd.Series(["Fallowland ", "Barrenland", "Shrubs", "Builtup"]))
    assert cleaned.tolist() == ["fallow", "barren", "shrub", "builtup"]
    with pytest.raises(ValueError, match="Unknown Land"):
        standardize_land(pd.Series(["Swamp"]))


def test_map_descriptions_merges_spellings_and_fails_on_unknown_names() -> None:
    mapped = map_descriptions(pd.Series([" Maize (Corn)", "Maize"]), LABEL_MAP)
    assert mapped.canonical_name.tolist() == ["Maize", "Maize"]
    with pytest.raises(ValueError, match="Mazie"):
        map_descriptions(pd.Series(["Mazie"]), LABEL_MAP)


def test_label_map_file_is_well_formed() -> None:
    table = load_label_map()
    assert table.index.is_unique
    assert not table.canonical_name.eq("").any()


def test_labels_use_description_for_cropland_only() -> None:
    labels = build_labels(
        survey_rows(
            [
                {"Description": "Maize (Corn)", "Latitude": 30.1},
                {"Land": "Orchard", "Description": "Mango", "Latitude": 30.2},
                {"Land": "Orchard", "Description": "Mix Dates Wheat", "Latitude": 30.3},
            ]
        ),
        LABEL_MAP,
    )
    assert labels.label.tolist() == ["Maize", "orchard", "orchard"]
    assert labels.crop.iloc[0] == "Maize"
    assert labels.crop.iloc[1:].isna().all()
    assert "mixed_description" in labels["flags"].iloc[2]


def test_cropland_mixed_rows_are_kept_with_their_own_label() -> None:
    labels = build_labels(survey_rows([{"Description": "Mix Dates Wheat"}]), LABEL_MAP)
    assert labels.label.iloc[0] == "Mixed / intercrop"
    assert labels.usable.iloc[0]


def test_shared_id_keeps_both_rows_with_separate_keys() -> None:
    labels = build_labels(
        survey_rows(
            [
                {
                    "ID": "3-309-9-1-08032023-1-307",
                    "Season": "Rabi",
                    "Latitude": 34.9,
                    "Description": "Wheat",
                },
                {"ID": "3-309-9-1-08032023-1-307", "Season": "Rabi", "Latitude": 34.8, "Land": "Barrenland"},
            ]
        ),
        LABEL_MAP,
    )
    assert labels.source_id.nunique() == 1
    assert labels.point_id.is_unique
    assert labels.usable.all()
    assert labels["flags"].str.contains("dup_id").all()


def test_repeated_coordinates_keep_one_row_when_labels_agree_and_none_when_they_conflict() -> None:
    labels = build_labels(
        survey_rows(
            [
                {"ID": "3-1-1-2-01082023-1-1"},
                {"ID": "3-1-1-2-01082023-1-2"},
                {"ID": "3-1-1-2-01082023-1-3", "Latitude": 31.0, "Description": "Wheat"},
                {"ID": "3-1-1-2-01082023-1-4", "Latitude": 31.0},
            ]
        ),
        LABEL_MAP,
    )
    assert labels.usable.tolist() == [True, False, False, False]
    dup, clash = "duplicate_point", "conflicting_duplicate_point"
    assert labels.exclude_reason.tolist() == [pd.NA, dup, clash, clash]


def test_rows_are_set_aside_with_a_reason() -> None:
    labels = build_labels(
        survey_rows(
            [
                {"Description": "Cotton Stalk Residues", "Latitude": 30.1},
                {"ID": "3-1-1-2-99999999-1-1", "Latitude": 30.2},
                {"ID": "3-1-1-1-01082023-1-1", "Latitude": 30.3},  # ID says Rabi, Season says Kharif
                {"Latitude": 10.0, "ID": "3-1-1-2-01082023-1-2"},
                {"Land": "Orchard", "Description": "Cotton Stalk Residues", "Latitude": 30.4},
            ]
        ),
        LABEL_MAP,
    )
    assert labels.exclude_reason.tolist() == [
        "non_crop_description",
        "no_id_date",
        "season_mismatch",
        "outside_pakistan",
        pd.NA,
    ]
    assert set(labels.exclude_reason.dropna()) <= set(EXCLUDE_ORDER)


def test_source_row_is_the_one_based_excel_row() -> None:
    labels = build_labels(survey_rows([{}, {"Latitude": 30.5}]), LABEL_MAP)
    assert labels.source_row.tolist() == [2, 3]


def test_stratified_sample_is_reproducible_and_keeps_group_proportions() -> None:
    rows = [
        {"season": s, "label": c, "province": p, "point_id": f"{s}-{c}-{p}-{i}"}
        for s, c, p, count in [
            ("Rabi", "Wheat", "Punjab", 600),
            ("Rabi", "Wheat", "Sindh", 300),
            ("Kharif", "Rice", "Sindh", 100),
        ]
        for i in range(count)
    ]
    labels = pd.DataFrame(rows)
    first = stratified_sample(labels, n=100, seed=1)
    again = stratified_sample(labels, n=100, seed=1)
    pd.testing.assert_frame_equal(first, again)
    assert len(first) == 100
    sizes = first.groupby(["season", "label", "province"]).size()
    assert sizes.loc[("Rabi", "Wheat", "Punjab")] == 60
    assert sizes.loc[("Rabi", "Wheat", "Sindh")] == 30
    assert sizes.loc[("Kharif", "Rice", "Sindh")] == 10
