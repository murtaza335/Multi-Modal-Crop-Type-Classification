"""Turn the raw survey rows into clean labels (see docs/DATA.md and docs/DECISIONS.md)."""

from pathlib import Path

import numpy as np
import pandas as pd

from crop.config import DEV_SAMPLE_SIZE, LABEL_MAP, PAKISTAN_BBOX, SEED

LAND_CLASSES = {
    "cropland": "cropland",
    "builtup": "builtup",
    "orchard": "orchard",
    "fallowland": "fallow",
    "barrenland": "barren",
    "shrub": "shrub",
    "shrubs": "shrub",
    "water": "water",
    "forest": "forest",
    "grassland": "grassland",
}
SEASON_CODES = {"1": "Rabi", "2": "Kharif"}
STATUSES = {"ok", "mixed", "exclude"}
FLAG_NAMES = ("no_id_date", "season_mismatch", "dup_id", "outside_pakistan", "mixed_description")
# Reasons a row is set aside, strongest first. Each row gets the first one that applies.
EXCLUDE_ORDER = (
    "outside_pakistan",
    "no_id_date",
    "season_mismatch",
    "non_crop_description",
    "conflicting_duplicate_point",
    "duplicate_point",
)


def clean_survey_text(survey: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "description": survey["Description"].astype("string").str.strip(),
            "stage_raw": survey["Stage"].astype("string").str.strip(),
        }
    )


def parse_survey_date(source_id: str) -> pd.Timestamp:
    """Survey date from an ID: the DDMMYYYY part of seven-part IDs, or the date of a timestamp ID."""
    text = str(source_id).strip()
    if "T" in text:
        return pd.to_datetime(text[:10], format="%Y-%m-%d", errors="coerce")
    parts = text.split("-")
    if len(parts) == 7 and len(parts[4]) == 8:
        return pd.to_datetime(parts[4], format="%d%m%Y", errors="coerce")
    return pd.NaT


def season_from_id(source_id: str) -> str | None:
    """Season named by the fourth part of a seven-part ID (1 = Rabi, 2 = Kharif); None for other IDs."""
    parts = str(source_id).strip().split("-")
    return SEASON_CODES.get(parts[3]) if len(parts) == 7 else None


def standardize_land(land: pd.Series) -> pd.Series:
    cleaned = land.astype("string").str.strip().str.lower()
    unknown = sorted(set(cleaned.dropna()) - set(LAND_CLASSES))
    if unknown or cleaned.isna().any():
        raise ValueError(f"Unknown Land values: {unknown}")
    return cleaned.map(LAND_CLASSES)


def load_label_map(path: Path = LABEL_MAP) -> pd.DataFrame:
    """Spelling list indexed by raw description, with columns canonical_name, status, note."""
    table = pd.read_csv(path, keep_default_na=False, dtype=str)
    if table.raw_description.duplicated().any():
        raise ValueError("label_map.csv has repeated raw descriptions")
    if not set(table.status) <= STATUSES:
        raise ValueError(f"label_map.csv has unknown status values: {set(table.status) - STATUSES}")
    return table.set_index("raw_description")


def map_descriptions(description: pd.Series, label_map: pd.DataFrame) -> pd.DataFrame:
    """Canonical name and status for each description; any description not in the list is an error."""
    text = description.astype("string").str.strip()
    unknown = sorted(set(text.dropna()) - set(label_map.index))
    if unknown or text.isna().any():
        raise ValueError(f"Descriptions missing from label_map.csv: {unknown[:10]} ({len(unknown)} in all)")
    return pd.DataFrame(
        {"canonical_name": text.map(label_map.canonical_name), "status": text.map(label_map.status)},
        index=description.index,
    )


def _join_flags(flags: pd.DataFrame) -> pd.Series:
    joined = pd.Series("", index=flags.index)
    for name in flags.columns:
        joined = joined + np.where(flags[name], name + ";", "")
    return joined.str.rstrip(";")


def build_labels(survey: pd.DataFrame, label_map: pd.DataFrame) -> pd.DataFrame:
    """One row per survey row, in workbook order, with labels, flags and an exclude_reason.

    `survey` needs the raw columns ID, Season, Province, District, Latitude, Longitude, Land,
    Description and Stage. Rows are flagged here and removed later, so the losses can be reported.
    """
    source_id = survey["ID"].astype("string").str.strip()
    season = survey["Season"].astype("string").str.strip()
    land_class = standardize_land(survey["Land"])
    mapped = map_descriptions(survey["Description"], label_map)
    is_crop = land_class == "cropland"

    survey_date = source_id.map(parse_survey_date)
    lat_min, lat_max, lon_min, lon_max = PAKISTAN_BBOX
    id_season = source_id.map(season_from_id)
    flags = pd.DataFrame(
        {
            "no_id_date": survey_date.isna(),
            "season_mismatch": id_season.notna() & (id_season != season),
            "dup_id": source_id.duplicated(keep=False),
            "outside_pakistan": ~(
                survey["Latitude"].between(lat_min, lat_max) & survey["Longitude"].between(lon_min, lon_max)
            ),
            "mixed_description": mapped.status == "mixed",
        }
    )

    # Same ID on different observations: keep every row, give each its own internal key.
    occurrence = source_id.groupby(source_id).cumcount() + 1
    point_id = source_id.where(~flags.dup_id, source_id + "#" + occurrence.astype(str))

    label = land_class.where(~is_crop, mapped.canonical_name)
    labels = pd.DataFrame(
        {
            "point_id": point_id,
            "source_id": source_id,
            "source_row": survey.index.to_numpy() + 2,  # one-based Excel row, header is row 1
            "season": season,
            "province": survey["Province"].astype("string").str.strip(),
            "district": survey["District"].astype("string").str.strip(),
            "survey_date": survey_date,
            "lat": survey["Latitude"],
            "lon": survey["Longitude"],
            "land_class": land_class,
            "crop": mapped.canonical_name.where(is_crop),
            "label": label,
            "stage_raw": survey["Stage"].astype("string").str.strip(),
            "flags": _join_flags(flags),
        },
        index=survey.index,
    )

    # Repeated coordinates within a season: keep the first if the labels agree, drop all if they conflict.
    same_spot = labels.groupby(["lat", "lon", "season"])
    repeated = same_spot.lat.transform("size") > 1
    conflicting = repeated & (same_spot.label.transform("nunique") > 1)
    reasons = pd.DataFrame(
        {
            "outside_pakistan": flags.outside_pakistan,
            "no_id_date": flags.no_id_date,
            "season_mismatch": flags.season_mismatch,
            "non_crop_description": is_crop & (mapped.status == "exclude"),
            "conflicting_duplicate_point": conflicting,
            "duplicate_point": repeated & ~conflicting & (same_spot.cumcount() > 0),
        }
    )[list(EXCLUDE_ORDER)]
    first = reasons.to_numpy().argmax(axis=1)
    labels["exclude_reason"] = pd.Series(
        np.where(reasons.any(axis=1), np.array(EXCLUDE_ORDER, dtype=object)[first], None),
        index=labels.index,
        dtype="string",
    )
    labels["usable"] = labels.exclude_reason.isna()
    return labels


def stratified_sample(labels: pd.DataFrame, n: int = DEV_SAMPLE_SIZE, seed: int = SEED) -> pd.DataFrame:
    """About n rows, proportional to each season x label x province group; same input gives same sample."""
    if n >= len(labels):
        return labels.copy()
    keys = ["season", "label", "province"]
    ordered = labels.sort_values("point_id")
    sizes = ordered.groupby(keys).size()
    exact = sizes * n / len(ordered)
    take = np.floor(exact).astype(int)
    for key in (exact - take).sort_values(ascending=False, kind="stable").index[: n - take.sum()]:
        take.loc[key] += 1
    parts = [
        group.sample(n=int(take.loc[key]), random_state=seed)
        for key, group in ordered.groupby(keys)
        if take.loc[key] > 0
    ]
    return pd.concat(parts).sort_values("point_id")
