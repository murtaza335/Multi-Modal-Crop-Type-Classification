"""Join Earth Engine features to the cleaned labels: one model-ready table per season.

Nothing here is fitted on data, so it is safe to run before cross-validation splits.
Columns in META_COLUMNS describe the point (grouping, labels, location) and are never model inputs;
the model inputs are exactly `feature_names(season)`.
"""

import pandas as pd

from crop.config import FEATURES
from crop.gee_features import feature_names, month_windows

META_COLUMNS = [
    "point_id",
    "season",
    "province",
    "district",
    "survey_date",
    "lat",
    "lon",
    "land_class",
    "crop",
    "label",
    "orbit_pass",
]


def load_features(input_name: str, season: str) -> pd.DataFrame:
    """All district files for one season (empty table if none exist yet)."""
    folder = FEATURES / input_name / season
    files = sorted(folder.glob("*.csv")) if folder.exists() else []
    if not files:
        return pd.DataFrame(columns=["point_id", "orbit_pass", *feature_names(season)])
    table = pd.concat((pd.read_csv(file, dtype={"point_id": str}) for file in files), ignore_index=True)
    if table.point_id.duplicated().any():
        raise ValueError(f"Repeated point_id in the {season} feature files")
    return table.rename(columns={"s1_orbit": "orbit_pass"})


def build_season_table(labels: pd.DataFrame, features: pd.DataFrame, season: str) -> pd.DataFrame:
    """Labels of one season with their features; points without a feature row keep empty features."""
    rows = labels[labels.season == season]
    base = rows[[column for column in META_COLUMNS if column in rows and column != "orbit_pass"]]
    table = base.merge(features, on="point_id", how="left", validate="one_to_one")
    return table.reindex(columns=[*META_COLUMNS, *feature_names(season)]).reset_index(drop=True)


def without_features(table: pd.DataFrame) -> pd.DataFrame:
    """Points that no feature file covers (district not extracted yet, or its extraction failed)."""
    return table[table.orbit_pass.isna()]


def missing_by_month(table: pd.DataFrame, season: str) -> pd.DataFrame:
    """Share of points with no clear observation per month, among points that have a feature row.

    The mask is the same for every optical band, so NDVI stands for Sentinel-2 and VH for Sentinel-1.
    """
    covered = table[table.orbit_pass.notna()]
    tags = [tag for tag, _, _ in month_windows(season)]
    return pd.DataFrame(
        {
            "month": tags,
            "points": len(covered),
            "s2_missing_share": [covered[f"s2_ndvi_{tag}"].isna().mean() for tag in tags],
            "s1_missing_share": [covered[f"s1_vh_{tag}"].isna().mean() for tag in tags],
        }
    )
