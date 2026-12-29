"""Model-input columns for each research-question feature set: sensors x temporal setting.

Sensors: `s2` (optical), `s1` (radar), `fused` (both).
Temporal settings:
- `series`: the six monthly values plus the six season statistics of every band (the original 193 columns,
  or a subset for one sensor). `s2_ndvi_buffer_std` belongs to `s2` here.
- `month`: the monthly composite of the point's own survey month (`*_svm`), a one-month stand-in for a
  single image that needs no new extraction.
- `single`: the observation nearest the survey date (`*_sd`, from `03_extract_features.py --single-date`).
- `first{k}`: only the first k months of the season, plus the statistics recomputed on those k months.

Every derived column uses only the point's own values, so building them before the split cannot leak.
Metadata (location, district, dates, day offsets, clear-image counts, growth stage) is never returned.
"""

import re

import numpy as np
import pandas as pd

from crop.gee_features import HETEROGENEITY, SD_SUFFIX, month_windows
from crop.temporal import STATS, band_stats, bands, stat_names

SENSORS = ("s2", "s1", "fused")
SVM = "svm"  # survey-month suffix
FORBIDDEN = re.compile(r"(lat|lon|district|province|orbit|survey|stage|_sd_days|nclear)")


def _sensor_filter(names: list[str], sensors: str) -> list[str]:
    if sensors not in SENSORS:
        raise ValueError(f"sensors must be one of {SENSORS}, not {sensors!r}")
    prefixes = ("s1_", "s2_") if sensors == "fused" else (f"{sensors}_",)
    return [name for name in names if name.startswith(prefixes)]


def first_k(temporal: str) -> int | None:
    match = re.fullmatch(r"first([1-6])", temporal)
    return int(match.group(1)) if match else None


def columns(season: str, sensors: str, temporal: str) -> list[str]:
    """Names of the model-input columns for one feature set (call `add_derived` first for month/first-k)."""
    tags = [tag for tag, _, _ in month_windows(season)]
    if temporal == "series":
        monthly = [f"{band}_{tag}" for band in bands(season) for tag in tags]
        names = [*monthly, HETEROGENEITY, *stat_names(season)]
    elif temporal == SVM or temporal == "month":
        names = [f"{band}_{SVM}" for band in bands(season)]
    elif temporal == "single":
        names = [f"{band}_{SD_SUFFIX}" for band in bands(season)]
    elif (k := first_k(temporal)) is not None:
        monthly = [f"{band}_{tag}" for band in bands(season) for tag in tags[:k]]
        names = [*monthly, *[f"{band}_f{k}_{stat}" for band in bands(season) for stat in STATS]]
    else:
        raise ValueError(f"unknown temporal setting {temporal!r}")
    names = _sensor_filter(names, sensors)
    leaked = [name for name in names if FORBIDDEN.search(name)]
    if leaked:
        raise AssertionError(f"metadata columns in a feature set: {leaked}")
    return names


def survey_month_tags(table: pd.DataFrame, season: str) -> pd.Series:
    """Month tag (e.g. 'm03') of each point's survey date; it must fall inside the season window."""
    tags = "m" + pd.to_datetime(table.survey_date).dt.month.map("{:02d}".format)
    allowed = {tag for tag, _, _ in month_windows(season)}
    outside = ~tags.isin(allowed)
    if outside.any():
        raise ValueError(f"{int(outside.sum())} survey dates fall outside the {season} window")
    return tags


def add_derived(table: pd.DataFrame, season: str, temporal: str) -> pd.DataFrame:
    """The table plus the per-point derived columns a temporal setting needs (no-op for series/single)."""
    if temporal in ("series", "single"):
        return table
    if temporal in (SVM, "month"):
        tags = survey_month_tags(table, season).to_numpy()
        extra = {}
        for band in bands(season):
            values = np.full(len(table), np.nan)
            for tag in np.unique(tags):
                rows = tags == tag
                values[rows] = table.loc[rows, f"{band}_{tag}"].to_numpy(dtype=float)
            extra[f"{band}_{SVM}"] = values
        return pd.concat([table, pd.DataFrame(extra, index=table.index)], axis=1)
    k = first_k(temporal)
    if k is None:
        raise ValueError(f"unknown temporal setting {temporal!r}")
    tags = [tag for tag, _, _ in month_windows(season)][:k]
    extra = {}
    for band in bands(season):
        stats = band_stats(table[[f"{band}_{tag}" for tag in tags]].to_numpy(dtype=float))
        for stat in STATS:
            extra[f"{band}_f{k}_{stat}"] = stats[stat]
    return pd.concat([table, pd.DataFrame(extra, index=table.index)], axis=1)
