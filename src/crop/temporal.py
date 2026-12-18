"""Season-wide summary of each band's monthly series: max, min, mean, std, amplitude, slope.

Every statistic uses only the point's own monthly values, so nothing is fitted on other points and
computing them before cross-validation cannot leak. Months with no clear observation (NaN) are skipped;
a statistic is NaN when too few months remain (std/mean/max/min need 1, slope needs 2).
"""

import numpy as np
import pandas as pd

from crop.gee_features import S1_NAMES, S2_INDICES, S2_NAMES, feature_names, month_windows

STATS = ["max", "min", "mean", "std", "amp", "slope"]


def bands(season: str) -> list[str]:
    """Monthly bands as 'sensor_band', e.g. 's2_ndvi', in feature order."""
    return [f"s2_{band}" for band in S2_NAMES + S2_INDICES] + [f"s1_{band}" for band in S1_NAMES]


def stat_names(season: str) -> list[str]:
    return [f"{band}_{stat}" for band in bands(season) for stat in STATS]


def band_stats(values: np.ndarray) -> dict[str, np.ndarray]:
    """Statistics along axis 1 of a (points, months) array; slope is change per month."""
    valid = ~np.isnan(values)
    count = valid.sum(axis=1)
    filled = np.where(valid, values, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, filled.sum(axis=1) / count, np.nan)
        centred = np.where(valid, values - mean[:, None], 0.0)
        std = np.where(count > 0, np.sqrt((centred**2).sum(axis=1) / count), np.nan)
        month = np.broadcast_to(np.arange(values.shape[1], dtype=float), values.shape)
        month_mean = np.where(count > 0, np.where(valid, month, 0.0).sum(axis=1) / count, np.nan)
        month_centred = np.where(valid, month - month_mean[:, None], 0.0)
        spread = (month_centred**2).sum(axis=1)
        slope = np.where(count >= 2, (month_centred * centred).sum(axis=1) / spread, np.nan)
    high = np.where(count > 0, np.where(valid, values, -np.inf).max(axis=1), np.nan)
    low = np.where(count > 0, np.where(valid, values, np.inf).min(axis=1), np.nan)
    return {"max": high, "min": low, "mean": mean, "std": std, "amp": high - low, "slope": slope}


def add_band_stats(table: pd.DataFrame, season: str) -> pd.DataFrame:
    """The table plus one column per (band, statistic), placed after the monthly features."""
    tags = [tag for tag, _, _ in month_windows(season)]
    columns = {}
    for band in bands(season):
        stats = band_stats(table[[f"{band}_{tag}" for tag in tags]].to_numpy(dtype=float))
        for stat in STATS:
            columns[f"{band}_{stat}"] = stats[stat]
    return pd.concat([table, pd.DataFrame(columns, index=table.index)], axis=1)


def model_input_names(season: str) -> list[str]:
    """Monthly features followed by the season statistics: every column a model may use."""
    return [*feature_names(season), *stat_names(season)]
