"""Monthly Sentinel-2 (optical) and Sentinel-1 (radar) features per survey point, via Earth Engine.

Feature names follow `{sensor}_{band}_{month}` (e.g. `s2_ndvi_m07`, `s1_vh_m07`); months are calendar
months inside the season window. A month with no clear observation is left empty (NaN).
"""

import os
import re
import time
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from crop.config import BUFFER_M, CLOUD_SCORE_MIN, FEATURES, SEASON_WINDOWS

S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
S2_NAMES = ["b02", "b03", "b04", "b05", "b06", "b07", "b08", "b8a", "b11", "b12"]
S2_INDICES = ["ndvi", "evi", "ndwi"]
S1_NAMES = ["vv", "vh", "vh_vv"]  # VV and VH in dB; vh_vv is VH minus VV (the dB ratio)
HETEROGENEITY = "s2_ndvi_buffer_std"  # spread of season-median NDVI inside the circle
PIXEL_SCALE_M = 10
RETRIES = 4


# ---------------------------------------------------------------- plain helpers (no Earth Engine)


def month_windows(season: str) -> list[tuple[str, str, str]]:
    """(tag, start, end_exclusive) for each calendar month in the season window, e.g. ('m11', ...)."""
    first, last = (pd.Timestamp(day) for day in SEASON_WINDOWS[season])
    windows = []
    start = first.replace(day=1)
    while start <= last:
        end = start + pd.offsets.MonthBegin(1)
        windows.append((f"m{start.month:02d}", start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")))
        start = end
    return windows


def feature_names(season: str) -> list[str]:
    tags = [tag for tag, _, _ in month_windows(season)]
    s2 = [f"s2_{band}_{tag}" for band in S2_NAMES + S2_INDICES for tag in tags]
    s1 = [f"s1_{band}_{tag}" for band in S1_NAMES for tag in tags]
    return s2 + s1 + [HETEROGENEITY]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def output_path(input_name: str, season: str, district: str) -> Path:
    return FEATURES / input_name / season / f"{slug(district)}.csv"


def chunks(frame: pd.DataFrame, size: int) -> Iterator[pd.DataFrame]:
    for start in range(0, len(frame), size):
        yield frame.iloc[start : start + size]


def extraction_settings() -> dict:
    """Everything that changes the feature values; saved next to the outputs."""
    return {
        "buffer_m": BUFFER_M,
        "cloud_score_min": CLOUD_SCORE_MIN,
        "season_windows": SEASON_WINDOWS,
        "s2_collection": "COPERNICUS/S2_SR_HARMONIZED + GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED (cs_cdf)",
        "s1_collection": "COPERNICUS/S1_GRD, IW, VV+VH, one orbit direction per district and season",
        "monthly_statistic": "median over clear images, then median inside the circle",
        "scale_m": PIXEL_SCALE_M,
    }


# ---------------------------------------------------------------- Earth Engine


def init_ee():
    import ee

    project = os.environ.get("EE_PROJECT")
    if not project:
        raise RuntimeError("Set the EE_PROJECT environment variable to your Earth Engine Cloud project ID.")
    ee.Initialize(project=project)
    return ee


def _fetch(ee, thing):
    """getInfo with a few retries for timeouts and quota hiccups."""
    for attempt in range(RETRIES):
        try:
            return thing.getInfo()
        except ee.EEException:
            if attempt == RETRIES - 1:
                raise
            time.sleep(5 * 2**attempt)


def _monthly_median(ee, collection, bands: list[str], prefix: str, tag: str, start: str, end: str):
    """Median of one month's images; a month with no images gives a fully masked image with the same bands."""
    names = [f"{prefix}_{band}_{tag}" for band in bands]
    empty = ee.Image.constant([0] * len(bands)).toFloat().rename(bands).updateMask(ee.Image.constant(0))
    month = collection.filterDate(start, end).select(bands)
    return ee.Image(ee.Algorithms.If(month.size().gt(0), month.median(), empty)).rename(names)


def _s2_collection(ee, region, start: str, end: str):
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate(start, end)
    cloud = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filterBounds(region)
        .filterDate(start, end)
    )

    def prepare(image):
        refl = image.select(S2_BANDS, S2_NAMES).divide(10000)
        nir, red, blue, green = (refl.select(band) for band in ("b08", "b04", "b02", "b03"))
        ndvi = nir.subtract(red).divide(nir.add(red)).rename("ndvi")
        evi = (
            nir.subtract(red)
            .multiply(2.5)
            .divide(nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1))
            .rename("evi")
        )
        ndwi = green.subtract(nir).divide(green.add(nir)).rename("ndwi")
        clear = image.select("cs_cdf").gte(CLOUD_SCORE_MIN)
        return refl.addBands([ndvi, evi, ndwi]).updateMask(clear).copyProperties(image, ["system:time_start"])

    return s2.linkCollection(cloud, ["cs_cdf"]).map(prepare)


def _s1_collection(ee, region, start: str, end: str, orbit: str):
    radar = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .filter(ee.Filter.eq("orbitProperties_pass", orbit))
    )

    def prepare(image):
        vv, vh = image.select("VV"), image.select("VH")
        return (
            ee.Image.cat([vv, vh, vh.subtract(vv)])
            .rename(S1_NAMES)
            .copyProperties(image, ["system:time_start"])
        )

    return radar.map(prepare)


def choose_orbit(ee, region, season: str) -> str:
    """The radar orbit direction with more images over the region (keeps the series consistent)."""
    start, end = SEASON_WINDOWS[season]
    counts = _fetch(
        ee,
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate(start, pd.Timestamp(end).strftime("%Y-%m-%d"))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .aggregate_histogram("orbitProperties_pass"),
    )
    return max(counts, key=counts.get) if counts else "DESCENDING"


def _stack(ee, region, season: str, orbit: str):
    window_start, window_end = SEASON_WINDOWS[season]
    window_end = (pd.Timestamp(window_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    s2 = _s2_collection(ee, region, window_start, window_end)
    s1 = _s1_collection(ee, region, window_start, window_end, orbit)
    bands = []
    for band in S2_NAMES + S2_INDICES:
        bands += [
            _monthly_median(ee, s2, [band], "s2", tag, start, end).rename(f"s2_{band}_{tag}")
            for tag, start, end in month_windows(season)
        ]
    for band in S1_NAMES:
        bands += [
            _monthly_median(ee, s1, [band], "s1", tag, start, end).rename(f"s1_{band}_{tag}")
            for tag, start, end in month_windows(season)
        ]
    season_ndvi = s2.select("ndvi").median().rename(HETEROGENEITY)
    return ee.Image.cat(bands), season_ndvi


def extract_chunk(ee, points: pd.DataFrame, season: str, orbit: str) -> pd.DataFrame:
    """One feature row per point (columns: point_id plus feature_names(season))."""
    circles = ee.FeatureCollection(
        [
            ee.Feature(ee.Geometry.Point([float(lon), float(lat)]).buffer(BUFFER_M), {"point_id": pid})
            for pid, lat, lon in zip(points.point_id, points.lat, points.lon, strict=True)
        ]
    )
    region = circles.geometry().bounds()
    stack, season_ndvi = _stack(ee, region, season, orbit)
    medians = _fetch(
        ee,
        stack.reduceRegions(
            collection=circles, reducer=ee.Reducer.median(), scale=PIXEL_SCALE_M, tileScale=4
        ),
    )
    spread = _fetch(
        ee,
        season_ndvi.reduceRegions(
            collection=circles, reducer=ee.Reducer.stdDev(), scale=PIXEL_SCALE_M, tileScale=4
        ),
    )
    table = pd.DataFrame([f["properties"] for f in medians["features"]])
    std = pd.DataFrame([f["properties"] for f in spread["features"]])
    std_by_point = std.set_index("point_id")["stdDev"] if "stdDev" in std else pd.Series(dtype=float)
    table[HETEROGENEITY] = table.point_id.map(std_by_point)
    return table.reindex(columns=["point_id", *feature_names(season)])


def extract_district(ee, points: pd.DataFrame, season: str, chunk_size: int) -> pd.DataFrame:
    """Features for every point of one district and season (all points share one radar orbit direction)."""
    box = ee.Geometry.Rectangle(
        [points.lon.min() - 0.01, points.lat.min() - 0.01, points.lon.max() + 0.01, points.lat.max() + 0.01]
    )
    orbit = choose_orbit(ee, box, season)
    parts = [extract_chunk(ee, chunk, season, orbit) for chunk in chunks(points, chunk_size)]
    table = pd.concat(parts, ignore_index=True)
    table.insert(1, "s1_orbit", orbit)
    return table


# ---------------------------------------------------------------- single-date features (RQ2)
#
# For each point, the value of the clear Sentinel-2 observation nearest to its survey date (chosen per pixel
# with qualityMosaic on closeness in days), and the nearest Sentinel-1 image in the district orbit direction.
# `*_sd_days` (days between image and survey) and `s2_nclear_*` (clear S2 observations per month) are
# metadata: they describe data availability and are never model inputs.

SD_SUFFIX = "sd"


def single_date_feature_names() -> list[str]:
    """Model-input columns from the single-date extraction."""
    return [f"s2_{band}_{SD_SUFFIX}" for band in S2_NAMES + S2_INDICES] + [
        f"s1_{band}_{SD_SUFFIX}" for band in S1_NAMES
    ]


def single_date_metadata_names(season: str) -> list[str]:
    tags = [tag for tag, _, _ in month_windows(season)]
    return ["s2_sd_days", "s1_sd_days", *[f"s2_nclear_{tag}" for tag in tags]]


def single_date_settings() -> dict:
    from crop.config import SD_S1_WINDOW_DAYS, SD_S2_WINDOW_DAYS

    return {
        **extraction_settings(),
        "single_date": "nearest clear S2 pixel (qualityMosaic, -days) and nearest S1 image to survey date",
        "s2_window_days": SD_S2_WINDOW_DAYS,
        "s1_window_days": SD_S1_WINDOW_DAYS,
        "s1_orbit": "same orbit direction as the monthly features of the district and season",
    }


def _nearest(ee, collection, bands: list[str], names: list[str], survey_ms, days_name: str):
    """Per pixel, the unmasked observation closest in time to survey_ms; masked image if none."""

    def closeness(image):
        days = ee.Number(image.get("system:time_start")).subtract(survey_ms).abs().divide(86_400_000)
        mask = image.select(bands[0]).mask()
        day_band = ee.Image.constant(days).toFloat().rename(days_name).updateMask(mask)
        return image.select(bands).addBands([day_band, day_band.multiply(-1).rename("closeness")])

    empty = (
        ee.Image.constant([0] * (len(bands) + 1))
        .toFloat()
        .rename([*names, days_name])
        .updateMask(ee.Image.constant(0))
    )
    mosaic = (
        collection.map(closeness).qualityMosaic("closeness").select([*bands, days_name], [*names, days_name])
    )
    return ee.Image(ee.Algorithms.If(collection.size().gt(0), mosaic, empty))


def _single_date_stack(ee, region, season: str, orbit: str, survey_date: str):
    from crop.config import SD_S1_WINDOW_DAYS, SD_S2_WINDOW_DAYS

    day = pd.Timestamp(survey_date)
    survey_ms = ee.Number(int(day.tz_localize("UTC").timestamp() * 1000))

    def window(days: int) -> tuple[str, str]:
        return (
            (day - pd.Timedelta(days=days)).strftime("%Y-%m-%d"),
            (day + pd.Timedelta(days=days + 1)).strftime("%Y-%m-%d"),
        )

    s2_bands = S2_NAMES + S2_INDICES
    s2 = _s2_collection(ee, region, *window(SD_S2_WINDOW_DAYS))
    s1 = _s1_collection(ee, region, *window(SD_S1_WINDOW_DAYS), orbit)
    s2_near = _nearest(ee, s2, s2_bands, [f"s2_{b}_{SD_SUFFIX}" for b in s2_bands], survey_ms, "s2_sd_days")
    s1_near = _nearest(ee, s1, S1_NAMES, [f"s1_{b}_{SD_SUFFIX}" for b in S1_NAMES], survey_ms, "s1_sd_days")

    window_start, window_end = SEASON_WINDOWS[season]
    window_end = (pd.Timestamp(window_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    season_s2 = _s2_collection(ee, region, window_start, window_end).select("ndvi")
    counts = [
        season_s2.filterDate(start, end).count().unmask(0).rename(f"s2_nclear_{tag}")
        for tag, start, end in month_windows(season)
    ]
    return ee.Image.cat([s2_near, s1_near, *counts])


def extract_single_date_chunk(ee, points: pd.DataFrame, season: str, orbit: str, survey_date) -> pd.DataFrame:
    """Single-date rows for points that share one survey date (point_id, features, metadata)."""
    circles = ee.FeatureCollection(
        [
            ee.Feature(ee.Geometry.Point([float(lon), float(lat)]).buffer(BUFFER_M), {"point_id": pid})
            for pid, lat, lon in zip(points.point_id, points.lat, points.lon, strict=True)
        ]
    )
    stack = _single_date_stack(ee, circles.geometry().bounds(), season, orbit, str(survey_date))
    result = _fetch(
        ee,
        stack.reduceRegions(
            collection=circles, reducer=ee.Reducer.median(), scale=PIXEL_SCALE_M, tileScale=4
        ),
    )
    table = pd.DataFrame([f["properties"] for f in result["features"]])
    columns = ["point_id", *single_date_feature_names(), *single_date_metadata_names(season)]
    return table.reindex(columns=columns)


def extract_single_date_district(
    ee, points: pd.DataFrame, season: str, chunk_size: int, orbit: str | None = None
) -> pd.DataFrame:
    """Single-date features for one district and season, grouped by survey date."""
    if orbit is None:
        box = ee.Geometry.Rectangle(
            [
                points.lon.min() - 0.01,
                points.lat.min() - 0.01,
                points.lon.max() + 0.01,
                points.lat.max() + 0.01,
            ]
        )
        orbit = choose_orbit(ee, box, season)
    parts = [
        extract_single_date_chunk(ee, chunk, season, orbit, survey_date)
        for survey_date, group in points.groupby("survey_date")
        for chunk in chunks(group, chunk_size)
    ]
    table = pd.concat(parts, ignore_index=True)
    table.insert(1, "s1_orbit", orbit)
    return table
