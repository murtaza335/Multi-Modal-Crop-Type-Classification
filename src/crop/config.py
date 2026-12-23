"""Project-wide paths and constants. Import from here instead of hard-coding."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW_SURVEY = DATA / "raw" / "survey_2022_23.xlsx"
INTERIM = DATA / "interim"
SURVEY_TEXT = INTERIM / "survey_text.parquet"
SURVEY_TIMESTAMP_IDS = INTERIM / "survey_timestamp_ids.parquet"
LABEL_MAP = ROOT / "src" / "crop" / "label_map.csv"
LABELS = INTERIM / "labels.parquet"
LABELS_EXCLUDED = INTERIM / "labels_excluded.parquet"
DEV_SAMPLE = INTERIM / "dev_sample.parquet"
FEATURES = DATA / "features"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

SEED = 42
N_FOLDS = 5
DEV_SAMPLE_SIZE = 20_000
MIN_CLASS_POINTS = 300  # classes below this (per season) merge into "other"

# Rough bounding box around Pakistan (lat_min, lat_max, lon_min, lon_max); a first sanity screen only.
PAKISTAN_BBOX = (23.0, 37.5, 60.5, 78.0)

# Feature windows follow the label's season (inclusive month ranges).
SEASON_WINDOWS = {
    "Rabi": ("2022-11-01", "2023-04-30"),
    "Kharif": ("2023-05-01", "2023-10-31"),
}

# Earth Engine feature extraction (changing any of these means re-extracting everything).
BUFFER_M = 20  # radius of the circle around each point; its median is the feature value
CLOUD_SCORE_MIN = 0.6  # keep Sentinel-2 pixels with Cloud Score+ cs_cdf at or above this
EE_CHUNK_POINTS = 300  # points sent to Earth Engine per request

# Single-date features (RQ2): nearest observation to each point's survey date, inside these windows.
SD_S2_WINDOW_DAYS = 15  # nearest clear Sentinel-2 pixel within +-15 days
SD_S1_WINDOW_DAYS = 6  # nearest Sentinel-1 image within +-6 days (12-day revisit)
