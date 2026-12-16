"""Project-wide paths and constants. Import from here instead of hard-coding."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW_SURVEY = DATA / "raw" / "survey_2022_23.xlsx"
INTERIM = DATA / "interim"
SURVEY_TEXT = INTERIM / "survey_text.parquet"
FEATURES = DATA / "features"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

SEED = 42
N_FOLDS = 5
DEV_SAMPLE_SIZE = 20_000
MIN_CLASS_POINTS = 300  # classes below this (per season) merge into "other"

# Feature windows follow the label's season (inclusive month ranges).
SEASON_WINDOWS = {
    "Rabi": ("2022-11-01", "2023-04-30"),
    "Kharif": ("2023-05-01", "2023-10-31"),
}
