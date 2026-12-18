"""Labels + Earth Engine features -> data/processed/{season}.parquet (or dev_{season}.parquet with --dev).

Run after scripts/01_clean_labels.py and scripts/03_extract_features.py --input full.
Features always come from data/features/full; --dev keeps only the points in the 20k development sample.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from crop.config import DEV_SAMPLE, LABELS, PROCESSED, RESULTS
from crop.dataset import build_season_table, load_features, missing_by_month, without_features
from crop.temporal import add_band_stats

SEASONS = ["Rabi", "Kharif"]


def write_parquet(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temp_path = Path(directory) / path.name
        table.to_parquet(temp_path, index=False)
        temp_path.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dev", action="store_true", help="only the 20k development sample")
    args = parser.parse_args()

    labels = pd.read_parquet(DEV_SAMPLE if args.dev else LABELS)
    prefix = "dev_" if args.dev else ""
    for season in SEASONS:
        features = load_features("full", season)
        table = build_season_table(labels, features, season)
        missing_rows = without_features(table)
        write_parquet(add_band_stats(table, season), PROCESSED / f"{prefix}{season}.parquet")
        report = missing_by_month(table, season)
        RESULTS.mkdir(exist_ok=True)
        report.to_csv(RESULTS / f"{prefix}feature_missing_{season}.csv", index=False)

        print(f"\n{season}: {len(table):,} labelled points, {len(table) - len(missing_rows):,} with features")
        if len(missing_rows):
            print(f"  {len(missing_rows):,} points have no feature row; districts affected:")
            print(missing_rows.district.value_counts().head(10).to_string())
        print(report.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
