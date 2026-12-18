"""Monthly S1/S2 features per point -> data/features/{dev|full}/{season}/{district}.csv

Needs the EE_PROJECT environment variable and `earthengine authenticate`.
Examples:
  uv run python scripts/03_extract_features.py --max-districts 1          # quick test on the dev sample
  uv run python scripts/03_extract_features.py                            # whole dev sample
  uv run python scripts/03_extract_features.py --input full               # all usable points
  uv run python scripts/03_extract_features.py --input full --shard 0/4   # one of 4 parallel workers
Existing district files are skipped, so an interrupted run can simply be started again.
"""

import argparse
import json
import traceback
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from crop.config import DEV_SAMPLE, EE_CHUNK_POINTS, FEATURES, LABELS
from crop.gee_features import extract_district, extraction_settings, init_ee, output_path


def write_csv(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temp_path = Path(directory) / path.name
        table.to_csv(temp_path, index=False)
        temp_path.replace(path)


def check_settings(folder: Path, force: bool) -> None:
    """Refuse to mix files made with different settings."""
    settings_file = folder / "extraction_settings.json"
    current = json.loads(json.dumps(extraction_settings()))
    if settings_file.exists() and json.loads(settings_file.read_text()) != current and not force:
        raise SystemExit(
            f"{settings_file} differs from the current settings. Re-run with --force to redo all."
        )
    folder.mkdir(parents=True, exist_ok=True)
    if not settings_file.exists():
        settings_file.write_text(json.dumps(current, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", choices=["dev", "full"], default="dev")
    parser.add_argument("--season", choices=["Rabi", "Kharif"])
    parser.add_argument("--district", action="append", help="only this district (repeatable)")
    parser.add_argument("--max-districts", type=int, help="stop after this many district files")
    parser.add_argument("--chunk-size", type=int, default=EE_CHUNK_POINTS)
    parser.add_argument("--force", action="store_true", help="redo files that already exist")
    parser.add_argument(
        "--shard", default="0/1", help="K/N: this worker takes every N-th district file (K from 0)"
    )
    args = parser.parse_args()
    shard, shards = (int(part) for part in args.shard.split("/"))

    points = pd.read_parquet(DEV_SAMPLE if args.input == "dev" else LABELS)
    if args.season:
        points = points[points.season == args.season]
    if args.district:
        points = points[points.district.isin(args.district)]
    folder = FEATURES / args.input
    check_settings(folder, args.force)
    ee = init_ee()

    done = failed = skipped = 0
    # Largest districts first, dealt out round-robin so every worker gets a similar load.
    groups = sorted(points.groupby(["season", "district"]), key=lambda item: (-len(item[1]), item[0]))
    for (season, district), group in groups[shard::shards]:
        path = output_path(args.input, season, district)
        if path.exists() and not args.force:
            skipped += 1
            continue
        if args.max_districts and done >= args.max_districts:
            break
        try:
            table = extract_district(ee, group, season, args.chunk_size)
            write_csv(table, path)
            done += 1
            print(f"{season:7} {district:25} {len(table):6,} points -> {path.relative_to(FEATURES)}")
        except Exception as error:  # keep going; the failure is logged and the district can be retried
            failed += 1
            with open(folder / "failures.log", "a") as log:
                log.write(f"{datetime.now():%Y-%m-%d %H:%M} {season} {district}: {error!r}\n")
                log.write(traceback.format_exc() + "\n")
            print(f"{season:7} {district:25} FAILED: {error!r}")
    print(f"\nDone {done}, skipped (already exist) {skipped}, failed {failed}.")


if __name__ == "__main__":
    main()
