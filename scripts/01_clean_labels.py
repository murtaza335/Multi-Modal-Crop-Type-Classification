"""Raw survey -> labels.parquet, labels_excluded.parquet, dev_sample.parquet in data/interim."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from crop.cleaning import build_labels, load_label_map, stratified_sample
from crop.config import DEV_SAMPLE, LABELS, LABELS_EXCLUDED, MIN_CLASS_POINTS, RAW_SURVEY

COLUMNS = ["ID", "Season", "Province", "District", "Latitude", "Longitude", "Land", "Description", "Stage"]


def write_parquet(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temp_path = Path(directory) / path.name
        table.to_parquet(temp_path, index=False)
        temp_path.replace(path)
    print(f"Wrote {len(table):,} rows to {path}")


def main() -> None:
    survey = pd.read_excel(
        RAW_SURVEY, usecols=COLUMNS, dtype={"ID": "string"}, keep_default_na=False, na_values=[""]
    )
    everything = build_labels(survey, load_label_map())
    usable = everything[everything.usable].drop(columns=["usable", "exclude_reason"])
    excluded = everything[~everything.usable].drop(columns=["usable"])

    write_parquet(usable.reset_index(drop=True), LABELS)
    write_parquet(excluded.reset_index(drop=True), LABELS_EXCLUDED)
    write_parquet(stratified_sample(usable).reset_index(drop=True), DEV_SAMPLE)

    print("\nRows set aside, by reason and season:")
    print(pd.crosstab(excluded.exclude_reason, excluded.season, margins=True))
    print("\nUsable rows by land class and season:")
    print(pd.crosstab(usable.land_class, usable.season, margins=True))
    crops = usable[usable.land_class == "cropland"]
    for season, group in crops.groupby("season"):
        sizes = group.crop.value_counts()
        print(
            f"\n{season}: crops with at least {MIN_CLASS_POINTS} rows (info only; cut is made inside folds)"
        )
        print(sizes[sizes >= MIN_CLASS_POINTS].to_string())


if __name__ == "__main__":
    main()
