from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from crop.config import RAW_SURVEY, SURVEY_TIMESTAMP_IDS


def main() -> None:
    survey = pd.read_excel(
        RAW_SURVEY,
        usecols=[
            "ID",
            "Season",
            "Province",
            "District",
            "Latitude",
            "Longitude",
            "Land",
            "Description",
            "Stage",
        ],
        dtype={"ID": "string"},
    )
    timestamp_ids = (
        survey["ID"].str.strip().str.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+", na=False)
    )
    review = survey.loc[timestamp_ids].copy()
    review.columns = review.columns.str.lower()
    review.insert(0, "excel_row", review.index + 2)

    SURVEY_TIMESTAMP_IDS.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=SURVEY_TIMESTAMP_IDS.parent) as directory:
        temp_path = Path(directory) / SURVEY_TIMESTAMP_IDS.name
        review.to_parquet(temp_path, index=False)
        temp_path.replace(SURVEY_TIMESTAMP_IDS)

    print(f"Wrote {len(review):,} rows to {SURVEY_TIMESTAMP_IDS}")


if __name__ == "__main__":
    main()
