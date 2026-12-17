from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from crop.cleaning import clean_survey_text
from crop.config import RAW_SURVEY, SURVEY_TEXT


def main() -> None:
    survey = pd.read_excel(
        RAW_SURVEY,
        usecols=["Description", "Stage"],
        dtype="string",
        keep_default_na=False,
        na_values=[""],
    )
    cleaned = clean_survey_text(survey)

    SURVEY_TEXT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=SURVEY_TEXT.parent) as directory:
        temp_path = Path(directory) / SURVEY_TEXT.name
        cleaned.to_parquet(temp_path, index=False)
        temp_path.replace(SURVEY_TEXT)

    print(f"Wrote {len(cleaned):,} rows to {SURVEY_TEXT}")


if __name__ == "__main__":
    main()
