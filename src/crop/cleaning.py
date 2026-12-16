import pandas as pd


def clean_survey_text(survey: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "description": survey["Description"].astype("string").str.strip(),
            "stage_raw": survey["Stage"].astype("string").str.strip(),
        }
    )
