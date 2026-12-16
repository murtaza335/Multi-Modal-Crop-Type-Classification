import pandas as pd

from crop.cleaning import clean_survey_text


def test_clean_survey_text_trims_whitespace_and_preserves_missing_values() -> None:
    raw = pd.DataFrame(
        {
            "Description": ["  Maize (Corn)\t", "Barseem"],
            "Stage": ["Peak Growth ", None],
        }
    )
    expected = pd.DataFrame(
        {"description": ["Maize (Corn)", "Barseem"], "stage_raw": ["Peak Growth", None]},
        dtype="string",
    )

    pd.testing.assert_frame_equal(clean_survey_text(raw), expected)
