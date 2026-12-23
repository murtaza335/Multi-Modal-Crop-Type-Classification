"""The comparisons behind each research question, fixed in advance (DECISIONS 2026-12-23).

Each comparison names run A and run B (delta = A - B, so a positive delta supports the hypothesis), or two
such pairs for a difference of differences. `primary` comparisons are Holm-corrected together.
"""

from dataclasses import dataclass

SEASONS = ("Rabi", "Kharif")


def run(
    season: str, model: str, sensors: str = "fused", temporal: str = "series", scheme: str = "district"
) -> str:
    return f"{season}_{model}_{sensors}_{temporal}_{scheme}"


@dataclass(frozen=True)
class Comparison:
    hypothesis: str
    season: str  # Rabi | Kharif | both (difference of differences)
    a: str
    b: str
    primary: bool
    description: str
    a2: str | None = None  # second pair for a difference of differences: (a - b) - (a2 - b2)
    b2: str | None = None


def comparisons() -> list[Comparison]:
    out: list[Comparison] = []
    lgb = "lightgbm"
    for s in SEASONS:
        out += [
            Comparison("H1a", s, run(s, lgb), run(s, lgb, "s2"), True, "fused vs S2, season series"),
            Comparison(
                "H2", s, run(s, lgb), run(s, lgb, temporal="single"), True, "series vs single date, fused"
            ),
            Comparison("H3", s, run(s, lgb, scheme="random"), run(s, lgb), True, "random vs district CV"),
            Comparison("H4a", s, run(s, "lightgbm-tuned"), run(s, "rf-tuned"), True, "tuned LightGBM vs RF"),
            # secondary
            Comparison("H1a-rf", s, run(s, "rf"), run(s, "rf", "s2"), False, "fused vs S2, Random Forest"),
            Comparison("H1a-s1", s, run(s, lgb), run(s, lgb, "s1"), False, "fused vs S1 alone"),
            Comparison(
                "H1a-single",
                s,
                run(s, lgb, temporal="single"),
                run(s, lgb, "s2", "single"),
                False,
                "fused vs S2, single date",
            ),
            Comparison(
                "H1a-month",
                s,
                run(s, lgb, temporal="month"),
                run(s, lgb, "s2", "month"),
                False,
                "fused vs S2, survey-month composite",
            ),
            Comparison(
                "H1c",
                s,
                run(s, lgb, temporal="single"),
                run(s, lgb, "s2", "single"),
                False,
                "fusion gain at single date minus fusion gain with series",
                a2=run(s, lgb),
                b2=run(s, lgb, "s2"),
            ),
            Comparison(
                "H2-s2", s, run(s, lgb, "s2"), run(s, lgb, "s2", "single"), False, "series vs single, S2"
            ),
            Comparison(
                "H2-month",
                s,
                run(s, lgb),
                run(s, lgb, temporal="month"),
                False,
                "series vs survey-month composite, fused",
            ),
            Comparison(
                "H2-month-single",
                s,
                run(s, lgb, temporal="month"),
                run(s, lgb, temporal="single"),
                False,
                "survey-month composite vs single date, fused",
            ),
            Comparison(
                "H2-rf", s, run(s, "rf"), run(s, "rf", temporal="single"), False, "series vs single, RF"
            ),
            Comparison(
                "H3-rf", s, run(s, "rf", scheme="random"), run(s, "rf"), False, "random vs district, RF"
            ),
            Comparison(
                "H3-s2",
                s,
                run(s, lgb, "s2", scheme="random"),
                run(s, lgb, "s2"),
                False,
                "random vs district, S2",
            ),
            Comparison(
                "H3-province",
                s,
                run(s, lgb),
                run(s, lgb, scheme="province"),
                False,
                "district CV vs leave-one-province-out",
            ),
            Comparison("H4-untuned", s, run(s, lgb), run(s, "rf"), False, "untuned LightGBM vs RF"),
            Comparison(
                "H4-xgb", s, run(s, "xgboost-tuned"), run(s, "rf-tuned"), False, "tuned XGBoost vs RF"
            ),
            Comparison(
                "H4-cat", s, run(s, "catboost-tuned"), run(s, "rf-tuned"), False, "tuned CatBoost vs RF"
            ),
            Comparison(
                "H4-tuning", s, run(s, "lightgbm-tuned"), run(s, lgb), False, "tuned vs untuned LightGBM"
            ),
        ]
    out.append(
        Comparison(
            "H1b",
            "both",
            run("Kharif", lgb),
            run("Kharif", lgb, "s2"),
            True,
            "fusion gain in Kharif minus fusion gain in Rabi",
            a2=run("Rabi", lgb),
            b2=run("Rabi", lgb, "s2"),
        )
    )
    return out
