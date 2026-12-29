"""Paired comparisons of research-question runs -> results/rq/hypotheses.csv (or one pair on screen).

Examples:
  uv run python scripts/06_compare.py                     # every comparison, Holm on the primary family
  uv run python scripts/06_compare.py --dev               # same on the development-sample runs
  uv run python scripts/06_compare.py --pair Rabi_lightgbm_fused_series_district Rabi_rf_fused_series_district
Comparisons whose runs do not exist yet are listed as `pending`.
"""

import argparse
import json

import pandas as pd

from crop.compare import difference_of_differences, holm, paired, verdict
from crop.hypotheses import comparisons
from crop.runs import RQ_RESULTS, load_predictions


def available(run_id: str, dev: bool) -> bool:
    return (RQ_RESULTS / ("dev" if dev else "") / "runs" / run_id / "predictions.parquet").exists()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--pair", nargs=2, metavar=("A", "B"))
    args = parser.parse_args()

    if args.pair:
        a, b = (load_predictions(run, args.dev) for run in args.pair)
        print(json.dumps(paired(a, b), indent=2))
        return

    rows = []
    for c in comparisons():
        needed = [r for r in (c.a, c.b, c.a2, c.b2) if r]
        row = {
            "hypothesis": c.hypothesis,
            "season": c.season,
            "primary": c.primary,
            "description": c.description,
            "a": c.a,
            "b": c.b,
            "a2": c.a2,
            "b2": c.b2,
        }
        missing = [r for r in needed if not available(r, args.dev)]
        if missing:
            rows.append(row | {"status": "pending", "missing": ";".join(missing)})
            continue
        load = lambda r: load_predictions(r, args.dev)  # noqa: E731
        if c.a2:
            result = difference_of_differences((load(c.a), load(c.b)), (load(c.a2), load(c.b2)))
        else:
            result = paired(load(c.a), load(c.b))
            result["fold_deltas"] = " ".join(f"{d:+.3f}" for d in result.get("fold_deltas", []))
        rows.append(row | {"status": "done"} | result)
        print(
            f"{c.hypothesis:16} {c.season:6} delta macro-F1 {result['macro_f1_delta']:+.4f} "
            f"[{result['macro_f1_ci_low']:+.4f}, {result['macro_f1_ci_high']:+.4f}]",
            flush=True,
        )

    table = pd.DataFrame(rows)
    done_primary = (table.status == "done") & table.primary
    table["p_holm"] = pd.NA
    if done_primary.any():
        table.loc[done_primary, "p_holm"] = holm(table.loc[done_primary, "macro_f1_p"].astype(float))
    table["verdict"] = [
        verdict(r.macro_f1_delta, r.p_holm if r.primary else r.macro_f1_p)
        if r.status == "done"
        else "pending"
        for r in table.itertuples()
    ]
    out = RQ_RESULTS / ("dev" if args.dev else "") / "hypotheses.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\n{int((table.status == 'done').sum())} of {len(table)} comparisons done -> {out}")


if __name__ == "__main__":
    main()
