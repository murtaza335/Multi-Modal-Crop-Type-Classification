"""Run every research-question run listed in results/rq/matrix.csv that is not finished yet (both seasons).

Examples:
  uv run python scripts/run_matrix.py --dev                     # whole matrix on the 20k sample (smoke test)
  uv run python scripts/run_matrix.py --only R1,R2,R3           # chosen rows, full data
  uv run python scripts/run_matrix.py --rq 1 --season Kharif    # one research question, one season
  uv run python scripts/run_matrix.py --tuned --only R25,R26 --tune-fraction 0.25 --device cuda  # GPU
Tuned rows run only with --tuned. A run is skipped when its predictions exist and were made with the
current label map; failures are logged to results/rq/failures.log and the next run starts.
"""

import argparse
import traceback
from datetime import datetime

import pandas as pd

from crop.runs import RQ_RESULTS, RunSpec, execute, is_complete, load_table

SEASONS = ["Rabi", "Kharif"]


def read_matrix() -> pd.DataFrame:
    return pd.read_csv(RQ_RESULTS / "matrix.csv", dtype={"rq": str}).fillna({"note": ""})


def specs_for(row, season: str, args) -> RunSpec:
    return RunSpec(
        season=season,
        model=row.model,
        sensors=row.sensors,
        temporal=row.temporal,
        scheme=row.scheme,
        tuned=bool(row.tuned),
        n_configs=args.n_configs,
        tune_fraction=args.tune_fraction,
        device=args.device,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dev", action="store_true", help="use the 20k development sample")
    parser.add_argument("--only", help="comma list of matrix ids")
    parser.add_argument("--rq", help="comma list of research questions (1-4)")
    parser.add_argument("--season", choices=SEASONS, action="append")
    parser.add_argument("--tuned", action="store_true", help="include the nested-tuning rows")
    parser.add_argument("--n-configs", type=int, default=12, help="random-search budget per outer fold")
    parser.add_argument(
        "--tune-fraction", type=float, default=1.0, help="share of outer training rows to tune on"
    )
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cpu", help="cuda: XGBoost and CatBoost on the GPU"
    )
    parser.add_argument("--force", action="store_true", help="redo finished runs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    matrix = read_matrix()
    if args.only:
        matrix = matrix[matrix.id.isin(args.only.split(","))]
    if args.rq:
        matrix = matrix[matrix.rq.isin(args.rq.split(","))]
    if not args.tuned:
        matrix = matrix[matrix.tuned == 0]

    cache: dict = {}
    for season in args.season or SEASONS:
        for row in matrix.itertuples():
            spec = specs_for(row, season, args)
            if is_complete(spec, args.dev) and not args.force:
                print(f"skip {row.id:6} {spec.run_id} (done)")
                continue
            print(f"run  {row.id:6} {spec.run_id}", flush=True)
            if args.dry_run:
                continue
            try:
                key = (season, spec.temporal)
                if key not in cache:
                    cache.clear()  # keep one table in memory
                    cache[key] = load_table(season, args.dev, spec.temporal)
                out = execute(spec, args.dev, cache[key])
                print(f"done {row.id:6} -> {out.relative_to(RQ_RESULTS)}", flush=True)
            except Exception as error:  # keep going; log and retry later
                with open(RQ_RESULTS / "failures.log", "a") as log:
                    log.write(f"{datetime.now():%Y-%m-%d %H:%M} {spec.run_id} dev={args.dev}: {error!r}\n")
                    log.write(traceback.format_exc() + "\n")
                print(f"FAIL {row.id:6} {spec.run_id}: {error!r}", flush=True)


if __name__ == "__main__":
    main()
