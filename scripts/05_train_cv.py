"""Cross-validate models per season: district-grouped (headline) and random (leakage comparison).

Reads data/processed/{season}.parquet (dev_{season}.parquet with --dev), writes the folds next to it and
the metrics to results/cv/. Inputs are all monthly features plus season statistics (fused, season series).
"""

import argparse
import json
from datetime import datetime

import pandas as pd

from crop.config import LABELS, MIN_CLASS_POINTS, N_FOLDS, PROCESSED, RESULTS, SEED
from crop.cv import SCHEMES, make_folds
from crop.experiment import run_scheme
from crop.models import BOOSTERS, MODELS
from crop.temporal import model_input_names

SEASONS = ["Rabi", "Kharif"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dev", action="store_true", help="use the 20k development sample")
    parser.add_argument("--season", choices=SEASONS, action="append", help="default: both")
    parser.add_argument("--models", default="baseline,rf", help=f"comma list from {sorted(MODELS)}")
    parser.add_argument("--district-only", action="store_true", help="run only district-grouped CV")
    parser.add_argument("--smote-target", type=int, help="SMOTE classes below this size up to it (boosters)")
    parser.add_argument(
        "--weighting", choices=["balanced", "sqrt", "none"], default="balanced", help="booster sample weights"
    )
    args = parser.parse_args()

    prefix = "dev_" if args.dev else ""
    out = RESULTS / "cv"
    names = args.models.split(",")
    if set(names) - MODELS.keys():
        parser.error(f"choose models from {sorted(MODELS)}")
    schemes = ["district"] if args.district_only else SCHEMES
    if args.district_only or set(names).intersection(BOOSTERS):
        out /= "_".join(schemes + names)
        if args.smote_target or args.weighting != "balanced":
            out = out.with_name(f"{out.name}_smote{args.smote_target or 0}_{args.weighting}")
    out.mkdir(parents=True, exist_ok=True)
    full_counts = pd.read_parquet(LABELS, columns=["season"]).season.value_counts()

    for season in args.season or SEASONS:
        table = pd.read_parquet(PROCESSED / f"{prefix}{season}.parquet")
        table = table[table.orbit_pass.notna()].reset_index(drop=True)  # points with features
        columns = model_input_names(season)

        folds = make_folds(table)
        fold_path = PROCESSED / f"{prefix}folds_{season}.parquet"
        if fold_path.exists() and set(names).intersection(BOOSTERS):
            pd.testing.assert_frame_equal(folds, pd.read_parquet(fold_path))
        else:
            folds.to_parquet(fold_path, index=False)

        rows, classes, confusions = [], [], {}
        for scheme in schemes:
            for name in names:
                print(f"{season} | {scheme} folds | {name}", flush=True)
                result = run_scheme(
                    table,
                    columns,
                    folds[f"{scheme}_fold"].to_numpy(),
                    MODELS[name],
                    MIN_CLASS_POINTS,
                    int(full_counts[season]),
                    balanced_boosting=name in BOOSTERS,
                    smote_target=args.smote_target,
                    weighting=args.weighting,
                )
                key = dict(season=season, scheme=scheme, model=name)
                rows.append(result["folds"].assign(**key))
                classes.append(result["classes"].assign(**key))
                confusions[f"{scheme}_{name}"] = result["confusion"]

        metrics = pd.concat(rows, ignore_index=True)
        metrics.to_csv(out / f"{prefix}{season}_folds.csv", index=False)
        pd.concat(classes, ignore_index=True).to_csv(out / f"{prefix}{season}_per_class.csv", index=False)
        for key, matrix in confusions.items():
            matrix.to_csv(out / f"{prefix}{season}_confusion_{key}.csv")
        summary = (
            metrics.groupby(["scheme", "model"])[["macro_f1", "kappa", "accuracy"]]
            .agg(["mean", "std"])
            .round(3)
        )
        summary.to_csv(out / f"{prefix}{season}_summary.csv")
        config = dict(
            season=season,
            dev=args.dev,
            n_points=len(table),
            n_districts=int(table.district.nunique()),
            n_folds=N_FOLDS,
            seed=SEED,
            min_class_points=MIN_CLASS_POINTS,
            n_features=len(columns),
            models=names,
            schemes=schemes,
            run_at=datetime.now().isoformat(timespec="seconds"),
        )
        if set(names).intersection(BOOSTERS):
            config["boosting_weights"] = f"{args.weighting} per training fold after label merging"
            config["smote_target"] = args.smote_target
            config["boosting_params"] = {
                name: {k: v for k, v in MODELS[name]().get_params().items() if pd.notna(v)}
                for name in names
                if name in BOOSTERS
            }
        (out / f"{prefix}{season}_config.json").write_text(json.dumps(config, indent=2))
        print(f"\n{season} summary (mean, std over folds)\n{summary.to_string()}\n")


if __name__ == "__main__":
    main()
