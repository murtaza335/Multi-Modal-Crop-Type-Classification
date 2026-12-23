"""SHAP explanations of the season model on held-out districts -> results/rq/shap/ (RQ4, also RQ1 evidence).

For each district fold the model is refitted on the training districts with the settings that run used in
that fold (tuned LightGBM by default; the fixed reference LightGBM if no tuned run exists yet), then
explained with TreeExplainer on held-out rows only: every held-out maize, sugarcane and rice point plus a
class-stratified sample of up to 3,000 others. SHAP describes what the model relies on; it does not show
what causes crops to differ.

Outputs per season:
  {season}_importance.csv   mean |SHAP| per feature and class (feature, sensor, band, period, class, value)
  {season}_contrast.csv     maize-vs-sugarcane contrast: mean |SHAP_sugarcane - SHAP_maize| per feature
  {season}_values.parquet   SHAP of the maize/sugarcane outputs + feature values for the explained rows
                            (git-ignored; for dependence plots)
  {season}_meta.json        which run and settings were explained
"""

import argparse
import json

import numpy as np
import pandas as pd

from crop import feature_sets
from crop.config import LABELS, MIN_CLASS_POINTS, SEED
from crop.evaluation import fold_min_points, kept_classes, merge_rare
from crop.experiment import class_weights
from crop.models import build
from crop.runs import RQ_RESULTS, load_table

SEASONS = ["Rabi", "Kharif"]
FOCUS = ["Maize", "Sugarcane", "Rice"]
OTHERS_PER_FOLD = 3000


def describe(feature: str) -> tuple[str, str, str]:
    """(sensor, band, period) from a name like s2_ndvi_m07, s1_vh_vv_slope or s2_ndvi_buffer_std."""
    sensor, rest = feature.split("_", 1)
    if rest == "ndvi_buffer_std":
        return sensor, "ndvi", "buffer_std"
    band, period = rest.rsplit("_", 1)
    return sensor, band, period


def explained_rows(y_test: pd.Series, seed: int) -> np.ndarray:
    """Positions within the test fold: all focus-class rows plus a stratified sample of the rest."""
    rng = np.random.default_rng(seed)
    focus = np.flatnonzero(y_test.isin(FOCUS).to_numpy())
    rest = np.flatnonzero(~y_test.isin(FOCUS).to_numpy())
    if len(rest) > OTHERS_PER_FOLD:
        labels = y_test.iloc[rest].to_numpy()
        shares = pd.Series(labels).value_counts(normalize=True)
        picks = []
        for label, share in shares.items():
            pool = rest[labels == label]
            take = min(len(pool), max(5, round(share * OTHERS_PER_FOLD)))
            picks.append(rng.choice(pool, size=take, replace=False))
        rest = np.concatenate(picks)
    return np.sort(np.concatenate([focus, rest]))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--season", choices=SEASONS, action="append")
    parser.add_argument(
        "--run", default=None, help="run model to explain (default: lightgbm-tuned, else lightgbm)"
    )
    args = parser.parse_args()

    import shap

    out_dir = RQ_RESULTS / "shap"
    out_dir.mkdir(parents=True, exist_ok=True)
    for season in args.season or SEASONS:
        candidates = [args.run] if args.run else ["lightgbm-tuned", "lightgbm"]
        chosen = None
        for model_name in candidates:
            config_path = RQ_RESULTS / "runs" / f"{season}_{model_name}_fused_series_district" / "config.json"
            if config_path.exists():
                chosen = model_name, json.loads(config_path.read_text())
                break
        if chosen is None:
            raise SystemExit(f"no finished fused/series/district LightGBM run for {season}")
        run_name, config = chosen
        print(f"{season}: explaining {config['run_id']}", flush=True)

        table, folds = load_table(season, dev=False)
        columns = feature_sets.columns(season, "fused", "series")
        features = table[columns]
        numbers = folds.district_fold.to_numpy()
        n_full = int(pd.read_parquet(LABELS, columns=["season"]).season.value_counts()[season])

        importance_parts, contrast_parts, value_parts = [], [], []
        for number in sorted(set(numbers)):
            train, test = np.flatnonzero(numbers != number), np.flatnonzero(numbers == number)
            kept = kept_classes(
                table.label.iloc[train], fold_min_points(MIN_CLASS_POINTS, len(train), n_full)
            )
            y_train = merge_rare(table.label.iloc[train], kept)
            y_test = merge_rare(table.label.iloc[test], kept)
            settings = dict(config["fold_params"][str(number)])
            weighting = settings.pop("weighting")

            model = build("lightgbm", settings)
            classes = np.array(sorted(set(y_train)))
            encoded = np.searchsorted(classes, y_train.to_numpy())
            model.fit(features.iloc[train], encoded, sample_weight=class_weights(encoded, weighting))

            rows = explained_rows(y_test, SEED + int(number))
            x = features.iloc[test].iloc[rows]
            values = np.asarray(shap.TreeExplainer(model).shap_values(x))  # (rows, features, classes)
            if values.shape != (len(x), len(columns), len(classes)):
                values = np.moveaxis(values, 0, -1)  # older shap: (classes, rows, features)
            weight = len(x)
            for k, name in enumerate(classes):
                importance_parts.append(
                    pd.DataFrame(
                        {
                            "feature": columns,
                            "class": name,
                            "value": np.abs(values[:, :, k]).mean(0),
                            "n": weight,
                        }
                    )
                )
            if {"Maize", "Sugarcane"} <= set(classes):
                m, s = (
                    int(np.flatnonzero(classes == "Maize")[0]),
                    int(np.flatnonzero(classes == "Sugarcane")[0]),
                )
                pair = y_test.iloc[rows].isin(["Maize", "Sugarcane"]).to_numpy()
                diff = (
                    values[pair][:, :, s] - values[pair][:, :, m]
                )  # contribution to log-odds sugarcane vs maize
                contrast_parts.append(
                    pd.DataFrame({"feature": columns, "value": np.abs(diff).mean(0), "n": int(pair.sum())})
                )
                frame = x[pair].reset_index(drop=True).add_prefix("x__")
                frame = pd.concat(
                    [frame, pd.DataFrame(diff, columns=[f"shap__{c}" for c in columns])], axis=1
                )
                frame.insert(0, "label", y_test.iloc[rows][pair].to_numpy())
                frame.insert(1, "fold", int(number))
                value_parts.append(frame)
            print(f"  fold {number}: explained {len(x)} held-out rows", flush=True)

        importance = pd.concat(importance_parts)
        importance = (
            importance.assign(weighted=importance.value * importance.n)
            .groupby(["feature", "class"], as_index=False)[["weighted", "n"]]
            .sum()
            .assign(value=lambda t: t.weighted / t.n)
            .drop(columns=["weighted", "n"])
        )
        described = pd.DataFrame(
            [describe(f) for f in importance.feature], columns=["sensor", "band", "period"]
        )
        importance = pd.concat([importance.reset_index(drop=True), described], axis=1)
        importance.to_csv(out_dir / f"{season}_importance.csv", index=False)
        if contrast_parts:
            contrast = pd.concat(contrast_parts)
            contrast = (
                contrast.assign(weighted=contrast.value * contrast.n)
                .groupby("feature", as_index=False)[["weighted", "n"]]
                .sum()
                .assign(value=lambda t: t.weighted / t.n)
                .drop(columns=["weighted", "n"])
                .sort_values("value", ascending=False)
            )
            described = pd.DataFrame(
                [describe(f) for f in contrast.feature], columns=["sensor", "band", "period"]
            )
            pd.concat([contrast.reset_index(drop=True), described], axis=1).to_csv(
                out_dir / f"{season}_contrast.csv", index=False
            )
            pd.concat(value_parts, ignore_index=True).to_parquet(
                out_dir / f"{season}_values.parquet", index=False
            )
        meta = {
            "season": season,
            "run_id": config["run_id"],
            "model": run_name,
            "fold_params": config["fold_params"],
        }
        (out_dir / f"{season}_meta.json").write_text(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
