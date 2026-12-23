"""Research-question runs: one model x feature set x fold scheme per season, all fitting inside the fold.

A run writes `results/rq/runs/<run_id>/` (or `results/rq/dev/runs/...` on the development sample):
config.json, folds.csv, per_class.csv, confusion.csv, predictions.parquet (git-ignored) and, for tuned
runs, tuning.csv. Comparisons and the report are computed from these files only.
"""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

from crop import feature_sets
from crop.config import FEATURES, LABEL_MAP, LABELS, MIN_CLASS_POINTS, PROCESSED, RESULTS, ROOT, SEED
from crop.evaluation import fold_min_points, kept_classes, merge_rare, per_class_scores, score
from crop.experiment import class_weights
from crop.gee_features import single_date_feature_names, single_date_metadata_names
from crop.models import BOOSTERS, build, effective_device

RQ_RESULTS = RESULTS / "rq"
SCHEMES = ("district", "random", "province")


@dataclass(frozen=True)
class RunSpec:
    season: str
    model: str  # baseline | rf | lightgbm | xgboost | catboost
    sensors: str = "fused"  # s2 | s1 | fused
    temporal: str = "series"  # series | month | single | first1..first6
    scheme: str = "district"  # district | random | province
    tuned: bool = False
    weighting: str = "balanced"  # used when not tuned
    n_configs: int = 12  # random-search budget per outer fold when tuned
    tune_fraction: float = 1.0  # share of outer training rows used for the inner search (per district)
    device: str = "cpu"  # cpu | cuda (cuda affects XGBoost and CatBoost only; not part of the run id)

    @property
    def run_id(self) -> str:
        model = f"{self.model}-tuned" if self.tuned else self.model
        return f"{self.season}_{model}_{self.sensors}_{self.temporal}_{self.scheme}"


def run_dir(spec: RunSpec, dev: bool) -> Path:
    return RQ_RESULTS / ("dev" if dev else "") / "runs" / spec.run_id


# ---------------------------------------------------------------- data


def load_single_date(season: str, dev: bool) -> pd.DataFrame:
    """Single-date features + metadata for every extracted point of a season."""
    folder = FEATURES / ("full_sd" if (FEATURES / "full_sd" / season).exists() else "dev_sd") / season
    files = sorted(folder.glob("*.csv")) if folder.exists() else []
    if not files:
        raise FileNotFoundError(
            f"no single-date features in {folder}; run 03_extract_features.py --single-date"
        )
    table = pd.concat((pd.read_csv(f, dtype={"point_id": str}) for f in files), ignore_index=True)
    columns = ["point_id", *single_date_feature_names(), *single_date_metadata_names(season)]
    return table.reindex(columns=columns)


def load_table(season: str, dev: bool, temporal: str = "series") -> tuple[pd.DataFrame, pd.DataFrame]:
    """The season table (points with features) with derived columns for `temporal`, and its saved folds."""
    prefix = "dev_" if dev else ""
    table = pd.read_parquet(PROCESSED / f"{prefix}{season}.parquet")
    table = table[table.orbit_pass.notna()].reset_index(drop=True)
    folds = pd.read_parquet(PROCESSED / f"{prefix}folds_{season}.parquet")
    if not (folds.point_id.to_numpy() == table.point_id.to_numpy()).all():
        raise ValueError(f"saved folds for {season} do not match the table rows; rebuild with 05_train_cv.py")
    if temporal == "single":
        single = load_single_date(season, dev)
        table = table.merge(single, on="point_id", how="left", validate="one_to_one")
        absent = ~table.point_id.isin(single.point_id)
        if absent.any():
            raise ValueError(f"{int(absent.sum())} {season} points have no single-date row yet")
    table = feature_sets.add_derived(table, season, temporal)
    return table, folds


def fold_numbers(table: pd.DataFrame, folds: pd.DataFrame, scheme: str) -> np.ndarray:
    if scheme in ("district", "random"):
        return folds[f"{scheme}_fold"].to_numpy()
    if scheme == "province":  # leave one province out
        return pd.factorize(table.province, sort=True)[0]
    raise ValueError(f"unknown scheme {scheme!r}")


# ---------------------------------------------------------------- fitting


def fit_predict(
    name: str,
    params: dict,
    weighting: str,
    x_fit: pd.DataFrame,
    y_fit: pd.Series,
    x_test: pd.DataFrame,
    *,
    x_valid: pd.DataFrame | None = None,
    y_valid: pd.Series | None = None,
    patience: int = 30,
    device: str = "cpu",
) -> tuple[np.ndarray, int | None]:
    """Fit one model on the fold's training rows and predict labels for x_test.

    Labels are encoded on the training rows. Sample weights follow `weighting` (balanced = inverse
    frequency, sqrt, none); Random Forest with `balanced` keeps its balanced_subsample class weights. With a
    validation set, boosters stop early; the best number of rounds is returned (None otherwise).
    """
    model = build(name, params, device)
    if name == "baseline":
        model.fit(x_fit, y_fit)
        return np.asarray(model.predict(x_test)), None
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(y_fit)
    weights = class_weights(encoded, weighting)
    if name == "rf":
        if weighting == "balanced":
            weights = None
        else:
            model.set_params(class_weight=None)
    kwargs: dict = {"sample_weight": weights}
    if x_valid is not None and name in BOOSTERS:
        known = y_valid.isin(encoder.classes_).to_numpy()
        eval_set = [(x_valid[known], encoder.transform(y_valid[known]))]
        if name == "lightgbm":
            from lightgbm import early_stopping

            kwargs |= {"eval_set": eval_set, "callbacks": [early_stopping(patience, verbose=False)]}
        elif name == "xgboost":
            model.set_params(early_stopping_rounds=patience)
            kwargs |= {"eval_set": eval_set, "verbose": False}
        else:  # catboost
            kwargs |= {"eval_set": eval_set, "early_stopping_rounds": patience}
    model.fit(x_fit, encoded, **kwargs)
    codes = np.asarray(model.predict(x_test)).reshape(-1).astype(int)
    best = None
    if x_valid is not None and name in BOOSTERS:
        if name == "lightgbm":
            best = model.best_iteration_
        elif name == "xgboost":
            best = model.best_iteration + 1
        else:
            best = model.get_best_iteration() + 1
    return encoder.inverse_transform(codes), best


# ---------------------------------------------------------------- tuning (nested, inside each outer fold)

ROUNDS_PARAM = {"lightgbm": "n_estimators", "xgboost": "n_estimators", "catboost": "iterations"}
MAX_ROUNDS = 800

SEARCH_SPACE = {
    "rf": {
        "max_features": ["sqrt", 0.2, 0.4],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_depth": [None, 20, 30],
        "weighting": ["balanced", "sqrt"],
    },
    "lightgbm": {
        "num_leaves": [15, 31, 63, 127],
        "max_depth": [-1],
        "learning_rate": [0.05, 0.1],
        "min_child_samples": [10, 20, 50, 100],
        "colsample_bytree": [0.3, 0.5, 0.8],
        "reg_lambda": [0.0, 1.0, 5.0],
        "weighting": ["balanced", "sqrt"],
    },
    "xgboost": {
        "max_depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1],
        "min_child_weight": [1, 5, 10],
        "colsample_bytree": [0.3, 0.5, 0.8],
        "reg_lambda": [0.0, 1.0, 5.0],
        "weighting": ["balanced", "sqrt"],
    },
    "catboost": {
        "depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1],
        "l2_leaf_reg": [1.0, 3.0, 10.0],
        "rsm": [0.3, 0.5, 0.8],
        "weighting": ["balanced", "sqrt"],
    },
}


def search_space(name: str, device: str = "cpu") -> dict:
    """The model's search space; CatBoost on GPU drops `rsm`, which it does not support there."""
    space = dict(SEARCH_SPACE[name])
    if name == "catboost" and effective_device(name, device) == "cuda":
        space.pop("rsm")
    return space


def sample_configs(name: str, n: int, seed: int = SEED, device: str = "cpu") -> list[dict]:
    """n distinct random configurations from the model's search space (same seed -> same list)."""
    space = search_space(name, device)
    rng = np.random.default_rng(seed)
    configs: list[dict] = []
    seen = set()
    for _ in range(n * 50):
        config = {key: values[rng.integers(len(values))] for key, values in space.items()}
        key = json.dumps(config, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            configs.append(config)
        if len(configs) == n:
            break
    return configs


def district_subsample(districts: pd.Series, fraction: float, seed: int = SEED) -> np.ndarray:
    """Positions of a `fraction` sample drawn within every district (all districts stay represented)."""
    if fraction >= 1:
        return np.arange(len(districts))
    rng = np.random.default_rng(seed)
    picks = []
    for positions in districts.reset_index(drop=True).groupby(districts.to_numpy()).indices.values():
        size = max(1, round(len(positions) * fraction))
        picks.append(rng.choice(positions, size=size, replace=False))
    return np.sort(np.concatenate(picks))


@contextmanager
def _atomic(path: Path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _write_json(path: Path, data: dict) -> None:
    with _atomic(path) as stream:
        stream.write(json.dumps(data, indent=2, default=_json_default).encode())


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    except (ValueError, OSError):
        path.unlink(missing_ok=True)
        return None


def _save_piece(path: Path, data: dict) -> None:
    payload = json.dumps(data, default=_json_default)
    _write_json(path, {"payload": payload, "sha256": hashlib.sha256(payload.encode()).hexdigest()})


def _load_piece(path: Path) -> dict | None:
    piece = _read_json(path)
    if piece is None:
        return None
    try:
        payload = piece["payload"]
        if hashlib.sha256(payload.encode()).hexdigest() == piece["sha256"]:
            return json.loads(payload)
    except (KeyError, TypeError, AttributeError, ValueError):
        pass
    path.unlink(missing_ok=True)
    return None


def tune(
    name: str,
    x: pd.DataFrame,
    y_raw: pd.Series,
    districts: pd.Series,
    n_full: int,
    n_configs: int,
    fraction: float = 1.0,
    inner_folds: int = 3,
    device: str = "cpu",
    checkpoint: Path | None = None,
) -> tuple[dict, str, list[dict]]:
    """Random search on inner district folds of one outer training set. Returns (params, weighting, log)."""
    rows = district_subsample(districts, fraction)
    x, y_raw, districts = x.iloc[rows], y_raw.iloc[rows], districts.iloc[rows]
    scale = n_full * fraction  # the 300-point rule refers to the full season; scale to the subsample
    splitter = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True, random_state=SEED)
    splits = list(splitter.split(x, y_raw, groups=districts))
    log = []
    for number, config in enumerate(sample_configs(name, n_configs, device=device)):
        if checkpoint is not None:
            path = checkpoint.with_name(f"{checkpoint.stem}_tune{number:02d}.json")
            saved = _load_piece(path)
            if saved is not None:
                print(f"  {path.stem} resumed from checkpoint", flush=True)
                log.append(saved)
                continue
        weighting = config["weighting"]
        params = {k: v for k, v in config.items() if k != "weighting"}
        if name in ROUNDS_PARAM:
            params[ROUNDS_PARAM[name]] = MAX_ROUNDS
        scores, rounds = [], []
        for train, valid in splits:
            kept = kept_classes(y_raw.iloc[train], fold_min_points(MIN_CLASS_POINTS, len(train), scale))
            y_train, y_valid = merge_rare(y_raw.iloc[train], kept), merge_rare(y_raw.iloc[valid], kept)
            predicted, best = fit_predict(
                name,
                params,
                weighting,
                x.iloc[train],
                y_train,
                x.iloc[valid],
                x_valid=x.iloc[valid] if name in ROUNDS_PARAM else None,
                y_valid=y_valid if name in ROUNDS_PARAM else None,
                device=device,
            )
            classes = sorted(set(y_valid))  # truth classes only, as in the comparisons
            scores.append(score(y_valid, predicted, classes)["macro_f1"])
            rounds.append(best)
        entry = {"config": number, **config, "inner_macro_f1": float(np.mean(scores))}
        if name in ROUNDS_PARAM:
            entry["best_rounds"] = int(np.median(rounds))
        if checkpoint is not None:
            _save_piece(path, entry)
        log.append(entry)
    best = max(log, key=lambda e: e["inner_macro_f1"])
    params = {k: best[k] for k in search_space(name, device) if k != "weighting"}
    if name in ROUNDS_PARAM:
        params[ROUNDS_PARAM[name]] = best["best_rounds"]
    return params, best["weighting"], log


# ---------------------------------------------------------------- one run


def label_map_hash() -> str:
    return hashlib.sha256(LABEL_MAP.read_bytes()).hexdigest()[:12]


def git_state() -> str:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "src"], cwd=ROOT, capture_output=True, text=True
        )
        return commit + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return str(value)


def execute(spec: RunSpec, dev: bool = False, table_and_folds=None, out: Path | None = None) -> Path:
    """Run one spec through its folds and write its result folder. Returns the folder."""
    started = time.time()
    out = out or run_dir(spec, dev)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").unlink(missing_ok=True)
    table, folds = table_and_folds or load_table(spec.season, dev, spec.temporal)
    columns = feature_sets.columns(spec.season, spec.sensors, spec.temporal)
    features = table[columns]
    numbers = fold_numbers(table, folds, spec.scheme)
    n_full = int(pd.read_parquet(LABELS, columns=["season"]).season.value_counts()[spec.season])

    partial = out / ".partial"
    signature = {**asdict(spec), "dev": dev, "label_map": label_map_hash(), "features": columns}
    if partial.exists() and _read_json(partial / "signature.json") != signature:
        shutil.rmtree(partial)
    partial.mkdir(exist_ok=True)
    _write_json(partial / "signature.json", signature)
    resumed_folds = []
    fold_rows, class_rows, predictions, tuning_rows, fold_params = [], [], [], [], {}
    for number in sorted(set(numbers)):
        checkpoint = partial / f"fold{number}.json"
        saved = _load_piece(checkpoint)
        if saved is not None:
            fold_rows.append(saved["row"])
            class_rows.append(pd.DataFrame(saved["classes"]))
            predictions.append(pd.DataFrame(saved["predictions"]))
            tuning_rows.extend(saved["tuning"])
            fold_params[int(number)] = saved["params"]
            resumed_folds.append(int(number))
            print(f"  {spec.run_id} fold {number} resumed from checkpoint", flush=True)
            continue
        tuning_start = len(tuning_rows)
        train, test = np.flatnonzero(numbers != number), np.flatnonzero(numbers == number)
        y_train_raw, y_test_raw = table.label.iloc[train], table.label.iloc[test]
        kept = kept_classes(y_train_raw, fold_min_points(MIN_CLASS_POINTS, len(train), n_full))
        y_train, y_test = merge_rare(y_train_raw, kept), merge_rare(y_test_raw, kept)

        params, weighting = {}, spec.weighting
        if spec.tuned:
            params, weighting, log = tune(
                spec.model,
                features.iloc[train],
                y_train_raw,
                table.district.iloc[train],
                n_full,
                spec.n_configs,
                spec.tune_fraction,
                device=spec.device,
                checkpoint=checkpoint,
            )
            tuning_rows += [{"fold": int(number), **entry} for entry in log]
        fold_params[int(number)] = {"weighting": weighting, **params}
        fold_start = time.time()
        predicted, _ = fit_predict(
            spec.model,
            params,
            weighting,
            features.iloc[train],
            y_train,
            features.iloc[test],
            device=spec.device,
        )
        fit_seconds = time.time() - fold_start

        classes = sorted(set(y_test) | set(predicted))
        fold_rows.append(
            {
                "fold": int(number),
                "n_train": len(train),
                "n_test": len(test),
                "fit_seconds": round(fit_seconds, 1),
                **score(y_test, predicted, classes),
                "macro_f1_truth": score(y_test, predicted, sorted(set(y_test)))["macro_f1"],
            }
        )
        class_rows.append(per_class_scores(y_test, predicted, classes).assign(fold=int(number)))
        predictions.append(
            pd.DataFrame(
                {
                    "point_id": table.point_id.iloc[test].to_numpy(),
                    "district": table.district.iloc[test].to_numpy(),
                    "province": table.province.iloc[test].to_numpy(),
                    "fold": int(number),
                    "y_true": y_test.to_numpy(),
                    "y_pred": predicted,
                }
            )
        )
        _save_piece(
            checkpoint,
            {
                "row": fold_rows[-1],
                "classes": class_rows[-1].to_dict("list"),
                "predictions": predictions[-1].to_dict("list"),
                "tuning": tuning_rows[tuning_start:],
                "params": fold_params[int(number)],
            },
        )
        print(f"  {spec.run_id} fold {number}: macro-F1 {fold_rows[-1]['macro_f1']:.3f}", flush=True)

    preds = pd.concat(predictions, ignore_index=True)
    names = sorted(set(preds.y_true) | set(preds.y_pred))
    matrix = confusion_matrix(preds.y_true, preds.y_pred, labels=names)
    with _atomic(out / "confusion.csv") as stream:
        pd.DataFrame(matrix, index=names, columns=names).to_csv(stream)
    with _atomic(out / "folds.csv") as stream:
        pd.DataFrame(fold_rows).to_csv(stream, index=False)
    with _atomic(out / "per_class.csv") as stream:
        pd.concat(class_rows, ignore_index=True).to_csv(stream, index=False)
    if tuning_rows:
        with _atomic(out / "tuning.csv") as stream:
            pd.DataFrame(tuning_rows).to_csv(stream, index=False)
    with _atomic(out / "predictions.parquet") as stream:
        preds.to_parquet(stream, index=False)
    folds_table = pd.DataFrame(fold_rows)
    config = {
        "run_id": spec.run_id,
        "device_used": effective_device(spec.model, spec.device),
        "machine": platform.node(),
        "cpu_count": os.cpu_count(),
        **asdict(spec),
        "dev": dev,
        "n_points": len(table),
        "n_districts": int(table.district.nunique()),
        "n_folds": len(set(numbers)),
        "n_features": len(columns),
        "features": columns,
        "seed": SEED,
        "min_class_points": MIN_CLASS_POINTS,
        "fold_params": fold_params,
        "resumed_folds": resumed_folds,
        "default_params": {
            k: v
            for k, v in build(spec.model, {}, spec.device).get_params().items()
            if v is not None and not callable(v)
        },
        "macro_f1_mean": float(folds_table.macro_f1.mean()),
        "macro_f1_std": float(folds_table.macro_f1.std()),
        "kappa_mean": float(folds_table.kappa.mean()),
        "label_map": label_map_hash(),
        "git": git_state(),
        "seconds": round(time.time() - started, 1),
        "run_at": datetime.now().isoformat(timespec="seconds"),
    }
    _write_json(out / "config.json", config)
    shutil.rmtree(partial)
    return out


def load_predictions(run_id: str, dev: bool = False) -> pd.DataFrame:
    return pd.read_parquet(RQ_RESULTS / ("dev" if dev else "") / "runs" / run_id / "predictions.parquet")


def is_complete(spec: RunSpec, dev: bool) -> bool:
    """A finished run with the current label map (otherwise it is redone)."""
    folder = run_dir(spec, dev)
    if not (folder / "predictions.parquet").exists() or not (folder / "config.json").exists():
        return False
    return json.loads((folder / "config.json").read_text()).get("label_map") == label_map_hash()
