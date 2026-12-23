"""Check a new machine before running experiments on it: does it reproduce our numbers, and how fast is it?

1. Reproduction: refits the reference LightGBM (fixed settings, S1 + S2 season series, district folds) and
   compares every fold's macro-F1 and kappa with the committed results in
   results/cv/district_lightgbm_catboost_xgboost/{season}_folds.csv. PASS means identical to 1e-6, so results
   from this machine can be combined with results from the laptop.
2. Speed: times one training fit per model on fold 0 (fixed settings, 200 boosting rounds), on CPU, and on
   the GPU for XGBoost and CatBoost if one is available (--device cuda).

Writes results/rq/machine_check_<machine>.json and prints a summary. Takes about 5-15 minutes.
  uv run python scripts/check_machine.py --device cuda      # GPU machine
  uv run python scripts/check_machine.py --skip-speed       # reproduction only
"""

import argparse
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from crop import feature_sets
from crop.config import ROOT
from crop.models import build
from crop.runs import RQ_RESULTS, RunSpec, execute, load_table

REFERENCE = ROOT / "results" / "cv" / "district_lightgbm_catboost_xgboost"
TOLERANCE = 1e-6
ROUNDS = {"lightgbm": "n_estimators", "xgboost": "n_estimators", "catboost": "iterations"}


def reproduction(season: str) -> dict:
    expected = pd.read_csv(REFERENCE / f"{season}_folds.csv")
    expected = expected[(expected.model == "lightgbm") & (expected.scheme == "district")].set_index("fold")
    with tempfile.TemporaryDirectory() as tmp:
        out = execute(RunSpec(season=season, model="lightgbm"), out=Path(tmp))
        got = pd.read_csv(out / "folds.csv").set_index("fold")
    diff = (got[["macro_f1", "kappa"]] - expected[["macro_f1", "kappa"]]).abs().to_numpy().max()
    return {
        "season": season,
        "expected_macro_f1": expected.macro_f1.round(6).tolist(),
        "got_macro_f1": got.macro_f1.round(6).tolist(),
        "max_abs_difference": float(diff),
        "status": "PASS" if diff < TOLERANCE else "DIFFERENT",
    }


def gpu_available() -> bool:
    try:
        from xgboost import XGBClassifier

        XGBClassifier(n_estimators=1, device="cuda").fit(np.random.rand(20, 3), np.arange(20) % 2)
        return True
    except Exception:  # no CUDA device or no CUDA-enabled build
        return False


def speed(season: str, device: str) -> list[dict]:
    from sklearn.preprocessing import LabelEncoder

    table, folds = load_table(season, dev=False)
    x = table[feature_sets.columns(season, "fused", "series")]
    train = folds.district_fold.to_numpy() != 0
    y = LabelEncoder().fit_transform(table.label[train])
    rows = []
    devices = ["cpu"] + (["cuda"] if device == "cuda" else [])
    for name in ("lightgbm", "xgboost", "catboost", "rf"):
        for dev in devices:
            if dev == "cuda" and name not in ("xgboost", "catboost"):
                continue
            params = {ROUNDS[name]: 200} if name in ROUNDS else {}
            model = build(name, params, dev)
            start = time.time()
            model.fit(x[train], y)
            seconds = time.time() - start
            rows.append(
                {"model": name, "device": dev, "rows": int(train.sum()), "seconds": round(seconds, 1)}
            )
            print(f"  {name:9} {dev:5} {seconds:7.1f} s", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--season", choices=["Rabi", "Kharif"], default="Kharif")
    parser.add_argument("--skip-speed", action="store_true")
    args = parser.parse_args()

    report = {"machine": platform.node(), "cpu_count": os.cpu_count(), "device": args.device}
    if args.device == "cuda" and not gpu_available():
        raise SystemExit("--device cuda given, but XGBoost cannot use a CUDA GPU here (check nvidia-smi)")

    print(f"1. Reproduction check, {args.season} reference LightGBM (5 folds) ...", flush=True)
    report["reproduction"] = repro = reproduction(args.season)
    print(f"   expected {repro['expected_macro_f1']}\n   got      {repro['got_macro_f1']}")
    print(f"   {repro['status']} (max difference {repro['max_abs_difference']:.2e})", flush=True)

    if not args.skip_speed:
        print(f"2. Speed, one {args.season} fold, 200 boosting rounds:", flush=True)
        report["speed"] = speed(args.season, args.device)

    out = RQ_RESULTS / f"machine_check_{platform.node()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out}")
    if repro["status"] != "PASS":
        raise SystemExit("Reproduction DIFFERENT: do not mix this machine and the laptop. Report it.")


if __name__ == "__main__":
    main()
