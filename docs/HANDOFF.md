# Handoff: GPU machine runs tuned XGBoost and CatBoost (RQ4)

> **Finished (2026-12-30):** the runs described below are complete and merged; this file is kept as a record. Results: [final_report.pdf](final_report.pdf).

For the agent on the second machine (the one with a CUDA GPU). Written 2026-12-23. Read `AGENTS.md` first; its
rules are binding. Background: `docs/RESEARCH_PLAN.md` (why), and the 2026-12-23 entries in `docs/DECISIONS.md`
(the fixed protocol, the 25% tuning budget, the two-machine split). This file says **exactly what your machine
does**. The laptop does everything else.

## 1. The split (decided; do not change)

| Machine | Runs |
|---|---|
| **Laptop** (12 CPU cores), already running | every untuned row of `results/rq/matrix.csv` (RQ1–RQ3, fixed XGBoost/CatBoost), then tuned Random Forest (R23) and tuned LightGBM (R24). Afterwards: comparisons, SHAP, the report |
| **You** (GPU machine) | the machine check, then **tuned XGBoost (R25) and tuned CatBoost (R26)**, both seasons, with `--device cuda` |

- The two machines run **at the same time**, independently. Nothing you do needs the laptop's results.
- Your 4 run folders (2 models × 2 seasons) don't overlap with the laptop's, so the branches merge cleanly.
- XGBoost and CatBoost train on the GPU. CatBoost on GPU has no `rsm` (column sampling): it is unsupported
  there for multiclass and is dropped automatically (`crop.runs.search_space`). Everything else (folds, inner
  district splits, 25% inner sample, 12 configurations, early stopping, rare-class merge) is identical to the
  laptop's code.

## 2. Setup

```bash
git clone https://github.com/murtaza335/Multi-Modal-Crop-Type-Classification.git
cd Multi-Modal-Crop-Type-Classification
git switch research/main
git switch -c rq/full-runs-gpu                   # your branch; never commit to research/main directly
nvidia-smi                                       # must list a GPU
uv sync --locked                                 # Python 3.12, pinned library versions (same as the laptop)
uv run pytest -q                                 # expect 62 passed
```

**Data.** The data is git-ignored and arrives separately as `crop_handoff_data.tar.gz` (181 MB). The user tells
you where it is. Put it in `data/`, then:

```bash
sha256sum data/crop_handoff_data.tar.gz          # must start with fd6b8d46cfd93f19; otherwise re-download
tar -xzf data/crop_handoff_data.tar.gz           # from the repo root; fills data/processed, data/interim, data/features/full_sd
uv run python -c "from crop.runs import load_table; t,f=load_table('Kharif',False); print(t.shape)"   # (92930, 204)
```

**Never** regenerate `data/processed/folds_*.parquet`, and never run `scripts/05_train_cv.py`: the saved folds
are what make results comparable across machines.

## 3. Step 1: machine check (~10–20 min). Do not skip it.

```bash
uv run python scripts/check_machine.py --device cuda
```

1. **Reproduction:** it refits the reference LightGBM on CPU over the 5 Kharif district folds, and must match the
   committed scores exactly. Expected per-fold macro-F1: `[0.565078, 0.572961, 0.549574, 0.526084, 0.62043]`.
   The laptop matched with difference 0.
   - **PASS:** continue.
   - **DIFFERENT:** stop. Do not run anything else. Report the expected and actual numbers and the output of
     `uv pip list | grep -Ei "lightgbm|xgboost|catboost|scikit|numpy|pandas"`.
2. **Speed:** it times one fit per model on CPU, and XGBoost/CatBoost on GPU. Report the table.
   - If GPU is **not faster** than CPU for both XGBoost and CatBoost, stop and report. Running on GPU would then
     only add a device difference for no gain, and the laptop will run R25/R26 on CPU instead.

The check writes `results/rq/machine_check_<machine>.json`; commit it.

## 4. Step 2: the tuned runs (~2–3 h expected on a GPU)

Run in the background and keep a log; the session may outlive your attention:

```bash
mkdir -p results/rq
nohup uv run python -u scripts/run_matrix.py --tuned --only R25,R26 \
      --tune-fraction 0.25 --n-configs 12 --device cuda > results/rq/gpu_tuned.log 2>&1 &
tail -f results/rq/gpu_tuned.log                 # progress: one line per outer fold
```

- **Order:** Rabi R25, Rabi R26, Kharif R25, Kharif R26. Each run = 5 outer folds × 12 configurations × 3 inner
  fits + 5 refits.
- **Resuming:** a finished run (its `predictions.parquet` exists) is skipped. If the process dies, restart the
  same command. A failed run is logged in `results/rq/failures.log` and the next one starts; retry one with
  `--only R26 --season Kharif --force`.
- **The arguments are fixed by decision:** `--tune-fraction 0.25 --n-configs 12`. Don't change them, and don't add
  other rows (R23/R24 and all untuned rows belong to the laptop).
- **GPU memory errors (CatBoost, depth 8):** retry that run once. If it fails again, stop and report; don't change
  settings yourself.

## 5. Step 3: check the results

For each of the 4 folders `results/rq/runs/{Rabi,Kharif}_{xgboost,catboost}-tuned_fused_series_district/`:

- the folder has `config.json`, `folds.csv`, `per_class.csv`, `confusion.csv`, `tuning.csv`, `predictions.parquet`;
- in `config.json`: `"device_used": "cuda"`, `"n_features": 193`, and `"label_map": "<hash>"` identical in all 4;
- `tuning.csv` has 5 × 12 = 60 rows; CatBoost rows have no `rsm` column;
- macro-F1 should be in the same range as the untuned boosters (Rabi ~0.50–0.60, Kharif ~0.48–0.60).
  **Above 0.95 means suspected leakage:** stop and report.

Quick summary:

```bash
python3 -c "
import json,glob
for f in sorted(glob.glob('results/rq/runs/*-tuned_*/config.json')):
    c=json.load(open(f)); print(c['run_id'], round(c['macro_f1_mean'],3), '±', round(c['macro_f1_std'],3), c['device_used'], c['seconds'],'s')"
```

## 6. Step 4: commit, push, report

`predictions.parquet` is normally git-ignored. **Force-add yours** (4 files, a few MB): the laptop needs them for
the comparisons and the report.

```bash
git add results/rq/machine_check_*.json results/rq/runs/*-tuned_fused_series_district/
git add -f results/rq/runs/*-tuned_fused_series_district/predictions.parquet
git status --short                               # only your 4 run folders + the machine check
git commit -m "Add GPU-tuned XGBoost and CatBoost runs (R25, R26), both seasons"
git push -u origin rq/full-runs-gpu              # only with the user's OK
```

Don't merge into `research/main` and don't open a PR; the laptop merges your branch before the final comparisons.

**Report to the user:**
1. the machine check: PASS/DIFFERENT and the speed table;
2. the 4 runs: macro-F1 mean ± sd, kappa, runtime, and the chosen settings per fold (`fold_params` in `config.json`);
3. anything unusual: failures, retries, GPU memory errors, warnings that repeated;
4. the pushed branch name and commit hash.

## 7. Don't

- don't touch label cleaning, features, folds or `docs/report_text.md`;
- don't run comparisons (`06_compare.py`), SHAP or the report: the laptop does those after merging;
- don't change the search space, the budget or the protocol; questions go to the user;
- don't decide the open team questions (the 13 label-map changes on `experiment/gradient-boosting`, the label
  spot-check, the deadline).
