# Handoff: finish the research-question runs and the final report

For an agent (or person) continuing on a different machine. Written 2026-12-23. Read `AGENTS.md` first (its rules
are binding), then `docs/RESEARCH_PLAN.md` (the why) and the 2026-12-23 entries in `docs/DECISIONS.md` (the fixed
protocol). This file is the **how and what's left**.

## 1. State at handoff

**Done and tested** (branch `research/main`):
- Labels, monthly S1/S2 features and **single-date features for all 136,764 points**: 139 district files, 0
  failures. No more Earth Engine work is needed.
- Experiment code:
  - `src/crop/feature_sets.py`: feature sets;
  - `src/crop/runs.py`: one run loop, with optional nested tuning;
  - `src/crop/compare.py`: district bootstrap, Holm, McNemar;
  - `src/crop/hypotheses.py`: the fixed comparisons;
  - `scripts/run_matrix.py`, `06_compare.py`, `07_shap.py`, `08_build_report.py`.
- `tests/`: 60 tests pass. The whole matrix ran on the 20k dev sample (60 runs, 0 unexpected failures), and a dev
  test PDF was built.
- **Reproduction check passed:** the new loop reproduces the earlier LightGBM result exactly (full Rabi macro-F1
  0.570 ± 0.036, kappa 0.683; dev 0.532 ± 0.031).

**Not done** (your job):
1. The full-data runs: every row of `results/rq/matrix.csv`, both seasons; the tuned rows at 25%.
2. The comparisons, SHAP, and writing the answers into `docs/report_text.md`.
3. Building `docs/final_report.pdf`.

Four full Rabi runs were finished on the old laptop but are **deliberately not shipped**. Rerun everything on your
machine, so that all reported numbers come from one machine and one environment.

## 2. Set up the machine

```bash
git clone https://github.com/murtaza335/Multi-Modal-Crop-Type-Classification.git
cd Multi-Modal-Crop-Type-Classification
git switch research/main
git switch -c rq/full-runs                      # work here; merge back into research/main at the end
uv sync --locked                                # Python 3.12, pinned library versions
tar -xzf /path/to/crop_handoff_data.tar.gz      # run from the repo root; fills data/ (see below)
uv run pytest -q                                # expect 60 passed
```

The data is git-ignored and travels separately as `crop_handoff_data.tar.gz` (181 MB, sha256 starts `fd6b8d46cfd93f19`). Its paths are relative to
the repo root:

| Path | Needed for |
|---|---|
| `data/processed/{Rabi,Kharif}.parquet` | every run (labels + 193 monthly/statistic features) |
| `data/processed/folds_{Rabi,Kharif}.parquet` | every run: **the saved folds; never regenerate them** |
| `data/interim/labels.parquet` | season sizes for the 300-point rule |
| `data/features/full_sd/` | single-image runs (`temporal = single`) and the RQ2 coverage table |
| `data/processed/dev_*`, `data/interim/dev_sample.parquet` | optional dev smoke test |

Check after unpacking:

```bash
uv run python -c "from crop.runs import load_table; t,f=load_table('Kharif',False,'single'); print(t.shape)"
# expect (92930, 228) and no error
```

## 3. Run order (one job at a time unless the machine has lots of RAM)

Random Forest on Kharif needs ~4.6 GB RAM per fit (`n_jobs=-1`). The boosters use 6 threads (`n_jobs=6` in
`src/crop/models.py`). **Keep 6, even on a bigger machine**: the value is recorded in every run's config, and
changing it mid-study can shift numbers slightly. Timings on the old laptop (one Kharif fold, 74k rows): fixed
LightGBM 26 s, Random Forest 107 s.

```bash
# 0. optional smoke test, ~30 min
uv run python scripts/run_matrix.py --dev --only R1,R3,R9 --season Rabi

# 1. all untuned runs, both seasons (~3-4 h on the laptop)
uv run python -u scripts/run_matrix.py 2>&1 | tee results/rq/full_untuned.log

# 2. CHECK before going on: the reference run must reproduce the earlier numbers
python3 -c "import json;[print(s, round(json.load(open(f'results/rq/runs/{s}_lightgbm_fused_series_district/config.json'))['macro_f1_mean'],3)) for s in ('Rabi','Kharif')]"
#    expect Rabi 0.570, Kharif 0.567 (from results/cv/district_lightgbm_catboost_xgboost/). If not: stop and find out why.

# 3. comparisons on what exists so far (fast)
uv run python scripts/06_compare.py

# 4. nested tuning, 25% inner sample, 12 configurations (~10-12 h on the laptop)
uv run python -u scripts/run_matrix.py --tuned --rq 4 --tune-fraction 0.25 --n-configs 12 2>&1 | tee results/rq/full_tuned.log

# 5. comparisons again (now with H4a), then SHAP on the tuned LightGBM
uv run python scripts/06_compare.py
uv run python scripts/07_shap.py

# 6. report (after writing the answers, section 5)
uv run python scripts/08_build_report.py
```

- **Resuming:** `run_matrix.py` skips runs whose `predictions.parquet` exists and was made with the current label
  map, so you can stop and restart it at any time.
- **Failures:** a failed run is logged to `results/rq/failures.log` and the next one starts. Rerun a single row with
  `--only <id> --season <season> --force`.
- **Tuning parameters are fixed by decision:** `--tune-fraction 0.25 --n-configs 12` (DECISIONS 2026-12-23,
  "Tuning budget"). Don't change them without a new dated entry in `docs/DECISIONS.md`.
- **GPU (optional):** the code has no `--device` switch yet. If you add one, run **all** of RQ4 (tuned and untuned
  models) on the same device, record the device in `config.json`, and add a DECISIONS entry. RQ1–RQ3 stay on CPU.
  Random Forest stays on CPU (cuML's forest cannot take the missing values).

## 4. Sanity checks while it runs

- Every `results/rq/runs/<id>/config.json` has `"label_map": "<same hash>"` and the same `git` commit prefix.
- Single-image runs have 16 (fused), 13 (s2) or 3 (s1) features. Series runs have 193 / 157 / 36.
- **Too good means leakage.** If any district-fold macro-F1 is > 0.95, or a single-image run beats the season
  series, stop. Check the run's `features` list in `config.json` for metadata names (lat, lon, district, days,
  nclear) and check the fold file.
- Dev-sample hints to expect roughly (not targets):
  - fused − S2 ≈ +0.03;
  - single image ≈ 0.28–0.32 vs season ≈ 0.51–0.53;
  - random − district ≈ +0.07;
  - province holdout ≈ 0.09 harder.

## 5. Writing the answers (docs/report_text.md)

The report text already contains the methods and every number as a placeholder (e.g. `{{H1a.Kharif.delta}}`),
filled by `08_build_report.py` from `results/rq/hypotheses.csv` and the run folders. Your part:

1. Replace each `{{answer.*}}` (`summary`, `rq1`, `rq2`, `rq3`, `rq4`, `limitations`) with a short paragraph.
   **Use placeholders for numbers, never typed values.** State the verdict exactly as the pre-registered rule gives
   it: *supported* only if Holm p < 0.05 **and** |Δ| ≥ 0.01. Otherwise write "no clear difference", even if the
   mean looks better.
2. Points to cover:
   - **RQ1:** fusion gain per season (H1a), whether it is larger in Kharif (H1b), and the single-image case (H1c).
     Every point had a clear S2 pixel within ±15 days (median 1.3 days, `rq2_single_date_coverage`), so cloud gaps
     were small. Say this when explaining a small Kharif effect.
   - **RQ2:** series vs single image vs survey-month composite, and the season-progress curve (when the map becomes
     usable). The single image is taken at *each point's* survey date, which is optimistic; say so.
   - **RQ3:** the gap, the per-class gap (rare, few-district crops lose most) and the worst districts from the map.
     Random CV is optimistic.
   - **RQ4:** tuned LightGBM vs tuned RF (H4a) and the other boosters. Maize vs sugarcane: use the profile figure
     (sugarcane stays green all season; maize has a short peak) and the SHAP contrast. SHAP explains the model, not
     the crops.
   - **Limitations:**
     - one survey year;
     - point-specific single dates;
     - roadside clustered sampling;
     - labels from surveyor text, with the label map still a draft (13 proposed changes on
       `experiment/gradient-boosting` were not applied);
     - the `other` class;
     - tuning on a 25% inner sample.
3. Build, then **open the PDF and look at every figure** for label collisions and empty panels. Any `[pending]` left
   in the PDF means a run or comparison is missing.

## 6. Finish

- Update the checkboxes in `docs/PLAN.md` (Phase 4–5).
- Commit the small result files: `results/rq/runs/*/{config.json,folds.csv,per_class.csv,confusion.csv,tuning.csv}`,
  `results/rq/hypotheses.csv`, `results/rq/shap/*.csv` / `*.json`, `results/report/`, `docs/final_report.pdf`,
  `docs/report_text.md`.
  - `predictions.parquet` and the SHAP `values.parquet` are git-ignored on purpose; keep them on disk, because the
    comparisons and the report read them.
- Merge `rq/full-runs` into `research/main`. Opening a PR to `master` is the team's call.
- Report back: the four answers with their numbers, anything that looked suspicious, and any run that failed.

## 7. Open team decisions (don't decide these yourself)

- The 13 label-map changes on `experiment/gradient-boosting`. Adopting them means rebuilding the labels and rerunning
  everything.
- The 200-record label spot-check (Phase 1). Its results belong in `docs/DATA.md`.
- The submission deadline and WP owners in `docs/PLAN.md`.
