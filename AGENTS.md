# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, Cursor, etc.) and humans working in this repo.
Read this file first, then `docs/PLAN.md` for the current phase and `docs/DATA.md` before touching the data.

## What this project is

Multi-class crop / land-cover classification for Pakistan from **Sentinel-1 (radar) + Sentinel-2 (optical)
monthly time series**, trained on a 136,822-point field survey (2022-23), **one model per season**
(Rabi, Kharif), evaluated with **district-grouped cross-validation**.

Team project (4 people): Muhammad Murtaza, Huzaifa Naeem, Ayan ur Rehman, Hammad Asim Kayani.
Source of truth for scope: `docs/proposal.docx` (summarised in `docs/PLAN.md`).

### Research questions (everything we build should serve one of these)
1. Does S1+S2 fusion beat S2 alone, and by how much more in Kharif (monsoon) than Rabi?
2. Does a season-long monthly series beat a single image near the survey date?
3. How much does accuracy drop under district-grouped CV vs random CV?
4. Does gradient boosting beat Random Forest, and which features separate confusable crops (maize vs sugarcane)?

## Non-negotiable rules

These protect the validity of the results. Do not relax them without a written entry in `docs/DECISIONS.md`.

1. **Never evaluate on districts seen in training** for any headline number. The main CV is
   `GroupKFold` (or `StratifiedGroupKFold`) with `groups = district`. Random CV is only reported *next to it*
   to measure leakage.
2. **Everything fitted goes inside the fold**: scaling, imputation, SMOTE, feature selection, hyperparameter
   tuning, class-merging thresholds. Use sklearn `Pipeline`s / nested CV. No fitting on the full dataset
   before splitting.
3. **One model per season.** Rabi features = Nov 2022 – Apr 2023; Kharif = May – Oct 2023. The window
   follows the label's season, not a fixed offset from the survey date.
4. **Labels come from the text columns** (`Land` = level 1, cleaned `Description` = level 2). The numeric
   `Code` column is unreliable and must not be used as a label or feature.
5. **Dates come from the `ID`**, not the `Date` column (mixed Excel/text formats, day–month swaps).
6. **`Stage` (growth stage) is never a feature** — it would not exist when mapping a new area.
7. **Raw data is read-only.** `data/raw/` is never modified; every derived file is produced by code in
   `src/` or `scripts/` and can be regenerated.
8. **Report macro-F1 and Cohen's kappa plus per-class results**, never overall accuracy alone
   (cropland is 77% of points; rice dominates Kharif).
9. **Seed everything** (`SEED = 42` in `src/crop/config.py`) and log the config of every experiment.

## Repo layout

```
AGENTS.md            this file (CLAUDE.md points here)
README.md            short human intro + setup
docs/
  PLAN.md            phases, milestones, who owns what, status
  DATA.md            data dictionary + audit findings + cleaning rules
  DECISIONS.md       dated log of design decisions (append-only)
  proposal.docx      the approved proposal
data/                (git-ignored except .gitkeep)
  raw/               original survey xlsx — read-only
  interim/           cleaned labels (parquet)
  features/          Earth Engine exports (CSV/parquet per district & season)
  processed/         model-ready tables
gee/                 Earth Engine scripts (Python API preferred; JS only for quick inspection)
src/crop/            importable package: config, cleaning, features, cv, models, evaluation
scripts/             thin CLI entry points that call src/crop (one step each)
notebooks/           exploration only — no logic that results depend on
results/             metrics tables, figures, SHAP plots (small files committed)
models/              trained models (git-ignored)
tests/               pytest; at minimum tests for cleaning + CV splitting
```

Rule of thumb: if a result in the report depends on it, it lives in `src/` or `scripts/`, not a notebook.

## Environment

- Python **3.12** via `uv` (system Python is 3.14; several geo/ML wheels lag behind it).
  - `uv sync` to install, `uv run <cmd>` to run.
- Core libs: pandas, pyarrow, numpy, scikit-learn, xgboost, lightgbm, catboost, shap, earthengine-api,
  geopandas, matplotlib, openpyxl.
- Earth Engine: each member authenticates with `earthengine authenticate`; the Cloud project ID is read
  from env var `EE_PROJECT` (never hard-code it, never commit credentials).

## Commands

```bash
uv sync                                   # install
uv run pytest                             # tests
uv run ruff check . && uv run ruff format .
uv run python scripts/01_clean_labels.py  # raw xlsx -> data/interim/labels.parquet
# later steps: 02_export_points, 03_extract_features (GEE), 04_build_dataset, 05_train_cv, 06_shap
```

## Coding conventions

- Small pure functions in `src/crop/`, type hints, docstrings only where intent isn't obvious.
- Paths come from `src/crop/config.py` (built on the repo root), never hard-coded absolute paths.
- Parquet for intermediate tables; CSV only for GEE exports and small result tables.
- Column names: `snake_case`. Feature names: `{sensor}_{band}_{month|stat}`, e.g. `s2_ndvi_m07`,
  `s1_vh_vv_amp`.
- Large GEE jobs: batch by district, make exports idempotent (skip if output exists), log failures.
- Develop on the ~20k stratified sample first; only scale to all 136,822 points once the pipeline runs end to end.

## When working as an agent

- Check `docs/PLAN.md` for the current phase; don't jump ahead to modelling before labels and features are clean.
- Any change to label mapping, class merging, season windows, CV scheme or metrics → add a dated entry to
  `docs/DECISIONS.md` with the reason.
- Update the status checkboxes in `docs/PLAN.md` when you finish a task.
- Don't commit data, models, credentials, or notebook outputs with large embedded images.
- If a number looks too good (e.g. macro-F1 > 0.95 under grouped CV), suspect leakage first and say so.
