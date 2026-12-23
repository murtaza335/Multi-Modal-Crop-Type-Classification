# Project plan

Status legend: `[ ]` todo · `[~]` in progress · `[x]` done. Owners are placeholders — fill in at the first team meeting.
Deadline / submission date: **TBD** (add here once known, then back-plan the phases).

The remaining work to answer RQ1–RQ4 and build the final report is planned in [RESEARCH_PLAN.md](RESEARCH_PLAN.md).

## Phase 0 — Setup
- [x] Context files (AGENTS.md, docs/), repo skeleton, `pyproject.toml`
- [x] Local Git repo and shared GitHub remote verified
- [x] Python 3.12 and `uv sync --locked` verified in this checkout
- [x] Raw survey workbook available locally and excluded from Git
- [ ] Confirm every team member can push to a branch and run `uv sync --locked`
- [ ] Choose a shared Earth Engine-enabled Google Cloud project and verify each member can authenticate and run an Earth Engine request
- [ ] Owners assigned to phases below

## Phase 1 — Label cleaning (owner: ?)
Goal: `data/interim/labels.parquet`, one clean row per usable point. See `docs/DATA.md` for the rules.
- [x] Trim `Description` and `Stage` and preserve missing growth stages in `data/interim/survey_text.parquet`
- [x] Extract the 2,085 Rabi rows with timestamp IDs for review
- [x] Parse survey dates from the seven-part IDs and timestamp IDs (`parse_survey_date`)
- [~] Crop-name mapping table `src/crop/label_map.csv` (395 trimmed descriptions → canonical names; needs review)
- [x] Level-1 (`land_class`) and level-2 (`crop`) labels. The < 300 → `other` merge is made inside training folds (Phase 4), not stored
- [x] Set aside repeated points and non-crop rows; points checked inside Pakistan and inside their districts (district check done by hand by the project owner, 2026-12-18)
- [x] `route_id` dropped: the ID parts do not define a route (see DECISIONS 2026-12-18)
- [ ] Spot-check 200 random records; record findings in DATA.md
- [x] 20k stratified development sample (by season × label × province)
- [x] Tests for date parsing and name mapping (`tests/test_cleaning.py`)

**Done when:** label counts per season/class match DATA.md expectations and the tests pass.

## Phase 2 — Feature extraction in Earth Engine (owner: ?) — start early, it is the slow part
- [x] Send points (dev sample first) to Earth Engine in chunks; no table asset needed
- [x] S2: SR harmonized, Cloud Score+ mask, monthly median, bands + NDVI/EVI/NDWI
- [x] S1: GRD IW, VV, VH, VH/VV ratio, monthly median (dB), one orbit direction per district and season
- [x] Buffer median per point (20 m) + buffer heterogeneity (`s2_ndvi_buffer_std`)
- [x] Season windows: Rabi Nov 2022–Apr 2023, Kharif May–Oct 2023
- [x] Single-date features (nearest clear image to survey date) for RQ2: all points, 0 failures (`--single-date`, `data/features/full_sd/`)
- [x] Batch export by district × season; idempotent; failure log (`scripts/03_extract_features.py`; tried on one district only)
- [x] Scale to all points (monthly and single-date)

**Done when:** every labelled point has a feature row (or a recorded reason it doesn't).

## Phase 3 — Dataset + temporal features (owner: ?)
- [x] Join features to labels (`scripts/04_build_dataset.py`); NaNs kept for tree models; % missing per month saved to `results/feature_missing_{season}.csv`. Model inputs are exactly the `s1_*`/`s2_*` feature columns: `lat`, `lon`, `district`, `orbit_pass` and `stage` are never inputs
- [x] Per-band stats: max, min, mean, std, amplitude, slope (`src/crop/temporal.py`, added to the season tables; 96 columns per season)
- [x] Feature-set definitions: `s2`, `s1`, `fused` × `series`, `month`, `single`, `first{k}` (`src/crop/feature_sets.py`)

## Phase 4 — Modelling + validation (owner: ?)
- [x] CV module: district-grouped 5-fold (main) and random 5-fold (comparison); same folds reused across models
- [x] Majority baseline and Random Forest on development and full data
- [x] Compare fixed-parameter LightGBM, CatBoost and XGBoost on original development and full data using district folds. [Results](../results/cv/district_lightgbm_catboost_xgboost/)
- [~] Tune models inside training folds: code done and tested on the dev sample (`--tuned --tune-fraction 0.25`); full runs pending (see `docs/HANDOFF.md`)
- [x] Metrics and paired comparison: district bootstrap, Holm, McNemar (`src/crop/compare.py`, `scripts/06_compare.py`)
- [~] Research-question runs (`results/rq/matrix.csv`): all tested on the dev sample; full runs pending (see `docs/HANDOFF.md`)
- [~] Stretch: leave-one-province-out is in the run matrix (R21); stacking not planned

## Phase 5 — Explainability + outputs (owner: ?)
- [~] SHAP per class for each season's best model (focus: maize vs sugarcane, rice vs others in Kharif): `scripts/07_shap.py` written, not run yet
- [~] Results tables + figures: `scripts/08_build_report.py` written and tested on dev results
- [ ] Stretch: demonstration crop map for one well-sampled district (labelled as a demonstration)
- [~] Final report (`docs/report_text.md` → `docs/final_report.pdf`): methods written, answers pending + released feature dataset + code
