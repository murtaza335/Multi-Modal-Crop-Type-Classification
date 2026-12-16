# Project plan

Status legend: `[ ]` todo · `[~]` in progress · `[x]` done. Owners are placeholders — fill in at the first team meeting.
Deadline / submission date: **TBD** (add here once known, then back-plan the phases).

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
- [ ] Load xlsx, parse survey date from `ID`; flag the ~2,085 rows without an ID date
- [ ] Crop-name mapping table `src/crop/label_map.csv` (397 raw descriptions → canonical names)
- [ ] Level-1 (`land_class`) and level-2 (`crop`) labels; merge classes < ~300 clean points into `other`
- [ ] Drop exact duplicates and ambiguous rows; coordinate sanity check (inside Pakistan, inside its district)
- [ ] Recover `route_id` from `ID`
- [ ] Spot-check 200 random records; record findings in DATA.md
- [ ] 20k stratified development sample (by season × class × province)
- [ ] Tests for date parsing and name mapping

**Done when:** label counts per season/class match DATA.md expectations and the tests pass.

## Phase 2 — Feature extraction in Earth Engine (owner: ?) — start early, it is the slow part
- [ ] Upload points (dev sample first) as an EE table asset
- [ ] S2: SR harmonized, cloud mask (SCL or Cloud Score+), monthly median, bands + NDVI/EVI/NDWI
- [ ] S1: GRD IW, VV, VH, VH/VV ratio, monthly median (dB), consistent orbit handling
- [ ] Buffer median per point (e.g. 20–30 m) + buffer heterogeneity flag
- [ ] Season windows: Rabi Nov 2022–Apr 2023, Kharif May–Oct 2023
- [ ] Single-date features (nearest clear image to survey date) for RQ2
- [ ] Batch export by district × season; idempotent; failure log
- [ ] Scale to all points

**Done when:** every labelled point has a feature row (or a recorded reason it doesn't).

## Phase 3 — Dataset + temporal features (owner: ?)
- [ ] Join features to labels; missing-month handling (NaNs allowed for tree models; record % missing per month)
- [ ] Per-band stats: max, min, mean, std, amplitude, slope
- [ ] Feature-set definitions: `s2`, `s1`, `fused` × `season_series`, `single_date`

## Phase 4 — Modelling + validation (owner: ?)
- [ ] CV module: district-grouped 5-fold (main) and random 5-fold (comparison); same folds reused across models
- [ ] Baseline (majority class), Random Forest, XGBoost, LightGBM, CatBoost — class weights, tuning inside folds
- [ ] Metrics: macro-F1, kappa, per-class F1, confusion matrices; paired comparison across folds
- [ ] Ablations (RQ1, RQ2) per season
- [ ] Stretch: leave-one-province-out; stacking ensemble

## Phase 5 — Explainability + outputs (owner: ?)
- [ ] SHAP per class for each season's best model (focus: maize vs sugarcane, rice vs others in Kharif)
- [ ] Results tables + figures in `results/`
- [ ] Stretch: demonstration crop map for one well-sampled district (labelled as a demonstration)
- [ ] Final report + released feature dataset + code
