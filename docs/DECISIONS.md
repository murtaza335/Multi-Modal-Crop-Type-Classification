# Decision log

Append-only. Newest at the bottom. Format: date · decision · why · who.
Changing an earlier decision = a new entry that references the old one.

## 2026-12-02 · From the proposal
- **One model per season** (Rabi, Kharif): wheat is Rabi-only, rice is Kharif-only; mixing seasons confuses the label space.
- **District-grouped 5-fold CV is the headline metric**; random 5-fold only reported alongside to quantify leakage.
- **Labels from text columns** (`Land`, `Description`); numeric `Code` ignored (mixes classes).
- **Survey date from `ID`**, not the `Date` column.
- **Growth stage is not a feature** (unavailable when mapping a new area).
- **Season windows**: Rabi Nov 2022–Apr 2023, Kharif May–Oct 2023, matched to label season.
- **Models**: majority baseline, RF, XGBoost, LightGBM, CatBoost. RBF-SVM dropped (doesn't scale to >100k rows). Stacking = stretch.
- **Imbalance**: class-weighted loss first; SMOTE optional, inside training folds only.
- **Metrics**: macro-F1, Cohen's kappa, per-class confusion matrices, paired comparisons across folds.
- **Develop on ~20k stratified sample**, then scale to all points.

## 2026-12-07 · Repo setup
- **Python 3.12 via uv** (system 3.14 too new for some geo/ML wheels).
- **Earth Engine via Python API** (`earthengine-api`) so extraction is scripted and reproducible; JS editor only for quick inspection.
- **Parquet** for intermediate tables.

## 2026-12-18 · Label names and rare classes
- **Spelling list** `src/crop/label_map.csv` maps the 395 trimmed descriptions to canonical names (draft until a team member reviews it). Combined descriptions map to `Mixed / intercrop`.
- **Classes with fewer than ~300 points per season become `other`**, including mixed cropland rows. The count is taken inside each training fold; `labels.parquet` keeps the real names. This replaces the DATA.md wording that stores `other` in the saved label.
- **The current raw workbook is treated as the original.** Survey dates come from the `ID`, so its `Date` cell formats do not affect cleaning.
- **Only cropland rows use the description.** Every other `Land` class (orchard, built-up, water, etc.) is the label itself, so orchard stays one class and the 147 melon/watermelon/strawberry/pumpkin/lotus rows filed there are kept.
- **Cotton stalk residues (56 Rabi rows) are excluded**: not a growing crop.
- **`route_id` is dropped.** 86 of the 852 five-part ID groups span more than one district, so the ID parts do not define a route.
- **Rows set aside go to `labels_excluded.parquet`** with a reason, so `labels.parquet` holds only usable rows.
- **Apple chilli, apple chilly and apple grass are treated as mixed.** `FODDER KIRING`, `HARDAL` and `Jinber Khashak` fall into `other` under the 300 rule.

## 2026-12-18 · Earth Engine feature extraction (defaults, change by a new entry)
- **Circle around each point: 20 m radius**, median of the pixels inside; plus `s2_ndvi_buffer_std` (spread of season-median NDVI inside the circle) as a heterogeneity measure.
- **Sentinel-2 cloud masking: Cloud Score+** (`cs_cdf` >= 0.6) on `S2_SR_HARMONIZED`. Bands B2-B8A, B11, B12 plus NDVI, EVI, NDWI; monthly median of clear images.
- **Sentinel-1: IW, VV and VH in dB plus VH-VV; one orbit direction per district and season** (the one with more images), so the series is consistent within a district. Monthly median.
- **Missing months stay empty (NaN)**, never filled; tree models can handle them.
- **Points are sent to Earth Engine in chunks of 300**, results saved locally per district and season, so no Earth Engine table asset is uploaded. Files go in `data/features/dev/` or `data/features/full/` with the settings used in `extraction_settings.json`; the script refuses to mix settings.
- **Model inputs are only the `s1_*` / `s2_*` feature columns.** `lat`, `lon`, `district`, `province` and `orbit_pass` (constant within a district and season) are kept as metadata only, because they would let a model recognise places instead of crops.
- **Season summary measures (2026-12-18).** For each of the 16 bands (13 S2 incl. NDVI/EVI/NDWI, 3 S1) six statistics over the season's months, named `{sensor}_{band}_{stat}`: `max`, `min`, `mean`, `std` (population), `amp` (max - min), `slope` (least-squares change per month). Missing months are skipped; a statistic is NaN if too few months remain. They use only the point's own values, so computing them before the CV split cannot leak. Added to `data/processed/{season}.parquet` by `04_build_dataset.py` (97 monthly + 96 summary columns; `crop.temporal.model_input_names`). Summary columns belong to the `season_series` feature sets only.
- Not built yet: single-date features near the survey date (RQ2).

### Cross-validation setup (2026-12-18)
- **Folds:** 5 folds, assigned once with `SEED = 42` and saved as `data/processed/folds_{season}.parquet` (`district_fold`, `random_fold`). District folds use `StratifiedGroupKFold` (groups = district, stratified on `label`); random folds use `StratifiedKFold`. Every model uses the same folds. Headline numbers are the district folds; random folds are reported next to them as the leakage measure.
- **"Other" rule inside each fold:** a class is kept if the training rows hold at least `300 x n_train / n_full_season` examples (the 300-point rule scaled to the training share and to the sample size, so it means the same on the 20k dev sample and on all points). Everything else, in train and test, becomes `other`; decided from training labels only.
- **Metrics:** macro-F1 (over classes present in the fold's truth or predictions), Cohen's kappa, accuracy (shown, never alone), per-class F1, pooled confusion matrix. Written to `results/cv/`.
- **First models:** majority-class baseline and Random Forest (300 trees, balanced subsample class weights, NaN handled natively). Inputs: all monthly features + season statistics (fused, season series); feature-set ablations come later.

## Open questions
- [~] Buffer radius for point medians (20 m? 30 m?) — check against typical field size. Default chosen 2026-12-18 (see above); revisit if results are poor.
- [~] S2 cloud masking: SCL vs Cloud Score+. Default chosen 2026-12-18 (see above); revisit if results are poor.
- [~] S1: mix ascending/descending orbits or pick one per district? Default chosen 2026-12-18 (see above); revisit if results are poor.
- [ ] Exact "other" threshold per season (~300 points).
- [ ] Fate of the 2,085 rows without an ID date.
- [ ] Grouping: district vs route — district is the plan; route-grouped CV could be an extra comparison.

## 2026-12-19 · Rare-crop oversampling experiment

- Compare the existing class-weighted Random Forest with the same forest trained on randomly duplicated
  onion rows for Rabi and millet rows for Kharif. Double the target count by sampling with replacement
  within each training fold, after deciding which labels to keep using the original training counts.
- Use the existing five district folds for both arms and score the original held-out rows. Add precision
  and recall to the per-class results to measure whether gains in detection come with more false positives.
- Run `uv run python scripts/05_train_cv.py --oversampling-experiment` for both seasons. Add `--dev` for
  a smoke test. Results are written to `results/cv/oversampling/`.
- On the full data, pooled millet F1 rose from 0.076 to 0.115 and improved in all five folds, with
  recall rising from 4.7% to 7.9%. Pooled onion F1 moved from 0.297 to 0.301, with recall rising
  from 18.2% to 19.1% and precision dropping from 81.1% to 71.1%.
- Mean macro-F1 moved from 0.5495 to 0.5553 in Rabi and from 0.5301 to 0.5320 in Kharif. Mean
  Cohen's kappa moved from 0.6765 to 0.6797 in Rabi and from 0.7706 to 0.7702 in Kharif.
