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

## 2026-12-19 · Gradient boosting on original survey rows

- Compare LightGBM, CatBoost and XGBoost with the saved weighted Random Forest on identical district
  folds and 193 seasonal features. Check saved fold assignments before training. Keep missing values.
- Fit label encoding and inverse-frequency sample weights on the merged training labels of each fold.
  Each survey point appears once in its original training partition. Use fixed settings for this first
  comparison (60 rounds, depth 5, learning rate 0.1, feature sampling 0.5). Tuning remains a separate step.
- Run `uv run python scripts/05_train_cv.py --district-only --models lightgbm,catboost,xgboost`.
  Add `--dev` for the development sample. Configurations, fold metrics, per-class F1 and pooled
  confusion matrices are in `results/cv/district_lightgbm_catboost_xgboost/`.
- The configuration records estimator constructor parameters. XGBoost's classifier changes its default
  `binary:logistic` objective to `multi:softprob` at fit time for the multiclass labels in every fold.

## 2026-12-21 · SMOTE oversampling experiment (branch `experiment/smote-boosting`)

- **Setup.** Inside each training fold, after the rare-class merge, every class with fewer than 1500 rows is raised to 1500 with SMOTE (`crop.oversampling.smote_rows`, k = 5). The `other` class is never oversampled. Held-out districts are untouched. SMOTE runs on median-imputed, standardised training rows; each synthetic row then takes the missing-month pattern of a real row of its class, so boosters cannot tell real from synthetic by "no gaps".
- **Variants.** Sample weights `sqrt` (square root of inverse frequency) and `none`, compared with the earlier `balanced` weights without SMOTE. Same district folds, same 193 features, same booster settings. Output: `results/cv/district_lightgbm_xgboost_catboost_smote1500_{sqrt,none}/`.
- **Result (district folds, macro-F1, LightGBM).** Rabi 0.570 -> 0.585 (sqrt) / 0.583 (none); Kharif 0.567 -> 0.575 (sqrt) / 0.565 (none). Kappa and accuracy rise more (precision recovers, recall drops slightly). Fold-to-fold std is about 0.03, so the macro-F1 gain is within noise. CatBoost is worse than the other two with SMOTE.
- **Conclusion.** SMOTE with softer weights trades a little rare-class recall for precision, which addresses the over-calling, but does not clearly lift macro-F1. Not adopted as default; decide after threshold tuning and feature work.

## 2026-12-19 · Rare-crop oversampling experiment (branch `experiment/rare-crop-oversampling`, results only)

Brought over on 2026-12-23 without merging the branch (it would delete the boosting results and overwrite the
2026-12-19 boosting entry above).

- Compare the class-weighted Random Forest with the same forest trained on randomly duplicated onion rows
  (Rabi) and millet rows (Kharif): the target count is doubled by sampling with replacement inside each
  training fold, after the rare-class merge. Same five district folds; held-out rows untouched.
- Full data: pooled millet F1 0.076 -> 0.115 (recall 4.7% -> 7.9%); onion F1 0.297 -> 0.301 (recall
  18.2% -> 19.1%, precision 81.1% -> 71.1%). Mean macro-F1 0.5495 -> 0.5553 (Rabi), 0.5301 -> 0.5320
  (Kharif). Within fold noise; not adopted. Results in `results/cv/oversampling/`.

## 2026-12-23 · Research-question protocol (see `docs/RESEARCH_PLAN.md`)

Fixed before any of the research-question runs.

- **Hypotheses.**
  - H1a: fused S1+S2 beats S2 alone.
  - H1b: the fusion gain is larger in Kharif than in Rabi.
  - H1c: the fusion gain is larger with single-date images than with monthly composites.
  - H2: the season series beats a single image near the survey date.
  - H3: district-grouped CV scores lower than random CV.
  - H4a: LightGBM beats Random Forest, both tuned inside the folds.
  - H4b (descriptive): maize and sugarcane are separated mainly by the timing of growth.
  - Primary family, Holm-corrected together: H1a×2 seasons, H1b, H2 (fused)×2, H3×2, H4a×2.
- **Reference model for RQ1–RQ3:** LightGBM with the fixed settings in `crop.models.lightgbm`,
  `balanced` sample weights, **no SMOTE**. The SMOTE gain (2026-12-21) is within fold noise and would
  interact with the feature set. Random Forest repeats the main comparisons as a robustness check.
- **Comparison statistics.**
  - Out-of-fold predictions are saved per run.
  - Primary: a district cluster bootstrap (2,000 replicates, seed 42) of the difference in macro-F1 and
    kappa between two runs on the same points, with a two-sided bootstrap p and Holm correction across
    the primary family.
  - A difference is called *supported* only if the adjusted p < 0.05 **and** |Δ macro-F1| ≥ 0.01.
  - Per-fold differences and McNemar are reported as secondary information.
  - Macro-F1 inside comparisons is taken over the classes present in the truth, so both runs are scored
    on the same class set.
- **Single date:** for each point, the nearest clear S2 observation within ±15 days of its survey date
  (per pixel, Earth Engine `qualityMosaic` on closeness), and the nearest S1 observation within ±6 days in
  the district's orbit direction. The same 20 m circle median. Days from the survey date are metadata,
  never a feature.
- **Survey-month composite** (`*_svm`): the monthly composite of the point's survey month. This is a
  single-month stand-in for a single image that needs no new extraction.
- **Tuning (RQ4):** nested. The outer loop is the saved district folds. The inner loop is a 3-fold
  `StratifiedGroupKFold` by district on the outer training rows only, with the rare merge and weights
  redone inside each inner fold. Each model gets the same random-search budget, selected on inner
  macro-F1. Never tune on the development sample and score on the full data (dev points sit in the full
  test folds).
- **Label map frozen** at the version on `master`, the one every saved result was produced with. The 13
  changed rows on `experiment/gradient-boosting` are not applied; adopting them needs a team review and
  a rerun of every run.

## 2026-12-23 · Tuning budget (RQ4)

- The nested search (12 random configurations x 3 inner district folds per outer fold) runs on a **25% sample of
  each outer training set, drawn within every district** (`--tune-fraction 0.25`). Full-size inner searches were
  timed at about 30-40 h on the project laptop; 25% is about 10-12 h. The chosen configuration is refitted on
  100% of the outer training rows and tested once on the held-out districts, so tuning never sees test data.
  Boosters stop early on the inner validation fold (up to 800 rounds, patience 30); the refit uses the median
  best round count. Decided by the project owner, 2026-12-23.
- **Comparisons across fold schemes (H3, added 2026-12-23).** Random, district and province folds merge different
  rare classes into `other`, so one point can be `Onion` in one run and `other` in the other. For such a
  comparison, every class merged in either run is treated as `other` in both runs (truth and predictions); the
  merged classes are listed in `hypotheses.csv` (`merged_for_comparison`). Comparisons on the same folds are
  unaffected.

## 2026-12-23 · Two machines and GPU for XGBoost / CatBoost (RQ4)

- **Split of the full runs.**
  - The laptop (12 CPU cores) runs every untuned row of `results/rq/matrix.csv` plus tuned Random Forest
    (R23) and tuned LightGBM (R24).
  - A second machine with a CUDA GPU runs tuned XGBoost (R25) and tuned CatBoost (R26) with `--device cuda`.
  - Every primary comparison (RQ1-RQ3, H4a = LightGBM vs RF) stays within the laptop; the GPU runs enter only
    secondary comparisons (H4-xgb, H4-cat). Each run's `config.json` records `device_used` and `machine`.
- **Same environment check.** Before running, the second machine runs `scripts/check_machine.py`, which refits the
  reference LightGBM on CPU and must reproduce the committed fold scores exactly (tolerance 1e-6). The laptop
  passed with difference 0.
- **CatBoost on GPU has no `rsm`** (column sampling is unsupported on GPU for multiclass). It is dropped from
  CatBoost's search space and settings on GPU; the report states this. Random Forest and LightGBM always run on
  CPU (scikit-learn has no GPU forest, cuML's forest cannot take missing values, and LightGBM's GPU mode is
  rarely faster at this table size).
- If the second machine fails the check, or has no usable GPU, the laptop runs R25 and R26 on CPU afterwards.
