# Implementation plan: answering the four research questions

Goal: run the experiments that answer RQ1–RQ4 under one fixed protocol, then build a final report from
saved results with one script. This plan comes after `docs/PLAN.md` Phases 0–4 as they stand on
2026-12-23. Its work packages (WP) replace the open items of Phases 2–5.

Read `AGENTS.md` first. Every rule there still applies. In particular: headline numbers use district
folds, everything fitted stays inside the fold, and comparisons use macro-F1 + kappa + per-class F1.

---

## 1. Starting point (what we already have)

| Item | State |
|---|---|
| Labels | `data/interim/labels.parquet`, Rabi 43,834 points / 64 districts, Kharif 92,930 / 75 districts |
| Features | 193 per season: 97 monthly (13 S2 bands/indices + 3 S1 bands × 6 months + `s2_ndvi_buffer_std`) + 96 season statistics |
| Survey dates | Rabi: all in March 2023. Kharif: Aug 2023 (49,491) and Sep 2023 (43,439). No missing dates |
| S2 gaps | Monthly composites are almost complete (≤ 1% missing, even in the Kharif monsoon) |
| Folds | `data/processed/folds_{season}.parquet`, 5 district folds + 5 random folds, seed 42 |
| Best result | LightGBM + SMOTE(1500) + sqrt weights: macro-F1 0.585 Rabi / 0.575 Kharif (district folds) |
| Leakage gap | RF macro-F1 random folds − district folds: +0.15 Rabi, +0.14 Kharif |
| Missing | Feature-set switch, single-date features, saved out-of-fold predictions, significance tests, tuning, SHAP |

Fold-to-fold std of macro-F1 is about 0.03, and most model differences so far are about 0.01–0.04. **So
the report can only claim a difference that the comparison statistics in §3 support.** This is the main
reason this plan adds saved predictions and a district bootstrap.

---

## 2. Hypotheses (fixed before running)

Write these into `docs/DECISIONS.md` before any run, so the report cannot be accused of choosing them
after seeing the results.

| ID | Hypothesis | Comparison (district folds, per season) |
|---|---|---|
| H1a | Fusing S1 and S2 beats S2 alone | `fused` − `s2`, season series |
| H1b | The fusion gain is larger in Kharif than in Rabi | (Δ Kharif) − (Δ Rabi) |
| H1c | The fusion gain is larger for single images than for monthly composites | Δ fusion at single date − Δ fusion with season series |
| H2 | A season-long monthly series beats a single image near the survey date | `season_series` − `single_date`, for `s2` and `fused` |
| H3 | District-grouped CV scores lower than random CV | random − district, same model and features |
| H4a | Tuned LightGBM beats tuned Random Forest | LightGBM − RF, fused season series |
| H4b | Maize and sugarcane are separated mainly by the timing of growth (monthly NDVI/red-edge and late-season S1), not by single-month brightness | SHAP on the maize and sugarcane classes (descriptive, no test) |

Primary tests (Holm-corrected together): H1a ×2 seasons, H1b, H2 (fused) ×2, H3 ×2, H4a ×2.
Everything else is secondary or descriptive and is labelled as such in the report.

---

## 3. Shared protocol (applies to every experiment)

### 3.1 Reference model for the feature questions (RQ1, RQ2, RQ3)
- **LightGBM with the current fixed settings** (`crop.models.lightgbm`), `balanced` sample weights,
  **no SMOTE**. Why: the SMOTE gain is within fold noise, SMOTE behaves differently per feature set
  (which would mix two effects), and a fixed model keeps the runs cheap. SMOTE stays an appendix
  result. Record this in `DECISIONS.md`.
- Repeat the key RQ1/RQ2 comparisons with **Random Forest** as a robustness check. If both models
  agree, the conclusion doesn't depend on the model.
- RQ4 uses **tuned** models (§ WP5), because it compares models.

### 3.2 Folds and labels
- Reuse the saved fold files for every run. The runner already checks this for boosters; extend the
  check to every run.
- Merging rare classes into `other` stays inside each fold (unchanged). The class list depends only on
  the training labels, so it is the same for every feature set and model within a fold. This is what
  makes paired comparisons valid.

### 3.3 Outputs of every run
Each run writes one folder `results/rq/<run_id>/` with:
- `config.json`: season, model, model params, feature set, temporal set, scheme, n_features, the list of
  feature columns, git commit, run time.
- `folds.csv`, `per_class.csv` (with precision and recall added), `confusion.csv`: as now.
- **`predictions.parquet`** (new): `point_id, district, province, fold, y_true, y_pred`, plus class
  probabilities for the reference model. About 1–3 MB each, **git-ignored** and regenerated from code.
  All comparison statistics come from these files, so we never need to retrain to compute a test.

### 3.4 Comparison statistics (`src/crop/compare.py`, new)
For models or feature sets A and B, scored on the same held-out points:
1. **Per-fold paired differences** (5 values): report all five and how many are > 0. With 5 folds this
   is descriptive only: the smallest possible two-sided Wilcoxon p is 0.0625.
2. **District cluster bootstrap (primary):** resample *districts* with replacement from the pooled
   out-of-fold predictions (2,000 replicates, seed 42), recompute macro-F1 and kappa for A and B on
   the same resample, and report Δ with a 95% percentile CI and a two-sided bootstrap p. Districts are
   resampled because points within a district are not independent.
3. **H1b and H1c (difference of differences):** bootstrap each season or setting independently and take
   the difference of the Δ distributions.
4. **McNemar on pooled correctness (secondary only):** this ignores clustering, so it supports the
   bootstrap and never replaces it.
5. Decision rule written in advance: a difference is **"supported"** if the Holm-adjusted bootstrap p is
   < 0.05 **and** |Δ macro-F1| ≥ 0.01. Otherwise the report calls the result "no clear difference".
- Macro-F1 for comparisons is computed over the **classes present in the fold's truth**, so A and B are
  scored on the same class set. The current `score()` also counts classes that appear only in
  predictions; keep it for the per-run tables but use the truth-only set inside `compare.py`, and
  record this in `DECISIONS.md`.

### 3.5 Naming
`run_id = {season}_{model}_{sensors}_{temporal}_{scheme}`, e.g. `Kharif_lightgbm_fused_series_district`.
Sensors: `s1 | s2 | fused`. Temporal: `series | month | single | first{k}`. Every run in §5 has an ID.

---

## 4. Work packages

### WP0: Consolidate branches and freeze inputs (½ day, blocks everything)
1. `git pull` on `master` (local `master` is 13 commits behind `origin/master`).
2. Merge `experiment/smote-boosting` into `master` (it contains `e5850e5`, the boosting comparison, plus
   SMOTE).
3. From `experiment/rare-crop-oversampling`, bring over only `results/cv/oversampling/` and its decision
   entry, added as a new dated entry. Don't merge the branch: it deletes the boosting results and
   overwrites the 2026-12-19 decision entry.
4. **Label map:** `experiment/gradient-boosting` changes 13 real entries in `src/crop/label_map.csv` and
   switches the file to CRLF line endings. Review the 13 changes as a team. If accepted, rebuild
   `labels.parquet` and the processed tables, then **rerun the baseline** (WP2 run R0). Every result
   in the final report must use the same label map. Normalise line endings with `.gitattributes`.
5. Finish the open Phase 1 item, the 200-record spot-check, and record findings in `DATA.md`. The report
   needs a sentence on label quality.
6. Put the submission date in `docs/PLAN.md` and assign WP owners.

**Done when:** one `master` holds all code and results, the label map is frozen, and the tests pass.

### WP1: Experiment infrastructure (1½ days, blocks WP2–WP5)
1. **`src/crop/feature_sets.py`**
   - `columns(season, sensors, temporal) -> list[str]` built from `crop.temporal` / `gee_features`.
   - `s2` = all `s2_*` columns including `s2_ndvi_buffer_std`. `s1` = all `s1_*`. `fused` = both.
   - `series` = 6 monthly values + 6 season statistics per band (current set).
   - `month` = the survey-month composite only (Rabi `m03`. Kharif: each point's own survey month,
     `m08` or `m09`, written into common columns `*_svm`). This is a proxy for a single image that
     needs no new Earth Engine work.
   - `single` = the single-date columns from WP3 (`*_sd`).
   - `first{k}` = only the first k months of the season, plus statistics recomputed on those k months
     (for the RQ2 curve).
   - Asserts that metadata (`lat`, `lon`, `district`, `province`, `orbit_pass`, `survey_date`, `stage`,
     day offsets) is never returned.
2. **`scripts/05_train_cv.py`**: add `--sensors`, `--temporal`, `--out results/rq/<run_id>` and
   `--save-predictions`. Keep the current defaults so the old commands still reproduce old results.
3. **`run_scheme`**: return the out-of-fold predictions (and probabilities) as well as the metrics, and
   add per-class precision and recall.
4. **`src/crop/compare.py`** (§3.4) and **`scripts/06_compare.py`**: given two run IDs, write
   `results/rq/compare/<A>__vs__<B>.csv`.
5. **`scripts/run_matrix.py`**: reads `results/rq/matrix.csv` (the table in §5), runs every missing run
   (skips finished ones), and logs failures. Same idempotent style as the Earth Engine script.
6. **Tests:**
   - feature sets are disjoint by sensor, contain no metadata, and have the expected column counts;
   - `first{k}` statistics match `band_stats` on the truncated array;
   - bootstrap gives Δ = 0 with a CI of [0, 0] for identical predictions, and is deterministic for a
     given seed;
   - predictions cover every point exactly once per scheme.
7. Run the whole matrix on the **dev sample** first (`--dev`) to time it and catch bugs, then on the
   full data.

**Done when:** `uv run python scripts/run_matrix.py --dev` finishes, and `06_compare.py` gives sensible
output on two dev runs.

### WP2: RQ1, S1 + S2 fusion vs S2 alone (1 day of runs and analysis after WP1)
**Runs:** R1–R6 and R1rf–R4rf in §5.
**Analysis:**
1. Table: macro-F1 / kappa (mean ± std over folds) for `s1`, `s2`, `fused` per season, with Δ(fused − s2)
   and its bootstrap CI. Tests H1a.
2. Difference of differences: Kharif Δ − Rabi Δ with CI. Tests H1b.
3. Per-class Δ F1 (fused − s2) for every class, both seasons, as a bar chart with bootstrap CIs. Expect
   rice, cotton and sugarcane in Kharif to matter most.
4. Once WP3 is done: the same Δ for single-date features (tests H1c). Monthly composites are almost
   gap-free even in the monsoon (§1), so **single dates are where radar's cloud independence should
   show**. Also report the share of points whose single S2 image is missing or cloudy per season.
5. From WP5 SHAP: the share of total |SHAP| from `s1_*` features per season and class (does the model
   actually use radar?).
**Figures:** `rq1_fusion_gain.png` (grouped bars per season), `rq1_per_class_delta.png`.
**Write-up:** one paragraph answering "yes/no, by how much, more in Kharif or not", including what the
monthly-composite caveat means.

### WP3: Single-date features and RQ2 (critical path: start on day 1)
**Earth Engine extraction** (`gee_features.py` + `scripts/03b_extract_single_date.py`):
1. For each district × survey date, filter S2 to survey date ± 15 days with the same Cloud Score+ mask.
   Add a band `closeness = −|image date − survey date|` in days, and take `qualityMosaic('closeness')`.
   This gives the nearest clear observation per pixel. Reduce inside the same 20 m circle (median).
   Output `s2_{band}_sd` and `s2_sd_days` (days from survey; **metadata, never a feature**).
2. Do the same for S1 (survey date ± 6 days, same orbit direction as the monthly features): `s1_{band}_sd`,
   `s1_sd_days`.
3. If no clear S2 image falls within ± 15 days, leave the values empty (NaN). Don't widen the window
   silently. Record how many points are affected.
4. Also export the **number of clear S2 observations per month** per point (`s2_nclear_mXX`, metadata).
   It supports the cloud argument in RQ1 and costs little extra in the same pass.
5. Same rules as the monthly run: batches by district × season, idempotent, failure log, settings file;
   the script refuses to mix settings. Do the dev sample first, then all points.
6. `04_build_dataset.py` joins `*_sd` columns. Add `results/feature_missing_sd_{season}.csv`.

**Runs:** R7–R14 in §5 (the `month` runs can start before the extraction finishes).
**Analysis:**
1. Table: `single` vs `month` vs `series`, for `s2` and `fused`, per season, with bootstrap Δ (series −
   single) → H2. `month` is the middle step: it shows how much comes from compositing a month versus
   seeing the whole season.
2. **Season-progress curve** (R15–R16): macro-F1 using months 1..k (k = 1…6) of the fused series. This
   shows how early in the season each map becomes reliable. Mark the survey month on the x-axis.
3. Per-class view: which crops need the full series (e.g. sugarcane, a year-round crop, vs annual crops)?
4. Report how far single images were from the survey date (median and IQR of `s2_sd_days`), and how
   F1 varies with that distance (descriptive).

**Caveat to state:** a single image near *each point's* survey date is an optimistic single-date
setting, since a real map would use one date for the whole region. Because of the § 3 metadata rule,
the day offset cannot act as a hidden feature.
**Fallback:** if the extraction isn't finished by the report freeze date, answer RQ2 with `month` vs
`series` plus the season-progress curve, and state clearly that `month` stands in for a single image.

### WP4: RQ3, district-grouped vs random CV (½ day, after WP1)
**Runs:** R17–R20 in §5. Random-fold runs for the reference LightGBM; RF random runs already exist but
are rerun with prediction saving.
**Analysis:**
1. Table: district vs random macro-F1 / kappa / accuracy for RF and LightGBM, both seasons, with the gap
   and its CI (the two schemes score the same points, so the bootstrap is paired by point).
2. **Per-class gap:** which classes lose most when districts are unseen? Classes concentrated in a few
   districts (e.g. onion, millet, sesame) should lose most. Plot gap against the number of districts a
   class occurs in.
3. **Per-district scores:** macro-F1 and accuracy for each held-out district, shown as a map (geopandas,
   district centroids sized by number of points) and a histogram. Name the worst districts and ask
   why: rare crops, an unusual province, or few points.
4. Stretch, only if time allows: leave-one-province-out (R21–R22). This is the hardest transfer test.
**Write-up:** "Random CV overstates macro-F1 by X (CI …). Headline numbers in this report are district
CV." This is the report's methodological contribution, so give it a full section.

### WP5: RQ4, boosting vs Random Forest + maize/sugarcane explanation (3–4 days, can start after WP1)
**5a. Nested tuning** (`src/crop/tuning.py`, `scripts/05b_tune_cv.py`):
- Outer loop: the saved 5 district folds (unchanged, so results are comparable with everything else).
- Inner loop: 3-fold `StratifiedGroupKFold` by district **on the outer training rows only**. The rare
  merge, label encoding and sample weights are all redone inside each inner fold.
- Search: random search, **the same budget for each model** (e.g. 20 configurations), chosen by inner
  macro-F1:
  - RF: `max_features` {sqrt, 0.2, 0.4}, `min_samples_leaf` {1, 2, 5, 10}, `max_depth` {None, 20, 30},
    300 trees.
  - LightGBM: `num_leaves` {15, 31, 63, 127}, `learning_rate` {0.03, 0.05, 0.1},
    `min_child_samples` {10, 20, 50, 100}, `colsample_bytree` {0.3, 0.5, 0.8}, `reg_lambda`
    {0, 1, 5}, rounds up to 2,000 with early stopping on the inner validation fold. The selected
    configuration keeps the median best round.
  - XGBoost: the equivalent grid. CatBoost: tune only if time allows; otherwise report it with fixed
    settings and say so (it was clearly weakest untuned).
  - Weighting {balanced, sqrt} as one of the searched options, so the class-weight choice is also made
    inside the fold.
- Refit the chosen configuration on all outer training rows, score the outer test fold, and save the
  chosen parameters per fold (`tuning.csv`). If the parameters vary wildly across folds, the report says
  so.
- **Time limit:** first time one tuned run on the dev sample. If the full run takes more than ~8 h per
  model and season, tune on a 30% district-stratified subsample of the **outer training rows** (still
  inside the fold).
  - **Never tune on the dev sample and evaluate on full data**: dev points are also in the full test
    folds, so that would leak.
  - Record whichever option is used in `DECISIONS.md`.

**5b. Model comparison** (runs R23–R30): tuned RF, LightGBM, XGBoost (CatBoost) on fused series, district
folds, both seasons, plus the untuned results as "before tuning" rows. Report it as a table with
bootstrap Δ (LightGBM − RF) → H4a, plus training time per fold (a practical point for national
mapping).

**5c. SHAP** (`scripts/07_shap.py`):
- For each outer fold, use that fold's tuned LightGBM and `shap.TreeExplainer` on held-out rows: all held-out
  maize and sugarcane points plus a class-stratified sample of up to 3,000 others. Never explain on the
  training rows. Aggregate across folds.
- Outputs per season:
  1. Top-20 features by mean |SHAP| per class (beeswarm for maize, sugarcane, rice, wheat).
  2. |SHAP| **grouped** by sensor (S1/S2), by band and by month. Use these as heatmaps: band × month for
     maize and sugarcane. This also gives RQ1 evidence.
  3. **Maize vs sugarcane:**
     - confusion counts in both directions, per season;
     - SHAP of the features that separate them (difference in mean SHAP between the two classes for the
       sugarcane output);
     - dependence plots for the top 3;
     - **median monthly NDVI, red-edge (B05/B06) and VH profiles with IQR bands** for the two crops, the
       figure that makes the explanation visible. Sugarcane stays green all season; maize has a short
       peak.
  4. The same for rice vs others in Kharif (proposal requirement).
- SHAP explains model behaviour. It doesn't prove what causes the crop differences, so the report words
  it that way.

### WP6: Report build (2 days, starts with the WP2 tables, finished after everything else)
`scripts/08_build_report.py`, built the same way as `scripts/make_smote_report.py` (HTML → PDF from
saved results only). It never trains anything.
- Inputs: `results/rq/**`, `results/rq/compare/**`, SHAP outputs. Writes
  `results/report/tables/*.csv`, `results/report/figures/*.png` and **`docs/final_report.pdf`**.
- Every number in the text is read from a results file, not typed by hand. Use a small template
  with placeholders, so rerunning an experiment updates the report.
- Outline:
  1. Summary: the four answers in four sentences, each with its number and CI.
  2. Data: survey, cleaning rules, class counts per season, label quality spot-check.
  3. Features: S1/S2 processing, monthly composites, statistics, single-date extraction.
  4. Validation protocol: district folds, in-fold rare merge, weights, bootstrap, Holm, decision rule.
     Short, but complete enough that a reviewer can check for leakage.
  5. RQ1 · 6. RQ2 · 7. RQ3 · 8. RQ4 (each: question → setup → table → figure → answer → caveats).
  9. Per-class results and confusion matrices of the final model per season.
  10. Limitations: one survey year; survey-date timing; monthly composites hide clouds; labels from
      surveyor text; `other` class definition.
  11. Reproducibility: the exact commands, the git commit, and the seed.
  - Appendix: SMOTE and rare-crop oversampling experiments; untuned model comparison.
- Optional stretch (only after everything above): demonstration crop map for one well-sampled district,
  clearly labelled as a demonstration.

---

## 5. Experiment matrix

All runs use district folds unless the scheme says otherwise. LGB = reference LightGBM (§3.1). Each row
is run for **both seasons** (so the IDs below are per season, e.g. `Rabi_R1`).

| Run | RQ | Model | Sensors | Temporal | Scheme | Notes |
|---|---|---|---|---|---|---|
| R0 | — | LGB | fused | series | district | Rerun of current best without SMOTE, with predictions saved; check it matches 0.570 / 0.567 |
| R1 | 1 | LGB | s2 | series | district | |
| R2 | 1 | LGB | s1 | series | district | |
| R3 | 1 | LGB | fused | series | district | = R0 |
| R1rf–R3rf | 1 | RF | s2 / s1 / fused | series | district | Robustness |
| R7 | 2 | LGB | s2 | month | district | No new extraction needed |
| R8 | 2 | LGB | fused | month | district | |
| R9 | 2 | LGB | s2 | single | district | Needs WP3 |
| R10 | 2 | LGB | fused | single | district | Needs WP3 (also feeds H1c) |
| R11 | 1/2 | LGB | s1 | single | district | Needs WP3 |
| R12–R14 | 2 | RF | s2 single, fused single, fused month | — | district | Robustness |
| R15 | 2 | LGB | s2 | first1…first6 | district | Season-progress curve (6 runs) |
| R16 | 2 | LGB | fused | first1…first6 | district | (6 runs) |
| R17 | 3 | LGB | fused | series | random | |
| R18 | 3 | RF | fused | series | random | Rerun with predictions |
| R19 | 3 | RF | fused | series | district | Rerun with predictions (= R3rf) |
| R20 | 3 | LGB | s2 | series | random | Gap for S2-only as well |
| R21–R22 | 3 | LGB, RF | fused | series | province | Stretch: leave-one-province-out |
| R23–R26 | 4 | tuned RF, LGB, XGB, CatBoost | fused | series | district | Nested tuning (WP5) |
| R27–R30 | 4 | tuned LGB | s2, fused | series | random + district | Only if the tuned model changes the RQ1/RQ3 conclusions |

Runs without tuning take minutes each (measure on dev). Tuning (R23–R26) is the only expensive block.

---

## 6. Schedule and owners

The deadline is not set yet (`docs/PLAN.md`). Days below are working days from the start; set real
dates once the deadline is known. Four tracks run in parallel:

| Day | Track A: infrastructure + RQ1/RQ3 | Track B: Earth Engine + RQ2 | Track C: tuning + RQ4 | Track D: SHAP + report |
|---|---|---|---|---|
| 1 | WP0 consolidation, label map review | WP3 extraction code, dev sample | Review WP1 design; tuning code skeleton | Spot-check 200 records; report template |
| 2 | WP1 feature sets, predictions, compare | Dev extraction checked; start full extraction | WP5a tuning code + tests | Report skeleton on dev results |
| 3 | WP1 matrix runner; dev matrix | Full extraction running; R7, R8, R15, R16 | Time tuning on dev; choose budget | SHAP script on dev |
| 4 | Full runs R0–R3, R1rf–R3rf, R17–R20 | Full extraction running | Tuning R23–R24 (RF, LGB) | Data + protocol sections |
| 5 | WP2 + WP4 analysis, figures | Join `*_sd`; R9–R14 | Tuning R25–R26 | SHAP on tuned LightGBM (when ready) |
| 6 | Stretch: R21–R22 | WP3 analysis, figures | WP5b comparison | Maize/sugarcane figures |
| 7–8 | Write RQ1 + RQ3 sections | Write RQ2 section | Write RQ4 section | Assemble, check every number traces to a file |
| 9 | **Results freeze**: no more runs | | | Final PDF, team review |
| 10 | Buffer | | | Submit |

Critical path: **WP0 → WP1 → everything else**, and **WP3 extraction → R9–R14**. If the extraction
slips past day 6, use the RQ2 fallback (WP3).

---

## 7. Risks and fallbacks

| Risk | Effect | Fallback |
|---|---|---|
| Label map changes after runs | Results don't match labels | Freeze in WP0; R0 check against old numbers |
| Single-date extraction slow / quota | RQ2 incomplete | `month` vs `series` + season-progress curve, stated clearly as a proxy |
| Many points lack a clear S2 image near the survey date (Kharif monsoon) | Single-date S2 weak | That is a result (supports H1c), not a failure; report the share |
| Nested tuning too slow | RQ4 late | 30% subsample of outer training rows; tune RF + LightGBM only; CatBoost untuned |
| Differences too small to detect | "No clear difference" answers | Fine: decision rule fixed in advance; report CIs, not just means |
| A number looks too good (e.g. district macro-F1 > 0.95) | Possible leakage | Stop, check feature lists in `config.json` and the fold assignment before reporting |
| Results produced on different code versions | Report not reproducible | `config.json` stores the git commit; report build refuses runs from a different label map |

---

## 8. Done-when checklist for submission

- [ ] All runs in §5 (except stretch rows) have `config.json` + `predictions.parquet` from the same commit
      and label map
- [ ] Each hypothesis H1a–H4a has a comparison file with Δ, CI, Holm-adjusted p and the decision-rule
      verdict
- [ ] Every RQ section has a table, a figure and a one-paragraph answer that quotes numbers from files
- [ ] SHAP figures for maize vs sugarcane (both seasons) and rice vs others (Kharif)
- [ ] Per-class F1 tables and confusion matrices for the final model per season
- [ ] `DECISIONS.md` entries: hypotheses, reference model, comparison statistics, single-date definition,
      tuning protocol, SMOTE status
- [ ] `docs/PLAN.md` checkboxes updated; `uv run pytest` and `ruff` pass
- [ ] `docs/final_report.pdf` rebuilt by one command from saved results; feature dataset and code ready to
      release as the proposal promised
