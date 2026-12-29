# Team Guide — Short Version

**Crop-type classification in Pakistan from Sentinel-1 and Sentinel-2 time series.** Read this in about 30
minutes. Every number is from our saved results. The long guide has the details if anyone needs them.

## 1. The project in five sentences

1. We predict the **crop or land cover** at a location from **satellite images only** (free Sentinel-1 radar + Sentinel-2 optical).
2. We learn from a national field survey: **136,764 points** (2022-23), **one model per season** — Rabi (winter, wheat) and Kharif (summer, rice/cotton).
3. Each point gets **193 features**: 6 monthly values of 16 bands + season statistics.
4. We **always test on whole districts the model never saw** (district-grouped 5-fold CV).
5. We answer 4 questions: does radar help? does a season of images beat one image? how much does a random split cheat? does boosting beat Random Forest?

**Best result:** tuned LightGBM, macro-F1 **0.591 (Rabi) / 0.590 (Kharif)**, kappa 0.72 / 0.78, accuracy 81% / 82%,
on unseen districts. Major crops F1: rice 0.96, wheat 0.93, cotton 0.88, sugarcane 0.89.

## 2. Data

| | Rabi (winter) | Kharif (summer) |
|---|---|---|
| Points / districts | **43,834** / 64 | **92,930** / 75 |
| Surveyed | March 2023 | August–September 2023 |
| Image window | Nov 2022 – Apr 2023 | May – Oct 2023 |
| Biggest class | Wheat 57% | Rice 39% |
| Classes modelled | 15 + `other` | 17 + `other` |

- Raw 136,822 rows → removed **58** (56 cotton stalk residues, 2 repeated points).
- **Survey date from the ID** (the `Date` column mixes formats). **397 crop spellings** → clean names.
- Classes with **< 300 points** → `other`, decided **inside each training fold** (so test data never influence the model).
- **Never used as input:** location, district, date, growth stage, `Code` — the model must recognise *crops*, not *places*.

## 3. Satellites and features

| | Sentinel-2 (optical) | Sentinel-1 (radar) |
|---|---|---|
| Measures | reflected sunlight: greenness, pigments, water | its own microwave echo: structure, moisture |
| Clouds | blocked → we mask with Cloud Score+ (keep ≥ 0.6) | sees through |
| We used | 10 bands + NDVI, EVI, NDWI (13) | VV, VH, VH−VV in dB (3) |

**Extraction (Google Earth Engine):** a **20 m circle** around each point, **monthly median** of clear images.
Missing months almost never happened (≤ 0.7% in Kharif August, 0% otherwise).

**193 features** = 16 bands × 6 months (96) + 6 statistics × 16 bands (96: max, min, mean, std, amplitude,
slope) + 1 (NDVI spread inside the circle). Names like `s2_ndvi_m07`.

**Key formulas**

- NDVI = (NIR − Red) / (NIR + Red). Dense crop ≈ 0.8, bare soil ≈ 0.1.
- EVI = 2.5 (NIR − Red) / (NIR + 6 Red − 7.5 Blue + 1). Does not saturate in dense crops; the **most used feature** in SHAP.

**Phenology (why a time series):** each crop has its own greenness calendar. Kharif median NDVI:

| | May | Jun | Jul | Aug | Sep | Oct | Season mean |
|---|---|---|---|---|---|---|---|
| Sugarcane | 0.47 | 0.62 | 0.71 | 0.71 | 0.72 | 0.69 | **0.65** |
| Maize | 0.26 | 0.23 | 0.28 | 0.55 | 0.65 | 0.43 | **0.42** |

In September they look alike (0.65 vs 0.72), but over the season they are completely different.

## 4. Validation, models, metrics

**District CV (our headline).** Survey points are a few hundred metres apart along roads. A **random split** puts
a test point's neighbours in training, so the model can recognise the *place*. We hold out **whole districts**
(5 folds, 11–17 districts each, seed 42, saved once and used by every model). Random CV is reported only to
measure how much it overstates.

**No leakage:** everything learned (the `other` merge, class weights, tuning) is fitted on training districts only.

**Models.**

- **Random Forest:** many deep trees built independently; they vote (bagging).
- **Gradient boosting** (LightGBM, XGBoost, CatBoost): small trees built one after another, each fixing the
  previous errors (F_m = F_{m−1} + η·h_m).
- **Reference model:** LightGBM, 60 rounds, learning rate 0.1, depth 5, balanced class weights.
- **Tuning:** nested — inside each training set, a district-grouped inner CV on a 25% sample chooses among 12
  random settings; then we refit on all training data and test once.

**Metric: macro-F1** = the average F1 over all classes, so small crops count as much as wheat.
Example: always predicting "wheat" gives **57% accuracy but macro-F1 0.04**. We also report **kappa**
(accuracy corrected for chance).

**Is a difference real?** We resample **whole districts 2,000 times** (bootstrap) and look at the 95% interval of
the difference, then apply **Holm correction** over our 9 main tests.
Rule: **supported** = corrected p < 0.05 **and** gain ≥ 0.01.

## 5. Results — the four questions

| Question | Rabi | Kharif | Verdict |
|---|---|---|---|
| **RQ1** S1+S2 vs S2 only | +0.032 [0.022, 0.041] | +0.034 [0.025, 0.042] | **Supported** |
| RQ1b larger gain in Kharif? | difference +0.002 [−0.012, 0.015] | | **Not supported** |
| **RQ2** season series vs single image | +0.216 [0.195, 0.235] | +0.245 [0.222, 0.262] | **Supported** (biggest effect) |
| **RQ3** random CV vs district CV | +0.075 [0.057, 0.089] | +0.084 [0.058, 0.105] | **Supported** |
| **RQ4** tuned LightGBM vs tuned RF | +0.004 [−0.003, 0.011] | +0.032 [0.020, 0.044] | Rabi **no**, Kharif **yes** |

**RQ1 — radar.** Fold means: S1 only 0.35, S2 only 0.54, both 0.57. Radar adds about 3 points in both seasons,
**not more in the monsoon**. Why: optical monthly composites were >99% complete even in August, so radar rarely
had to fill gaps. With only one image, radar's gain rises to 4–5 points.

**RQ2 — time.** One image near the survey date gives 0.35 / 0.32; the full season gives 0.57 / 0.57. Adding
months: Rabi 0.28 → 0.38 → 0.46 → 0.50 → 0.55 → 0.57 (gains get smaller at the end). Crops are recognised by
**how they change**, not by one snapshot.

**RQ3 — honest testing.** The same model scores random **0.68**, district **0.57**, held-out province ~**0.40**.
Crops grown in few districts lose most (groundnut, 7 districts: −0.22). The tested difference (0.075) is smaller
than 0.68 − 0.57 because the test compares like-for-like (see Q8 below).

**RQ4 — models.** Tuned: RF 0.585 / 0.560, LightGBM **0.591 / 0.590**. Tied in Rabi. In Kharif LightGBM wins on
macro-F1 but **not on accuracy** (+0.001) — its advantage is on the smaller crops. Tuning itself adds about +0.02.
Untuned: XGBoost 0.557 / 0.555, CatBoost 0.503 / 0.485. ⚠ **Tuned XGBoost/CatBoost are pending** (GPU machine).

![RQ2](../../results/report/figures/rq2_temporal.png)

## 6. Explainability and failures

**SHAP** splits each prediction into feature contributions (computed on held-out districts only).

- About **80% optical, 20% radar**.
- Rabi uses February–April greenness; Kharif uses August values and how much a field changes over the season.
- **Maize vs sugarcane:**
  - Kharif → season-mean EVI/NDVI (sugarcane green all season).
  - Rabi → April red-edge and the NDVI trend.
  - They are rarely confused (~1–2%).

**Where the model fails:**

| Weak class | F1 | Mostly predicted as |
|---|---|---|
| Millet (Kharif) | 0.16 | maize, sorghum |
| Chillies (Kharif) | 0.12 | cotton (65%) |
| Grassland / shrub | 0.22–0.39 | each other, barren, forest |
| Coriander (Rabi) | 0.00 | berseem |
| `other` | 0.34–0.41 | mixture by construction |

**Why macro-F1 is ~0.59:** it averages 18–19 classes equally. In Kharif, 70% of points are in classes with
F1 ≥ 0.87, but 7–8 small or mixed classes pull the average down.

**What we tried for rare crops (not adopted):**

| Experiment | Result |
|---|---|
| Duplicate onion/millet rows (RF) | millet recall 4.7% → 7.9%, onion precision 81% → 71%; macro-F1 +0.006 / +0.002 |
| SMOTE (synthetic rows) to 1,500 per class | LightGBM 0.570 → 0.585 (Rabi), 0.567 → 0.575 (Kharif) — within fold noise (SD ~0.03) |

**Lesson:** copies and interpolations of the same few districts add no new information about how a crop
looks in a **new** district. **Data augmentation** (time shifts, noise, month dropout) is **future work only**.

## 7. Limitations and future work

**Limitations:**
- One year only.
- Roadside sampling.
- Labels not independently audited.
- Rare crops in few districts.
- Province-level transfer is weak (~0.40).
- 25% tuning budget.
- Tuned XGBoost/CatBoost pending.

**Future work** (in priority order):
1. Test on another year.
2. Survey more districts for rare crops.
3. Label audit.
4. Phenology-based augmentation.
5. Better timing features (start/peak/end of season).
6. Temporal deep learning.

## 8. The 12 questions most likely to come up

1. **Why is macro-F1 only ~0.59?** It averages 18–19 classes equally; a few small or mixed classes are hard.
   The major crops reach 0.88–0.96, accuracy is 81–82%, and the baseline is 0.04.
2. **Why district CV?** Points cluster along roads; a random split lets neighbours leak and overstates by 7–8 points.
   District CV matches the real use: mapping places without survey data.
3. **How did you prevent leakage?** No location/date/stage inputs (blocked in code); everything learned is fitted
   on training districts only; tuning uses nested district CV; the same saved folds for all models.
4. **Does it learn crops or geography?** It never sees location; it is tested on unseen districts; SHAP shows it
   uses crop-calendar signals (Feb–Apr greenness for winter crops, August and seasonal change for summer crops).
5. **Why didn't radar help more in the monsoon?** Optical monthly composites were almost complete (≤ 0.7% missing),
   so there were few gaps to fill; radar helps more when optical data are thin (single image: +4–5 points).
6. **Why is LightGBM better only in Kharif?** Rabi is dominated by wheat with a clear calendar, and both models
   capture it. Kharif has more mid-sized crops with overlapping calendars; LightGBM is better on those (macro-F1),
   while accuracy is equal. (This is an explanation, not tested.)
7. **Why did SMOTE fail?** The gain was within noise; synthetic points sit between existing points from the same
   districts and add no new geographic variety.
8. **Why is the RQ3 difference 0.075, not 0.68 − 0.57 = 0.11?** The tests use pooled predictions and treat classes
   merged into `other` in either run as `other` in both. That is a like-for-like, conservative number.
9. **Why are all Holm p-values 0.005?** 0.0005 is the smallest p possible with 2,000 resamples; × 9 tests = 0.0045.
10. **Can it classify before harvest?** Partly: with the first 4 months, macro-F1 is ~0.50; the full season gives 0.57.
11. **Why no deep learning?** Gradient boosting is the strongest standard for tabular features, fast and explainable.
    Temporal deep learning is future work under the same protocol.
12. **What is new in your work?** Not a new algorithm: a rigorous, controlled evaluation on a large Pakistani survey.
    District CV throughout, measured leakage per crop, hypotheses fixed in advance with district bootstrap and Holm,
    and SHAP on unseen districts.

## 9. Do not say

- "XGBoost/CatBoost tuned results show…" → they are pending.
- "Radar is essential in the monsoon" → the gain is the same in both seasons.
- "LightGBM beats Random Forest" → only in Kharif, only on macro-F1.
- "SMOTE helped" → the gain was within noise.
- "We tried data augmentation" → it is future work only.
- "We made a crop map" → we didn't.
- "It works for other years or provinces" → untested / ~0.40.
- "The labels are verified" → no audit was done.
- Accuracy alone, or random-CV numbers presented as our performance.

## 10. Memorise

**136,764** points · **193** features · **20 m**, **6 months**, **5 district folds**, **seed 42** ·
best macro-F1 **0.59** (both seasons) · radar **+0.03** · season vs single **+0.22 / +0.25** · random-split leak
**+0.075 / +0.084** · boosting wins only in Kharif **+0.032** · tuning **+0.02**.
