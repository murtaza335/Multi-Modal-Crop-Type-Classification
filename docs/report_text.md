# Crop-type classification in Pakistan from Sentinel-1 and Sentinel-2 time series

Final report · Muhammad Murtaza, Huzaifa Naeem, Ayan ur Rehman, Hammad Asim Kayani · built by `scripts/08_build_report.py` from saved results

<!-- Numbers in double braces are filled from results files by scripts/08_build_report.py. Do not type numbers by hand. -->

## Summary

{{answer.summary}}

{{table:hypotheses_primary}}

## 1. Data and labels

The labels come from a field survey of 136,822 georeferenced observations from 2022-23. Each label is read from the text columns: the level-1 land class, and for cropland the cleaned crop name. The numeric code column mixes classes and is not used. Survey dates come from the observation ID, not the spreadsheet's date column. After cleaning, 136,764 rows are usable (56 cotton stalk residue rows and 2 repeated points are set aside). The Rabi (winter) season has 43,834 points in 64 districts, all surveyed in March 2023. The Kharif (monsoon) season has 92,930 points in 75 districts, surveyed in August and September 2023.

There is **one model per season**, because wheat grows only in Rabi and rice only in Kharif. Inside every training fold, a class with fewer than 300 points per season (scaled to the training share) is merged into `other`; the merge is decided from the training labels only. Growth stage is never a feature, because it would not exist when mapping a new area.

## 2. Features

Every point is described by the median of the pixels inside a 20 m circle around it.

- **Sentinel-2 (optical):** surface reflectance (bands B2–B8A, B11, B12) plus NDVI, EVI and NDWI. Cloudy pixels are removed with Cloud Score+ (`cs_cdf` ≥ 0.6), and each month is the median of the clear images.
- **Sentinel-1 (radar):** VV and VH backscatter in dB plus their difference, from one orbit direction per district and season, as a monthly median.
- **Season series:** six monthly values per band (Rabi November–April, Kharif May–October), plus six statistics per band over the season: maximum, minimum, mean, standard deviation, amplitude and slope. Together with the spread of NDVI inside the circle, that is 193 features.
- **Survey-month composite:** the monthly composite of the point's own survey month (16 values).
- **Single image:** for each point, the clear Sentinel-2 observation nearest its survey date (within ±15 days, chosen per pixel), and the nearest Sentinel-1 image (within ±6 days) in the same orbit direction (16 values). The number of days between image and survey is recorded but is never a feature.

Missing months stay empty; the tree models handle missing values natively.

{{table:rq2_single_date_coverage}}

## 3. Validation protocol

- **Headline numbers hold out whole districts.** Districts are split into 5 folds (`StratifiedGroupKFold`, seed 42), and a model is always tested on districts it has never seen. Random 5-fold CV is reported only to measure how optimistic it is (RQ3). Every run uses the same saved folds.
- **Everything fitted stays inside the fold:** the rare-class merge, label encoding, class weights and hyperparameter tuning.
- **Tuning (RQ4)** is nested. Inside each outer training set, 12 random setting combinations per model are compared on 3 inner folds that are also split by district. To keep the computation feasible, the inner search uses a 25% sample of the outer training rows, drawn within every district. The chosen setting is then refitted on all outer training rows and tested once on the held-out districts.
- **Hardware.** Random Forest and LightGBM were trained on CPU. Tuned XGBoost and CatBoost were trained on a CUDA GPU on a second machine, after that machine reproduced the reference results exactly. CatBoost on GPU does not support column sampling (`rsm`), so that setting is absent from its search. Each run records its device.
- **Reference model for RQ1–RQ3:** LightGBM with fixed settings and class-balanced weights. Random Forest repeats the main comparisons as a check.
- **Metrics:** macro-F1 (each class counts equally), Cohen's kappa and per-class F1. Overall accuracy is shown but never on its own, because wheat and rice dominate the seasons.
- **Is a difference real?** Both runs score the same held-out points. Whole districts are resampled with replacement 2,000 times, and both runs are re-scored on each resample. This gives a 95% interval and a p-value for the difference in macro-F1 that respect the fact that points within a district are alike. The nine primary tests are Holm-corrected together. A difference is called *supported* only if the corrected p < 0.05 **and** it is at least 0.01 macro-F1. The hypotheses and this rule were written down before the runs (`docs/DECISIONS.md`, 2026-12-23).

## 4. RQ1 · Does adding Sentinel-1 radar to Sentinel-2 help, and more in Kharif?

{{table:rq1_sensors}}

{{figure:rq1_sensors}}

- Fusion vs S2 alone, Rabi: Δ macro-F1 {{H1a.Rabi.delta}}, 95% CI {{H1a.Rabi.ci}}, Holm p {{H1a.Rabi.p_holm}}: **{{H1a.Rabi.verdict}}**.
- Fusion vs S2 alone, Kharif: Δ {{H1a.Kharif.delta}}, CI {{H1a.Kharif.ci}}, Holm p {{H1a.Kharif.p_holm}}: **{{H1a.Kharif.verdict}}**.
- Larger gain in Kharif than in Rabi (difference of the two gains): {{H1b.both.delta}}, CI {{H1b.both.ci}}, Holm p {{H1b.both.p_holm}}: **{{H1b.both.verdict}}**.
- Fusion gain with single images minus fusion gain with the season series: Rabi {{H1c.Rabi.delta}} {{H1c.Rabi.ci}}; Kharif {{H1c.Kharif.delta}} {{H1c.Kharif.ci}}.
- Same comparison with Random Forest: Rabi {{H1a-rf.Rabi.delta}} {{H1a-rf.Rabi.ci}}; Kharif {{H1a-rf.Kharif.delta}} {{H1a-rf.Kharif.ci}}.

{{figure:rq1_per_class}}

{{answer.rq1}}

## 5. RQ2 · Does a season-long series beat a single image near the survey date?

{{table:rq2_temporal}}

{{figure:rq2_temporal}}

- Season series vs single image (S1 + S2), Rabi: Δ {{H2.Rabi.delta}}, CI {{H2.Rabi.ci}}, Holm p {{H2.Rabi.p_holm}}: **{{H2.Rabi.verdict}}**.
- Same, Kharif: Δ {{H2.Kharif.delta}}, CI {{H2.Kharif.ci}}, Holm p {{H2.Kharif.p_holm}}: **{{H2.Kharif.verdict}}**.
- Season series vs survey-month composite: Rabi {{H2-month.Rabi.delta}} {{H2-month.Rabi.ci}}; Kharif {{H2-month.Kharif.delta}} {{H2-month.Kharif.ci}}.
- S2 only, series vs single image: Rabi {{H2-s2.Rabi.delta}} {{H2-s2.Rabi.ci}}; Kharif {{H2-s2.Kharif.delta}} {{H2-s2.Kharif.ci}}.

{{figure:rq2_progress}}

{{answer.rq2}}

## 6. RQ3 · How much does accuracy drop on unseen districts?

{{table:rq3_schemes}}

- Random folds minus district folds (LightGBM, S1 + S2), Rabi: {{H3.Rabi.delta}}, CI {{H3.Rabi.ci}}, Holm p {{H3.Rabi.p_holm}}: **{{H3.Rabi.verdict}}**.
- Same, Kharif: {{H3.Kharif.delta}}, CI {{H3.Kharif.ci}}, Holm p {{H3.Kharif.p_holm}}: **{{H3.Kharif.verdict}}**.
- Random Forest: Rabi {{H3-rf.Rabi.delta}} {{H3-rf.Rabi.ci}}; Kharif {{H3-rf.Kharif.delta}} {{H3-rf.Kharif.ci}}.
- District folds minus leave-one-province-out: Rabi {{H3-province.Rabi.delta}}; Kharif {{H3-province.Kharif.delta}}.

{{figure:rq3_class_gap}}

{{figure:rq3_district_map}}

{{answer.rq3}}

## 7. RQ4 · Does gradient boosting beat Random Forest, and what separates maize from sugarcane?

{{table:rq4_models}}

{{figure:rq4_models}}

- Tuned LightGBM vs tuned Random Forest, Rabi: Δ {{H4a.Rabi.delta}}, CI {{H4a.Rabi.ci}}, Holm p {{H4a.Rabi.p_holm}}: **{{H4a.Rabi.verdict}}**.
- Same, Kharif: Δ {{H4a.Kharif.delta}}, CI {{H4a.Kharif.ci}}, Holm p {{H4a.Kharif.p_holm}}: **{{H4a.Kharif.verdict}}**.
- Tuned XGBoost vs tuned RF: Rabi {{H4-xgb.Rabi.delta}} {{H4-xgb.Rabi.ci}}; Kharif {{H4-xgb.Kharif.delta}} {{H4-xgb.Kharif.ci}}.
- Tuned CatBoost vs tuned RF: Rabi {{H4-cat.Rabi.delta}} {{H4-cat.Rabi.ci}}; Kharif {{H4-cat.Kharif.delta}} {{H4-cat.Kharif.ci}}.
- Effect of tuning on LightGBM: Rabi {{H4-tuning.Rabi.delta}} {{H4-tuning.Rabi.ci}}; Kharif {{H4-tuning.Kharif.delta}} {{H4-tuning.Kharif.ci}}.

### Maize vs sugarcane

SHAP values describe how the model uses each feature. They are computed with the model of each fold, on that fold's held-out districts only. They explain the model's behaviour, not the biology.

{{figure:profiles_maize_sugarcane}}

{{figure:shap_maize_sugarcane_Rabi}}

{{figure:shap_maize_sugarcane_Kharif}}

{{figure:shap_heatmap_Rabi}}

{{figure:shap_heatmap_Kharif}}

{{answer.rq4}}

## 8. Per-class results of the final models

{{table:final_per_class_Rabi}}

{{figure:confusion_Rabi}}

{{table:final_per_class_Kharif}}

{{figure:confusion_Kharif}}

## 9. Limitations

{{answer.limitations}}

## 10. Reproducibility

All code is in the repository; data, models and per-point predictions are regenerated by the scripts.

- `uv run python scripts/01_clean_labels.py`: survey → clean labels
- `uv run python scripts/03_extract_features.py --input full` and `--single-date`: Earth Engine features
- `uv run python scripts/04_build_dataset.py`: season tables
- `uv run python scripts/05_train_cv.py`: saved folds (and the earlier baseline / Random Forest runs)
- `uv run python scripts/run_matrix.py` and `--tuned --tune-fraction 0.25`: every research-question run (`results/rq/matrix.csv`)
- `uv run python scripts/06_compare.py`: comparisons → `results/rq/hypotheses.csv`
- `uv run python scripts/07_shap.py`: SHAP
- `uv run python scripts/08_build_report.py`: this report

Seed 42 everywhere. Each run's `config.json` records its settings, feature list, label-map hash and git commit.

## Appendix · Oversampling experiments

Two earlier experiments tried to help the rare crops: random duplication of onion and millet rows for Random Forest, and SMOTE oversampling to 1,500 rows per class for the boosters. Both stayed inside the training folds. Both changed macro-F1 by less than the fold-to-fold spread, so neither is part of the models above (details: `docs/smote_experiment_report.pdf`, `docs/DECISIONS.md`).
