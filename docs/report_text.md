# Multi-Modal Crop Type Classification in Pakistan Using Sentinel-1/2 Time Series and Ensemble Learning

<!-- Source of docs/final_report.pdf and docs/final_report.docx. Values in double braces are filled from results files by scripts/08_build_report.py; do not type results by hand. -->

{{authors:Muhammad Murtaza (503477) · Huzaifa Naeem (508819)}}

{{authors:Ayan ur Rehman (518151) · Hammad Asim Kayani (513776)}}

{{authors:Instructor: Muhammad Imran Malik}}

{{authors:Machine Learning Project · Final Report · December 2026}}

{{authors:Code: https://github.com/murtaza335/Multi-Modal-Crop-Type-Classification}}

## Abstract

We classify crops and land cover in Pakistan from monthly Sentinel-1 radar and Sentinel-2 optical time series, using 136,764 field observations from the 2022–23 Rabi and Kharif seasons. One model is trained per season and evaluated on districts excluded from training. The tuned gradient-boosting models reach a macro-F1 of about 0.59 in both seasons. Using the full season instead of a single image gives the largest improvement ({{H2.Rabi.delta}} macro-F1 in Rabi, {{H2.Kharif.delta}} in Kharif). Adding radar to optical data gives a smaller, consistent gain ({{H1a.Rabi.delta}} and {{H1a.Kharif.delta}}) that is not measurably larger in the monsoon season. Random cross-validation overstates macro-F1 by {{H3.Rabi.size}} and {{H3.Kharif.size}}. Major crops such as wheat and rice are mapped reliably; rare crops such as millet are not.

## 1. Introduction

Open global land-cover products treat cropland as one class or cover only a few crops, and reported accuracies often come from test points close to the training points. This project builds a reproducible multi-class crop classifier for Pakistan and measures how well it transfers to districts it has not seen. It addresses four research questions:

- **RQ1.** Does adding Sentinel-1 radar to Sentinel-2 improve classification, and more so in Kharif (monsoon) than in Rabi?
- **RQ2.** Does a season-long monthly series outperform a single image near the survey date?
- **RQ3.** How much does performance fall on unseen districts compared with random cross-validation?
- **RQ4.** Does gradient boosting outperform Random Forest, and which features separate maize from sugarcane?

## 2. Data

The labels come from a georeferenced field survey of 136,822 points in 83 districts of four provinces. We removed 56 cotton-residue records and two repeated points. Labels combine the surveyed land class with a standardised crop name, and survey dates are recovered from the observation ID.

{{table:dataset|Survey data by season.}}

Each point is described by the median of the pixels within 20 m. Sentinel-2 provides ten spectral bands plus NDVI, EVI and NDWI, after cloud masking with Cloud Score+ (threshold 0.6). Sentinel-1 provides VV, VH and their difference in decibels, from one orbit direction per district and season. All data were extracted with Google Earth Engine.

{{table:features|Input features per point (193 in total).}}

Two reduced inputs are used for RQ2: the composite of the survey month, and a single image (the nearest clear Sentinel-2 observation within ±15 days and the nearest Sentinel-1 image within ±6 days). Coordinates, district, survey date and growth stage are never used as features.

## 3. Methods

**Validation.** Districts are divided into five folds, so every model is tested only on districts absent from its training data. All runs share the same folds (seed 42). Random five-fold and leave-one-province-out validation are used only for RQ3.

**Leakage control.** Class merging, label encoding, class weights and tuning are fitted inside each training fold. Classes with fewer than 300 points per season, scaled to the training share, are merged into Other.

**Models.** We compare Random Forest, LightGBM, XGBoost and CatBoost. RQ1–RQ3 use LightGBM with fixed settings, so that only the inputs or the validation scheme change. For RQ4, all four models are tuned with nested cross-validation: 12 random configurations per outer fold, scored on three inner district-grouped folds using a 25% sample of the training data, then refitted on the full training fold.

**Metrics.** We report macro-F1, which weights every class equally, together with Cohen's kappa and per-class F1. Result tables give the mean ± standard deviation over folds.

**Significance.** Paired differences are computed on pooled held-out predictions, with 95% confidence intervals from 2,000 bootstrap resamples of whole districts. They can therefore differ slightly from differences between fold means. The nine primary tests are Holm-corrected. A difference is called *supported* only if the corrected p < 0.05 and the change is at least 0.01 macro-F1. The hypotheses and this rule were fixed before the full runs.

## 4. Results

{{ref:table:hypotheses_primary}} summarises the nine primary tests; seven are supported.

{{table:hypotheses_primary|Primary hypothesis tests: change in pooled macro-F1, first option minus second.}}

### 4.1 Radar and optical fusion (RQ1)

{{table:rq1_sensors|Performance by sensor, full-season series, district folds.}}

Fusion improves macro-F1 in both seasons and in every fold. Random Forest shows the same pattern ({{H1a-rf.Rabi.delta}} in Rabi, {{H1a-rf.Kharif.delta}} in Kharif). The gain is **not** measurably larger in Kharif: the difference between seasons is {{H1b.both.delta}} (95% CI {{H1b.both.ci}}). A likely reason is that monthly optical composites were almost complete even during the monsoon, so radar rarely had to fill gaps. The largest gains are for onion in Rabi and groundnut in Kharif, while rice and maize barely change ({{ref:figure:rq1_per_class}}).

{{figure:rq1_per_class|Change in per-class F1 when Sentinel-1 is added to Sentinel-2.|88}}

### 4.2 Season-long series and single images (RQ2)

{{table:rq2_temporal|Performance by observation window, district folds.}}

The full series outperforms a single image by {{H2.Rabi.size}} in Rabi and {{H2.Kharif.size}} in Kharif, the largest effects in the study. It also outperforms the survey-month composite ({{H2-month.Rabi.delta}} and {{H2-month.Kharif.delta}}). Performance rises with every added month, with smaller gains towards the end of the season ({{ref:figure:rq2_progress}}). Crops are therefore distinguished mainly by how they develop, and early-season maps would be less reliable.

{{figure:rq2_progress|Macro-F1 as months are added from the start of the season. Dotted lines mark the survey months.|88}}

### 4.3 Transfer to unseen districts (RQ3)

{{table:rq3_schemes|Performance by validation scheme, radar and optical series.}}

On a matched class set, random validation overstates macro-F1 by {{H3.Rabi.size}} in Rabi and {{H3.Kharif.size}} in Kharif. Performance falls further when an entire province is held out. The loss is concentrated in less common crops, such as chickpea and onion in Rabi and groundnut, millet and sesame in Kharif; wheat, rice and sugarcane change little. Accuracy also varies between districts, and several of the weakest lie at the edges of the surveyed area ({{ref:figure:rq3_district_map}}).

{{figure:rq3_district_map|Accuracy in each held-out district (LightGBM, fixed settings). Marker size reflects the number of points; the three weakest districts are labelled.|92}}

### 4.4 Model comparison (RQ4)

{{table:rq4_models|Model performance before and after tuning, district folds.}}

{{table:rq4_tests|Tuned boosting models compared with tuned Random Forest (pooled macro-F1). XGBoost and CatBoost are secondary tests, without correction for multiple testing.}}

In Kharif, all three boosting models outperform Random Forest by more than 0.03 macro-F1. The gain comes from the smaller classes: overall accuracy changes by at most 0.005. In Rabi, the primary LightGBM comparison shows no clear difference. CatBoost has a small advantage, just above the 0.01 threshold, that should be confirmed on new data.

CatBoost has the highest mean in Rabi and XGBoost in Kharif, but the boosting models are within 0.007 of each other in Rabi and 0.001 in Kharif, so we do not name a single best model. Tuning improved every model, CatBoost most of all.

### 4.5 Performance by class

{{table:final_per_class_Rabi|Rabi: F1 by class for the tuned models (pooled held-out predictions).}}

Point counts cover only the folds in which a class was modelled separately, so Coriander, Sunflower and Chillies are partial.

Wheat, rice, cotton, sugarcane and Rabi maize are the most reliable crops, with F1 of about 0.85 or more except for sugarcane in Rabi. Millet is the clearest failure: tuned XGBoost finds {{hit.Kharif_xgboost-tuned_fused_series_district.Millet}} of {{n.Kharif_xgboost-tuned_fused_series_district.Millet}} millet points, and only {{prec.Kharif_xgboost-tuned_fused_series_district.Millet}} of its millet predictions are correct. Millet is confused mainly with maize and sorghum. Confusion matrices are given in Appendix A.

{{table:final_per_class_Kharif|Kharif: F1 by class for the tuned models (pooled held-out predictions).}}

### 4.6 Maize and sugarcane

The two crops are rarely confused. In Kharif, tuned LightGBM labels {{cm.Kharif_lightgbm-tuned_fused_series_district.Maize.Sugarcane}} of {{n.Kharif_lightgbm-tuned_fused_series_district.Maize}} maize points as sugarcane and {{cm.Kharif_lightgbm-tuned_fused_series_district.Sugarcane.Maize}} of {{n.Kharif_lightgbm-tuned_fused_series_district.Sugarcane}} sugarcane points as maize. Their growth profiles explain why ({{ref:figure:profiles_maize_sugarcane}}): in Kharif, sugarcane stays green from June to October while maize peaks in August–September; in Rabi, maize greens up strongly by April while sugarcane remains low.

{{figure:profiles_maize_sugarcane|Monthly profiles of maize and sugarcane: median (line) and interquartile range (band).|92}}

SHAP values on held-out districts agree with these profiles. Season-mean EVI and NDVI are the strongest separators in Kharif ({{ref:figure:shap_maize_sugarcane_Kharif}}), and April red-edge reflectance and the NDVI slope in Rabi. Optical features account for 87–89% of the SHAP importance for these crops in Kharif and 78–79% in Rabi. SHAP describes how the model uses the features, not what causes the crops to differ.

{{figure:shap_maize_sugarcane_Kharif|Features that best separate maize from sugarcane in Kharif (tuned LightGBM).|54}}

## 5. Limitations

- **One survey year.** Performance under a different year's weather or cropping calendar is untested.
- **Sampling.** Points follow survey routes and are clustered, so areas far from roads are under-represented.
- **Label quality.** A planned manual check of 200 labels was not completed, so the level of label noise is unknown.
- **Tuning budget.** Settings were selected on a 25% sample with 12 configurations. In Kharif, four of five CatBoost folds stopped close to the 800-round limit, so its score may be slightly underestimated.
- **Hardware.** Tuned XGBoost and CatBoost ran on a GPU, the other models on a CPU. The second machine reproduced the reference scores exactly before its runs, but CatBoost could not use column sampling on the GPU.

## 6. Conclusion

Season-long satellite series are the most important ingredient for crop classification in Pakistan. Radar adds a modest, consistent improvement in both seasons. Gradient boosting clearly outperforms Random Forest in Kharif, with little to separate the boosting models. Evaluation on unseen districts is essential, because random validation gives an optimistic picture.

The current models suit major crops better than rare ones. The next steps are to audit the rare-crop labels, collect more samples of these crops from additional districts, and test the models on another survey year.

## 7. Reproducibility

The project repository (https://github.com/murtaza335/Multi-Modal-Crop-Type-Classification) holds all code, settings and result tables; each run records its settings, features and code version. The numbered programs in `scripts/` (01–08) run the pipeline from the raw survey to this report, and `scripts/run_matrix.py` runs the experiments.

{{pagebreak}}

## Appendix A. Confusion matrices

{{figure:confusion_Rabi|Rabi confusion matrix, tuned LightGBM. Values are shares of each true class; shares below 0.05 are not printed.|60}}

{{figure:confusion_Kharif|Kharif confusion matrix, tuned LightGBM. Values are shares of each true class; shares below 0.05 are not printed.|60}}

{{pagebreak}}

## Appendix B. All experiments

{{table:all_runs|All 70 runs (35 per season). Macro-F1 is the mean ± standard deviation over folds; κ is Cohen's kappa.}}

## Appendix C. Oversampling experiments

Two earlier experiments tried to improve the rare crops: duplicating onion and millet samples for Random Forest, and SMOTE oversampling for the boosting models. The best SMOTE variant raised LightGBM macro-F1 from 0.570 to 0.585 in Rabi and from 0.567 to 0.575 in Kharif. These changes are within the variation between folds, so neither method was adopted.
