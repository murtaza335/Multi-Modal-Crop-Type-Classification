# Presentation Script — 20 minutes, four presenters

**Crop-type classification in Pakistan from Sentinel-1 and Sentinel-2 time series**

No time limit is stated anywhere in the repository, so this assumes **20 minutes + questions**. Speaking pace
≈ 130 words per minute. Assign Members 1–4 at the team meeting; the split follows the suggested topics, with
Member 3 given slightly more time because they carry the results.

| Member | Topics | Slides | Time |
|---|---|---|---|
| 1 | Motivation, dataset, satellites, cleaning | 1–5 | 4.5 min |
| 2 | Features, phenology, fusion, pipeline, validation design | 6–9 | 4.5 min |
| 3 | Models, metrics, statistics, RQ1–RQ4 results | 10–15 | 6 min |
| 4 | SHAP, failure analysis, oversampling, limitations, future work, conclusion | 16–20 | 5 min |

**Rules for everyone**
- Say "**macro-F1**" and "**districts never seen in training**" every time you quote a headline number.
- Say "**pending**" for tuned XGBoost/CatBoost — never present them as finished.
- Use "about 0.59" for overall macro-F1, and give per-crop numbers to show what works.
- Point at the figure while you talk; each figure is in `results/report/figures/`.

---

## Member 1 — Introduction, dataset, satellites, preprocessing (4.5 min)

**Slides**
1. Title + team (+ one map of survey points, coloured by province)
2. The problem: what is growing where? Why surveys are slow; what satellites offer
3. The dataset: 136,822 survey rows → 136,764 usable; Rabi vs Kharif table; class imbalance bar
4. Sentinel-1 vs Sentinel-2 (two-column comparison table) + Earth Engine extraction recipe
5. Cleaning: dates from the ID, 397 spellings → clean names, 58 rows removed, rare classes → `other` inside folds

**Script**

> (Slide 1) Good morning. We are [names]. Our project is crop-type classification in Pakistan from
> Sentinel-1 and Sentinel-2 satellite time series.
>
> (Slide 2) Pakistan plans procurement, water and flood relief around a few crops — wheat in winter; rice,
> cotton and sugarcane in summer. But knowing *what is planted where* still depends on field surveys that are
> slow, expensive and cover few locations. Satellites image the whole country every few days, for free. Our
> question is: how well can a model trained on survey points recognise crops from these images —
> *honestly*, in districts it has never seen?
>
> (Slide 3) Our ground truth is the Pakistan Agricultural Ground Truthing Survey 2022-23: 136,822 GPS points,
> each with a land class and a crop name. After cleaning we keep 136,764. There are two seasons. Rabi, the
> winter season, has 43,834 points in 64 districts, all surveyed in March 2023, and wheat is 57% of them. Kharif, the
> summer monsoon season, has 92,930 points in 75 districts, surveyed in August and September, and rice is 39%.
> Because wheat only grows in Rabi and rice only in Kharif, we train **one model per season**. The data are
> very imbalanced — wheat has 76 times more points than grassland — which is why we never rely on accuracy alone.
>
> (Slide 4) We used two free satellites. Sentinel-2 is optical: it measures reflected sunlight in ten bands
> from blue to shortwave infrared, at 10 to 20 metres, every five days — but it cannot see through clouds.
> Sentinel-1 is radar: it sends its own microwave pulse, so it works through clouds and at night, and it
> responds to plant structure and soil moisture. We used Google Earth Engine: for every survey point we
> took a 20-metre circle, removed cloudy pixels with Cloud Score+, and computed the median of every month of
> the season — November to April for Rabi, May to October for Kharif.
>
> (Slide 5) Cleaning mattered. The date column mixed Excel numbers and text with day–month swaps, so we take
> the date from the point ID. Surveyors typed 397 spellings of crop names; we mapped them to clean names with a
> lookup table. We removed 56 cotton-stalk-residue rows and 2 repeated points. Classes with fewer than 300
> points in a season become "other" — and importantly, we make that decision **inside each training fold**,
> so the test data never influence the model design. The model never sees location, district, date or growth
> stage — only satellite values.
>
> **Transition:** "So each point now has a clean label and six months of satellite data. [Member 2] will show
> how we turned those images into features the model can learn from."

**Numbers to remember:** 136,822 → 136,764; Rabi 43,834 / 64 districts / March; Kharif 92,930 / 75 districts /
Aug–Sep; wheat 57%, rice 39%; 20 m circle; Cloud Score+ ≥ 0.6; 300-point rule inside folds; 58 removed.

**Must understand:** optical vs radar; why one model per season; why the `other` decision is inside the fold.

---

## Member 2 — Feature engineering, phenology, fusion, pipeline, validation design (4.5 min)

**Slides**
6. The 193 features: 16 bands × 6 months + 6 season statistics per band + 1 (table)
7. Phenology: NDVI calendar of maize, sugarcane, rice, cotton (use `profiles_maize_sugarcane.png` or a table)
8. Pipeline diagram (scripts 01 → 08)
9. Validation: random vs district folds (three-district picture)

**Script**

> (Slide 6) For each point and month we have 13 optical values — ten reflectance bands plus three indices,
> NDVI, EVI and NDWI — and three radar values: VV, VH and their ratio. Six months gives 96 numbers. For each of
> the 16 bands we add six season statistics — maximum, minimum, mean, standard deviation, amplitude and the
> slope over the season — another 96. Plus one number for how mixed the 20-metre circle is. 193 features in
> total, named like `s2_ndvi_m07`: sensor, band, month.
>
> NDVI is the key index: near-infrared minus red over their sum. Healthy leaves absorb red light and reflect
> near-infrared, so a dense crop is around 0.8 and bare soil around 0.1. EVI is similar but does not saturate
> in dense canopies.
>
> (Slide 7) Why a time series? Because of **phenology** — each crop has its own calendar. Look at Kharif. Sugarcane is a
> long crop: its median NDVI is above 0.6 from June to October. Maize is sown in July: it is low until July,
> peaks at 0.65 in September, then is harvested. In September alone they look similar — 0.65 versus 0.72 — but
> over the season they are completely different. Rice is bare or flooded until July and peaks at 0.75 in
> September. This is why our statistics like season-mean NDVI are so useful.
>
> Fusion simply means putting radar and optical columns side by side and letting the model use both.
>
> (Slide 8) The pipeline is a chain of scripts: clean labels; extract features in Earth Engine; build season
> tables; fix the folds once; run every experiment from one matrix file; compare runs statistically; explain
> with SHAP; build the report. Every number in our report is regenerated by these scripts with seed 42.
>
> (Slide 9) The most important design choice: **how we test**. Survey points lie a few hundred metres apart
> along roads. If we split randomly, a test point's neighbours from the same village are in training, and the
> model can recognise the *place* rather than the *crop*. So we hold out **whole districts**: five folds, each
> containing 11 to 17 complete districts, and a model is always tested on districts it never saw. We still ran
> random splits, but only to measure how much they would overstate.
>
> **Transition:** "With features and an honest test design in place, [Member 3] will present the models and
> what we found for our four research questions."

**Numbers:** 193 = 96 + 96 + 1; S2-only 157, S1-only 36; NDVI formula; maize Sept 0.65 vs sugarcane 0.72;
season mean 0.42 vs 0.65; 5 district folds, 11–17 districts each.

**Must understand:** NDVI/EVI formulas, phenology, why statistics before CV do not leak, spatial autocorrelation.

---

## Member 3 — Models, metrics, statistics, results (6 min)

**Slides**
10. Models: Random Forest (bagging) vs gradient boosting; tuned inside folds (nested CV)
11. Metrics: why macro-F1 (baseline example: 57% accuracy, macro-F1 0.04) + kappa; bootstrap by district
12. RQ1 — fusion (`rq1_sensors.png`)
13. RQ2 — time series vs single image (`rq2_temporal.png`, `rq2_progress.png`)
14. RQ3 — random vs district vs province (`rq3_class_gap.png` or the schemes table)
15. RQ4 — models (`rq4_models.png`) + summary table of verdicts

**Script**

> (Slide 10) We compared Random Forest — many deep trees voting independently — with gradient boosting,
> where small trees are added one after another, each correcting the previous errors: LightGBM, XGBoost and
> CatBoost. Our reference model for the first three questions is LightGBM with fixed settings. For the model
> comparison we tuned Random Forest and LightGBM with **nested** cross-validation: inside each training set,
> a second district-grouped split chooses the settings, so the test districts are never used for tuning.
> Because of laptop limits we tuned on a 25% sample within each district, then refitted on all training data.
>
> (Slide 11) Our main metric is **macro-F1**, the average F1 over all classes, so small crops count as much as
> wheat. A model that always says "wheat" gets 57% accuracy in Rabi but a macro-F1 of 0.04. We also report
> Cohen's kappa. To decide whether a difference is real, we resample **whole districts** 2,000 times and look at
> the 95% interval of the difference, with a Holm correction for our nine main tests. A hypothesis counts as
> supported only if the corrected p is below 0.05 *and* the gain is at least 0.01.
>
> (Slide 12) **RQ1 — does radar help?** Yes, modestly. Adding Sentinel-1 to Sentinel-2 raises macro-F1 by 3.2
> points in Rabi and 3.4 in Kharif, positive in every fold. But we expected a bigger gain in the monsoon, and
> there is none — the difference is 0.2 points, not significant. The reason we found: monthly cloud-free
> composites were more than 99% complete even in August, so radar rarely had to fill a gap. When we give the
> model only one image, radar's gain grows to 4–5 points.
>
> (Slide 13) **RQ2 — time series or single image?** This is our biggest effect. With one image near the survey
> date, macro-F1 is 0.35 in Rabi and 0.32 in Kharif. With the full season it is 0.57 in both — a gain of
> 22 to 25 points. Every added month helps, with smaller gains towards the end. Crops are recognised by how they
> change over the season.
>
> (Slide 14) **RQ3 — does random cross-validation overstate?** Yes. The same model scores 0.68 with random
> folds, 0.57 with district folds and about 0.40 when a whole province is held out. Compared like-for-like,
> random splitting overstates macro-F1 by 7.5 points in Rabi and 8.4 in Kharif. Crops grown in only a few
> districts — groundnut in seven districts, chickpea, millet — lose the most.
>
> (Slide 15) **RQ4 — boosting versus Random Forest?** After both are tuned with the same budget, they are tied
> in Rabi: 0.591 versus 0.585, not significant. In Kharif, LightGBM wins by 3.2 points of macro-F1,
> significant — but overall accuracy is the same, so LightGBM's advantage is on the smaller crops. Tuning
> itself adds about 2 points. Tuned XGBoost and CatBoost are still running on a GPU machine. Our best model,
> tuned LightGBM, reaches macro-F1 0.59 in both seasons, kappa 0.72 and 0.78, accuracy 81 and 82%, on
> districts it never saw.
>
> **Transition:** "Numbers tell us *how well*; [Member 4] will show *why* the model decides as it does, where it
> fails, and what we tried to fix it."

**Numbers:** best macro-F1 0.591 / 0.590; kappa 0.717 / 0.780; acc 0.808 / 0.822. RQ1 +0.032 / +0.034,
H1b +0.002 (p 0.82). RQ2 +0.216 / +0.245; single 0.350 / 0.324. RQ3 +0.075 / +0.084; random 0.680 / 0.671,
province 0.419 / 0.375. RQ4 Rabi +0.004 (n.s.), Kharif +0.032; tuning +0.023 / +0.022.

**Must understand:** bagging vs boosting, nested CV, macro-F1 vs accuracy vs kappa, bootstrap CI, Holm,
pooled vs fold-mean numbers (Guide 11.8).

---

## Member 4 — SHAP, failure analysis, oversampling, limitations, future work, conclusion (5 min)

**Slides**
16. SHAP: what it is + `shap_heatmap_Kharif.png` (or Rabi); radar vs optical share
17. Maize vs sugarcane: `shap_maize_sugarcane_Kharif.png` + NDVI profiles
18. Where the model fails: per-class F1 (best vs worst) + main confusions
19. What we tried: oversampling, SMOTE (table) → why it did not help → augmentation as future work
20. Limitations, future work, conclusion

**Script**

> (Slide 16) To understand the model we used SHAP, which splits each prediction into contributions from
> each feature. We computed it only on held-out districts. About 80% of what the model uses is optical and 20%
> radar. In Rabi it relies on February to April greenness — the wheat peak and spring maize; in Kharif on
> August values and on how much a field changes over the season.
>
> (Slide 17) For maize versus sugarcane, in Kharif the strongest separators are season-average EVI and NDVI:
> sugarcane stays green all season, maize only in August–September. In Rabi it is April red-edge and the NDVI
> trend. And in practice they are well separated: only about 1% of sugarcane points are called maize.
>
> (Slide 18) Where does the model fail? The big crops are excellent: rice 0.96 F1, wheat 0.93, sugarcane and
> cotton about 0.89. The weak ones are millet, chillies, grassland, shrub and coriander. Millet is mostly called
> maize or sorghum; chillies are mostly called cotton; shrub, forest and grassland blur into each other. Because
> macro-F1 averages all classes equally, these few weak classes hold the average at 0.59, even though 70% of
> Kharif points belong to classes above 0.87.
>
> (Slide 19) We tried to help the rare crops. Duplicating onion and millet rows raised millet recall from 5 to
> 8% but cut onion precision by 10 points; macro-F1 moved by less than one point. SMOTE, which creates
> synthetic points between real ones, gave up to 1.5 points — within fold-to-fold noise. The lesson: copies and
> interpolations of the same few districts do not teach the model what a crop looks like in a *new* district.
> That points to phenology-based augmentation — shifting curves in time, adding noise, dropping months — and
> above all to more diverse data, which we leave as future work.
>
> (Slide 20) Our limitations: one survey year; roadside sampling; labels not independently audited; and tuned
> XGBoost and CatBoost still pending. Next steps: test on another year, add data from more districts, try
> phenology-aware augmentation and temporal deep learning.
>
> [Closing — see Guide Section 17] To sum up: using free satellite images we can identify Pakistan's major crops
> in districts the model has never seen. *Time* is the key ingredient, radar adds a small, reliable gain, and
> honest validation matters — a random split would have flattered us by 7 to 8 points. Thank you; we're happy to
> take questions.

**Numbers:** SHAP optical 79% / 83%; best F1 rice 0.96, wheat 0.93, cotton 0.88, sugarcane 0.89; worst
millet 0.16, chillies 0.12, grassland 0.22–0.26; oversampling millet recall 4.7 → 7.9%, onion precision
81 → 71%; SMOTE LightGBM Rabi 0.570 → 0.585 (within SD ~0.03).

**Must understand:** SHAP limits (model, not biology; correlated features); oversampling vs augmentation vs new data.

---

## Hand-over checklist (practise once)

| From → to | Sentence |
|---|---|
| 1 → 2 | "Each point now has a clean label and six months of satellite data; [Member 2] will show how we turned that into features." |
| 2 → 3 | "With features and an honest test design, [Member 3] will present the models and results." |
| 3 → 4 | "Numbers tell us *how well*; [Member 4] will show *why* and where the model fails." |
| 4 → Q&A | "Thank you — we'd be happy to take your questions." |

**During Q&A:** the person who presented the topic answers first; others add one sentence at most. If unsure,
say "we did not test that; our expectation is … and it is in our future work." Never invent a number.
