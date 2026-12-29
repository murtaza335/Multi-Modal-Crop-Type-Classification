# Viva Preparation — 60 questions with answers

Format for every question: **Short answer** (say this to Sir) · **Detail** (for our understanding) ·
**Follow-up** → answer. Numbers are from the saved results (district folds unless stated). Section numbers
refer to `TEAM_DISCUSSION_GUIDE.md`.

---

## A. Basic conceptual questions

**Q1. What exactly does your model do?**
- **Short:** For a location and a season, it predicts the crop or land cover from 193 Sentinel-1/2 time-series features.
- **Detail:** One LightGBM per season; input = 6 monthly values of 13 optical + 3 radar bands plus 96 season statistics and one heterogeneity value; output = one of 15 (Rabi) / 17 (Kharif) named classes or `other`. Location, district, date and growth stage are never inputs.
- **Follow-up:** *Why not include latitude/longitude — they'd improve accuracy?* → They would let the model learn "this place grows rice" instead of "this looks like rice"; it would fail in new areas and inflate scores. We block them in code.

**Q2. Why is this problem important?**
- **Short:** Crop maps support food security, procurement and water planning; surveys are slow and costly, satellites are free and national.
- **Detail:** Our model, trained once on a survey, could label all locations in the surveyed provinces after the season.
- **Follow-up:** *Has it been deployed?* → No; we evaluated it, we did not produce an operational map (future work).

**Q3. What are Rabi and Kharif, and why separate models?**
- **Short:** Rabi = winter season (Nov–Apr; wheat), Kharif = summer/monsoon (May–Oct; rice, cotton). Different crops and different months, so one model each.
- **Detail:** Wheat is Rabi-only, rice Kharif-only; a joint model would need to learn two unrelated calendars. Image windows follow the label's season.
- **Follow-up:** *What about sugarcane, which spans both?* → It appears in both datasets (929 Rabi, 8,087 Kharif points) and each model learns its season-specific appearance.

**Q4. What is NDVI?**
- **Short:** (NIR − Red)/(NIR + Red): high (~0.8) for dense green vegetation, ~0.1 for bare soil, negative for water.
- **Detail:** Chlorophyll absorbs red; leaf cell structure reflects NIR. Example: NIR 0.40, red 0.05 → 0.78.
- **Follow-up:** *Why also EVI?* → NDVI saturates in dense canopies; EVI corrects for soil and atmosphere and keeps rising. EVI features were the top SHAP features.

**Q5. What is the difference between bagging and boosting?**
- **Short:** Bagging (Random Forest) builds independent deep trees and averages them; boosting builds small trees sequentially, each correcting the previous errors.
- **Detail:** Bagging reduces variance; boosting reduces bias and needs a learning rate and a stopping point. Guide 7.2.
- **Follow-up:** *Which overfits more easily?* → Boosting, if run for too many rounds; we used early stopping on inner validation folds.

---

## B. Dataset questions

**Q6. Where does the data come from, and how big is it?**
- **Short:** Pakistan Agricultural Ground Truthing Survey 2022-23 (ADB data dictionary): 136,822 points; 136,764 after cleaning (Rabi 43,834; Kharif 92,930).
- **Detail:** 83 districts in total, 4 provinces; Rabi surveyed in March 2023, Kharif in August–September 2023.
- **Follow-up:** *How were points collected?* → Along survey routes (IDs are sequential within groups); the exact protocol is not documented in our materials, so we don't claim more.

**Q7. Why not use the `Date` and `Code` columns?**
- **Short:** `Date` mixes Excel serials and text with day–month swaps; `Code` mixes classes (code 7 appears with 9 land classes). The ID contains a reliable date; the text columns contain reliable classes.
- **Follow-up:** *How do you know the ID date is right?* → All 134,737 seven-part IDs parse; the season code inside the ID matches the `Season` column in 100% of rows; the 2,085 timestamp IDs agree with `Date` in all rows.

**Q8. What did you remove and why?**
- **Short:** 58 rows: 56 "cotton stalk residues" (not a growing crop) and 2 repeated points.
- **Follow-up:** *Did you remove off-season oddities like one Rabi rice point?* → No; such points fall into `other` under the 300-point rule.

**Q9. How imbalanced is the data?**
- **Short:** Very: wheat is 57% of Rabi, rice 39% of Kharif; the largest modelled class is ~76× (Rabi) / ~56× (Kharif) the smallest.
- **Follow-up:** *How did you deal with it?* → Macro-F1 as the metric, class-weighted training, `other` for classes < 300 points, and we tested oversampling and SMOTE.

**Q10. What is the `other` class?**
- **Short:** All classes with fewer than 300 points in a season, plus mixed/intercrop rows — decided inside each training fold.
- **Detail:** Threshold scales with the training size: 300 × n_train/n_season (≈ 240 in a Rabi fold).
- **Follow-up:** *Doesn't `other` hurt macro-F1?* → Yes (F1 0.34–0.41), because it is a mixture; we report it openly.

**Q11. Did you check label quality?**
- **Short:** Partly: spellings standardised, impossible values checked, locations checked; the planned 200-point spot-check was **not** completed, so label noise is unknown.
- **Follow-up:** *How would noise affect results?* → It would lower all scores and cap achievable F1; it would not by itself favour one model or sensor, since all use the same labels.

---

## C. Remote-sensing questions

**Q12. Why Sentinel-1 and Sentinel-2?**
- **Short:** Free, 10–20 m, frequent revisit, and complementary: optical sees greenness and pigments, radar sees structure and moisture through clouds.
- **Follow-up:** *Why not Landsat?* → 30 m and 16-day revisit; Sentinel-2 is finer and more frequent. Could be added for longer histories.

**Q13. How does radar "see" crops?**
- **Short:** It measures backscatter of its own microwave pulse; VV responds to soil moisture/roughness and stems, VH to canopy volume (multiple scattering).
- **Detail:** C-band (~5.6 cm) interacts with leaves/stems of similar size. Flooded rice fields appear very dark (specular reflection). We used VV, VH and VH−VV (dB), monthly medians.
- **Follow-up:** *What is speckle?* → Grainy noise from interference within a radar pixel; median over time and over the 20 m circle reduces it.

**Q14. How did you handle clouds?**
- **Short:** Cloud Score+ per pixel, keeping pixels with `cs_cdf ≥ 0.6`, then monthly medians of clear observations.
- **Follow-up:** *How much data was still missing?* → Almost none: 0% in Rabi, max 0.7% (August) in Kharif; radar 0%.

**Q15. Why a 20 m circle instead of one pixel?**
- **Short:** GPS error and field edges; the median of ~12 pixels is more robust than one pixel.
- **Detail:** We also store the NDVI standard deviation inside the circle (`s2_ndvi_buffer_std`) as a heterogeneity feature — it ranked 6th in Rabi SHAP.
- **Follow-up:** *Did you test other radii?* → No; 20 m was a documented default (open question 20 vs 30 m).

**Q16. Why only one orbit direction for radar?**
- **Short:** Ascending and descending passes view from different angles; mixing them adds geometric noise. We pick, per district and season, the direction with more images.
- **Follow-up:** *Could both help?* → Possibly (more observations); listed as future work.

**Q17. What is temporal compositing and why the median?**
- **Short:** Combining all clear images of a month into one value per pixel; the median ignores outliers like missed clouds.
- **Detail:** e.g. [0.62, 0.65, 0.64, 0.20, 0.66, 0.63] → mean 0.567, median 0.635.

**Q18. How did you get single-date features?**
- **Short:** For each point, the clear Sentinel-2 pixel nearest its survey date within ±15 days and the nearest Sentinel-1 image within ±6 days, using `qualityMosaic` on closeness.
- **Detail:** Every point got both; median distance 1.3 days (S2), 2.1–2.4 days (S1).

---

## D. Feature-engineering questions

**Q19. How many features and how are they named?**
- **Short:** 193 per season: 16 bands × 6 months (96) + 16 × 6 statistics (96) + 1 heterogeneity. Names `{sensor}_{band}_{month|stat}`, e.g. `s2_ndvi_m07`.
- **Follow-up:** *Why 16 bands?* → 10 S2 reflectance bands + NDVI, EVI, NDWI + S1 VV, VH, VH−VV.

**Q20. What are the season statistics and why add them?**
- **Short:** max, min, mean, std, amplitude and least-squares slope of each band's 6 monthly values; they summarise the curve's shape.
- **Detail:** For our Malakand sugarcane point: NDVI mean 0.623, amp 0.243, slope +0.035/month. Kharif SHAP top features are statistics (`s2_evi_std`, `s2_evi_amp`).
- **Follow-up:** *Do statistics computed before the split leak?* → No — each uses only that point's own 6 values; nothing is learned from other points.

**Q21. What is phenology and how does it help?**
- **Short:** The timing of crop growth stages; each crop has its own greenness calendar, which the time series captures.
- **Detail:** Kharif: sugarcane NDVI ≥ 0.6 Jun–Oct; maize low until July, peak 0.65 in September; rice bare until July, peak 0.75 in September.

**Q22. What does "fusion" mean in your project?**
- **Short:** Feature-level fusion: S1 and S2 columns side by side in one model.
- **Follow-up:** *Alternatives?* → Decision-level fusion (combine two models' votes) or deep fusion networks; not tested.

**Q23. Did you do feature selection?**
- **Short:** No; tree ensembles handle 193 features and pick informative ones themselves; column sampling (`colsample_bytree`) is tuned.
- **Follow-up:** *Wouldn't selection help?* → Possibly a little, but it would have to be done inside folds to avoid leakage.

---

## E. Machine-learning questions

**Q24. Why LightGBM as the reference model?**
- **Short:** Best fixed-setting booster in our first comparison (0.570 / 0.567 vs XGBoost 0.557 / 0.555, CatBoost 0.503 / 0.485) and fast enough for ~60 runs.

**Q25. What are your LightGBM settings?**
- **Short:** Fixed: 60 rounds, learning rate 0.1, max depth 5, 63 bins, 50% of features per tree, balanced weights. Tuned: typically 31 leaves, learning rate 0.05, 50% features, L2 = 5, ~106–199 rounds.

**Q26. How do your models handle missing months?**
- **Short:** Natively: tree models learn which branch NaN goes to. We never impute (except inside SMOTE's synthetic generation).
- **Follow-up:** *How much is missing?* → Almost nothing (≤ 0.7% of points in any month).

**Q27. Why does CatBoost perform so poorly?**
- **Short:** With equal fixed settings (60 depth-5 trees) it was the weakest (0.503 / 0.485); its tuned run is pending.
- **Detail:** *Possible reason:* symmetric depth-5 trees and only 60 iterations are a small model for 16–18 classes; tuning (more rounds, depth up to 8) will show. Don't claim more.

**Q28. Why didn't you use deep learning?**
- **Short:** Our data are 193 tabular features per point; gradient boosting is the strongest standard on tabular data, fast on a laptop, and explainable with SHAP. Temporal deep learning (TempCNN, LSTM, Transformers) is our future work.
- **Detail:** A deep model would need the same district CV and tuning; with ~44k Rabi points and strong imbalance, the risk of overfitting to districts is real.
- **Follow-up:** *Would it beat LightGBM?* → Unknown; the literature reports gains on large datasets with raw dense time series, so it is worth testing, but we have no evidence for our data.

**Q29. What is class weighting?**
- **Short:** Each training point's loss is multiplied by a weight inversely proportional to its class frequency, $w_k = n / (K n_k)$.
- **Detail:** Kharif groundnut gets ~56× the weight of rice; `sqrt` weighting softens this to ~7.5×.

---

## F. Mathematical questions

**Q30. Define precision, recall, F1.**
- **Short:** Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R) = 2TP/(row + column total).
- **Follow-up:** *Compute for 6 TP, 2 FN, 3 FP.* → P = 6/9 = 0.667, R = 6/8 = 0.75, F1 = 12/17 = 0.706.

**Q31. Define macro-F1 and weighted F1.**
- **Short:** Macro = unweighted mean of class F1s; weighted = mean weighted by class size.
- **Detail:** Our toy example (Guide 10.2): macro 0.666, weighted 0.927.

**Q32. What is Cohen's kappa?**
- **Short:** κ = (p_o − p_e)/(1 − p_e): accuracy corrected for chance agreement; 0 = chance, 1 = perfect.
- **Detail:** p_e = Σ row_k × col_k / N². Toy example: p_o 0.92, p_e 0.791 → κ 0.617. Majority baseline: κ = 0.

**Q33. Write the gradient-boosting update.**
- **Short:** F_m(x) = F_{m−1}(x) + η·h_m(x), where h_m is a tree fitted to the negative gradient of the loss and η the learning rate.

**Q34. How is the slope feature computed?**
- **Short:** Least squares: Σ(t − t̄)(x_t − x̄) / Σ(t − t̄)²; change per month. Malakand point: 0.605/17.5 = 0.035.

---

## G. Statistical questions

**Q35. How did you test if a difference is real?**
- **Short:** District cluster bootstrap: resample the districts 2,000 times, recompute both models' macro-F1 on the same draw, and take the 95% interval of the difference; two-sided p from how often the difference crosses 0.
- **Follow-up:** *Why districts and not points?* → Points within a district are not independent; resampling points would give falsely narrow intervals.

**Q36. What is the Holm correction and why use it?**
- **Short:** A step-down correction for multiple tests: sort p-values, multiply the i-th smallest by (m − i + 1), keep the sequence non-decreasing. With 9 tests, the chance of a false positive would otherwise be ~37%.
- **Detail:** Seven p = 0.0005 → 0.0045; H4a-Rabi 0.208 → 0.416; H1b 0.820 → 0.820.

**Q37. Why are all your Holm p-values 0.005?**
- **Short:** 0.0005 is the smallest p with 2,000 replicates (none crossed zero); × 9 tests = 0.0045, displayed 0.005. It means "as significant as our method can show".

**Q38. What is the 0.01 minimum effect?**
- **Short:** A practical-significance rule fixed before the runs: with ~90k points, tiny differences can be "significant"; we only call a difference supported if it is also ≥ 1 macro-F1 point.

**Q39. Why does the H3 difference (0.075) not equal 0.680 − 0.570 = 0.110?**
- **Short:** The hypothesis uses pooled scores with classes merged into `other` in either run treated as `other` in both (Coriander, Sunflower in Rabi); merging the hardest small classes raises the district score to 0.606. 0.075 is the like-for-like, conservative number.
- **Follow-up:** *Which should we quote?* → 0.075 / 0.084 as the tested effect; the 0.68 vs 0.57 bars as the plain fold means.

**Q40. What is McNemar's test and how did you use it?**
- **Short:** An exact binomial test on points one model gets right and the other wrong; we report it as secondary evidence only, because it ignores district clustering.

---

## H. Implementation-specific questions

**Q41. How are your folds built, and are they the same for all models?**
- **Short:** `StratifiedGroupKFold(5, shuffle, seed 42)` with groups = district, stratified by label, computed once and saved; every run loads the same file and checks alignment.
- **Detail:** Rabi folds: 11–17 districts, 8,152–9,799 points; Kharif: 14–16 districts, 18,007–19,426 points.

**Q42. How exactly did you tune?**
- **Short:** Nested: in each outer training set, 3-fold district-grouped inner CV on a 25% within-district sample; 12 random configurations; early stopping (≤ 800 rounds, patience 30); best by inner macro-F1; refit on 100%; test once.
- **Follow-up:** *Why 25%?* → Full-size tuning was timed at 30–40 h on our laptop; 25% took ~10–12 h for all planned models. Chosen by the project owner, documented.

**Q43. Is your pipeline reproducible?**
- **Short:** Yes: scripts 01–08, seed 42, saved folds, each run's `config.json` records settings, features, label-map hash, git commit and machine. A second machine must reproduce our fold scores exactly (`check_machine.py`) before contributing.

**Q44. How long did training take?**
- **Short:** Fixed LightGBM ≈ 11 s per Kharif fold; tuned runs: Rabi LightGBM 8 min, Rabi RF 18 min, Kharif LightGBM 18 min, Kharif RF 52 min.

**Q45. What is the status of tuned XGBoost and CatBoost?**
- **Short:** Running on a second machine with a GPU; results not yet received, so they are marked pending. All primary hypotheses are complete without them.

---

## I. Research-methodology questions

**Q46. Why did you use district-based cross-validation?**
- **Short:** Because points are clustered along routes; random splits put near-identical neighbours in train and test. District CV tests what we care about — performance in a district without survey data — and our RQ3 shows random CV would overstate by 7.5–8.4 points.
- **Follow-up:** *Why not route-grouped CV?* → The ID does not define a route reliably (86 of 852 groups cross districts); district is the defensible unit.

**Q47. How did you prevent data leakage?**
- **Short:** District folds; no location/date/stage features (enforced in code); everything learned — `other` merge, encoder, class weights, tuning, SMOTE — fitted inside training folds; tuning with nested district CV; same saved folds for all runs.
- **Follow-up:** *How would you detect leakage?* → Suspiciously high grouped-CV scores (> 0.95); our best is 0.59, and only random folds reach ~0.70.

**Q48. How do you know the model learns crops and not geography?**
- **Short:** It never sees location; it is tested on districts it never saw; SHAP shows it relies on the expected phenological signals (Feb–Apr greenness for winter crops, August and season variability for summer crops).
- **Detail:** Some geography remains implicit (e.g. climate shifts the calendar), which is why the province test drops to ~0.40 — we report that.
- **Follow-up:** *Could the model learn district-specific image dates?* → Monthly medians reduce that; district CV ensures any such shortcut does not help on held-out districts.

**Q49. Were your hypotheses decided before seeing results?**
- **Short:** Yes; hypotheses, primary family, statistics and decision rule are in `DECISIONS.md` dated before the research runs.

**Q50. Why compare tuned vs tuned?**
- **Short:** Otherwise the comparison measures whose default settings happen to fit; same budget for both makes it fair.

---

## J. Critical and challenging questions

**Q51. Why is your macro-F1 only about 0.59?**
- **Short:** Because macro-F1 averages 18–19 classes equally, and about 7–8 small or mixed classes (millet, chillies, grassland, shrub, `other`, sorghum, coriander) are hard; the major crops reach 0.88–0.96 F1, and accuracy is 81–82%, kappa 0.72–0.78, on unseen districts.
- **Detail:** 70% of Kharif points are in classes with F1 ≥ 0.87. The baseline macro-F1 is 0.03–0.04.
- **Follow-up:** *Is 0.59 good?* → Under district CV with 18 imbalanced classes, it is a realistic, honest number; random CV would have reported ~0.68–0.70.

**Q52. How can you justify your model's performance?**
- **Short:** Compared with a majority baseline (0.04 → 0.59), with honest district validation, statistical confidence intervals, and per-class results showing excellent major-crop mapping.

**Q53. Why did SMOTE fail?**
- **Short:** It gave +0.008 to +0.015 macro-F1, within fold noise (SD ~0.03). Synthetic points lie between existing points of the same class from the same districts, so they add no new information about how a crop looks elsewhere — which is what district CV tests.
- **Follow-up:** *Then what would work?* → New, more diverse data; possibly phenology-based augmentation (time shifts, noise, month dropout), to be tested inside folds.

**Q54. Why didn't radar help more in the monsoon?**
- **Short:** Because optical monthly composites were almost complete even in the monsoon (≤ 0.7% missing in August); radar rarely had to replace missing optical data.
- **Detail:** When we restrict optical information to one image, radar's gain rises to +0.047 in Kharif (H1c Kharif supported, secondary). The 2022-23 monsoon may have been less cloudy at our points than expected — not tested.

**Q55. Why is LightGBM better in Kharif but not conclusively in Rabi?**
- **Short:** In Rabi, tuned RF and LightGBM are tied (+0.004, CI includes 0); in Kharif LightGBM wins +0.032 on macro-F1 but not on accuracy (+0.001) or kappa (+0.004), so its advantage is on the smaller classes, of which Kharif has more with overlapping calendars.
- **Detail:** Per-fold Δ in Rabi have mixed signs (−0.003, +0.018, +0.024, −0.001, −0.010). The class-structure explanation is plausible, not tested.

**Q56. Can your model generalise to another year?**
- **Short:** Untested — we have one year. Weather and sowing dates shift the calendar; we would expect some drop. Multi-year validation is our first future step.

**Q57. Can your model classify crops before harvest?**
- **Short:** Partly: using only the first 4 months, macro-F1 is 0.50 (Rabi, Nov–Feb) and 0.51 (Kharif, May–Aug) versus 0.57 for the full season. The main model is a post-season mapper because it uses months after the survey date.

**Q58. What is the novelty of your research?**
- **Short:** Not a new algorithm; a rigorous, controlled evaluation on a large national Pakistani survey: district-grouped CV throughout, quantified leakage of random CV (per crop), pre-registered hypotheses with a district bootstrap and Holm correction, and SHAP on held-out districts.

**Q59. What would you change if you had another month?**
- **Short:** Finish tuned XGBoost/CatBoost; audit 200 labels; test phenology-based augmentation and a temporal deep model under the same protocol; tune at 100% instead of 25%.

**Q60. Your best Rabi model (0.591) is about the same as SMOTE + LightGBM (0.585). Why not use SMOTE?**
- **Short:** SMOTE's gain over plain LightGBM was within noise and it interacts with the feature-set comparisons; tuning gave a supported gain (+0.023). We never tested SMOTE plus tuning together — an honest open question.

---

## K. Questions targeting weaknesses

**Q61. Your labels weren't audited — how can you trust the results?**
- **Short:** All models and feature sets are evaluated on the same labels, so *comparisons* are fair; absolute scores could be lower than the true accuracy if labels are noisy. The audit is our first open task.

**Q62. Districts next to each other share conditions — isn't there still leakage?**
- **Short:** Some residual spatial dependence remains across fold boundaries; district CV reduces it substantially (random → district −0.075/−0.084), and our province test shows the further drop for larger distances.

**Q63. You tuned on only 25% — isn't your RQ4 conclusion weak?**
- **Short:** Both models had the same 25% budget, so the comparison is fair; absolute tuned scores may be slightly conservative. The Rabi "no clear difference" is a genuine tie within our budget, not proof of equality.

**Q64. The single-image baseline uses each point's own survey date — isn't that unrealistic?**
- **Short:** Yes, it is optimistic for the single image (a real map uses one date for a region), which makes our series-vs-single gain conservative.

**Q65. Why should we believe SHAP?**
- **Short:** SHAP is exact for tree models (TreeExplainer) and computed on held-out districts; but it explains the model, not causes, and splits credit among correlated features — we use it to check plausibility, not to prove mechanisms.
