# Quick Revision Sheet

> **Update 2026-12-30:** the tuned XGBoost and CatBoost runs are finished and included below. LightGBM is no longer
> the single best model (the tuned boosters score almost the same), and the "Don't" about presenting them as done
> no longer applies. See the [final report](../final_report.pdf).

**Crop-type classification in Pakistan · Sentinel-1 + Sentinel-2 · one model per season · district-grouped CV**

## Dataset

| | Rabi (winter) | Kharif (summer) |
|---|---|---|
| Usable points | **43,834** | **92,930** |
| Districts | 64 | 75 |
| Survey month(s) | March 2023 | Aug (49,491) + Sep (43,439) 2023 |
| Image window | Nov 2022 – Apr 2023 | May – Oct 2023 |
| Biggest class | Wheat 24,882 (57%) | Rice 36,493 (39%) |
| Modelled classes | 15 named + `other` | 17 named + `other` |

Raw 136,822 → **136,764** (−56 cotton stalk residues, −2 repeated points). 397 spellings → clean names.
Date from the **ID**; `Code`, `Date`, `Stage`, location: **never features**. Rare classes (< 300 per season,
scaled: 300 × n_train/n_season) → `other`, **inside each training fold**.

## Satellites and extraction

S2 `S2_SR_HARMONIZED`, Cloud Score+ `cs_cdf ≥ 0.6`, 10 bands B2–B8A, B11, B12 + NDVI, EVI, NDWI ·
S1 `S1_GRD` IW, VV, VH, VH−VV (dB), one orbit direction per district/season · **20 m circle median**,
monthly medians, 300 points per GEE request · single date: S2 ±15 d (median 1.3 d), S1 ±6 d (median ~2.2 d)
· missing: Rabi 0%, Kharif ≤ 0.7% (Aug), S1 0%.

## Features: 193 = 16 bands × 6 months (96) + 16 × 6 stats (96) + `s2_ndvi_buffer_std` (1)

S2-only 157 · S1-only 36 · stats: max, min, mean, std, amp, slope · names `s2_ndvi_m07`, `s1_vh_vv_amp`.

## Formulas

| | |
|---|---|
| NDVI | (B8 − B4)/(B8 + B4) |
| EVI | 2.5 (NIR − Red)/(NIR + 6 Red − 7.5 Blue + 1) |
| NDWI | (B3 − B8)/(B3 + B8) |
| Precision / Recall | TP/(TP+FP) · TP/(TP+FN) |
| F1 | 2PR/(P+R) = 2TP/(row + col) |
| Macro-F1 | mean of class F1s (equal weight) |
| Kappa | (p_o − p_e)/(1 − p_e), p_e = Σ row·col / N² |
| Class weight | w_k = n/(K·n_k) (balanced); √w_k (sqrt) |
| Boosting | F_m = F_{m−1} + η·h_m |
| Slope | Σ(t−t̄)(x−x̄)/Σ(t−t̄)² |
| Holm | i-th smallest p × (m − i + 1), running max |

## Models (district folds, macro-F1 fold mean ± SD)

| Model | Rabi | Kharif |
|---|---|---|
| Majority baseline | 0.042 (acc 0.566) | 0.031 (acc 0.392) |
| RF fixed / tuned | 0.549 / 0.585 | 0.530 / 0.560 |
| CatBoost fixed / tuned | 0.503 / 0.597 | 0.485 / 0.590 |
| XGBoost fixed / tuned | 0.557 / 0.592 | 0.555 / 0.591 |
| LightGBM fixed | 0.570 ± 0.036 | 0.567 ± 0.035 |
| **LightGBM tuned (best)** | **0.591 ± 0.027**, κ 0.717, acc 0.808 | **0.590 ± 0.033**, κ 0.780, acc 0.822 |

Fixed LightGBM: 60 rounds, lr 0.1, depth 5, 63 bins, colsample 0.5, balanced weights. RF: 300 trees,
balanced_subsample. Tuning: nested, inner 3-fold district CV, **25% within-district sample**, 12 random configs,
early stopping ≤ 800 / patience 30, refit on 100%.

## Hypotheses and verdicts (pooled Δ macro-F1, district bootstrap 2,000×, Holm over 9 primary tests)

| | Rabi | Kharif | Verdict |
|---|---|---|---|
| **H1a** S1+S2 > S2 | +0.032 [0.022, 0.041] | +0.034 [0.025, 0.042] | supported |
| **H1b** gain larger in Kharif | +0.002 [−0.012, 0.015], p 0.82 | | **not** supported |
| **H2** series > single image | +0.216 [0.195, 0.235] | +0.245 [0.222, 0.262] | supported |
| **H3** random > district CV | +0.075 [0.057, 0.089] | +0.084 [0.058, 0.105] | supported |
| **H4a** tuned LGB > tuned RF | +0.004 [−0.003, 0.011] | +0.032 [0.020, 0.044] | Rabi **no**, Kharif yes |
| H4-tuning (secondary) | +0.023 | +0.022 | supported |
| H3-province (secondary) | +0.097 | +0.120 | supported |
| H1c (secondary) | +0.008 n.s. | +0.013 | Kharif only |

Rule: supported ⇔ Holm p < 0.05 **and** |Δ| ≥ 0.01. Holm p floor 0.0045 ("0.005").

**Fold-mean anchors:** S1 / S2 / fused: Rabi 0.353 / 0.537 / 0.570; Kharif 0.344 / 0.536 / 0.567 · single
0.350 / 0.324 · survey month 0.395 / 0.366 · random 0.680 / 0.671 · province 0.419 / 0.375 · first-k (fused)
Rabi 0.276 → 0.570, Kharif 0.278 → 0.567.

## Per-class (tuned LightGBM, pooled F1)

Best: Rice 0.96 · Wheat 0.93 · Maize (Rabi) 0.90 · Sugarcane (Kharif) 0.89 · Water 0.87–0.89 · Cotton 0.88 ·
Built-up (Kharif) 0.88. Worst: Millet 0.16 (→ maize/sorghum) · Chillies 0.12 (→ cotton 65%) · grassland 0.22–0.26 ·
shrub 0.27–0.39 · `other` 0.34–0.41 · Coriander 0.00 (→ berseem). Maize ↔ sugarcane confusion only ~1–2%.

## SHAP

Optical 79% (Rabi) / 83% (Kharif) of importance. Rabi top: EVI Feb, EVI Mar, NDVI Feb. Kharif top: EVI std,
B11 min, EVI Aug. Maize vs sugarcane: Kharif → season-mean EVI/NDVI; Rabi → red-edge April (B5), NDVI slope.

## Imbalance experiments (not adopted)

Random oversampling (RF): millet F1 0.076 → 0.115, onion precision 81% → 71%; macro-F1 +0.006 / +0.002.
SMOTE to 1,500 (LightGBM): Rabi 0.570 → 0.585, Kharif 0.567 → 0.575 — within SD ~0.03. Augmentation: **proposed only**.

## Key decisions → justification

District CV → neighbours leak (+0.075/+0.084) · one model per season → different crops/months ·
`other` inside folds → no test influence · macro-F1 → imbalance · district bootstrap → non-independent points ·
tuned vs tuned → fair · 25% tuning → 30–40 h vs ~10–12 h; conservative, same for all.

## Don'ts

Don't quote accuracy alone · don't present XGBoost/CatBoost tuned as done · don't say random-CV numbers as
performance · don't claim a map, other years, label audit, or augmentation · don't say radar matters more in the
monsoon · don't say LightGBM wins in Rabi · don't quote inner tuning scores.

## Memorise

**0.59** macro-F1 both seasons · **+0.03** radar · **+0.22 / +0.25** series vs single · **+0.075 / +0.084**
leakage · Kharif-only boosting win **+0.032** · **193** features · **136,764** points · **20 m**, **6 months**, **5 district folds**, **seed 42**.
