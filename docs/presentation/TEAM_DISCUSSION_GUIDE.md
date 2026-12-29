# Team Discussion and Presentation Preparation Guide

**Crop-type classification in Pakistan from Sentinel-1 and Sentinel-2 time series**
Muhammad Murtaza · Huzaifa Naeem · Ayan ur Rehman · Hammad Asim Kayani

> **How to use this guide.** Read it top to bottom once tonight. Every number in it comes from the saved
> results in the repository (`results/rq/`, `results/cv/`, `results/report/`) or from the data files, and was
> checked while writing. Where something is **not finished** or **only a possible explanation**, it says so
> with a ⚠ or the words *possible reason*. Companion files in the same folder:
> `PRESENTATION_SCRIPT.md` (who says what tomorrow), `VIVA_PREPARATION.md` (questions with answers),
> `QUICK_REVISION.pdf` (one-hour-before sheet), `PRE_PRESENTATION_ISSUES.md` (what to fix or avoid saying).

**Status on the day of writing (2026-12-23).** All laptop experiments are finished (66 runs + 2 tuned
models per season). Tuned **XGBoost and CatBoost** were sent to a second machine with a GPU and their
results **have not arrived** yet. Everything below that depends on them is marked *pending*.

### Two kinds of numbers you will see (read this first)

| Kind | How it is computed | Where it appears | Example (Rabi, LightGBM, S1+S2, district folds) |
|---|---|---|---|
| **Fold mean ± SD** | Score each of the 5 test folds separately, then average the 5 scores | Run tables, bar charts | macro-F1 **0.570 ± 0.036** |
| **Pooled** | Put all out-of-fold predictions (every point predicted once) into one confusion matrix and score it once | Hypothesis tests (Δ, CI, p) | macro-F1 **0.559** |

They differ slightly. All hypothesis **differences (Δ)** use pooled values, so "Δ" is *not always* exactly
"one bar minus the other bar". Section 11.8 explains why.

---

# PART 1 — UNDERSTANDING THE PROJECT

## 1. Project introduction

### 1.1 What problem are we solving?

We want to know **what is growing where** in Pakistan. Given a location (a latitude/longitude) and a season,
our system predicts the **crop or land cover** at that spot: wheat, rice, cotton, sugarcane, maize, onion,
orchard, built-up, water, and so on.

We do this from **satellite images only**. The field survey is used to *teach* the model and to *test* it.
Once trained, the model could label any location in the country without sending someone there.

### 1.2 Real-world motivation

- Pakistan's economy and food security depend heavily on a few crops: wheat in winter, rice, cotton and
  sugarcane in summer. Government planning (procurement, water allocation, import decisions, flood relief)
  needs to know **how much of each crop** is planted and **where**.
- Today this mostly comes from **field surveys and reporting by officials**. Surveys are slow and expensive,
  they cover a limited number of locations, and results arrive late, often after decisions have been made.
- The 2022 floods showed why fast, map-based information matters: you want to know which crops were where
  *before* and *after* the event.

### 1.3 Why satellite imagery?

- **Coverage:** one Sentinel-2 image covers a strip about 290 km wide; the whole country is imaged every few days.
- **Free and consistent:** Sentinel-1 and Sentinel-2 data are free, and the same sensor measures every district
  the same way.
- **Time series:** crops change over the season (sowing → growth → peak → harvest). Satellites capture that
  change repeatedly, and **the shape of the change over time is what identifies a crop** (Section 5.4).

### 1.4 Why machine learning?

A human can tell wheat from rice by looking at a calendar of greenness, but we have **193 numbers per point**
and **136,764 points**. Writing rules by hand ("if NDVI in February > 0.6 and ... then wheat") does not scale to
~16–19 classes and does not handle overlap between crops. A machine-learning classifier **learns these rules from
the labelled survey points** and then applies them to new points.

### 1.5 Objectives and scope

| | In scope | Not in scope |
|---|---|---|
| Area | Pakistan, the surveyed districts of all 4 provinces | Other countries |
| Time | One agricultural year: Rabi 2022-23, Kharif 2023 | Other years (untested, see limitations) |
| Unit | One survey **point** (a 20 m circle) | Field boundaries, area estimates, yield |
| Output | One class label per point and season | A finished national crop map (only possible future work) |
| Models | Random Forest and gradient boosting (LightGBM, XGBoost, CatBoost) | Deep learning (discussed, not run) |

**Objectives** = answer four research questions (RQ1–RQ4, Part 3) with a validation design that tells the
truth about performance in *unseen districts*.

### 1.6 Our contributions (what is new or useful in our work)

1. **An honest evaluation design**: every headline number comes from **district-grouped cross-validation**
   (the model is always tested on districts it never saw in training), and we **measure** how much a careless
   random split would overstate accuracy (+0.075 to +0.084 macro-F1).
2. **A controlled set of comparisons** on one large national survey (136,764 points): optical vs radar vs
   both; single image vs survey month vs full season; Random Forest vs gradient boosting; fixed vs tuned.
   Each comparison changes **one thing only**, uses the same folds, and is tested statistically with a
   **district-level bootstrap** and Holm correction, with hypotheses written down before the runs.
3. **Explainability**: SHAP analysis on held-out districts showing which months and bands the model uses,
   and what separates maize from sugarcane.
4. **A reproducible pipeline**: every number is regenerated by scripts (`scripts/01…08`), seeds fixed (42),
   every run's settings saved in its `config.json`.

### 1.7 Input and output of our model

```
INPUT  (one point, one season)                         OUTPUT
-------------------------------                         ------
193 numbers:                                            one class, e.g. "Sugarcane"
  • 13 optical bands/indices × 6 months   (78)          (Rabi: 15 named classes + "other",
  • 3 radar bands × 6 months              (18)           Kharif: 17 named classes + "other")
  • 6 season statistics × 16 bands        (96)
  • 1 within-circle NDVI spread            (1)
```

The model **never** sees the location (lat/lon), district, province, date, or growth stage. Those are blocked
in code (`FORBIDDEN` pattern in `src/crop/feature_sets.py`), because they would let the model recognise *places*
instead of *crops*.

### 1.8 How it would work in the real world

1. Choose an area and a season (e.g. Kharif 2023, district Larkana).
2. Put a grid of points over the area (or field centres).
3. For each point, Earth Engine computes the same 193 numbers from Sentinel-1/2 (same script, same settings).
4. The trained season model predicts a class for each point → a crop map.
5. Expected quality in an unseen district: about **0.59 macro-F1, 0.78 kappa, 82% accuracy in Kharif**
   (tuned LightGBM), lower for rare crops, much higher for rice, cotton, wheat and sugarcane (F1 0.88–0.96).

⚠ We have **not** built such a map (it is listed as a stretch goal in `docs/PLAN.md`). We should talk about
this as "how it *would* work", not as something we did.

### 1.9 Short opening speech (≈ 60 seconds)

> "Good morning. Pakistan plans its food supply, water and relief around a handful of crops — wheat in
> winter, rice, cotton and sugarcane in summer — but knowing *what is planted where* still depends on slow,
> expensive field surveys. Our project asks: can free satellite images do this job, and how well, *honestly*,
> in places the model has never seen?
>
> We used a national ground survey of about 137 thousand points from 2022-23, extracted six months of
> Sentinel-1 radar and Sentinel-2 optical data for every point, and trained one model per season. Crucially,
> we always tested on **whole districts held out from training**, because neighbouring survey points look alike
> and a random split would flatter the model.
>
> We answer four questions: does radar add to optical data; does a season of images beat a single image;
> how much does a random split overstate accuracy; and does gradient boosting beat Random Forest. The short
> answers: radar helps a little, the season series helps enormously, random splits overstate by 7 to 8 points,
> and boosting wins clearly only in the summer season. Let us show you how we got there."

---

## 2. Dataset understanding

### 2.1 Source

`data/raw/survey_2022_23.xlsx` — **"Pakistan Agricultural Ground Truthing Survey Data 2022-2023"**. The
column definitions follow the Asian Development Bank (ADB) data dictionary for this survey (linked in
`docs/DATA.md`). One sheet, **136,822 rows**, one row = **one georeferenced field observation**.

**How it was collected (as far as documented).** Surveyors travelled along routes and recorded points
(coordinates, date, land class, crop description, growth stage). The ID structure shows points numbered in
sequence within groups (133,721 of 133,885 successive point numbers differ by exactly 1), which is consistent
with **route-based, roadside sampling**. ⚠ The exact survey protocol (who, how the route was chosen, how the
crop was identified) is **not documented in our repository**; do not invent details.

### 2.2 Columns and what we do with them

| Column | Example | Meaning | Our use |
|---|---|---|---|
| `ID` | `3-324-20-2-19082023-1-2` | Point ID; part 5 is the date `DDMMYYYY`, part 4 the season (1 = Rabi, 2 = Kharif) | **Source of the survey date** |
| `Season` | `Kharif` | Rabi or Kharif | Picks the season model |
| `Province` | `Khyber Pakhtunkhwa` | 4 provinces | Leave-one-province-out test; never a feature |
| `District` | `Malakand` | 83 districts in total | **CV group**; never a feature |
| `Date` | `19/08/2023` or `45086` | Mixed Excel numbers and text, day/month swapped | **Not used** |
| `Latitude`, `Longitude` | `34.4305, 71.9044` | GPS position (WGS84) | Where to read the satellite pixels; never a feature |
| `Code` | `3` | Numeric land code, inconsistent | **Not used** (code 7 appears with 9 different land classes) |
| `Land` | `Cropland` | Level-1 class (9 values) | Label for non-crop points |
| `Description` | `Sugarcane` | Crop name typed by surveyor, **397 raw variants** | Label for cropland points (after cleaning) |
| `Stage` | `Peak Growth` | Growth stage, blank for 33,708 rows | **Never a feature** (would not exist for a new area) |

### 2.3 What one observation represents

One row = "on this date, at this GPS point, the surveyor saw *this* land class / crop". We treat it as the
label of a **20 m radius circle** around the point (Section 3.8).

### 2.4 Seasons: Rabi and Kharif, and why we built one model per season

Pakistan has two cropping seasons:

| | **Rabi** (winter) | **Kharif** (summer / monsoon) |
|---|---|---|
| Sown → harvested | Oct–Dec → Mar–May | Apr–Jul → Sep–Nov |
| Main crops | Wheat, rapeseed-mustard, berseem (fodder), chickpea | Rice, cotton, sugarcane, maize, sorghum |
| Our image window | **1 Nov 2022 – 30 Apr 2023** (6 months) | **1 May 2023 – 31 Oct 2023** (6 months) |
| Survey dates in our data | **all in March 2023** | **August (49,491) and September (43,439) 2023** |
| Usable points | **43,834** in 64 districts | **92,930** in 75 districts |

**Why separate models (decision of 2026-12-02):** wheat exists only in Rabi and rice only in Kharif; their
images come from different months. One combined model would have to learn two unrelated calendars and a
label space where "January" means something completely different for each half of the data. Two models are
simpler and each is easier to interpret. The image window **follows the label's season**, not a fixed offset
from the survey date (rule 3 in `AGENTS.md`).

### 2.5 Class distributions (after cleaning)

**Rabi (43,834 points)** — classes with ≥ 300 points become modelled classes; the rest go to `other`.

| Class | Points | Share | | Class | Points | Share |
|---|---:|---:|---|---|---:|---:|
| Wheat | 24,882 | 56.8% | | Sugarcane | 929 | 2.1% |
| Rapeseed mustard | 2,787 | 6.4% | | Chickpea | 720 | 1.6% |
| builtup | 1,979 | 4.5% | | Onion | 566 | 1.3% |
| barren | 1,677 | 3.8% | | shrub | 550 | 1.3% |
| Berseem | 1,598 | 3.6% | | forest | 548 | 1.3% |
| orchard | 1,522 | 3.5% | | grassland | 328 | 0.7% |
| Maize | 1,198 | 2.7% | | *(Sunflower 281, Coriander 262, Tomato 261, Mixed 220, Garlic 194, … 41 more names)* | → `other` | |
| fallow | 1,147 | 2.6% | | water | 964 | 2.2% |

**Kharif (92,930 points)**

| Class | Points | Share | | Class | Points | Share |
|---|---:|---:|---|---|---:|---:|
| Rice | 36,493 | 39.3% | | Sorghum | 1,320 | 1.4% |
| Cotton | 13,316 | 14.3% | | forest | 1,097 | 1.2% |
| Sugarcane | 8,087 | 8.7% | | Jantar | 1,010 | 1.1% |
| builtup | 5,406 | 5.8% | | Sesame | 981 | 1.1% |
| fallow | 4,800 | 5.2% | | Millet | 723 | 0.8% |
| Maize | 4,756 | 5.1% | | grassland | 689 | 0.7% |
| orchard | 4,648 | 5.0% | | Groundnut | 652 | 0.7% |
| barren | 2,779 | 3.0% | | *(Chillies 297, Onion 230, Okra 222, Potato 209, … ~50 more names)* | → `other` | |
| shrub | 2,194 | 2.4% | | water | 1,663 | 1.8% |

*Jantar* is a green-manure / fodder legume (Sesbania) grown in summer.

**Class imbalance in one sentence:** the biggest class is **~76× (Rabi wheat vs grassland)** and **~56× (Kharif
rice vs groundnut)** larger than the smallest modelled class, and the crops below 300 points are even rarer.

### 2.6 District and province distribution (geographical imbalance)

| | Rabi | Kharif |
|---|---|---|
| Districts | 64 | 75 |
| Points per district (min / median / max) | 1 / 630 / 2,656 (Nasirabad) | 2 / 1,141 / 3,117 (Shahdadkot) |
| Punjab | 15,162 | 35,403 |
| Sindh | 10,615 | 36,339 |
| Balochistan | 11,689 | 13,695 |
| Khyber Pakhtunkhwa | 6,368 | 7,493 |

Many crops are **geographically concentrated**: e.g. Kharif groundnut appears in only **7 districts**, Rabi
chickpea in 18. When those districts are held out, the model has seen very few examples of how that crop
looks *elsewhere*. This drives a lot of the RQ3 results.

### 2.7 Dataset limitations (short list — full discussion in Section 15)

- One year only (2022-23).
- Roadside, route-based sampling → neighbouring points are very similar (spatial autocorrelation).
- Labels are free text typed by surveyors; no independent quality check yet (planned 200-point spot-check not done).
- Strong class and geographic imbalance.
- 2,085 Rabi rows have **timestamp IDs** instead of the 7-part format (dated 3–25 March 2023); we parse their date from the timestamp, so they are kept.

### 2.8 One observation's complete journey (our running example)

We follow the very first data row of the workbook (Excel row 3) all the way to a prediction.

| Step | What happens | Value for this point |
|---|---|---|
| Raw row | `ID 3-324-20-2-19082023-1-2`, Kharif, Khyber Pakhtunkhwa, Malakand, lat 34.4305, lon 71.9044, Land = Cropland, Description = Sugarcane, Stage = "Peak Growth " | |
| 1. Date from ID | part 5 = `19082023` → **19 Aug 2023**; part 4 = `2` = Kharif ✔ matches `Season` | `survey_date = 2023-08-19` |
| 2. Label | Cropland → use Description → spelling list maps "Sugarcane" → `Sugarcane` | `label = Sugarcane` |
| 3. Checks | inside Pakistan box, not a duplicate, season agrees → kept | `flags` empty |
| 4. Earth Engine | 20 m circle around the point; Kharif window May–Oct 2023; monthly medians | 193 numbers, e.g. below |
| 5. Season stats | computed from its own 6 monthly values | NDVI mean 0.623, amp 0.243, slope +0.035/month |
| 6. Fold | district fold **2** (all of Malakand is in fold 2) | trained on folds 0,1,3,4 |
| 7. Prediction | tuned LightGBM trained **without any Malakand point** predicts… | **Sugarcane ✔** |

Its NDVI calendar (greenness, Section 5.2):

| Month | May | Jun | Jul | Aug | Sep | Oct |
|---|---|---|---|---|---|---|
| NDVI | 0.61 | 0.50 | 0.58 | 0.65 | 0.66 | 0.74 |
| Radar VH (dB) | −15.3 | −16.9 | −15.8 | −13.1 | −15.4 | −17.1 |

It is **green all season** (never below 0.5). That is exactly the sugarcane signature (Section 5.4): the
median Kharif sugarcane point has NDVI ≥ 0.6 from June to October, while maize is low until July.

---

## 3. Satellite data acquisition

### 3.1 Remote sensing basics

A satellite sensor measures **energy coming back from the ground**. Different surfaces reflect or scatter
energy differently, so the measured values act as a "fingerprint" of the surface.

- **Passive optical sensors** (Sentinel-2) measure **sunlight reflected** by the ground in several
  wavelength ranges ("bands"). They need daylight and **cannot see through clouds**.
- **Active radar sensors** (Sentinel-1) **send their own microwave pulse** and measure the echo
  ("backscatter"). They work **day and night and through clouds**.

### 3.2 Key terms

| Term | Meaning | Our numbers |
|---|---|---|
| **Spatial resolution** | Size of one pixel on the ground | S2: 10 m (B2,B3,B4,B8), 20 m (B5,B6,B7,B8A,B11,B12); S1: 10 m pixel spacing |
| **Temporal resolution (revisit)** | How often the same place is imaged | S2: ~5 days (two satellites); S1: **12 days** in 2022-23 (only Sentinel-1A was working; Sentinel-1B failed in Dec 2021) |
| **Spectral band** | A wavelength range the sensor measures | S2: 10 bands used (blue to shortwave infrared) |
| **Polarisation** | Orientation of the radar wave sent/received | VV and VH (below) |
| **Reflectance** | Fraction of sunlight reflected, 0–1 | S2 values divided by 10,000 → 0–1 |
| **Backscatter (dB)** | Strength of the radar echo on a log scale | typical crops −20 to −8 dB |

### 3.3 Sentinel-2 (optical) — what each band tells us

Collection: **`COPERNICUS/S2_SR_HARMONIZED`** (surface reflectance, i.e. corrected for the atmosphere;
"harmonized" removes a processing-baseline offset introduced in 2022 so values are comparable over time).

| Band | Name (ours) | Wavelength | What it shows about crops |
|---|---|---|---|
| B2 | `b02` | Blue (~490 nm) | Atmosphere, soil, water |
| B3 | `b03` | Green (~560 nm) | Green leaves reflect a little green |
| B4 | `b04` | Red (~665 nm) | **Chlorophyll absorbs red** → low red = healthy vegetation |
| B5, B6, B7 | `b05`–`b07` | **Red edge** (705–783 nm) | The steep rise between red and NIR; sensitive to chlorophyll amount and crop type |
| B8 | `b08` | NIR (~842 nm) | **Leaf structure reflects NIR strongly** → high NIR = dense canopy |
| B8A | `b8a` | Narrow NIR (~865 nm) | Same, narrower |
| B11, B12 | `b11`, `b12` | Shortwave infrared (1610, 2190 nm) | **Water content** of leaves and soil; dry vs wet |

### 3.4 Sentinel-1 (radar)

Collection: **`COPERNICUS/S1_GRD`** (Ground Range Detected, already calibrated and in **dB** in Earth Engine).
Filters: **IW mode** (Interferometric Wide swath, the standard land mode), must contain **both VV and VH**.

- **VV** = sent vertically, received vertically. Sensitive to **soil moisture and surface roughness**, and to
  vertical structures (stems). Flooded rice fields look very dark in VV early in the season (water acts like a mirror).
- **VH** = sent vertically, received horizontally. The wave changes orientation only after **multiple bounces
  inside a canopy**, so VH grows with the **amount of vegetation volume** (leaves, stems).
- **VH − VV** (our `vh_vv`): in dB, subtracting is the same as the ratio VH/VV. It reduces the effect of soil
  moisture and highlights vegetation structure.

C-band radar (wavelength ~5.6 cm) interacts with leaves and stems of about that size, which is why it
"sees" crop structure.

### 3.5 Clouds: the problem and our masking

Clouds and their shadows hide the ground in optical images, especially in the monsoon (July–September).
We used **Cloud Score+** (`GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`), a per-pixel score `cs_cdf` from 0
(cloudy) to 1 (clear). We **keep a pixel only if `cs_cdf ≥ 0.6`** (`CLOUD_SCORE_MIN` in `src/crop/config.py`).

**Alternative:** the Sentinel-2 Scene Classification Layer (SCL). We chose Cloud Score+ as the default on
2026-12-18 (it is a newer, more accurate mask). ⚠ We did **not** run a comparison of SCL vs Cloud Score+; it
remains an "open question, default chosen" in `docs/DECISIONS.md`.

### 3.6 Google Earth Engine (GEE)

GEE is Google's cloud platform that stores the full Sentinel archives and runs computations next to the
data. Instead of downloading terabytes of images, we send our **points** and a **recipe**, and GEE returns
**a table of numbers**. We used the **Python API** (`earthengine-api`) so extraction is a script that anyone
can re-run (`scripts/03_extract_features.py`, `src/crop/gee_features.py`).

### 3.7 Temporal compositing (monthly medians)

For each month of the season we take **all clear images** of that month and compute the **per-pixel median**.

*Why the median?* If a month has 6 clear S2 observations of NDVI `[0.62, 0.65, 0.64, 0.20, 0.66, 0.63]`
(the 0.20 is a missed thin cloud), the mean is 0.567 but the **median is 0.635** — one bad value does not
spoil the month.

*Why monthly?* Daily data are irregular (clouds, orbit gaps). A regular 6-step calendar gives every point
the same feature layout, which tree models need.

### 3.8 Extraction against our survey points — every parameter we used

| Parameter | Value | Where | Why |
|---|---|---|---|
| Circle around point | **20 m radius** | `BUFFER_M` | GPS error and field edges; median of ~12 pixels is more stable than one pixel |
| Reducer inside circle | **median**, at **10 m** scale, `tileScale 4` | `extract_chunk` | robust to a mixed edge pixel |
| Heterogeneity | `s2_ndvi_buffer_std` = std of season-median NDVI inside the circle | `HETEROGENEITY` | tells if the circle is a uniform field or a mix |
| S2 collection | `S2_SR_HARMONIZED` + Cloud Score+ `cs_cdf ≥ 0.6` | `_s2_collection` | clear pixels only |
| S2 values | reflectance ÷ 10,000, + NDVI, EVI, NDWI per image | `prepare` | indices computed before the median |
| S1 collection | `S1_GRD`, IW, VV+VH, **one orbit direction per district and season** | `_s1_collection`, `choose_orbit` | ascending and descending passes look from different angles; mixing them adds noise. We pick the direction with **more images** over that district |
| S1 values | VV, VH (dB), VH − VV | `prepare` | |
| Season windows | Rabi 2022-11-01 → 2023-04-30; Kharif 2023-05-01 → 2023-10-31 | `SEASON_WINDOWS` | follow the label's season |
| Batch size | **300 points per request**, saved per district & season; skip if file exists | `EE_CHUNK_POINTS` | avoids GEE memory/time limits; idempotent restarts |
| Settings file | `extraction_settings.json`; the script refuses to mix settings | | reproducibility |

**Single-date extraction (for RQ2)**, `--single-date`: for each point the **nearest clear S2 pixel within
±15 days** of its survey date and the **nearest S1 image within ±6 days** (half the 12-day revisit), same orbit
direction, same 20 m circle; chosen per pixel with `qualityMosaic` on "closeness in days". Results: every point
got both; median distance **1.3 days for S2, 2.1–2.4 days for S1**.

### 3.9 Missing observations

A month is "missing" for a point if no clear pixel existed in that month. In our final tables this is
**very rare**:

| | Rabi (all months) | Kharif Jul | Kharif Aug | other Kharif months | Sentinel-1 |
|---|---|---|---|---|---|
| S2 missing share | 0.0% | 0.1% | **0.7%** | 0.0% | 0.0% everywhere |

Missing values are **left empty (NaN)** and never filled; LightGBM, XGBoost, CatBoost and scikit-learn's
Random Forest (≥ 1.4) handle NaN natively. This low missingness matters for RQ1 (Section 11/Part 3): optical
data almost never failed, so radar rarely had to "fill a gap".

### 3.10 Why these two satellites, and how they complement each other

| | Sentinel-2 (optical) | Sentinel-1 (radar) |
|---|---|---|
| Measures | Leaf pigment, canopy greenness, water content | Structure, roughness, moisture, volume |
| Clouds | Blocked | Sees through |
| Strength for crops | Excellent at greenness timing (phenology) | Flooded rice, stalk/stem structure, works in monsoon |
| Weakness | Gaps under cloud | Speckle noise, harder to interpret |
| Cost | Free | Free |

Both are free, global, ~10 m, and in Earth Engine → ideal for a national-scale student project.

---

## 4. Data cleaning and preprocessing

All of Phase 1 is in `src/crop/cleaning.py`, run by `scripts/01_clean_labels.py`. Output:
`data/interim/labels.parquet` (usable rows) and `labels_excluded.parquet` (rows set aside, with a reason).

### 4.1 Steps in chronological order

| # | Step | What exactly | Before → after |
|---|---|---|---|
| 1 | Trim text | strip spaces from `Description`, `Stage` (e.g. `"Peak Growth "`) | 397 → **395** distinct descriptions |
| 2 | Survey date from `ID` | 7-part IDs: part 5 `DDMMYYYY`; timestamp IDs (2,085 Rabi rows) parsed from the timestamp | all 136,822 rows get a date; the `Date` column is ignored |
| 3 | Season check | ID part 4 (1 = Rabi, 2 = Kharif) vs `Season` | **0 mismatches** |
| 4 | Level-1 label | clean `Land` → 9 classes: cropland, builtup, orchard, fallow, barren, shrub, water, forest, grassland | |
| 5 | Level-2 label (cropland only) | 395 spellings → canonical names via `src/crop/label_map.csv` (unmapped values make the script fail) | e.g. `Barseem`/`Berseem` → Berseem; `Maize (Corn)` → Maize; `Barrenland`/`Barren` → barren |
| 6 | Final label | cropland rows → crop name; every other land class → the land class itself | orchard stays one class (its 147 melon/watermelon/strawberry/pumpkin/lotus rows stay "orchard") |
| 7 | Combined descriptions | e.g. "apple chilli" → `Mixed / intercrop` | 220 Rabi, 99 Kharif (end up in `other`) |
| 8 | Exclusions | **56 "Cotton Stalk Residues"** (not a growing crop) + **2 repeated points** | 136,822 → **136,764** (all 58 removed are Rabi: 43,892 → 43,834) |
| 9 | Duplicate ID | one `ID` used by two different observations → kept as `…#1`, `…#2` | |
| 10 | Location checks | inside a Pakistan bounding box; points checked inside their districts (by hand, project owner, 2026-12-18) | 0 removed |
| 11 | Dev sample | ~20,000 stratified points (season × label × province) for fast development | `dev_sample.parquet` |

**Never used:** `Code` (mixes classes), `Date` (mixed formats), `Stage` (would not exist for a new area).
`route_id` was dropped because 86 of the 852 five-part ID groups cross district borders, so the ID does not
define a route.

### 4.2 Rare classes and the `other` category — done **inside each training fold**

Rule: a class is modelled only if it has **≥ 300 points in the season**; otherwise it becomes `other`.
But we do **not** apply this to the saved file. We apply it **inside every training fold**, using only the
training rows, with the threshold scaled to the training size:

$$\text{threshold} = 300 \times \frac{n_\text{train}}{n_\text{season}}$$

*Example.* Rabi has 43,834 points; a district fold trains on about 35,000 → threshold ≈ 300 × 35,000/43,834
≈ **240**. Sunflower (281 points total) is kept in a fold if at least ~240 of its points are in the training
districts, otherwise it becomes `other` for that fold — in **both** training and test labels, decided from the
training labels only.

*Why inside the fold?* Choosing classes is a decision learned from data. If we chose it using all data
(including test districts), the test set would influence the model design — a small but real leak (rule 2 in
`AGENTS.md`).

*Consequence you should know:* Sunflower (Rabi), Coriander (Rabi) and Chillies (Kharif) sit near the
threshold, so they are kept in some folds and merged in others. That is why the final per-class table shows
them with small point counts (e.g. Coriander 17 points).

### 4.3 What is done globally vs inside folds

| Done **once, on all data** (cannot leak) | Done **inside each training fold** (would leak otherwise) |
|---|---|
| Text trimming, date parsing, spelling list | Rare-class → `other` decision |
| Earth Engine extraction (each point uses only its own pixels) | Label encoding (`LabelEncoder` fitted on training labels) |
| Season statistics (each point uses only its own 6 values) | Class weights (inverse frequency of training labels) |
| Fold assignment (uses only district and label) | Hyperparameter tuning (inner CV on training districts only) |
| | SMOTE / oversampling (in those experiments) |

**Rule of thumb:** anything computed from *one point's own values* is safe to do globally; anything that
*learns from many points* (counts, means, scalers, model settings) must be learned inside the training fold.

### 4.4 Data-leakage prevention checklist

1. Test districts never appear in training (district folds).
2. No location, district, province, date, orbit or growth stage among the inputs (code raises an error if they appear).
3. Everything fitted (classes kept, encoder, weights, tuning, SMOTE) is fitted on training rows only.
4. Tuning never uses the test fold (nested CV, Section 9).
5. The same saved folds (`data/processed/folds_{season}.parquet`) are used by every model, so comparisons are fair.
6. Our own sanity check: the best district-fold macro-F1 is ~0.59; anything above ~0.95 would have made us suspect leakage first. The highest number we ever saw is **0.699 — and that is the random-split run**, which we *expect* to be inflated.

---

## 5. Feature engineering

### 5.1 The feature vector (exact count: 193 per season)

Naming convention: `{sensor}_{band}_{month or statistic}`.
Examples: `s2_ndvi_m07` (Sentinel-2 NDVI, July), `s1_vh_vv_amp` (radar VH−VV amplitude over the season).

| Family | Bands | × | Count |
|---|---|---|---:|
| S2 monthly | 10 reflectance bands + NDVI, EVI, NDWI = **13** | 6 months | 78 |
| S1 monthly | VV, VH, VH−VV = **3** | 6 months | 18 |
| Season statistics | 16 bands | 6 statistics (max, min, mean, std, amp, slope) | 96 |
| Heterogeneity | `s2_ndvi_buffer_std` | 1 | 1 |
| **Total (fused)** | | | **193** |
| S2 only | 78 + 78 + 1 | | 157 |
| S1 only | 18 + 18 | | 36 |

Month tags: Rabi `m11 m12 m01 m02 m03 m04`; Kharif `m05 m06 m07 m08 m09 m10`.

Other feature sets used in the research questions (`src/crop/feature_sets.py`):

| Set | Content | Fused count |
|---|---|---:|
| `series` | the full 193 above | 193 |
| `month` (`*_svm`) | the 16 monthly values of the point's **own survey month** | 16 |
| `single` (`*_sd`) | the 16 values from the **single image nearest the survey date** | 16 |
| `first1` … `first5` | first *k* months + statistics recomputed on those *k* months | 16k + 96 |

### 5.2 Vegetation and spectral indices

**NDVI — Normalized Difference Vegetation Index**

$$\text{NDVI} = \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}} = \frac{B8 - B4}{B8 + B4}$$

- NIR = near-infrared reflectance (B8), Red = red reflectance (B4), both 0–1.
- Healthy leaves absorb red (for photosynthesis) and reflect NIR (cell structure) → large difference → NDVI near 0.8.
- *Example:* dense crop NIR 0.40, Red 0.05 → (0.40 − 0.05)/(0.45) = **0.78**. Bare soil NIR 0.25, Red 0.20 → 0.05/0.45 = **0.11**. Water: NIR < Red → negative.
- Range −1 to +1. Our Kharif rice: ~0.1 in May–July (flooded/bare), **0.75 in September** (peak).

**EVI — Enhanced Vegetation Index**

$$\text{EVI} = 2.5 \times \frac{\text{NIR} - \text{Red}}{\text{NIR} + 6\,\text{Red} - 7.5\,\text{Blue} + 1}$$

- Blue (B2) corrects for haze; the "+1" and coefficients reduce soil background effects.
- NDVI **saturates** in very dense canopies (stays ~0.8–0.9); EVI keeps rising → better for separating dense crops (sugarcane, peak rice/maize).
- *Example:* NIR 0.40, Red 0.05, Blue 0.03 → 2.5 × 0.35 / (0.40 + 0.30 − 0.225 + 1) = 0.875 / 1.475 = **0.59**.
- EVI features are the **most important features in SHAP** in both seasons (Section 12).

**NDWI — Normalized Difference Water Index (McFeeters)**

$$\text{NDWI} = \frac{\text{Green} - \text{NIR}}{\text{Green} + \text{NIR}} = \frac{B3 - B8}{B3 + B8}$$

- Positive for open water, negative for vegetation. Useful for water bodies, **flooded rice fields** early in the season, and irrigation.

**Radar ratio VH − VV (dB)** — vegetation volume relative to surface scattering (Section 3.4).

### 5.3 Season statistics (96 features)

For each of the 16 bands, over its 6 monthly values $x_1,\dots,x_6$ (missing months skipped,
`src/crop/temporal.py`):

| Statistic | Formula | Agricultural meaning |
|---|---|---|
| `max` | $\max_t x_t$ | peak greenness / peak structure |
| `min` | $\min_t x_t$ | bare soil or harvested state |
| `mean` | $\bar x = \frac{1}{T}\sum_t x_t$ | overall "how green for how long" |
| `std` | $\sqrt{\frac{1}{T}\sum_t (x_t-\bar x)^2}$ (population) | how much the field changes over the season |
| `amp` | $\max - \min$ | size of the growth cycle |
| `slope` | least-squares slope of $x_t$ vs month index $t$ | greening up (+) or drying down (−) across the season |

$$\text{slope} = \frac{\sum_t (t-\bar t)(x_t-\bar x)}{\sum_t (t-\bar t)^2}$$

*Worked example — our Malakand sugarcane point (NDVI):* values 0.61, 0.50, 0.58, 0.65, 0.66, 0.74 →
max **0.743**, min **0.501**, mean **0.623**, amp **0.243**, std ≈ **0.075**, slope **+0.035 per month**
(Σ(t−t̄)(x−x̄) = 0.605, Σ(t−t̄)² = 17.5 → 0.605/17.5 = 0.035).

These summarise the **shape** of the curve so the model does not have to find it from 6 separate numbers.
They use only the point's own values, so computing them before the split **cannot leak**.

*What we did not engineer:* explicit phenology dates (start/peak/end of season), month-to-month differences,
or smoothing (e.g. Savitzky–Golay). The `std`, `amp` and `slope` capture part of that information;
explicit phenology metrics are listed as future work.

### 5.4 Phenology from scratch — maize vs sugarcane as the running example

**Phenology** = the timing of a plant's life stages: sowing → emergence → rapid growth → peak → senescence
(yellowing) → harvest. Each crop has its own calendar, and greenness (NDVI/EVI) traces it.

**Median NDVI of all surveyed points, Kharif (May–October 2023):**

| Crop | May | Jun | Jul | Aug | Sep | Oct | Story |
|---|---|---|---|---|---|---|---|
| **Sugarcane** | 0.47 | 0.62 | **0.71** | 0.71 | 0.72 | 0.69 | Planted months earlier; a 10–12-month crop → **green all season** |
| **Maize** | 0.26 | 0.23 | 0.28 | 0.55 | **0.65** | 0.43 | Sown in July → greens Aug–Sep → harvested Oct |
| Rice | 0.12 | 0.08 | 0.11 | 0.54 | **0.75** | 0.65 | Flooded/bare until July, peaks September |
| Cotton | 0.13 | 0.32 | 0.54 | **0.63** | 0.60 | 0.43 | Sown Apr–May, peak Aug |

In Kharif, maize and sugarcane are both green in **September** (0.65 vs 0.72) → a single September image
cannot separate them well. But **season-mean NDVI** (maize 0.42 vs sugarcane 0.65) separates them
immediately. This is precisely what SHAP found: the top maize-vs-sugarcane features in Kharif are
`s2_evi_mean` and `s2_ndvi_mean` (Section 12).

**Median NDVI, Rabi (Nov 2022 – Apr 2023):**

| Crop | Nov | Dec | Jan | Feb | Mar | Apr | Story |
|---|---|---|---|---|---|---|---|
| Wheat | 0.20 | 0.33 | 0.68 | **0.75** | 0.66 | 0.20 | Sown Nov, peak Feb, harvested Apr |
| **Maize** | 0.65 | 0.60 | 0.20 | 0.17 | 0.43 | **0.80** | Spring maize sown ~Feb, very green in April (the Nov value is the previous crop) |
| **Sugarcane** | 0.68 | 0.58 | 0.43 | 0.24 | 0.24 | 0.36 | Green in autumn, **low Feb–Apr** (harvest/crushing season, regrowth starting) |
| Rapeseed mustard | 0.31 | 0.48 | **0.62** | 0.56 | 0.31 | 0.13 | Earlier than wheat |

In Rabi, the clearest difference is **April**: maize 0.80 vs sugarcane 0.36. SHAP's top Rabi
maize-vs-sugarcane feature is `s2_b05_m04` (red-edge in April), then the NDVI slope (maize rising, sugarcane
falling over the season).


![Monthly NDVI, red-edge (B5) and radar VH of maize vs sugarcane, mean with spread, both seasons](../../results/report/figures/profiles_maize_sugarcane.png)
*Figure: Monthly NDVI, red-edge (B5) and radar VH of maize vs sugarcane, mean with spread, both seasons* (`results/report/figures/profiles_maize_sugarcane.png`)

⚠ *Interpretation caution:* the agronomic stories (sowing dates, harvest/crushing season) are our
**explanations** of the curves; the curves themselves are measured. We did not have sowing or harvest dates.

### 5.5 Sensor fusion

"Fusion" here means **feature-level fusion**: we simply put the S1 and S2 columns side by side (193 columns)
and let the model use both. Alternatives would be decision-level fusion (train two models and combine their
votes) or deep fusion networks. Feature-level fusion is the simplest and works well with tree models. RQ1
tests whether it helps.

### 5.6 How the final feature vector is built

`scripts/04_build_dataset.py` joins the Earth Engine CSVs (one per district and season) to the labels by
`point_id`, adds the 96 season statistics (`crop.temporal.add_band_stats`), and writes
`data/processed/{Rabi,Kharif}.parquet` (Kharif: 92,930 rows × 204 columns = 193 features + 11 metadata
columns). For other feature sets, `crop.feature_sets.add_derived` builds the survey-month (`*_svm`) and
first-*k* columns on the fly; `columns()` returns the exact list and raises an error if any metadata slipped in.

---

## 6. Complete machine-learning pipeline

```mermaid
flowchart TD
    A["Raw survey xlsx<br/>136,822 rows (read-only)"] -->|"01_clean_labels.py<br/>dates from ID, spelling list,<br/>exclusions"| B["labels.parquet<br/>136,764 rows<br/>Rabi 43,834 · Kharif 92,930"]
    B -->|"03_extract_features.py<br/>Earth Engine, 300 points/request"| C["Monthly S1/S2 features<br/>per district & season (CSV)"]
    B -->|"03_extract_features.py --single-date"| C2["Single-date features<br/>nearest image to survey date"]
    C -->|"04_build_dataset.py<br/>join + 96 season statistics"| D["Season tables<br/>193 features per point"]
    D -->|"05_train_cv.py<br/>StratifiedGroupKFold by district, seed 42"| E["Saved folds<br/>folds_{season}.parquet"]
    D --> F
    C2 --> F
    E --> F["run_matrix.py<br/>results/rq/matrix.csv: 35 run definitions<br/>per fold: merge rare → weights → (tune) → fit → predict"]
    F --> G["Per run: folds.csv, per_class.csv,<br/>confusion.csv, predictions.parquet, config.json"]
    G -->|"06_compare.py<br/>district bootstrap, Holm"| H["hypotheses.csv<br/>41 comparisons"]
    G -->|"07_shap.py<br/>refit per fold, TreeExplainer<br/>on held-out districts"| I["SHAP importance<br/>maize vs sugarcane contrast"]
    H --> J["08_build_report.py<br/>tables, figures, PDF"]
    I --> J
    G --> J
    J --> K["docs/final_report.pdf"]
```

| Script | Responsibility |
|---|---|
| `01_clean_survey_text.py`, `01_fetch_timestamp_ids.py` | trim text, list timestamp IDs for review |
| `01_clean_labels.py` | clean labels, exclusions, dev sample |
| `03_extract_features.py` | Earth Engine monthly (and `--single-date`) features, per district, idempotent |
| `04_build_dataset.py` | join, season statistics, missing-month report |
| `05_train_cv.py` | saved folds; the earlier baseline / RF / fixed-booster experiments |
| `run_matrix.py` | every research-question run (35 rows × 2 seasons), skips finished runs |
| `06_compare.py` | paired statistical comparisons → `results/rq/hypotheses.csv` |
| `07_shap.py` | SHAP explanations |
| `08_build_report.py` | report tables, figures, PDF (fills `{{placeholders}}` from results) |
| `check_machine.py` | proves a second machine reproduces our numbers exactly before it runs anything |

**Inside one fold (the core loop in `src/crop/runs.py::execute`):**

```mermaid
flowchart TD
    T["Training districts<br/>(4 folds)"] --> R["Count classes →<br/>keep ≥ 300×n_train/n_season,<br/>rest → other"]
    R --> W["Class weights<br/>(inverse frequency)"]
    W --> U{"Tuned run?"}
    U -->|yes| N["Inner 3-fold CV by district<br/>on 25% sample:<br/>12 configs → best"]
    U -->|no| M["Fixed settings"]
    N --> FIT["Fit on 100% of<br/>training rows"]
    M --> FIT
    FIT --> P["Predict held-out district fold<br/>(same 'other' merge)"]
    P --> S["Scores + predictions saved"]
```

---

# PART 2 — MODEL TRAINING AND EXPERIMENTAL METHODOLOGY

## 7. Machine-learning algorithms

All our models are built from **decision trees**, so we start there.

### 7.1 A decision tree in one minute

A decision tree asks a sequence of yes/no questions about the features:

```
                 s2_ndvi_m09 > 0.60 ?
                 /                  \
              yes                    no
     s2_ndvi_mean > 0.55 ?        s1_vh_m08 < -17 ?
       /          \                 /         \
  Sugarcane     Rice / Maize     water      fallow ...
```

**Learning** = choosing, at each step, the question that best separates the classes in the training data
(measured by Gini impurity or by the loss's gradient). **Prediction** = drop a point down the tree and read the
class at the leaf. One deep tree memorises the training data (overfits); shallow trees underfit. Ensembles fix this.

**Why trees suit our data:** they handle features on different scales (reflectance 0–1, dB −25 to −5) without
scaling, they handle **missing months (NaN)**, they capture interactions ("green in September **and** green in
June"), and they are fast on 100k rows.

### 7.2 Bagging vs boosting

| | **Bagging** (Random Forest) | **Boosting** (LightGBM, XGBoost, CatBoost) |
|---|---|---|
| Trees built | **independently, in parallel** | **one after another**; each fixes the previous ones' errors |
| Each tree | deep, trained on a bootstrap sample of rows and random subsets of features | shallow, trained on the **gradient of the loss** (the current errors) |
| Combining | **majority vote** / average of probabilities | **sum** of all trees' outputs (scaled by the learning rate) |
| Reduces mainly | variance (instability) | bias (systematic error) |
| Risk | rarely overfits, may plateau | can overfit if too many rounds → needs learning rate, early stopping |

### 7.3 Random Forest (RF)

- **Principle:** grow many deep trees; each on a bootstrap sample of the rows (sampling with replacement)
  and considering only a random subset of features at each split (`max_features`). Average their votes.
- **Intuition:** individual trees make different mistakes; averaging cancels them out.
- **Prediction:** $\hat y = \arg\max_k \frac{1}{B}\sum_{b=1}^{B} p_b(k \mid x)$, where $B$ = number of trees and $p_b$ the class probabilities of tree $b$.
- **Our fixed settings** (`src/crop/models.py`): **300 trees**, `class_weight="balanced_subsample"`, all CPU cores, seed 42.
- **Tuned search space:** `max_features` ∈ {sqrt, 0.2, 0.4}, `min_samples_leaf` ∈ {1, 2, 5, 10}, `max_depth` ∈ {None, 20, 30}, weighting ∈ {balanced, sqrt}.
- **Chosen in tuning:** mostly `max_features = 0.2`, `min_samples_leaf = 2`; Rabi chose `sqrt` weighting in all 5 folds.
- **Pros:** robust, few settings, hard to overfit. **Cons:** large in memory (several GB in Kharif), slower (≈60 s per Kharif fold in our saved runs vs ≈11 s for fixed LightGBM), weaker on rare classes than boosting here.

### 7.4 Gradient boosting (the idea behind LightGBM, XGBoost, CatBoost)

Start with a constant prediction. Then repeat for $m = 1 \dots M$ rounds:

$$F_m(x) = F_{m-1}(x) + \eta \cdot h_m(x)$$

- $F_m(x)$ = the model's score after $m$ trees (for multiclass, one score per class, turned into probabilities with softmax),
- $h_m$ = a small tree fitted to the **negative gradient** of the loss (for log-loss: "true class indicator minus predicted probability" — literally *the current errors*),
- $\eta$ = **learning rate** (0.05–0.1 for us): how big a step each tree takes.

Loss for multiclass (log-loss / cross-entropy): $L = -\sum_i w_i \log p_{i, y_i}$, where $p_{i,y_i}$ is the
predicted probability of the true class of point $i$ and $w_i$ is its **sample weight** (our class weights).

### 7.5 LightGBM (our main / reference model)

- **Special tricks:** histogram binning of features (fast), **leaf-wise** tree growth (splits the leaf with the
  largest gain, so trees are deep where needed), native NaN handling.
- **Fixed reference settings** (used for all RQ1–RQ3 runs): 60 rounds, learning rate 0.1, `max_depth` 5,
  `max_bin` 63, `colsample_bytree` 0.5 (each tree sees a random half of the features), balanced sample weights, 6 threads.
- **Tuned search space:** `num_leaves` {15, 31, 63, 127}, `learning_rate` {0.05, 0.1}, `min_child_samples`
  {10, 20, 50, 100}, `colsample_bytree` {0.3, 0.5, 0.8}, `reg_lambda` {0, 1, 5}, weighting {balanced, sqrt};
  rounds chosen by early stopping (max 800, patience 30).
- **Chosen in tuning (typical):** `num_leaves` 31, learning rate 0.05, `colsample_bytree` 0.5, `reg_lambda` 5,
  `min_child_samples` 10, **~106–199 rounds**, balanced weights (4 of 5 folds Kharif, 3 of 5 Rabi).
- **Why it is our reference:** best fixed-setting booster in our first comparison (2026-12-19) and fast
  (≈11 s per Kharif fold with fixed settings), so we could afford ~60 runs.

### 7.6 XGBoost

- Same boosting idea, **level-wise** growth (all leaves at one depth split together), second-order (Newton)
  steps, strong regularisation; `tree_method = hist` (histograms like LightGBM).
- Fixed settings: 60 rounds, learning rate 0.1, depth 5, `max_bin` 64, `colsample_bytree` 0.5.
- Search space: `max_depth` {4, 6, 8}, learning rate {0.05, 0.1}, `min_child_weight` {1, 5, 10},
  `colsample_bytree` {0.3, 0.5, 0.8}, `reg_lambda` {0, 1, 5}, weighting.
- ⚠ **Tuned XGBoost is pending** (running on the GPU machine with `device="cuda"`).

### 7.7 CatBoost

- Boosting with **symmetric (oblivious) trees** — the same question at every node of a level — and ordered
  boosting designed to reduce overfitting; famous for categorical features (we have none).
- Fixed settings: 60 iterations, learning rate 0.1, depth 5, `border_count` 63, `rsm` 0.5 (feature sampling).
- Search space: `depth` {4, 6, 8}, learning rate {0.05, 0.1}, `l2_leaf_reg` {1, 3, 10}, `rsm` {0.3, 0.5, 0.8}.
  On GPU, `rsm` is not supported for multiclass, so it is **dropped** there (logged in `DECISIONS.md`).
- ⚠ **Tuned CatBoost is pending** (GPU machine).
- With fixed settings it was clearly the weakest booster (0.503 Rabi, 0.485 Kharif). *Possible reason:* 60
  symmetric depth-5 trees are a very small model for 16–18 classes; with fixed, equal budgets CatBoost may
  simply need more rounds. Tuning will show whether that is the case.

### 7.8 The majority-class baseline

`DummyClassifier(strategy="most_frequent")` always predicts the biggest class (wheat in Rabi, rice in Kharif).
It shows what "no learning" looks like: **accuracy 0.566 (Rabi), 0.392 (Kharif) but macro-F1 0.042 / 0.031,
kappa 0.0**. This is the clearest demonstration of why accuracy alone is misleading (Section 10).

### 7.9 All model results (district folds, S1+S2 season series, fold mean ± SD)

| Model | Rabi macro-F1 | Rabi kappa | Kharif macro-F1 | Kharif kappa |
|---|---|---|---|---|
| Majority baseline | 0.042 | 0.000 | 0.031 | 0.000 |
| Random Forest, fixed | 0.549 ± 0.041 | 0.677 | 0.530 ± 0.036 | 0.771 |
| Random Forest, tuned | 0.585 ± 0.037 | 0.716 | 0.560 ± 0.039 | 0.776 |
| CatBoost, fixed | 0.503 ± 0.035 | 0.590 | 0.485 ± 0.035 | 0.670 |
| XGBoost, fixed | 0.557 ± 0.032 | 0.668 | 0.555 ± 0.034 | 0.743 |
| LightGBM, fixed (reference) | 0.570 ± 0.036 | 0.683 | 0.567 ± 0.035 | 0.756 |
| **LightGBM, tuned (best)** | **0.591 ± 0.027** | **0.717** | **0.590 ± 0.033** | **0.780** |
| XGBoost, tuned | *pending* | | *pending* | |
| CatBoost, tuned | *pending* | | *pending* | |

Accuracy of the best model: **0.808 (Rabi), 0.822 (Kharif)**.

### 7.10 Default vs tuned — what changed

Tuning gave **+0.023 (Rabi) / +0.022 (Kharif)** pooled macro-F1 for LightGBM (supported) and +0.036 / +0.030
fold-mean for Random Forest. The fixed LightGBM (60 rounds at learning rate 0.1) was *under-fitted*: tuning
picked slower learning (0.05) with ~2–3× more rounds and stronger L2 regularisation.

---

## 8. Cross-validation and data leakage

### 8.1 Train / validation / test

- **Training set:** rows the model learns from.
- **Validation set:** rows used to *choose settings* (hyperparameters, early stopping).
- **Test set:** rows used *only once* to report performance. If the test set influences any choice, the
  reported score is optimistic.

**Cross-validation (CV)** = split the data into *k* folds (we use **5**); train on 4, test on 1, repeat 5 times
so every point is tested exactly once (its prediction is "out-of-fold").

### 8.2 Random CV vs district CV — a three-district example

Imagine three districts (illustrative numbers):

| District | Points | Typical crops |
|---|---|---|
| Larkana (Sindh) | 6 | rice, rice, rice, rice, sugarcane, rice |
| Badin (Sindh) | 6 | rice, sugarcane, sugarcane, rice, cotton, rice |
| Malakand (KP) | 6 | maize, sugarcane, maize, maize, orchard, maize |

**Random split** (3 folds): each fold takes ~2 random points from *every* district. When we test a Malakand
maize point, the training set contains other Malakand maize points **a few hundred metres away on the same
road**, with the same soil, sowing date, weather and even the same image dates. The model can score well by
recognising *"this looks like Malakand"* rather than *"this looks like maize"*.

**District split** (3 folds): fold A = all of Larkana, fold B = all of Badin, fold C = all of Malakand. When we
test Malakand, **no Malakand point was used in training**. The model must recognise maize from what maize
looks like in *other* districts — exactly the situation when we map a district without survey data.

```mermaid
flowchart LR
    subgraph Random["Random 5-fold CV"]
      direction TB
      R1["Fold test = random 20% of points<br/>from EVERY district"] --> R2["Neighbours of each test point<br/>are in training → optimistic"]
    end
    subgraph District["District 5-fold CV (our headline)"]
      direction TB
      D1["Fold test = whole districts<br/>(~12–17 per fold)"] --> D2["No point of a test district<br/>is in training → honest"]
    end
```

### 8.3 Spatial autocorrelation, spatial leakage and distribution shift

- **Spatial autocorrelation:** nearby things are more alike than distant things (Tobler's first law). Our
  survey points sit **a few hundred metres apart along routes**, so neighbours share soil, irrigation, sowing
  dates and image acquisitions.
- **Spatial leakage:** when such neighbours are split between training and test, the test is no longer
  independent; the score measures "interpolation between neighbours", not generalisation.
- **Distribution shift:** a new district differs (soil, climate, sowing calendar, varieties, mix of crops).
  District CV *includes* this shift in the test; random CV hides it.

**Evidence that this matters in our data (RQ3):** random folds give **0.680 vs 0.570** fold-mean macro-F1
(Rabi LightGBM). Random-fold SDs are tiny (±0.006) because every fold is a near copy of the others;
district-fold SDs are ±0.03–0.04 because each fold contains different places.

### 8.4 How our folds were generated

`src/crop/cv.py`:

- **District folds:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` with
  `groups = district` and stratified on `label` — every district is in exactly one fold, and the algorithm tries
  to spread crops evenly across folds.
- **Random folds:** `StratifiedKFold(5, shuffle=True, random_state=42)` (for the leakage comparison only).
- **Province scheme:** leave-one-province-out (4 folds) for the extra test (H3-province).

| Fold | Rabi points | Rabi districts | Kharif points | Kharif districts |
|---|---:|---:|---:|---:|
| 0 | 9,799 | 12 | 18,545 | 15 |
| 1 | 9,084 | 11 | 18,007 | 16 |
| 2 | 8,547 | 12 | 18,032 | 15 |
| 3 | 8,252 | 12 | 18,920 | 14 |
| 4 | 8,152 | 17 | 19,426 | 15 |

**Consistency across experiments:** folds are computed **once** and saved
(`data/processed/folds_{season}.parquet`); every run loads the same file and `load_table` checks that the
points line up. So when we compare two models, they were tested on **exactly the same points with the same
training sets** → paired comparisons (Section 11).

### 8.5 Nested CV (used for tuning)

If we tuned settings on the same test fold we report, we would pick the settings that happen to suit those
districts → optimistic. **Nested CV** puts a second CV *inside* each training set:

```mermaid
flowchart TD
    O["Outer fold k: 4 folds train, 1 fold test (held-out districts)"] --> S["Training districts only"]
    S --> SS["25% sample drawn within every district"]
    SS --> I["Inner 3-fold StratifiedGroupKFold by district"]
    I --> C["12 random configurations × 3 inner folds<br/>(early stopping on the inner validation fold)"]
    C --> B["Best configuration by mean inner macro-F1"]
    B --> F["Refit on 100% of outer training rows<br/>(rounds = median best rounds)"]
    F --> T["Predict outer test districts ONCE"]
```

The outer test districts are never seen during tuning. Inner folds are **also district-grouped**, so tuning
optimises for "unseen district" performance, the same target as the final evaluation.

### 8.6 Everything else we did against leakage

See Section 4.4. One more point worth saying aloud: we check fold alignment and feature lists **in code**
(errors, not warnings), so a mistake stops the run instead of silently producing a good-looking number.

---

## 9. Hyperparameter tuning

### 9.1 What and why

**Parameters** are learned from data (the split thresholds inside trees). **Hyperparameters** are settings we
choose *before* training: number of trees/rounds, learning rate, tree size, regularisation, feature sampling,
class weighting. Defaults are generic; the best values depend on the dataset. Without tuning, a model
comparison can just reflect whose defaults happen to suit the data — which is why H4a compares **tuned vs tuned**.

### 9.2 Our procedure (exact)

| Item | Value |
|---|---|
| Strategy | **random search**: 12 distinct configurations drawn from the search space (seed 42) |
| Search spaces | Sections 7.3–7.7 (plus `weighting` ∈ {balanced, sqrt} for every model) |
| Inner validation | 3-fold `StratifiedGroupKFold` by district, inside each outer training set |
| Tuning data | **25% of each outer training set, drawn within every district** (`--tune-fraction 0.25`) |
| Rare-class merge & weights | redone inside each inner fold |
| Selection criterion | highest **mean inner macro-F1** (truth classes) |
| Early stopping (boosters) | up to 800 rounds, stop after 30 rounds without improvement on the inner validation fold |
| Final model | chosen settings refitted on **100%** of the outer training rows; rounds = median of the inner best rounds |
| Work per model per season | 5 outer folds × 12 configs × 3 inner folds = **180 inner fits** + 5 refits |

**Why random search and not grid search?** A full grid of LightGBM's space is 4×2×4×3×3×2 = 576 combinations;
random search covers the important dimensions with far fewer fits.

### 9.3 The 25% tuning budget — decision and consequences

- Full-size inner searches were **timed at about 30–40 hours** on our laptop; 25% took about 10–12 hours.
  The project owner chose 25% on 2026-12-23 (`DECISIONS.md`).
- **Effect:** settings are chosen on smaller training sets. With less data, the inner search may prefer
  slightly smaller/more regularised models and **fewer boosting rounds**. Then we refit on 4× more data with
  those settings. So the tuned scores are, *if anything*, **conservative** — possible, not proven.
- **No test data is touched**, so the estimate is still honest.
- Actual run times: Rabi LightGBM-tuned 7.8 min, Rabi RF-tuned 17.8 min, Kharif LightGBM-tuned 18.4 min,
  Kharif RF-tuned 51.5 min.

⚠ Observation you may be asked about: inner macro-F1 values (~0.72 in the Rabi LightGBM log) are **higher**
than the outer test score (0.59). Inner scores are only used to *rank* configurations, never reported as
performance. *Possible reasons* (not verified): different class sets after merging in small inner samples and
fewer, larger inner test groups. The honest number is the outer one.

### 9.4 Two machines and the GPU

Tuned XGBoost/CatBoost were assigned to a second machine with an NVIDIA GPU (`--device cuda`) to save time.
Before running, that machine must pass `scripts/check_machine.py`, which refits the reference LightGBM on CPU
and must reproduce our committed fold scores **exactly** (tolerance 1e-6); our laptop passed with difference 0.
Random Forest and LightGBM always run on CPU. ⚠ As of writing, those GPU results **have not been received**.

---

## 10. Evaluation metrics

### 10.1 Confusion matrix

Rows = **true** class, columns = **predicted** class. A small example with 100 test points:

| true \ predicted | Wheat | Maize | Onion | **row total** |
|---|---:|---:|---:|---:|
| **Wheat** | **85** | 3 | 2 | 90 |
| **Maize** | 1 | **6** | 1 | 8 |
| **Onion** | 1 | 0 | **1** | 2 |
| **column total** | 87 | 9 | 4 | 100 |

For a class $k$: **TP** = diagonal cell; **FN** = rest of its row (missed); **FP** = rest of its column (false alarms).

### 10.2 The metrics, calculated by hand

$$\text{Accuracy} = \frac{\sum_k TP_k}{N} = \frac{85+6+1}{100} = 0.92$$

$$\text{Precision}_k = \frac{TP_k}{TP_k+FP_k}\quad \text{Recall}_k = \frac{TP_k}{TP_k+FN_k}\quad F1_k = \frac{2\,P_k R_k}{P_k+R_k} = \frac{2\,TP_k}{\text{row}_k + \text{col}_k}$$

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Wheat | 85/87 = 0.977 | 85/90 = 0.944 | 170/177 = **0.960** |
| Maize | 6/9 = 0.667 | 6/8 = 0.750 | 12/17 = **0.706** |
| Onion | 1/4 = 0.250 | 1/2 = 0.500 | 2/6 = **0.333** |

- **Macro-F1** = plain average over classes = (0.960 + 0.706 + 0.333)/3 = **0.666**
- **Weighted F1** = average weighted by row totals = (90×0.960 + 8×0.706 + 2×0.333)/100 = **0.927**
- **Cohen's kappa** — agreement beyond chance:

$$\kappa = \frac{p_o - p_e}{1 - p_e},\qquad p_o = \text{accuracy},\qquad p_e = \sum_k \frac{\text{row}_k \times \text{col}_k}{N^2}$$

$p_e = (90×87 + 8×9 + 2×4)/100^2 = 0.791$ → $\kappa = (0.92 − 0.791)/(1 − 0.791) = $ **0.617**.

$p_e$ is the accuracy a model would get "by luck" if it guessed with the same class proportions. Kappa = 0
means no better than chance, 1 = perfect.

**Now the majority baseline** on the same 100 points (always "Wheat"): accuracy **0.90**, weighted F1 ≈ 0.85,
but Maize and Onion F1 = 0 → **macro-F1 = 0.316**, **kappa = 0**. Accuracy says "90% — great"; macro-F1 and
kappa say "useless". That is exactly our real baseline (accuracy 0.57 in Rabi, macro-F1 0.04).

### 10.3 Why macro-F1 is our primary metric

- Wheat is 57% of Rabi, rice 39% of Kharif, cropland 77% of all points. Accuracy and weighted F1 are
  dominated by these few classes.
- Our questions are about **telling crops apart**, including small ones (onion, groundnut, chickpea). Macro-F1
  gives every class an equal vote, so failing on small crops is visible.
- We **also** report kappa and accuracy (never accuracy alone, rule 8), and per-class precision/recall/F1.

Downside to know: macro-F1 is **noisy** — a class with few points can swing it, and the `other` class (a
mixture) pulls it down by construction.

### 10.4 Fold-averaged vs pooled — exactly how we compute them

- **Fold mean ± SD** (`folds.csv`): in each test fold, macro-F1 over the classes present in that fold's truth
  **or** predictions; then mean and standard deviation of the 5 values.
- **Pooled** (comparisons, per-class tables): all out-of-fold predictions together in one confusion matrix;
  macro-F1 over the classes present in the **truth** (so two runs are scored on the same class set).
- Example, Rabi LightGBM fused: fold mean **0.570**, pooled **0.559**. Kharif: 0.567 vs 0.561.

---

## 11. Statistical analysis

### 11.1 Why statistics at all?

Two models score 0.570 and 0.537. Is the 0.033 difference **real**, or would it disappear with a slightly
different set of districts? Statistics answers "how sure are we?".

### 11.2 Hypotheses, p-values, confidence intervals — plain definitions

- **Null hypothesis $H_0$:** "there is no difference" (e.g. adding radar changes macro-F1 by 0).
- **Alternative $H_1$:** "there is a difference".
- **p-value:** if $H_0$ were true, how often would we see a difference at least this large just by chance?
  Small p (e.g. < 0.05) → the data are hard to explain without a real difference.
- **95% confidence interval (CI):** a range of plausible values for the true difference. If it **excludes 0**,
  the difference is unlikely to be zero.
- **Statistical vs practical significance:** with 90,000 points, even 0.002 can be "significant". So we also
  require a **minimum effect of 0.01** macro-F1.

### 11.3 Bootstrap — and why we resample districts, not points

**Bootstrap** = estimate uncertainty by re-creating many "alternative datasets" from our own data: draw
samples **with replacement** and recompute the statistic each time. The spread of the recomputed values is
the uncertainty.

**Our version: the district cluster bootstrap** (`src/crop/compare.py`):

1. For each run, build one confusion matrix **per district** from the out-of-fold predictions.
2. One bootstrap replicate = draw **64 (Rabi) / 75 (Kharif) districts with replacement** (some appear twice,
   some not at all), add up their confusion matrices, compute macro-F1 for run A and run B **on the same draw**,
   store **Δ = A − B**.
3. Repeat **2,000** times (seed 42).
4. **95% CI** = 2.5th and 97.5th percentile of the 2,000 Δ values.
5. **Two-sided p** = 2 × min(share of Δ ≤ 0, share of Δ ≥ 0), floored at 1/2,000 = **0.0005**.

**Why districts?** Points within a district are not independent (Section 8.3). Resampling individual points
would pretend we have 90,000 independent observations and give far too narrow intervals. Resampling whole
districts treats the district as the unit of evidence — consistent with district CV.

### 11.4 Paired comparisons

Both runs predict **the same points with the same folds**, so we compare them *point by point / district by
district* within each replicate. Pairing removes the variation that is shared (e.g. "Thatta is hard for every
model") and makes small real differences detectable.

Extra evidence we also report (secondary):
- **Per-fold Δ** (5 numbers) — e.g. H1a Kharif: +0.038, +0.030, +0.022, +0.030, +0.036 → positive in every fold.
- **McNemar test** (exact binomial on points that one model gets right and the other wrong). It ignores
  clustering, so it is *supporting evidence only*.

### 11.5 Multiple testing and the Holm correction

If you run 9 tests at the 5% level, the chance of at least one false "significant" result is about
1 − 0.95⁹ ≈ **37%**. **Holm's step-down correction** controls this:

1. Sort the $m$ p-values from smallest to largest: $p_{(1)} \le \dots \le p_{(m)}$.
2. Multiply the $i$-th smallest by $(m - i + 1)$.
3. Make the sequence non-decreasing (running maximum), cap at 1.

**Our 9 primary tests:** seven have $p = 0.0005$ (the floor), then H4a-Rabi $p = 0.208$, then H1b $p = 0.820$.

| Rank | Test | raw p | × | Holm p |
|---|---|---|---|---|
| 1–7 | H1a×2, H2×2, H3×2, H4a-Kharif | 0.0005 | 9 (first) → running max | **0.0045** (shown as 0.005) |
| 8 | H4a Rabi | 0.208 | 2 | **0.416** |
| 9 | H1b | 0.820 | 1 | **0.820** |

That is why the report's "p (Holm)" column shows 0.005 for all the strong results — it is the **smallest
value our method can produce** with 2,000 replicates and 9 tests.

Only the 9 **primary** tests are Holm-corrected together. The ~30 **secondary** comparisons are descriptive
(raw p shown, no correction) and are used to check robustness.

### 11.6 Our decision rule (written before the runs)

> A hypothesis is **supported** if Holm-adjusted p < 0.05 **and** |Δ macro-F1| ≥ 0.01; **reversed** if the same
> holds with Δ < 0; otherwise **no clear difference**.

### 11.7 Full walk-through: H1a in Kharif ("adding radar to optical helps")

| Item | Value |
|---|---|
| Run A | LightGBM, **S1 + S2**, season series, district folds (193 features) |
| Run B | LightGBM, **S2 only**, season series, district folds (157 features) |
| Points / districts | 92,930 / 75 |
| Pooled macro-F1 | A **0.5607**, B **0.5266** |
| Δ | **+0.0340** |
| 95% CI (district bootstrap) | **[+0.0254, +0.0418]** — excludes 0 |
| p (bootstrap) | 0.0005 (none of the 2,000 replicates had Δ ≤ 0) |
| Holm p | 0.0045 |
| |Δ| ≥ 0.01? | yes |
| Per-fold Δ | +0.038, +0.030, +0.022, +0.030, +0.036 (all positive) |
| Kappa Δ / accuracy Δ | +0.027 / +0.022 |
| **Verdict** | **Supported** |

**How to say it:** "Adding radar raised macro-F1 by 3.4 points in Kharif. If we re-drew the districts 2,000
times, the gain stayed between 2.5 and 4.2 points and never went to zero, it was positive in all five folds,
and it survives the correction for testing nine hypotheses."

### 11.8 Why a Δ can differ from subtracting the bars

1. **Pooled vs fold mean.** Δ uses pooled macro-F1 (one big confusion matrix), bars show fold means. Example:
   H1a Rabi Δ = **+0.032** pooled; fold means 0.570 − 0.537 = **+0.033**. Close, not identical.
2. **Different `other` merges across schemes (H3).** Random folds train on 80% of *every* district, so
   Sunflower (281 points) falls below the threshold in all random folds and becomes `other`, while district
   folds keep it in some folds. To compare like with like, any class merged in **either** run is treated as
   `other` in **both** (Rabi: Coriander, Sunflower; Kharif: Chillies). Merging the hardest small classes raises
   the district score, so:
   - H3 Rabi pooled: random **0.680** vs district **0.606** → Δ = **+0.075**,
   - but fold means: 0.680 − 0.570 = **0.110**.
   Both are honest; the **0.075** is the conservative, like-for-like number, and the one in the hypothesis table.
3. **H1b** is a *difference of differences*: (Kharif gain) − (Rabi gain) = 0.0340 − 0.0316 = **+0.0024**,
   with the two seasons bootstrapped independently.

---

# PART 3 — RESEARCH QUESTIONS AND FINDINGS

All hypotheses were written down **before** the research runs (`docs/DECISIONS.md`, 2026-12-23,
`docs/RESEARCH_PLAN.md`). Unless stated otherwise:

- **Reference model** = LightGBM, fixed settings, balanced class weights, no SMOTE;
- **Validation** = the saved 5 district folds;
- **Δ** = pooled macro-F1 difference with district-bootstrap 95% CI;
- **Fold-mean** tables show mean ± SD over the 5 folds.

### Overview of all hypotheses and verdicts

| ID | Claim | Season | Δ macro-F1 [95% CI] | Holm p | Verdict |
|---|---|---|---|---|---|
| **H1a** | S1+S2 beats S2 alone | Rabi | +0.032 [+0.022, +0.041] | 0.005 | **supported** |
| **H1a** | | Kharif | +0.034 [+0.025, +0.042] | 0.005 | **supported** |
| **H1b** | the fusion gain is larger in Kharif | both | +0.002 [−0.012, +0.015] | 0.82 | **no clear difference** |
| **H2** | season series beats a single image | Rabi | +0.216 [+0.195, +0.235] | 0.005 | **supported** |
| **H2** | | Kharif | +0.245 [+0.222, +0.262] | 0.005 | **supported** |
| **H3** | random CV scores higher than district CV | Rabi | +0.075 [+0.057, +0.089] | 0.005 | **supported** |
| **H3** | | Kharif | +0.084 [+0.058, +0.105] | 0.005 | **supported** |
| **H4a** | tuned LightGBM beats tuned RF | Rabi | +0.004 [−0.003, +0.011] | 0.416 | **no clear difference** |
| **H4a** | | Kharif | +0.032 [+0.020, +0.044] | 0.005 | **supported** |
| H1c | fusion gain larger with single images than with series (secondary) | Rabi / Kharif | +0.008 [−0.007, +0.021] / +0.013 [+0.002, +0.024] | (raw p 0.28 / 0.026) | no clear / supported (secondary) |
| H4b | maize vs sugarcane separated mainly by growth timing | both | descriptive (SHAP) | — | consistent (Section 12) |
| H4-xgb, H4-cat | tuned XGBoost / CatBoost vs tuned RF | both | ⚠ **pending** | | |

---

## RQ1 — Does combining Sentinel-1 and Sentinel-2 improve classification?

1. **Background and motivation.** Optical data are the standard for crop mapping, but clouds create gaps,
   especially in the monsoon. Radar sees through clouds and measures structure. Many papers report that
   fusion helps; we wanted to measure *how much* on a national survey under honest (district) validation.
2. **Research question.** Does adding Sentinel-1 radar to Sentinel-2 improve macro-F1, and is the gain larger
   in Kharif (monsoon) than in Rabi?
3. **Initial hypotheses.** H1a: fused > S2 alone (both seasons). H1b: the gain is larger in Kharif.
   H1c (secondary): the gain is larger when optical information is thin (single image) than with the full series.
4. **Expected outcome and reasoning.** We expected a small positive gain overall, and a **bigger** one in Kharif
   because monsoon clouds should remove optical observations that radar can replace.
5. **Experimental setup.** Same model, same folds, same points; only the feature columns change:
   S2 only (157 columns), S1 only (36), fused (193). Repeated with Random Forest, with single images and with
   survey-month composites.
6. **Independent variable:** sensor set. **Dependent variables:** macro-F1 (primary), kappa, accuracy, per-class F1.
7. **Kept constant:** model and settings, class weights, folds, points, season window, rare-class rule.
8. **Models and features:** LightGBM reference (primary), Random Forest (robustness), season series / single / month.
9. **Results (fold mean ± SD, macro-F1):**

| Setting | Rabi S1 | Rabi S2 | **Rabi S1+S2** | Kharif S1 | Kharif S2 | **Kharif S1+S2** |
|---|---|---|---|---|---|---|
| LightGBM, season series | 0.353 | 0.537 | **0.570** | 0.344 | 0.536 | **0.567** |
| Random Forest, season series | 0.339 | 0.522 | **0.549** | 0.322 | 0.508 | **0.530** |
| LightGBM, single image | 0.162 | 0.310 | **0.350** | 0.139 | 0.276 | **0.324** |
| LightGBM, survey-month composite | 0.176 | 0.337 | **0.395** | 0.167 | 0.309 | **0.366** |

   Fusion gains (pooled Δ, S1+S2 minus S2):

| Comparison | Rabi | Kharif |
|---|---|---|
| H1a LightGBM, series (primary) | +0.032 [+0.022, +0.041] | +0.034 [+0.025, +0.042] |
| H1a-rf Random Forest, series | +0.028 [+0.019, +0.038] | +0.025 [+0.018, +0.031] |
| H1a-single, single image | +0.040 [+0.029, +0.049] | +0.047 [+0.039, +0.054] |
| H1a-month, survey month | +0.058 [+0.049, +0.066] | +0.057 [+0.047, +0.066] |
| H1a-s1: S1+S2 minus **S1 alone** | +0.213 | +0.221 |

   Per-class gains from fusion (largest): Rabi Onion +0.11, `other` +0.08, Sunflower +0.07, orchard +0.06;
   Kharif Groundnut +0.16, Jantar +0.07, grassland and shrub +0.05. Smallest: Rice +0.00, Maize +0.01.


![RQ1 — macro-F1 for S1 only, S2 only and S1+S2 (fold mean ± SD)](../../results/report/figures/rq1_sensors.png)
*Figure: RQ1 — macro-F1 for S1 only, S2 only and S1+S2 (fold mean ± SD)* (`results/report/figures/rq1_sensors.png`)

![RQ1 — per-class F1 change from adding S1](../../results/report/figures/rq1_per_class.png)
*Figure: RQ1 — per-class F1 change from adding S1* (`results/report/figures/rq1_per_class.png`)

10. **Statistical significance.** H1a supported in both seasons (Holm p 0.005, CI above 0, all 5 per-fold Δ
    positive). H1b: Δ = 0.0340 − 0.0316 = **+0.002**, CI [−0.012, +0.015], p 0.82 → **not supported**.
11. **In simple words.** Radar adds about **3 points** of macro-F1 in both seasons. It helps the small crops
    most, not the big ones. Radar alone is much weaker than optical alone (0.35 vs 0.54). The gain is the
    **same size** in winter and monsoon.
12. **Possible reasons.**
    - *Why the gain is modest:* our monthly optical composites were almost never missing — 0% in Rabi and at
      most **0.7% (August) in Kharif** (`results/feature_missing_*.csv`) — and every point had a clear S2 pixel
      within ±15 days of its survey date. With medians of all clear images in a month, the optical series is
      nearly complete even in the monsoon, so radar seldom has to fill a gap. **(Supported by our
      missing-data measurements; that this is *the* cause is an explanation.)**
    - *Why the gain grows when optical information is thin:* with a single image or one month, fusion adds
      +0.040 to +0.058 instead of +0.032 to +0.034. This is consistent with "radar helps more when optical
      information is limited". The H1c test is clear in Kharif (+0.013, CI excludes 0), not in Rabi.
    - *Why small crops gain most:* possibly because radar adds structural information that optical bands do
      not capture (e.g. groundnut's low, dense canopy, onion's bare-soil fraction). **Explanation, not tested.**
13. **Verdict.** H1a **supported** (both seasons). H1b **not supported**. H1c supported in Kharif only (secondary).
14. **Limitations.** One radar orbit direction per district; monthly medians of dB values (speckle reduced but
    texture lost); no radar texture or coherence features; one year — a cloudier year could show a larger
    radar benefit.
15. **Takeaway.** Fusion is worth doing (consistent, significant gain) but it is a **refinement**, not a game
    changer, because Sentinel-2 monthly composites in 2022-23 were almost complete.
16. **How to say it to Sir.** "We trained the same LightGBM three times with only the sensor columns changed.
    Adding radar raised macro-F1 by 3.2 points in Rabi and 3.4 in Kharif, significant after correction and
    positive in every fold. We expected a bigger gain in the monsoon, but the difference between seasons was
    0.2 points and not significant. Our missing-data check explains why: the monthly optical composites
    were 99%+ complete even in August, so radar rarely had to replace optical data. When we give the model
    only one image, radar's gain grows to about 4–5 points."

---

## RQ2 — Does a season-long time series beat single-date imagery?

1. **Background.** Many operational maps use one or a few images near peak season. Crops, however, are
   distinguished by **when** they green up and senesce (Section 5.4). How much do we lose with one image?
2. **Research question.** Does the 6-month monthly series beat a single image near the survey date?
3. **Hypothesis H2.** Series > single image (both seasons). Secondary: series > survey-month composite;
   survey-month > single image; the result holds for S2 only and for Random Forest.
4. **Expected outcome.** A large gain, because many crops look alike on any one date (e.g. maize and
   sugarcane in September: NDVI 0.65 vs 0.72).
5. **Setup.**
   - **Single image** (`single`, 16 features): the clear S2 observation nearest each point's survey date
     (within ±15 days, median 1.3 days away) and the nearest S1 image (±6 days, median 2.1–2.4 days).
   - **Survey-month composite** (`month`, 16 features): the monthly median of the point's own survey month.
   - **Season series** (193 features).
   - **Season progress** (`first1`…`first5`): only the first *k* months.
6. **Independent variable:** temporal information. **Dependent:** macro-F1, kappa, accuracy.
7. **Kept constant:** model, settings, folds, points, sensors (fused unless stated).
8. **Models:** LightGBM reference; Random Forest repeat (H2-rf); S2-only repeat (H2-s2).
9. **Results.**

| Setting (S1+S2, LightGBM) | Rabi macro-F1 | Kharif macro-F1 |
|---|---|---|
| Single image | 0.350 ± 0.033 | 0.324 ± 0.019 |
| Survey-month composite | 0.395 ± 0.030 | 0.366 ± 0.012 |
| **Season series** | **0.570 ± 0.036** | **0.567 ± 0.035** |

| Pooled Δ | Rabi | Kharif |
|---|---|---|
| **H2** series − single (primary) | **+0.216** [+0.195, +0.235] | **+0.245** [+0.222, +0.262] |
| H2-s2 (S2 only) | +0.225 | +0.258 |
| H2-rf (Random Forest) | +0.199 | +0.203 |
| H2-month: series − survey month | +0.171 | +0.202 |
| H2-month-single: survey month − single | +0.045 | +0.043 |

   Season progress (S1+S2 LightGBM, fold mean):

| Months used | 1 | 2 | 3 | 4 | 5 | 6 (full) |
|---|---|---|---|---|---|---|
| Rabi (Nov→Apr) | 0.276 | 0.381 | 0.455 | 0.501 | 0.546 | 0.570 |
| gain per added month | | +0.105 | +0.074 | +0.046 | +0.045 | +0.024 |
| Kharif (May→Oct) | 0.278 | 0.362 | 0.424 | 0.510 | 0.551 | 0.567 |
| gain per added month | | +0.084 | +0.062 | +0.086 | +0.041 | +0.016 |


![RQ2 — single image vs survey month vs season series](../../results/report/figures/rq2_temporal.png)
*Figure: RQ2 — single image vs survey month vs season series* (`results/report/figures/rq2_temporal.png`)

![RQ2 — macro-F1 as months are added through the season](../../results/report/figures/rq2_progress.png)
*Figure: RQ2 — macro-F1 as months are added through the season* (`results/report/figures/rq2_progress.png`)

10. **Significance.** All supported (Holm p 0.005; per-fold Δ between +0.19 and +0.28 in every fold).
11. **In simple words.** One image gets you about 0.33–0.35 macro-F1; the whole season gets 0.57. That is
    **the biggest effect in our whole project**, roughly 7× the radar effect. Each added month helps, with
    the gains getting smaller towards the end of the season.
12. **Possible reasons.** The crop calendar is the signal: wheat peaks in February, rapeseed in January,
    spring maize in April; rice and maize are bare until July, sugarcane is green all season. One date
    captures one point on each curve, and many crops overlap there. (The curves are measured; the agronomy is
    our explanation.) A month composite is only slightly better than a single image (+0.04), so the gain comes
    from **multiple dates**, not from noise reduction.
13. **Verdict.** H2 **supported** in both seasons; robust to sensor and model.
14. **Limitations / caveats.**
    - The single image is taken at **each point's own survey date**, which a real single-date map (one date
      for a whole region) would not have; this makes the single-image baseline **optimistic**, so the true gap
      is, if anything, larger.
    - The full series includes months **after** the survey (Rabi April; Kharif September–October): our main
      model is a **post-season mapping** model. The first-*k* curve shows what is possible earlier.
    - Gains flatten at the end (+0.024 and +0.016 for the 6th month) — the curve is still rising but
      **flattening**.
15. **Takeaway.** For crop-type mapping in Pakistan, use the whole season. An early-season map (first 3–4
    months) is possible but considerably weaker (0.42–0.51).
16. **How to say it to Sir.** "Using one image near the survey date, even one chosen per point within about a
    day, macro-F1 is 0.35 in Rabi and 0.32 in Kharif. With the full six-month series it is 0.57 in both — a
    gain of 22 to 25 points, the largest effect we measured, and it holds for optical-only data and for
    Random Forest too. Crops are recognised by how they change over the season, not by how they look on one
    day."

---

## RQ3 — Does random CV overestimate performance compared with district CV?

1. **Background.** Survey points are clustered along roads. Random splits put neighbours in training and test.
   Many published crop-mapping accuracies use random splits.
2. **Research question.** How much does accuracy drop when whole districts (or provinces) are held out?
3. **Hypothesis H3.** Random CV scores higher than district CV (both seasons). Secondary: same for RF and S2
   only; leave-one-province-out scores lower still.
4. **Expected outcome.** A noticeable drop, larger for crops grown in few districts.
5. **Setup.** Identical model and features; only the fold assignment changes: random 5-fold, district
   5-fold, leave-one-province-out (4 folds). For each pair, classes merged into `other` in either run are
   merged in both (Section 11.8).
6. **Independent:** validation scheme. **Dependent:** macro-F1, kappa, per-class F1.
7. **Constant:** model, settings, features, points.
8. **Models:** LightGBM (primary), Random Forest, LightGBM S2-only.
9. **Results (fold mean ± SD):**

| Setting | Rabi macro-F1 | Rabi kappa | Kharif macro-F1 | Kharif kappa |
|---|---|---|---|---|
| LightGBM S1+S2, **random** folds | 0.680 ± 0.006 | 0.743 | 0.671 ± 0.007 | 0.802 |
| LightGBM S1+S2, **district** folds | 0.570 ± 0.036 | 0.683 | 0.567 ± 0.035 | 0.756 |
| LightGBM S1+S2, **leave one province out** | 0.419 ± 0.028 | 0.567 | 0.375 ± 0.059 | 0.592 ± 0.158 |
| Random Forest, random | 0.699 ± 0.007 | 0.758 | 0.672 ± 0.004 | 0.817 |
| Random Forest, district | 0.549 ± 0.041 | 0.677 | 0.530 ± 0.036 | 0.771 |

| Pooled Δ (like-for-like) | Rabi | Kharif |
|---|---|---|
| **H3** random − district, LightGBM | **+0.075** [+0.057, +0.089] | **+0.084** [+0.058, +0.105] |
| H3-rf, Random Forest | +0.110 | +0.123 |
| H3-s2, S2 only | +0.080 | +0.092 |
| H3-province: district − province | +0.097 | +0.120 |

   Classes merged for the comparison: Rabi Coriander, Sunflower; Kharif Chillies (province comparison: 7 and 6 classes).

   **Which crops lose most** (random minus district F1): Rabi `other` +0.18, Chickpea +0.17 (grown in 18
   districts), forest +0.14, grassland +0.12, Onion +0.12; smallest Wheat +0.01. Kharif Groundnut +0.22
   (7 districts), Millet +0.22, Sesame +0.19, `other` +0.16; smallest Rice +0.00. The gap is **negatively
   correlated with the number of districts a class occurs in** (r = −0.45 Rabi, −0.72 Kharif).

   **Hardest held-out districts** (accuracy, ≥ 30 points): Rabi Upper Dir 0.35, Mirpur Khas 0.54, Thatta 0.55,
   Badin 0.58 (median district 0.80); Kharif Jhal Magsi 0.42, Haripur 0.45, Tharparkar 0.47, Mansehra 0.52
   (median 0.79). *(These are per-district **accuracy** values of the fixed LightGBM S1+S2 run, as in the
   district map figure; districts with ≥ 30 points.)*


![RQ3 — per-class F1 gap (random − district) against the number of districts a class occurs in](../../results/report/figures/rq3_class_gap.png)
*Figure: RQ3 — per-class F1 gap (random − district) against the number of districts a class occurs in* (`results/report/figures/rq3_class_gap.png`)

![RQ3 — accuracy per held-out district (fixed LightGBM S1+S2)](../../results/report/figures/rq3_district_map.png)
*Figure: RQ3 — accuracy per held-out district (fixed LightGBM S1+S2)* (`results/report/figures/rq3_district_map.png`)

10. **Significance.** Supported in both seasons (Holm p 0.005; all per-fold Δ between +0.07 and +0.09).
11. **In simple words.** If we had used a random split, we would have reported about **0.68** instead of
    **0.57** — the model looks 7–11 points better than it really is in a new district, and another 10–12
    points worse again in a new province.
12. **Possible reasons.** Neighbouring points share soil, irrigation, sowing dates and image dates, so a
    random split rewards recognising places. Crops grown in a few districts are hit hardest because, once
    those districts are held out, the model has seen that crop in very few other settings. **The correlation
    with the number of districts supports this; it does not prove the mechanism.** Random Forest loses more
    than LightGBM — *possibly* because deep, fully grown trees memorise local detail more.
13. **Verdict.** H3 **supported**; the province-level drop (secondary) also clear.
14. **Limitations.** District boundaries are administrative, not agro-ecological; neighbouring districts
    across a fold boundary still share conditions (residual spatial dependence); the province scheme has only
    4 folds and very high variance (Kharif kappa SD 0.158).
15. **Takeaway.** Validation design changes the answer more than most modelling choices. We report district
    CV everywhere and present random CV only as the size of the leakage.
16. **How to say it to Sir.** "We ran the identical model with three splitting schemes. Random folds gave 0.68,
    district folds 0.57, province folds about 0.40. Like-for-like, the random split overstates macro-F1 by
    7.5 points in Rabi and 8.4 in Kharif. The crops that lose most are those grown in only a few districts,
    like groundnut in seven districts. That is why every headline number we show is from district folds."

---

## RQ4 — Does gradient boosting beat Random Forest, and what separates maize from sugarcane?

1. **Background.** Random Forest is the classic choice in remote sensing; gradient boosting often wins on
   tabular data. Comparisons are often unfair (default vs tuned). Maize and sugarcane are both tall C4 grasses
   grown in the same areas in summer, a textbook confusion.
2. **Research question.** (a) Does tuned gradient boosting beat tuned Random Forest? (b) Which features
   separate maize from sugarcane?
3. **Hypotheses.** H4a: tuned LightGBM > tuned RF (both seasons). H4b (descriptive): maize vs sugarcane is
   separated mainly by the timing of growth. Secondary: untuned comparison; tuned XGBoost/CatBoost vs tuned RF;
   effect of tuning.
4. **Expected.** A small win for boosting; maize vs sugarcane separated by season-long greenness.
5. **Setup.** Both models tuned with the **same budget** (12 random configs, inner 3-fold district CV on 25% of
   each training set, Section 9), refitted on 100%, tested on the same outer district folds; S1+S2 season series.
6. **Independent:** algorithm (and tuning). **Dependent:** macro-F1, kappa, accuracy.
7. **Constant:** features, folds, points, weighting options, tuning budget.
8. **Models:** RF, LightGBM (tuned and fixed), XGBoost and CatBoost (fixed; tuned pending).
9. **Results.**

| Model (district folds) | Rabi macro-F1 | Rabi kappa | Kharif macro-F1 | Kharif kappa |
|---|---|---|---|---|
| RF fixed | 0.549 ± 0.041 | 0.677 | 0.530 ± 0.036 | 0.771 |
| RF tuned | 0.585 ± 0.037 | 0.716 | 0.560 ± 0.039 | 0.776 |
| LightGBM fixed | 0.570 ± 0.036 | 0.683 | 0.567 ± 0.035 | 0.756 |
| **LightGBM tuned** | **0.591 ± 0.027** | **0.717** | **0.590 ± 0.033** | **0.780** |
| XGBoost fixed / tuned | 0.557 / *pending* | 0.668 | 0.555 / *pending* | 0.743 |
| CatBoost fixed / tuned | 0.503 / *pending* | 0.590 | 0.485 / *pending* | 0.670 |

| Pooled Δ | Rabi | Kharif |
|---|---|---|
| **H4a** tuned LightGBM − tuned RF | +0.004 [−0.003, +0.011], Holm p 0.42 | **+0.032** [+0.020, +0.044], Holm p 0.005 |
| … kappa Δ / accuracy Δ | +0.001 / −0.005 | +0.004 / +0.001 (McNemar p 0.12) |
| … per-fold Δ | −0.003, +0.018, +0.024, −0.001, −0.010 | +0.017, +0.029, +0.038, +0.041, +0.026 |
| H4-untuned (fixed LightGBM − fixed RF) | +0.016 [−0.001, +0.032], p 0.058 | +0.040 [+0.023, +0.053] |
| … kappa Δ / accuracy Δ (untuned) | +0.007 / −0.022 | **−0.015 / −0.017** |
| H4-tuning (tuned − fixed LightGBM) | +0.023 [+0.016, +0.030] | +0.022 [+0.014, +0.032] |


![RQ4 — all models, fixed vs tuned (tuned XGBoost/CatBoost pending)](../../results/report/figures/rq4_models.png)
*Figure: RQ4 — all models, fixed vs tuned (tuned XGBoost/CatBoost pending)* (`results/report/figures/rq4_models.png`)

10. **Significance.** H4a: **Kharif supported**, **Rabi no clear difference** (CI includes 0; per-fold Δ have
    mixed signs).
11. **In simple words.** After both are tuned, LightGBM and Random Forest are **tied in winter**. In summer
    LightGBM is 3 points better on macro-F1 — but **not** on overall accuracy or kappa. LightGBM wins by being
    better on the **small classes**; Random Forest is just as good (untuned: even better) at the big ones.
12. **Possible reasons.**
    - Rabi is dominated by one crop (wheat, 57%) with a clear calendar; once tuned, both models capture the
      main structure. Kharif has more mid-sized crops with overlapping calendars (maize, sorghum, millet,
      sesame, groundnut), where boosting's sequential error correction plus class weights helps the rare ones.
      **Explanation, not tested.**
    - The accuracy/kappa pattern is evidence for the "small classes" explanation: macro-F1 rewards rare-class
      performance; accuracy does not.
13. **Verdict.** H4a **supported in Kharif only**. H4b: consistent with SHAP (below).
14. **Limitations.** 25% tuning budget; only 12 configurations; RF kept at 300 trees; tuned XGBoost/CatBoost
    **pending**; one season pair.
15. **Takeaway.** Model choice matters much less than temporal information or validation design. Tuning
    matters about as much as the algorithm (+0.02).
16. **How to say it to Sir.** "We tuned both models with exactly the same budget inside the folds. In Rabi
    they are tied — +0.4 points, not significant. In Kharif LightGBM is 3.2 points better on macro-F1,
    significant, but its overall accuracy is the same as Random Forest's, so its advantage is on the smaller
    crops. Tuned XGBoost and CatBoost are still running on a GPU machine."

### Part (b): what separates maize from sugarcane (H4b)

- **Kharif:** top separating features (mean |SHAP difference|, log-odds) are **`s2_evi_mean` (0.69)**,
  `s2_ndvi_mean` (0.53), `s2_b12_mean` (0.38), `s2_b04_mean` (0.24), `s2_b11_mean` (0.21) — season-average
  greenness and SWIR. Consistent with the curves: sugarcane green all season (median NDVI mean 0.65), maize only
  Aug–Sep (0.42).
- **Rabi:** **`s2_b05_m04` (red-edge, April; 0.92)**, `s2_ndvi_slope` (0.42), `s2_ndwi_m02`, `s2_evi_m04`,
  `s2_ndvi_m04` — the April contrast (spring maize NDVI 0.80 vs sugarcane 0.36) and opposite season trends.
- Radar features appear (`s1_vh_m04` in Rabi) but rank below optical.
- **How well are they separated in practice?** Very well: in Kharif only **57 of 4,756 maize** points (1.2%)
  were predicted as sugarcane and **81 of 8,087 sugarcane** (1.0%) as maize; in Rabi 19 of 1,198 and 6 of 929.
  Maize F1: 0.74 (Kharif), 0.90 (Rabi); sugarcane 0.89 / 0.73. Maize's main errors in Kharif are with millet
  and sorghum, not sugarcane.

![Kharif — features that separate maize from sugarcane (mean |SHAP difference|)](../../results/report/figures/shap_maize_sugarcane_Kharif.png)
*Figure: Kharif — features that separate maize from sugarcane (mean |SHAP difference|)* (`results/report/figures/shap_maize_sugarcane_Kharif.png`)

![Rabi — features that separate maize from sugarcane](../../results/report/figures/shap_maize_sugarcane_Rabi.png)
*Figure: Rabi — features that separate maize from sugarcane* (`results/report/figures/shap_maize_sugarcane_Rabi.png`)

- **Verdict on H4b:** consistent — the separators are timing features (season mean, April values, slope).
  ⚠ H4b is **descriptive**: SHAP shows what *the model* uses; it was not a statistical test.

---

# PART 4 — MODEL INTERPRETABILITY AND FAILURE ANALYSIS

## 12. SHAP and model explainability

### 12.1 Explainable AI and why we need it

A model that scores 0.59 is only useful if we can trust *why* it predicts what it predicts. Explainability
lets us check that the model uses **sensible crop signals** (greenness in the right months) rather than
artefacts, and it answers part (b) of RQ4.

### 12.2 What SHAP is (intuition)

**SHAP (SHapley Additive exPlanations)** comes from game theory. Think of the 193 features as players in a team
that produces a prediction. SHAP asks: *how much did each player contribute, compared with an average
prediction?* It considers adding features in all possible orders and averages each feature's marginal
contribution — the **Shapley value**. For tree models, **TreeExplainer** computes this exactly and quickly.

For one point and one class:

$$f(x) = \phi_0 + \sum_{j=1}^{193} \phi_j$$

- $f(x)$ = the model's raw output (log-odds) for that class at point $x$,
- $\phi_0$ = the average output over the data (the baseline),
- $\phi_j$ = SHAP value of feature $j$: how much feature $j$ pushed this prediction **up (+)** or **down (−)**.

*Example (illustrative):* for our Malakand point, a positive $\phi$ of `s2_evi_mean` for class *Sugarcane*
means "high season-average EVI pushed the model towards sugarcane"; the same feature has a negative $\phi$
for *Maize*.

- **Local** explanation: the $\phi_j$ of one point.
- **Global** importance: the **mean |φ|** of a feature over many points (how much it matters on average).

### 12.3 How we implemented it (`scripts/07_shap.py`)

- Model explained: the **tuned LightGBM** (S1+S2 series), refitted **per district fold** with exactly the
  settings that run used in that fold.
- Points explained: **only held-out districts** of each fold — every held-out Maize, Sugarcane and Rice
  point, plus a class-stratified sample of up to **3,000 other points per fold**. (Rabi: ~3,300–3,650 rows
  per fold; Kharif: ~11,700–13,700 rows per fold.)
- Outputs: `results/rq/shap/{season}_importance.csv` (mean |SHAP| per feature and class),
  `{season}_contrast.csv` (maize vs sugarcane: mean |SHAP_sugarcane − SHAP_maize| per feature).

### 12.4 Results

**Radar vs optical share of total importance** (sum of mean |SHAP| over all features and classes):

| | Optical (S2) | Radar (S1) |
|---|---|---|
| Rabi | 79% | 21% |
| Kharif | 83% | 17% |

Classes relying most on radar: Rabi forest 28%, Onion 27%, `other` 27%, Sunflower 26%; Kharif Chillies 31%,
forest 28%, Cotton 22%. Least: Kharif Sugarcane 11%, fallow 12%, Maize 13%; Rabi Berseem 14%.

**Top features overall** (mean |SHAP| averaged over classes):

| Rank | Rabi | Kharif |
|---|---|---|
| 1 | `s2_evi_m02` (EVI, February) | `s2_evi_std` (EVI variability over season) |
| 2 | `s2_evi_m03` (EVI, March) | `s2_b11_min` (SWIR minimum) |
| 3 | `s2_ndvi_m02` | `s2_evi_m08` (EVI, August) |
| 4 | `s2_evi_m04` | `s2_b11_m08` (SWIR, August) |
| 5 | `s2_evi_amp` | `s2_evi_amp` |
| 6 | `s2_ndvi_buffer_std` (within-circle heterogeneity) | `s2_ndvi_std` |
| best radar | `s1_vv_m03`, `s1_vh_m02` (ranks ~11–12) | |

**Reading:** Rabi relies on **February–April** greenness — the wheat/mustard peak and the spring-maize
green-up. Kharif relies on **August** and on **season variability** (amplitude, std) — the monsoon peak and
how strongly a field changes (rice and maize swing from bare to green; sugarcane and orchards stay green).
SWIR (B11) captures water content (flooded rice, irrigation). The within-circle heterogeneity
`s2_ndvi_buffer_std` ranks 6th in Rabi — mixed/edge circles behave differently from uniform fields.

**Maize vs sugarcane:** see RQ4 (b): Kharif → season means (EVI, NDVI, SWIR); Rabi → April red-edge and NDVI
slope. Figures: `shap_maize_sugarcane_{season}.png`, `profiles_maize_sugarcane.png`, `shap_heatmap_{season}.png`.


![Rabi — mean |SHAP| by month and band for key classes](../../results/report/figures/shap_heatmap_Rabi.png)
*Figure: Rabi — mean |SHAP| by month and band for key classes* (`results/report/figures/shap_heatmap_Rabi.png`)

![Kharif — mean |SHAP| by month and band for key classes](../../results/report/figures/shap_heatmap_Kharif.png)
*Figure: Kharif — mean |SHAP| by month and band for key classes* (`results/report/figures/shap_heatmap_Kharif.png`)

### 12.5 Interpreting the plots (what to say)

- **Heatmap** (months × bands, darker = more used): for Wheat the darkest cells are Feb–Mar EVI/NDVI; for
  Rice the Aug–Sep cells; for Sugarcane the season-wide cells.
- **Maize-vs-sugarcane bar chart:** orange bars = optical, green = radar; length = how strongly the feature
  pushes the decision between the two.
- **Profiles figure:** mean NDVI/red-edge/VH per month for maize and sugarcane with spread bands — shows *why*
  those features matter.

### 12.6 Limitations of SHAP — say these before Sir does

1. SHAP explains **the model**, not the biology. "The model uses April red-edge" ≠ "April red-edge is the
   physical cause".
2. **Correlated features share credit.** NDVI, EVI and red-edge in the same month are highly correlated;
   SHAP may split importance among them arbitrarily. This is also why radar's **21% SHAP share** is larger
   than its **3-point performance gain**: the model uses radar partly *instead of* correlated optical features,
   but removing radar costs little because optical can substitute.
3. Values are in log-odds of a multiclass model; magnitudes compare features *within* a class better than across.
4. Explained on a sample (all focus crops + up to 3,000 others per fold), not every point.

---

## 13. Class-wise performance and failure analysis

### 13.1 Final per-class results (tuned LightGBM, district folds)

F1 is pooled; precision and recall are fold means. "Points" = points of that class in the test folds where
the class was modelled.

**Rabi**

| Class | Points | F1 | Prec. | Recall | | Class | Points | F1 | Prec. | Recall |
|---|---:|---|---|---|---|---|---:|---|---|---|
| Wheat | 24,882 | **0.93** | 0.96 | 0.91 | | Chickpea | 720 | 0.69 | 0.69 | 0.65 |
| Maize | 1,198 | **0.90** | 0.87 | 0.88 | | barren | 1,677 | 0.67 | 0.62 | 0.73 |
| water | 964 | **0.89** | 0.89 | 0.90 | | orchard | 1,522 | 0.65 | 0.62 | 0.71 |
| builtup | 1,979 | 0.83 | 0.81 | 0.84 | | Onion | 566 | 0.48 | 0.44 | 0.47 |
| Rapeseed mustard | 2,787 | 0.76 | 0.73 | 0.79 | | fallow | 1,147 | 0.44 | 0.42 | 0.47 |
| Berseem | 1,598 | 0.76 | 0.71 | 0.82 | | forest | 548 | 0.43 | 0.41 | 0.43 |
| Sugarcane | 929 | 0.73 | 0.71 | 0.73 | | other | 2,346 | 0.41 | 0.42 | 0.42 |
| | | | | | | Sunflower | 76 | 0.38 | 0.35 | 0.50 |
| | | | | | | shrub | 550 | 0.27 | 0.26 | 0.30 |
| | | | | | | grassland | 328 | 0.22 | 0.27 | 0.21 |
| | | | | | | Coriander | 17 | 0.00 | 0.00 | 0.00 |

**Kharif**

| Class | Points | F1 | Prec. | Recall | | Class | Points | F1 | Prec. | Recall |
|---|---:|---|---|---|---|---|---:|---|---|---|
| Rice | 36,493 | **0.96** | 0.98 | 0.94 | | Groundnut | 652 | 0.56 | 0.47 | 0.44 |
| Sugarcane | 8,087 | **0.89** | 0.89 | 0.88 | | forest | 1,097 | 0.55 | 0.51 | 0.60 |
| Cotton | 13,316 | **0.88** | 0.91 | 0.85 | | Jantar | 1,010 | 0.51 | 0.49 | 0.57 |
| builtup | 5,406 | **0.88** | 0.88 | 0.88 | | Sesame | 981 | 0.43 | 0.43 | 0.53 |
| water | 1,663 | **0.87** | 0.86 | 0.89 | | shrub | 2,194 | 0.39 | 0.37 | 0.41 |
| orchard | 4,648 | 0.79 | 0.76 | 0.80 | | Sorghum | 1,320 | 0.37 | 0.32 | 0.43 |
| fallow | 4,800 | 0.74 | 0.72 | 0.76 | | other | 2,251 | 0.34 | 0.33 | 0.38 |
| Maize | 4,756 | 0.74 | 0.72 | 0.74 | | grassland | 689 | 0.26 | 0.28 | 0.26 |
| barren | 2,779 | 0.62 | 0.58 | 0.63 | | Millet | 723 | 0.16 | 0.20 | 0.21 |
| | | | | | | Chillies | 65 | 0.12 | 0.19 | 0.12 |

### 13.2 Where the errors go (confusion matrix, recall and top confusions)

| Class | Recall | Mostly predicted as |
|---|---|---|
| Kharif **Millet** | 0.17 | Maize 28%, Sorghum 19%, other 11% |
| Kharif **Chillies** | 0.09 | **Cotton 65%**, fallow 9% |
| Kharif Sorghum | 0.43 | Maize 12%, Millet 8% |
| Kharif Sesame | 0.47 | other 12%, Millet 9%, Sorghum 8% |
| Kharif grassland | 0.26 | shrub 19%, Rice 12%, barren 9% |
| Kharif shrub | 0.42 | barren 14%, forest 13% |
| Rabi **Coriander** | 0.00 | **Berseem 41%**, Rapeseed 18%, other 18% |
| Rabi grassland | 0.20 | barren 18%, shrub 15%, fallow 10% |
| Rabi shrub | 0.28 | **forest 24%**, barren 14% |
| Rabi fallow | 0.47 | barren 18% |
| Rabi Onion | 0.51 | other 16%, Wheat 12% |


![Rabi — confusion matrix of the tuned LightGBM (row-normalised)](../../results/report/figures/confusion_Rabi.png)
*Figure: Rabi — confusion matrix of the tuned LightGBM (row-normalised)* (`results/report/figures/confusion_Rabi.png`)

![Kharif — confusion matrix of the tuned LightGBM (row-normalised)](../../results/report/figures/confusion_Kharif.png)
*Figure: Kharif — confusion matrix of the tuned LightGBM (row-normalised)* (`results/report/figures/confusion_Kharif.png`)

### 13.3 Why is macro-F1 only ~0.59 when the main crops are at 0.88–0.96?

Macro-F1 is the **plain average** of 18–19 class F1s. In Kharif, the five best classes (rice, sugarcane,
cotton, built-up, water) cover **70% of all points** with F1 ≥ 0.87, but they are only 5 of 19 votes. Eight
classes have F1 below 0.45 and pull the average to 0.58. Accuracy (0.82) and kappa (0.78) tell the
"big-crop" story; macro-F1 tells the "every-class" story. **Both are true.**

### 13.4 Explanations — and how strong the evidence is

| Explanation | Evidence in our results | Status |
|---|---|---|
| **Crops grown in few districts generalise worst** | random−district F1 gap correlates with number of districts: r = −0.45 (Rabi), −0.72 (Kharif); groundnut (7 districts) and chickpea (18) among the largest gaps | **Supported (correlational)** |
| **Spectrally similar crops are confused** | Millet → maize/sorghum; sorghum → maize; coriander → berseem; chillies → cotton | **Observed** in confusion matrices; the "similar calendars" reason is an explanation |
| **Natural cover classes form a continuum** | shrub ↔ forest ↔ grassland ↔ barren ↔ fallow confusions | Observed; that the labels themselves are subjective/inconsistent is a *possible* reason (no label audit yet) |
| **`other` is a mixture** | `other` F1 0.34–0.41; confused with wheat, cotton, fallow | Expected by construction |
| **Few training examples** | Chillies (65 points where modelled), Coriander (17), Sunflower (76) are worst | Consistent; but onion (566) and millet (723) also fail, so size is not the whole story |
| **Chillies grown inside cotton areas with a similar season** | 65% of chillies predicted as cotton | *Possible reason, not tested* |
| **Mixed pixels / small fields** | `s2_ndvi_buffer_std` is an important feature (6th in Rabi) | *Possible reason, not tested* |
| **Class weighting → over-calling rare classes** | Rare classes often have precision < recall (Groundnut 0.47/0.44 is an exception; Sunflower 0.35/0.50, Sesame 0.43/0.53, Sorghum 0.32/0.43) | Observed; motivated the SMOTE/sqrt-weight experiment |

### 13.5 Precision–recall trade-off (in our words)

With **balanced class weights**, a groundnut point counts ~56× more than a rice point in training
(Section 14.2). The model therefore predicts rare classes more readily: **recall goes up, precision goes
down** (more false alarms). Softer `sqrt` weights reduce this; tuning chose `sqrt` in some folds.

---

## 14. Oversampling and previous experiments (the full history)

### 14.1 Timeline of everything we tried for minority classes

| Date | Experiment | Status | Kept? |
|---|---|---|---|
| 2026-12-02 | **Class-weighted loss** chosen as first answer to imbalance (proposal) | conducted (in every model) | **Yes — default** |
| 2026-12-18 | 300-point rule + `other` class, inside folds | conducted | **Yes** |
| 2026-12-18 | First models: majority baseline, Random Forest (300 trees, balanced subsample) | conducted | RF kept as comparison |
| 2026-12-19 | Fixed-setting **gradient boosting** (LightGBM, XGBoost, CatBoost) | conducted | LightGBM became the reference |
| 2026-12-19 | **Random oversampling** of onion (Rabi) and millet (Kharif) for RF — branch `experiment/rare-crop-oversampling` | conducted | No |
| 2026-12-21 | **SMOTE** to 1,500 rows per class + `sqrt`/`none` weights for boosters — branch `experiment/smote-boosting` | conducted | No |
| 2026-12-23 | Tuning with weighting ∈ {balanced, sqrt} | conducted | Yes (chosen per fold) |
| — | Time-series **data augmentation** (time shift, noise, month dropout) | **only proposed** (future work in report) | — |
| — | Threshold tuning / probability calibration per class | **only discussed** ("decide after threshold tuning" in DECISIONS) | — |
| — | Collecting more survey data | not possible in project | — |

### 14.2 Class weighting (kept)

**Problem:** with 39% rice, a model can reach high accuracy while ignoring groundnut.
**Mechanism:** multiply each training point's loss by a weight that is larger for rare classes
(scikit-learn "balanced"):

$$w_k = \frac{n}{K \cdot n_k}$$

- $n$ = training points, $K$ = number of classes, $n_k$ = points of class $k$.
- *Kharif example* ($n$ = 92,930, $K$ ≈ 18): rice $w = 92{,}930/(18 × 36{,}493) ≈ 0.14$; groundnut
  $w ≈ 92{,}930/(18 × 652) ≈ 7.9$ → groundnut counts **~56×** more.
- **`sqrt` weighting** uses $\sqrt{w_k}$: 0.38 vs 2.81 → ratio **~7.5×** (softer).

**Result:** compare the majority baseline (macro-F1 0.03–0.04) with our models (0.55–0.59). Weighting is part of
every model, so there is no clean "no weights" ablation in the research runs; the SMOTE experiment's `none`
variant is the closest (below).

### 14.3 Random oversampling (conducted, discarded)

- **Problem:** onion (Rabi) and millet (Kharif) had very low recall with RF.
- **Mechanism:** duplicate rows of the target class at random (with replacement) **inside each training fold,
  after the rare-class merge**, until its count doubles. Test districts untouched.
- **Intuition:** duplicates act like a higher weight for that class.
- **Results (Random Forest, district folds):**

| | Before | After |
|---|---|---|
| Millet F1 / recall | 0.076 / 4.7% | 0.115 / 7.9% |
| Onion F1 / recall / precision | 0.297 / 18.2% / **81.1%** | 0.301 / 19.1% / **71.1%** |
| Macro-F1 Rabi | 0.5495 | 0.5553 |
| Macro-F1 Kharif | 0.5301 | 0.5320 |

- **Why it failed:** duplicates add **no new information** — the same few onion fields from the same
  districts, just counted twice. The model draws a slightly bigger onion region in feature space: a few more
  onions caught (+1% recall) at the cost of more false alarms (−10 points precision). Gains are well within
  the fold-to-fold SD (~0.04).
- **Decision:** not adopted (`DECISIONS.md`, results in `results/cv/oversampling/`).

### 14.4 SMOTE (conducted, discarded)

- **Mechanism — SMOTE (Synthetic Minority Over-sampling Technique):** for a minority point $x_i$, pick one of
  its $k = 5$ nearest neighbours of the same class $x_{nn}$, and create

$$x_\text{new} = x_i + \lambda\,(x_{nn} - x_i),\qquad \lambda \sim \text{Uniform}(0, 1)$$

  i.e. a random point on the line between two real points.
- **Our implementation** (`crop.oversampling.smote_rows`): inside each training fold, after the rare merge;
  every class with < 1,500 rows raised to **1,500**; `other` never oversampled; SMOTE run on median-imputed,
  standardised rows; each synthetic row then **copies the missing-month pattern of a real row** of its class
  (so boosters cannot spot synthetic rows by "no gaps"). Variants: weights `sqrt` and `none`.
- **Results (district folds, fold-mean macro-F1):**

| Model | Season | Balanced weights, no SMOTE | SMOTE + `sqrt` | SMOTE + `none` |
|---|---|---|---|---|
| LightGBM | Rabi | 0.570 | **0.585** | 0.583 |
| LightGBM | Kharif | 0.567 | 0.575 | 0.565 |
| XGBoost | Rabi | 0.557 | 0.577 | 0.581 |
| XGBoost | Kharif | 0.555 | 0.564 | 0.557 |
| CatBoost | Rabi | 0.503 | 0.534 | 0.532 |
| CatBoost | Kharif | 0.485 | 0.499 | 0.487 |

  LightGBM kappa rose more: Rabi 0.683 → 0.711, Kharif 0.756 → 0.776 (precision recovered, recall dropped slightly).
- **Why it did not clearly help:** gains of +0.008 to +0.015 macro-F1 for LightGBM are **within the
  fold-to-fold SD (~0.03)**; what changed was mostly the precision/recall balance (similar to just using
  softer weights). Synthetic points lie **between existing points of the same class**, mostly from the same
  districts, so they do not teach the model what that crop looks like in a **new district** — which is
  exactly what district CV tests.
- **Decision:** not the default; SMOTE would also interact with the feature-set comparisons in RQ1–RQ3.
  ⚠ Honest note: SMOTE + sqrt LightGBM (0.585 Rabi) is close to tuned LightGBM (0.591); we never tested
  **SMOTE + tuning together**, so we cannot say whether it would add on top.

### 14.5 Why synthetic samples do not add geographic or agricultural diversity

The weakest crops fail mainly because of **where** they are grown (few districts) and **how varied** their
appearance is across Pakistan (different sowing dates, varieties, soils). Oversampling and SMOTE only remix
the examples we already have:

```
real onion points (Districts A, B)   ●  ●   ●●  ●
SMOTE points                           ○ ○  ○ ○○     ← all between A/B examples
onion in District C (test)                              ◆  ◆   ← looks different; nothing nearby
```

### 14.6 Oversampling vs augmentation vs new data

| | **Oversampling** (duplicate / SMOTE) | **Augmentation** (proposed) | **New observations** |
|---|---|---|---|
| What | copy or interpolate existing rows | create plausible *variations* using domain knowledge (shift the season, add noise, drop months) | survey more points, in more districts/years |
| New information? | none (same distribution) | some — encodes our *assumptions* about real variation | **real** new information |
| Helps unseen districts? | not in our tests | possibly (untested) | most likely |
| Cost | trivial | moderate (design + full re-runs) | high (field work) |
| Status in our project | **tested, small/no gain** | **future work** | not possible |

---

# PART 5 — LIMITATIONS AND FUTURE WORK

## 15. Project limitations (and what each one means for our conclusions)

| Limitation | Effect on our conclusions |
|---|---|
| **One survey year (2022-23)** | All numbers hold for this year's weather and calendar; generalisation to another year is **untested**. The 2022 floods may have made 2022-23 unusual. RQ1's small radar gain could be larger in a cloudier year. |
| **Roadside, route-based sampling** | Fields far from roads are under-represented; residual spatial dependence remains even with district folds (neighbouring districts). District CV reduces but does not remove optimism. |
| **Label quality unverified** | Labels are surveyors' free text standardised by our lookup table; the planned 200-point spot-check was not done, so label noise is unknown. Pending edits to the table affect only 218 points (0.16%), all rare classes. Noisy labels would lower all scores (they cap achievable F1). |
| **Class imbalance** | Macro-F1 is dominated by the weak small classes; class weighting trades precision for recall. |
| **Geographical concentration** | Crops in few districts (groundnut 7) have little diversity → the largest generalisation drop. |
| **Spatial distribution shift** | Leave-one-province-out falls to ~0.38–0.42 macro-F1 → the model is not ready for a province it has never seen. |
| **Computation** | Laptop-only: 25% tuning budget, 12 configurations, RF at 300 trees; XGBoost/CatBoost tuning moved to a GPU machine and is **pending**. |
| **Tuning limits** | Small search; settings chosen on 25% subsamples; possibly slightly conservative. Comparisons are fair (same budget) but not exhaustive. |
| **The `other` class** | A mixture of rare crops and mixed cropland; low F1 by construction; lowers macro-F1. Rare crops are not mapped individually. |
| **Satellite limits** | 10–20 m pixels vs small/intercropped fields (mixed pixels); one radar orbit; monthly medians remove within-month detail; Sentinel-1B was unavailable (12-day revisit). |
| **Evaluation limits** | 5 folds → fold SDs of 0.03–0.04; the bootstrap treats districts as exchangeable; single-date baseline uses each point's own survey date (optimistic); main model uses months after the survey date (post-season). |
| **SHAP** | explains the model, not causes; correlated features share credit. |

## 16. Future improvements (prioritised by our findings)

| Priority | Improvement | Why our results point to it | How to validate |
|---|---|---|---|
| 1 | **Multi-year validation** (train on 2022-23, test on another year) | the biggest untested assumption; needed for any operational use | train once, test on a new labelled year; same metrics |
| 2 | **More geographic diversity** (survey points in more districts for rare crops) | the RQ3 gap is largest for crops in few districts (r up to −0.72) | district CV; per-class gap vs number of districts |
| 3 | **Label audit** (the 200-point spot-check) | unknown label noise caps every score | estimate error rate; re-score on audited labels |
| 4 | **Phenology-based augmentation** | rare crops vary by sowing date across districts; oversampling did not add that variation | apply *inside training folds only*; district-fold comparison with bootstrap, same as RQ1–RQ4 |
| 4a | → *Temporal shifting*: shift a point's monthly curve by ±2–4 weeks (interpolate between months) | sowing dates differ between farms/districts | |
| 4b | → *Reflectance noise*: add small Gaussian noise (e.g. a few % of each band's SD) | soil, atmosphere, sensor differences | |
| 4c | → *Month dropout*: blank random months (set NaN) | mimics cloud gaps; stops reliance on one month | |
| 5 | **Better temporal features** | RQ2 shows timing is everything | explicit phenology metrics (start/peak/end of season, green-up rate), finer time steps (10–15-day composites), smoothing; compare with the same protocol |
| 6 | **Time-series deep learning** (1D-CNN, LSTM, Transformer e.g. TempCNN, LTAE) | learns curve shapes directly; strong in the literature on large datasets | same district folds; compare against tuned LightGBM; watch overfitting to districts |
| 7 | **Hierarchical / two-stage classification** (land cover first, then crop) | natural classes confuse each other; crops confuse with similar crops | per-level macro-F1 |
| 8 | **Threshold tuning / calibration per class** | class weighting causes over-calling (precision < recall) | tune inside folds; check precision/recall per class |
| 9 | **Radar improvements** (both orbits, texture, coherence, 6-day revisit with Sentinel-1C) | radar gain larger with thin optical data | H1-style comparison |
| 10 | **Finish tuned XGBoost/CatBoost** | completes RQ4 | `06_compare.py` H4-xgb, H4-cat |

## 17. Final conclusions

### What we achieved
- A complete, reproducible pipeline from 136,822 raw survey rows to explained predictions, with every number
  regenerated by scripts and every design decision logged.
- **Macro-F1 0.591 (Rabi) and 0.590 (Kharif)** in districts never seen in training; kappa 0.72 / 0.78;
  accuracy 0.81 / 0.82; F1 ≥ 0.87 for wheat and maize (Rabi), rice, cotton, sugarcane and built-up (Kharif), and water (both).

### What we demonstrated experimentally
1. Fusion helps a little and consistently (+0.03), not more in the monsoon.
2. **The season series is decisive** (+0.22 to +0.25 over a single image).
3. Random CV overstates by +0.075 / +0.084 (like-for-like), more for crops in few districts.
4. Tuned LightGBM beats tuned RF only in Kharif (+0.032, on rare classes); tuning itself adds ~+0.02.
5. Maize vs sugarcane is separated by season-long greenness / April contrast, and the two are rarely confused.

### What we could not establish
- Generalisation to another year or a new province (province test ~0.38–0.42).
- Whether tuned XGBoost/CatBoost beat RF (pending).
- Whether label noise limits our scores (no audit).
- Whether augmentation or SMOTE + tuning would help the weak crops.

### Strongest contribution
The **validation-and-comparison design**: district folds everywhere, controlled one-factor comparisons, district
bootstrap with pre-registered rules and Holm correction — which turned results into **defensible** findings
(including two hypotheses we expected and did **not** find support for).

### What unsuccessful experiments taught us
More copies of the same examples do not create new knowledge. Our weakest crops need **new places and
seasons**, not resampling. And the hypotheses that failed (H1b, H4a-Rabi) taught us about the data: Sentinel-2
composites were nearly complete even in the monsoon.

### Real-world applicability
Usable today for **post-season mapping of the major crops** (wheat, rice, cotton, sugarcane, maize) in
surveyed provinces; not yet for rare crops, early-season forecasts, unseen provinces or other years.

### Most promising next step
Multi-year and more geographically diverse training data, then phenology-aware augmentation and temporal deep learning.

### Closing speech (≈ 60 seconds)

> "To sum up: from a national survey of 137 thousand points and free Sentinel images, we can identify
> Pakistan's major crops in districts the model has never seen — rice at 0.96 F1, wheat at 0.93, cotton and
> sugarcane near 0.9 — with an overall macro-F1 of about 0.59 across all 18 classes. Three lessons stand
> out. First, *time* is the key: a full season of images beats a single image by more than 20 points.
> Second, radar adds a small but reliable improvement. Third, honest validation matters: a random split
> would have flattered us by 7 to 8 points. Our weakest classes are the crops grown in just a few
> districts, and our experiments show that resampling cannot fix that — what will fix it is more diverse
> data, more years, and phenology-aware methods. Thank you; we are happy to take your questions."

---

# PART 6 — TOMORROW'S PRESENTATION PREPARATION

## 18. Presentation structure (summary)

20 minutes (no other time limit appears in the repository), four presenters:

| Member | Topics | Slides | Time |
|---|---|---|---|
| 1 | Motivation, dataset, satellites, cleaning | 1–5 | 4.5 min |
| 2 | Features, phenology, fusion, pipeline, validation design | 6–9 | 4.5 min |
| 3 | Models, metrics, statistics, RQ1–RQ4 results | 10–15 | 6 min |
| 4 | SHAP, failures, oversampling, limitations, future work, conclusion | 16–20 | 5 min |

Member 3 gets the most time because the results carry the talk; Member 2 also introduces the validation design,
so Member 3 can go straight to results. Full speaking scripts, slides, numbers and transitions:
**`PRESENTATION_SCRIPT.md`** (included as Appendix A of the PDF).

## 19. Mock viva

65 questions with short answers, detailed explanations and follow-ups, grouped into basic, dataset, remote
sensing, features, ML, maths, statistics, implementation, methodology, critical and weakness questions:
**`VIVA_PREPARATION.md`** (Appendix B).

## 20. Last-minute revision

**`QUICK_REVISION.pdf`** — one compact sheet with every number, formula and verdict.

---

# PART 7 — PROJECT VERIFICATION (summary)

Full list with evidence: **`PRE_PRESENTATION_ISSUES.md`** (Appendix C). The most important points:

1. ✅ Every number in this guide was checked against `results/rq/runs/*/folds.csv`,
   `results/rq/hypotheses.csv`, `results/cv/*`, `results/report/tables/*` and the data files.
2. ⚠ **Tuned XGBoost and CatBoost are not completed** (GPU machine; no results received). All primary
   hypotheses are complete without them.
3. ⚠ The draft report contains statements to fix or avoid: the GPU runs described as done (Hardware bullet);
   "the season curve has not flattened" (it is flattening); "maize and sugarcane remain partly confused"
   (only ~1–2%); Rabi sugarcane "already established" in spring (its NDVI is low Feb–Apr).
4. ⚠ Two kinds of numbers (fold mean vs pooled) and the cross-scheme class merge explain every apparent
   mismatch between bars and Δ values (Section 11.8).
5. ⚠ Label audit not done; `docs/PLAN.md` checkboxes are out of date; the results branch is not pushed yet.
6. ✅ Code and documentation agree on: seasons, windows, features (193), fold design, rare-class rule, model
   settings, tuning protocol, statistics and decision rule.
