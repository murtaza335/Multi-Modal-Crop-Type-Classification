# Data

## Source

`data/raw/survey_2022_23.xlsx` — "Pakistan Agricultural Ground Truthing Survey Data 2022-2023".
One sheet, 136,822 rows, one row per georeferenced field observation. Read-only; never edit it.

## Columns

| Column | Example | Meaning | Use |
|---|---|---|---|
| `ID` | `3-324-20-2-19082023-1-2` | Encodes province, district code, route, season, survey date, sequence | **Source of the survey date and route ID** |
| `Season` | `Kharif` / `Rabi` | Survey season | Splits the two models |
| `Province` | `Khyber Pakhtunkhwa` | 4 provinces | Stratification, leave-one-province-out |
| `District` | `Malakand` | 83 districts | **CV group** |
| `Date` | `19/08/2023` or `45086` | Survey date — mixed formats, unreliable | Do not use; take date from `ID` |
| `Latitude`, `Longitude` | `34.4305`, `71.9044` | WGS84 point | Feature extraction |
| `Code` | `3` | Numeric land code, 23 values, inconsistent | **Do not use** |
| `Land` | `Cropland` | Level-1 land class (text) | Level-1 label |
| `Description` | `Sugarcane` | Crop / land description, 397 raw variants | Level-2 label after cleaning |
| `Stage` | `Peak Growth ` | Growth stage, blank for 33,708 rows, trailing spaces | **Never a feature**; optional analysis only |

### ID structure (7-part IDs, 134,737 rows)

`{province}-{district_code}-{x}-{season}-{DDMMYYYY}-{y}-{seq}`

- part 4: season code (`1` = Rabi, `2` = Kharif) — cross-check against `Season`
- part 5: survey date as `DDMMYYYY`
- route ID: parts 1–5 (+6) identify one survey route (~1,200 routes, median 79 points) — confirm in Phase 1
- meaning of `x` and `y` is unconfirmed — document here once known

2,085 rows have a **3-part ID with no date** → check by hand or drop (decision goes in DECISIONS.md).
1 `ID` value is duplicated.

## Known problems (from the proposal audit + checks on 2026-12-07)

1. **Mixed dates**: 87,331 Excel serial numbers + 49,491 text strings; day/month swaps visible
   (e.g. serial `45086` = 2023-06-09 in a Kharif row, almost certainly 6 Sep). → Use the ID date.
2. **Name variants**: 397 `Description` values, only 27 with ≥ 500 points
   (`Barren`/`Barrenland`, `Fallow (Agriculture)`/`Fallowland`, `Barseem`/`Berseem`, `Maize`/`Maize (Corn)`).
   → Mapping table `src/crop/label_map.csv` (raw → canonical), reviewed by a human; unmapped values fail loudly.
3. **`Code` mixes classes**: e.g. code 7 appears with Fallowland, Cropland, Builtup, Barrenland, Orchard,
   Water, Shrub, Forest, Grassland. → Ignore `Code`.
4. **Clustered roadside sampling**: points a few hundred metres apart along routes → strong spatial
   autocorrelation → district-grouped CV.
5. **Imbalance**: Cropland 77%; rice 36,494 vs chickpea 721.
6. **Text hygiene**: trailing spaces in `Stage` (and possibly elsewhere) → strip all strings.

## Expected counts (sanity checks for the cleaning step)

| | Kharif | Rabi |
|---|---|---|
| Points | 92,930 (75 districts) | 43,892 (64 districts) |
| Rice | 36,493 | 1 |
| Wheat | 0 | 24,881 |
| Cotton | 13,316 | 109 |
| Sugarcane | 8,087 | 929 |
| Maize | 4,756 | 1,198 |
| Rapeseed-mustard | 0 | 2,787 |
| Berseem | 4 | 1,598 |
| Sorghum | 1,320 | 17 |

Land class totals: Cropland 104,830 · Built-up 7,385 · Orchard 6,170 · Fallow 5,947 · Barren 4,456 ·
Shrub 2,744 · Water 2,628 · Forest 1,645 · Grassland 1,017.

Provinces: Punjab 50,565 (31 districts) · Sindh 46,954 (25) · Balochistan 25,440 (11) · KP 13,863 (16).

Off-season stragglers (e.g. 1 Rabi rice point) are likely errors or relay crops → review, probably drop or `other`.

## Cleaning rules (Phase 1 output: `data/interim/labels.parquet`)

Columns: `point_id, season, province, district, route_id, survey_date, lat, lon, land_class, crop, label, stage_raw, flags`

- `land_class`: cleaned `Land` (canonical names: cropland, builtup, orchard, fallow, barren, shrub, water, forest, grassland)
- `crop`: cleaned `Description` for cropland rows, else null
- `label` (the training target): `crop` for cropland rows, `land_class` otherwise; per-season classes with
  < ~300 clean points → `other` (threshold decided per season and logged)
- `flags`: `no_id_date`, `dup_id`, `season_mismatch`, `off_season_crop`, `coord_outside_district`
- Rows are flagged first, dropped in a separate explicit step, so we can report how many we lost and why.

## Derived data (all regenerable, git-ignored)

| Path | Produced by | Content |
|---|---|---|
| `data/interim/survey_text.parquet` | `scripts/01_clean_survey_text.py` | Trimmed `description` and optional `stage_raw` metadata, in workbook row order |
| `data/interim/labels.parquet` | `scripts/01_clean_labels.py` | Clean labels |
| `data/interim/dev_sample.parquet` | `scripts/01_clean_labels.py` | ~20k stratified sample |
| `data/features/{season}/{district}.csv` | GEE export | Monthly S1/S2 features per point |
| `data/processed/{season}.parquet` | `scripts/04_build_dataset.py` | Model-ready table |
