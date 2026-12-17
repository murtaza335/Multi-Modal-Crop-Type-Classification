# Data

## Source

`data/raw/survey_2022_23.xlsx` — "Pakistan Agricultural Ground Truthing Survey Data 2022-2023".
One sheet, 136,822 rows, one row per georeferenced field observation. Read-only; never edit it.

## Columns

| Column | Example | Meaning | Use |
|---|---|---|---|
| `ID` | `3-324-20-2-19082023-1-2` | Point identifier containing the season and date in the seven-part format, or a timestamp | **Source of the survey date** |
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

ADB's published data dictionary defines the full `ID` as the point identifier and gives a seven-part
example. It provides no field definitions for the individual segments. The workbook shows these patterns.
[ADB survey report, Table 2](https://www.adb.org/sites/default/files/project-documents/54319/54319-001-dpta-en.pdf#page=13)

| Part | Example | Workbook evidence |
|---|---|---|
| 1 | `3` | Geographic grouping code. It equals the first digit of part 2 in all 134,737 rows. Some codes occur in multiple provinces and their dominant province can change by season. |
| 2 | `324` | District-associated code. For example, `324` occurs mainly in Malakand and also appears in Lower Dir, Mardan, and Swat. |
| 3 | `20` | Code from `1` to `25` reused across dates and districts. Its meaning is unconfirmed. |
| 4 | `2` | Season code. `1` = Rabi and `2` = Kharif, with no mismatches against `Season`. |
| 5 | `19082023` | Survey date in `DDMMYYYY` format. All 134,737 values parse. |
| 6 | `1` | Two-valued code (`1` or `2`) of unknown meaning. Both values appear in 372 groups sharing the first five parts, and their point sequence ranges overlap in 368 of those groups. |
| 7 | `2` | Point sequence number. Within groups sharing the first five parts, 133,721 of 133,885 successive sorted point numbers differ by exactly one. |

The first five parts produce 852 groups. Including part 6 produces 1,224 groups. A physical route
definition remains unverified.

2,085 Rabi rows use **timestamp IDs** such as `2023-03-03T12:46:51.565`, dated March 3–25, 2023.
The ID calendar date agrees with the workbook's `Date` in all 2,085 rows. One seven-part `ID` value is
duplicated across two observations.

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

Columns: `point_id, source_id, source_row, season, province, district, survey_date, lat, lon, land_class, crop, label, stage_raw, flags`
(`labels_excluded.parquet` also has `exclude_reason`)

- `point_id`: internal unique key. Equals the original `ID`, except the two rows sharing one `ID`, which get `#1` / `#2`.
- `source_id`: the original `ID`; `source_row`: one-based Excel row (header = row 1).
- `survey_date`: from the `ID` (`DDMMYYYY` part, or the date of a timestamp ID).
- `land_class`: cleaned `Land` (cropland, builtup, orchard, fallow, barren, shrub, water, forest, grassland).
- `crop`: reviewed name from `src/crop/label_map.csv`, cropland rows only, otherwise null.
- `label` (the training target): `crop` for cropland rows, `land_class` otherwise. Real names are kept; classes with
  fewer than ~300 points in a season become `other` inside each training fold, never in this file.
- `flags` (`;`-separated): `no_id_date`, `season_mismatch`, `dup_id`, `outside_pakistan`, `mixed_description`.
- No `route_id`: the ID parts do not identify a route.
- Rows are flagged first, then set aside with an `exclude_reason` in `labels_excluded.parquet`:
  `non_crop_description` (cotton stalk residues), `duplicate_point`, `conflicting_duplicate_point`,
  `outside_pakistan`, `no_id_date`, `season_mismatch`. Result on the current file: 58 rows set aside
  (56 residues, 2 repeated points), 136,764 usable.

## Derived data (all regenerable, git-ignored)

| Path | Produced by | Content |
|---|---|---|
| `data/interim/survey_text.parquet` | `scripts/01_clean_survey_text.py` | Trimmed `description` and optional `stage_raw` metadata, in workbook row order |
| `data/interim/survey_timestamp_ids.parquet` | `scripts/01_fetch_timestamp_ids.py` | Timestamp IDs, review fields, and one-based `excel_row` including the header |
| `data/interim/labels.parquet` | `scripts/01_clean_labels.py` | Clean labels, both seasons, usable rows |
| `data/interim/labels_excluded.parquet` | `scripts/01_clean_labels.py` | Rows set aside, with `exclude_reason` |
| `data/interim/dev_sample.parquet` | `scripts/01_clean_labels.py` | ~20k stratified sample |
| `data/features/{dev\|full}/{season}/{district}.csv` | `scripts/03_extract_features.py` | Monthly S1/S2 features per point (`point_id`, `s1_orbit`, then feature columns) |
| `data/features/{dev\|full}/extraction_settings.json` | `scripts/03_extract_features.py` | Settings the files were made with |
| `data/processed/{season}.parquet` | `scripts/04_build_dataset.py` | Model-ready table: metadata columns, then the season's feature columns |
| `data/processed/dev_{season}.parquet` | `scripts/04_build_dataset.py --dev` | Same, development sample only |
| `results/feature_missing_{season}.csv` | `scripts/04_build_dataset.py` | Share of points with no clear observation per month |
