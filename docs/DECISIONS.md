# Decision log

Append-only. Newest at the bottom. Format: date · decision · why · who.
Changing an earlier decision = a new entry that references the old one.

## 2026-12-02 · From the proposal
- **One model per season** (Rabi, Kharif): wheat is Rabi-only, rice is Kharif-only; mixing seasons confuses the label space.
- **District-grouped 5-fold CV is the headline metric**; random 5-fold only reported alongside to quantify leakage.
- **Labels from text columns** (`Land`, `Description`); numeric `Code` ignored (mixes classes).
- **Survey date from `ID`**, not the `Date` column.
- **Growth stage is not a feature** (unavailable when mapping a new area).
- **Season windows**: Rabi Nov 2022–Apr 2023, Kharif May–Oct 2023, matched to label season.
- **Models**: majority baseline, RF, XGBoost, LightGBM, CatBoost. RBF-SVM dropped (doesn't scale to >100k rows). Stacking = stretch.
- **Imbalance**: class-weighted loss first; SMOTE optional, inside training folds only.
- **Metrics**: macro-F1, Cohen's kappa, per-class confusion matrices, paired comparisons across folds.
- **Develop on ~20k stratified sample**, then scale to all points.

## 2026-12-07 · Repo setup
- **Python 3.12 via uv** (system 3.14 too new for some geo/ML wheels).
- **Earth Engine via Python API** (`earthengine-api`) so extraction is scripted and reproducible; JS editor only for quick inspection.
- **Parquet** for intermediate tables.

## 2026-12-18 · Label names and rare classes
- **Spelling list** `src/crop/label_map.csv` maps the 395 trimmed descriptions to canonical names (draft until a team member reviews it). Combined descriptions map to `Mixed / intercrop`.
- **Classes with fewer than ~300 points per season become `other`**, including mixed cropland rows. The count is taken inside each training fold; `labels.parquet` keeps the real names. This replaces the DATA.md wording that stores `other` in the saved label.
- **The current raw workbook is treated as the original.** Survey dates come from the `ID`, so its `Date` cell formats do not affect cleaning.
- **Only cropland rows use the description.** Every other `Land` class (orchard, built-up, water, etc.) is the label itself, so orchard stays one class and the 147 melon/watermelon/strawberry/pumpkin/lotus rows filed there are kept.
- **Cotton stalk residues (56 Rabi rows) are excluded**: not a growing crop.
- **`route_id` is dropped.** 86 of the 852 five-part ID groups span more than one district, so the ID parts do not define a route.
- **Rows set aside go to `labels_excluded.parquet`** with a reason, so `labels.parquet` holds only usable rows.
- **Apple chilli, apple chilly and apple grass are treated as mixed.** `FODDER KIRING`, `HARDAL` and `Jinber Khashak` fall into `other` under the 300 rule.

## Open questions
- [ ] Buffer radius for point medians (20 m? 30 m?) — check against typical field size.
- [ ] S2 cloud masking: SCL vs Cloud Score+.
- [ ] S1: mix ascending/descending orbits or pick one per district?
- [ ] Exact "other" threshold per season (~300 points).
- [ ] Fate of the 2,085 rows without an ID date.
- [ ] Grouping: district vs route — district is the plan; route-grouped CV could be an extra comparison.
