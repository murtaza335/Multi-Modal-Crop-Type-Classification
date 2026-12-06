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

## Open questions
- [ ] Buffer radius for point medians (20 m? 30 m?) — check against typical field size.
- [ ] S2 cloud masking: SCL vs Cloud Score+.
- [ ] S1: mix ascending/descending orbits or pick one per district?
- [ ] Exact "other" threshold per season (~300 points).
- [ ] Fate of the 2,085 rows without an ID date.
- [ ] Grouping: district vs route — district is the plan; route-grouped CV could be an extra comparison.
