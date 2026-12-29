# Crop type classification in Pakistan (Sentinel-1/2 + ensemble learning)

Open, reproducible pipeline that maps crop types and other land classes across Pakistan from Sentinel-1 radar
and Sentinel-2 optical time series, trained on a 136,822-point ground survey (Rabi and Kharif 2022-23),
and evaluated on districts the model has never seen.

**Final report:** [PDF](docs/final_report.pdf) · [Word](docs/final_report.docx)

Team: Muhammad Murtaza, Huzaifa Naeem, Ayan ur Rehman, Hammad Asim Kayani.

## Results

Macro-F1 and Cohen's kappa on held-out districts (mean ± standard deviation over five district folds, tuned
models, radar + optical, full season):

| Model | Rabi macro-F1 | Rabi kappa | Kharif macro-F1 | Kharif kappa |
|---|---|---|---|---|
| Random Forest | 0.585 ± 0.037 | 0.716 ± 0.009 | 0.560 ± 0.039 | 0.776 ± 0.018 |
| LightGBM | 0.591 ± 0.027 | 0.717 ± 0.009 | 0.590 ± 0.033 | 0.780 ± 0.021 |
| XGBoost | 0.592 ± 0.034 | 0.719 ± 0.003 | 0.591 ± 0.030 | 0.784 ± 0.019 |
| CatBoost | 0.597 ± 0.027 | 0.727 ± 0.007 | 0.590 ± 0.035 | 0.784 ± 0.019 |

Primary comparisons (change in pooled macro-F1, first option minus second):

| Question | Comparison | Rabi | Kharif |
|---|---|---|---|
| RQ1 | Radar + optical vs optical only | +0.032 | +0.034 |
| RQ2 | Full season vs single image | +0.216 | +0.245 |
| RQ3 | Random vs district validation (overestimate) | +0.075 | +0.084 |
| RQ4 | Tuned LightGBM vs tuned Random Forest | +0.004 (no clear difference) | +0.032 |

- The gain from radar is not measurably larger in the monsoon season (+0.002, no clear difference).
- The three tuned boosting models score almost the same, so no single best model is named.
- Major crops such as wheat and rice are mapped reliably; rare crops such as millet are not.

All result tables are in [results/report/tables](results/report/tables).

## Setup

Requires [uv](https://docs.astral.sh/uv/); Python 3.12 and the locked dependencies are installed by:

```bash
uv sync --locked
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Put the survey file at `data/raw/survey_2022_23.xlsx`. The data and trained models are not committed.

Feature extraction needs a Google account with access to an Earth Engine-enabled Cloud project:

```bash
uv run --locked earthengine authenticate
export EE_PROJECT='your-shared-project-id'
```

## Reproducing the results

Run from the repository root, in this order:

```bash
# 1. Clean the labels, extract the satellite features, build the tables
uv run python scripts/01_clean_labels.py
uv run python scripts/03_extract_features.py --input full                 # monthly series
uv run python scripts/03_extract_features.py --input full --single-date   # single image (RQ2)
uv run python scripts/04_build_dataset.py

# 2. First cross-validation; also saves the district folds used by every later run
uv run python scripts/05_train_cv.py

# 3. All 70 experiment runs (finished runs are skipped)
uv run python scripts/run_matrix.py
uv run python scripts/run_matrix.py --tuned --only R23,R24 --tune-fraction 0.25
uv run python scripts/run_matrix.py --tuned --only R25,R26 --tune-fraction 0.25 --device cuda

# 4. Statistical comparisons, SHAP and the report
uv run python scripts/06_compare.py
uv run python scripts/07_shap.py
uv run python scripts/08_build_report.py                                  # the PDF needs Chrome
```

There is no step 02. Extraction and the full set of runs take many hours; add `--dev` to `run_matrix.py`
for a quick test on the 20,000-point sample (first run steps 04 and 05 with `--dev` too).

## Documentation

- Scope, rules and research questions: [AGENTS.md](AGENTS.md), [docs/proposal.docx](docs/proposal.docx)
- Plan and status: [docs/PLAN.md](docs/PLAN.md), [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md)
- The survey data, its problems and our cleaning rules: [docs/DATA.md](docs/DATA.md)
- Design decisions: [docs/DECISIONS.md](docs/DECISIONS.md)
