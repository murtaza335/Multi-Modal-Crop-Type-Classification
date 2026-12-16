# Crop type classification in Pakistan (Sentinel-1/2 + ensemble learning)

Open, reproducible pipeline that maps crop types and other land classes across Pakistan from Sentinel-1 radar
and Sentinel-2 optical time series, trained on a 136,822-point ground survey (Rabi and Kharif 2022-23),
and evaluated on districts the model has never seen.

- Scope and research questions: [AGENTS.md](AGENTS.md), [docs/proposal.docx](docs/proposal.docx)
- Current status and who does what: [docs/PLAN.md](docs/PLAN.md)
- The survey data, its problems and our cleaning rules: [docs/DATA.md](docs/DATA.md)
- Design decisions: [docs/DECISIONS.md](docs/DECISIONS.md)

## Setup

```bash
uv sync --locked              # Python 3.12 environment + locked dependencies
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Put the survey file at `data/raw/survey_2022_23.xlsx` (it is not committed).
Run `uv run --locked pytest` once the Phase 1 tests are in place.

### Earth Engine

Once the team chooses a shared Earth Engine-enabled Google Cloud project, each member authenticates
with a Google account that has access to it. Use the shared project ID in the command below.

```bash
uv run --locked earthengine authenticate
export EE_PROJECT='your-shared-project-id'
uv run --locked python -c 'import os, ee; ee.Initialize(project=os.environ["EE_PROJECT"]); print(ee.Number(1).getInfo())'
```

The last command should print `1` when the account and project can run an Earth Engine request.

Team: Muhammad Murtaza, Huzaifa Naeem, Ayan ur Rehman, Hammad Asim Kayani.
