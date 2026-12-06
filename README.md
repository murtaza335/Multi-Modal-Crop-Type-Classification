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
uv sync                       # Python 3.12 environment + dependencies
earthengine authenticate      # once per machine
export EE_PROJECT=<your-gee-cloud-project>
uv run pytest
```

Put the survey file at `data/raw/survey_2022_23.xlsx` (it is not committed).

Team: Muhammad Murtaza, Huzaifa Naeem, Ayan ur Rehman, Hammad Asim Kayani.
