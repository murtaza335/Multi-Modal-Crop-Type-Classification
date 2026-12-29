# Pre-presentation issues

> **Update 2026-12-30:** the tuned XGBoost and CatBoost runs are finished. Items below that call them pending are
> out of date; see the [final report](../final_report.pdf).

Checked on 2026-12-23 against the code, `results/rq/`, `results/cv/` and the draft `docs/final_report.pdf`
(branch `rq/full-runs-laptop`, commit `06751ee`). No source code or results were changed while preparing this.

**Priority:** 🔴 fix or avoid before presenting · 🟠 be ready to explain · 🟢 housekeeping

## 1. Incomplete work

| # | Issue | Evidence | What to do |
|---|---|---|---|
| 🔴 1.1 | **Tuned XGBoost and CatBoost are not finished.** 20 cells in the report show `[pending]` (rq4 table, H4-xgb, H4-cat). | No `rq/full-runs-gpu` branch on GitHub at the last check; `results/rq/hypotheses.csv` status `pending`. | Say "pending" on slides. If the GPU results arrive: merge, `06_compare.py`, `08_build_report.py`, re-read the RQ4 paragraph and the summary. |
| 🔴 1.2 | **The report's Hardware bullet and RQ4 text describe the GPU runs as done** ("Tuned XGBoost and CatBoost ran on a GPU on a second machine… That machine reproduced the reference results exactly"). | `docs/report_text.md` Methods / Hardware and the RQ4 answer. Not true yet. | Don't say this aloud. Either reword the report to "are being run on…" or finish the runs. |
| 🟠 1.3 | **Label spot-check (200 records) not done; label map marked "needs review".** | `docs/PLAN.md` Phase 1. | Mention it as a limitation; don't claim the labels were verified. |
| 🟢 1.4 | Branch `rq/full-runs-laptop` (all results + draft report) **not pushed**; not merged into `research/main` / `master`. | `git status`. | `git push -u origin rq/full-runs-laptop` so teammates can open the report. |
| 🟢 1.5 | `docs/PLAN.md` status is out of date (says SHAP "not run yet", report "answers pending", RQ runs "pending"). | PLAN Phases 4–5. | Update the checkboxes after the GPU runs. |
| 🟢 1.6 | `docs/DECISIONS.md` "Open questions" still lists the exact `other` threshold and "fate of the 2,085 rows" as open, but both were settled (300, scaled per fold; timestamp IDs parsed and kept). | DECISIONS "Open questions". | Housekeeping only; consistent in code. |

## 2. Report statements that the data do not support (fix the text or avoid saying them)

| # | Statement in the draft report | What the data show | Suggested wording |
|---|---|---|---|
| 🔴 2.1 | RQ2: "The season-progress curve rises steadily with every added month and **has not flattened** by the end of the window." | Gains per added month shrink: Rabi +0.105, +0.074, +0.046, +0.045, **+0.024**; Kharif +0.084, +0.062, +0.086, +0.041, **+0.016**. | "The curve rises with every added month, with smaller gains at the end of the season." |
| 🔴 2.2 | RQ4: "Even so, maize and sugarcane **remain partly confused** in both seasons." | Kharif: 57 of 4,756 maize (1.2%) → sugarcane, 81 of 8,087 sugarcane (1.0%) → maize; Rabi 19/1,198 and 6/929. | "Maize and sugarcane are rarely confused (about 1–2% in each direction); maize's main errors in Kharif are with millet and sorghum." |
| 🟠 2.3 | RQ4 (Rabi): "spring maize greens up late in the season **while ratoon sugarcane is already established**." | Median Rabi sugarcane NDVI is **low** Feb–Apr (0.24, 0.24, 0.36) vs maize 0.80 in April. | "…while sugarcane is low in February–April (around harvest and regrowth)." |
| 🟠 2.4 | Summary / RQ4: "Tuned LightGBM beats tuned Random Forest clearly in Kharif" | True for **macro-F1** (+0.032), but kappa Δ +0.004, accuracy Δ +0.001, McNemar p 0.12. | Add "on macro-F1 (the smaller classes); overall accuracy is the same". |
| 🟠 2.5 | RQ1: "Radar adds more when the optical information is thin." | H1c (secondary, uncorrected): Kharif +0.013 [+0.002, +0.024] supported; **Rabi +0.008 [−0.007, +0.021] not**. | "…clearly in Kharif, not significantly in Rabi." |

## 3. Numbers that look inconsistent but are correct (be ready to explain)

| # | What looks odd | Explanation |
|---|---|---|
| 🟠 3.1 | Run tables say Rabi LightGBM fused **0.570**, hypothesis table uses **0.559**. | Fold mean vs pooled (Guide 11.8). |
| 🟠 3.2 | H3 Δ **0.075** vs bars 0.680 − 0.570 = **0.110**. | Pooled + classes merged for comparison (Coriander, Sunflower → `other` in both) → district pooled 0.606. |
| 🟠 3.3 | H3-province "+0.097 / +0.120" vs fold means 0.570 − 0.419 = 0.151 and 0.567 − 0.375 = 0.192. | Same reason; 7 (Rabi) / 6 (Kharif) classes merged for that comparison. |
| 🟠 3.4 | All Holm p = 0.005. | Floor of 1/2,000 × 9 tests = 0.0045. |
| 🟠 3.5 | Final per-class table lists Coriander with 17 points and Sunflower with 76 (they have 262 and 281). | Near the 300 threshold: modelled only in some folds; the table counts points in folds where the class was modelled. |
| 🟠 3.6 | Untuned RF has **higher** accuracy/kappa than untuned LightGBM in Kharif (κ 0.771 vs 0.756), yet lower macro-F1. | RF better on big classes, LightGBM better on small ones. |
| 🟠 3.7 | Inner tuning scores (~0.72) are higher than outer test scores (0.59). | Inner scores only rank configurations; reasons not verified. Never quote inner scores as performance. |
| 🟠 3.8 | SHAP radar share 17–21% but fusion gain only 3 points. | Correlated features share SHAP credit; removing radar costs little because optical substitutes. |
| 🟠 3.9 | District map numbers (Upper Dir 0.35 …) | Those are **accuracy** per district (fixed LightGBM), not macro-F1. |

## 4. Consistency checks that passed

- Report counts (136,764; 43,834; 92,930; 64/75 districts) match `labels.parquet`.
- Feature count 193 = 78 + 18 + 96 + 1 matches `data/processed/Kharif.parquet` (204 columns = 193 + 11 metadata).
- Reported fold means and kappas match `results/rq/runs/*/folds.csv`; Δ, CI, p, Holm match `results/rq/hypotheses.csv`.
- Primary hypothesis verdicts in the report match the decision rule.
- Model settings in the report match `src/crop/models.py` and the tuned `fold_params` in each `config.json`.
- Missing-month and single-date coverage claims match `results/feature_missing_*.csv` and the coverage table.
- Seeds: 42 everywhere; one label-map hash (`44e646a6c8d9`) across all research runs.

## 5. Unsupported claims to avoid in the talk

- "Our model works for any year / any province." → untested / province ~0.40.
- "We produced a crop map of Pakistan." → we did not.
- "SMOTE improved results." → within noise.
- "Radar is essential in the monsoon." → the monsoon gain equals the winter gain.
- "LightGBM is better than Random Forest." → only in Kharif, only on macro-F1.
- "XGBoost/CatBoost tuned results show…" → pending.
- "The labels are verified." → not audited.
- "SHAP proves sugarcane is green all season." → SHAP shows model use; the NDVI curves show the greenness.
- "Data augmentation was tried." → only oversampling/SMOTE were tried; augmentation is future work.
- Any inner-CV score as performance.

## 6. Weak points Sir may challenge (prepared answers in `VIVA_PREPARATION.md`)

Macro-F1 ≈ 0.59 (Q51) · single year (Q56) · label quality (Q61) · 25% tuning (Q63) · residual spatial
dependence (Q62) · single-date optimism (Q64) · no deep learning (Q28) · SMOTE failure (Q53) · H1b not
supported (Q54) · H4a only in Kharif (Q55) · novelty (Q58) · pending GPU runs (Q45).

## 7. Must-do list before tomorrow (in order)

1. 🔴 Decide how to handle the pending XGBoost/CatBoost runs: present as pending (recommended) or finish tonight.
2. 🔴 Fix or avoid statements 1.2, 2.1, 2.2 (and ideally 2.3–2.5) in the report; rebuild the PDF if you change the text (`uv run python scripts/08_build_report.py`).
3. 🟢 Push `rq/full-runs-laptop` so every member can open the report and figures.
4. Every member reads Guide Sections 10–11 (metrics, statistics) and their own section of `PRESENTATION_SCRIPT.md`.
5. One full timed run-through (target 19–20 min).
