"""Build docs/smote_experiment_report.pdf from the saved cross-validation results.

Every number in the tables and charts is read from results/cv/. The only typed-in numbers are the
random-duplication Random Forest arm, whose files live on branch experiment/rare-crop-oversampling
(values copied from its docs/DECISIONS.md entry). Needs Google Chrome for the HTML -> PDF step.
"""

import html
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
CV = ROOT / "results" / "cv"
BOOST = CV / "district_lightgbm_catboost_xgboost"
SQRT = CV / "district_lightgbm_xgboost_catboost_smote1500_sqrt"
NONE = CV / "district_lightgbm_xgboost_catboost_smote1500_none"
OUT = ROOT / "docs" / "smote_experiment_report.pdf"
SEASONS = ["Rabi", "Kharif"]
RARE_BELOW = 2500  # held-out points; "rare" = classes smaller than this, excluding `other`
# Random Forest + random duplication of onion (Rabi) / millet (Kharif): branch experiment/rare-crop-oversampling
RF_DUP = {"Rabi": (0.555, 0.680, 0.803), "Kharif": (0.532, 0.770, 0.818)}

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

# (label, directory, model, colour). Colour = approach family.
ARMS = {
    "rf": ("Random Forest, weighted", CV, "rf", BLUE),
    "dup": ("Random Forest + duplicated onion/millet", None, None, BLUE),
    "xgb": ("XGBoost, weighted", BOOST, "xgboost", ORANGE),
    "lgb": ("LightGBM, weighted", BOOST, "lightgbm", ORANGE),
    "xgb_s": ("XGBoost + SMOTE (sqrt weights)", SQRT, "xgboost", AQUA),
    "lgb_s": ("LightGBM + SMOTE (sqrt weights)", SQRT, "lightgbm", AQUA),
    "lgb_n": ("LightGBM + SMOTE (no weights)", NONE, "lightgbm", AQUA),
}


def summary(directory: Path, season: str, model: str) -> tuple[float, float, float, float]:
    s = pd.read_csv(directory / f"{season}_summary.csv", header=[0, 1], index_col=[0, 1])
    row = s.loc[("district", model)]
    return (
        row[("macro_f1", "mean")],
        row[("macro_f1", "std")],
        row[("kappa", "mean")],
        row[("accuracy", "mean")],
    )


def confusion(directory: Path, season: str, model: str) -> pd.DataFrame:
    return pd.read_csv(directory / f"{season}_confusion_district_{model}.csv", index_col=0)


def class_table(directory: Path, season: str, model: str) -> pd.DataFrame:
    cm = confusion(directory, season, model)
    tp, sup, pred = np.diag(cm.values), cm.sum(axis=1).values, cm.sum(axis=0).values
    p, r = tp / np.maximum(pred, 1), tp / np.maximum(sup, 1)
    f = 2 * p * r / np.maximum(p + r, 1e-9)
    return pd.DataFrame({"support": sup, "precision": p, "recall": r, "f1": f}, index=cm.index)


def rare_means(directory: Path, season: str, model: str) -> tuple[float, float]:
    t = class_table(directory, season, model)
    t = t[(t.support < RARE_BELOW) & (t.index != "other")]
    return t.precision.mean(), t.recall.mean()


def fold_gain(season: str, model: str) -> np.ndarray:
    a = pd.read_csv(BOOST / f"{season}_folds.csv").query("model == @model").macro_f1.to_numpy()
    b = pd.read_csv(SQRT / f"{season}_folds.csv").query("model == @model").macro_f1.to_numpy()
    return b - a


# ---------- charts (inline SVG, static) ----------
def svg_text(x, y, s, size=11, fill=INK, anchor="start", weight="400"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
        f'font-weight="{weight}">{html.escape(s)}</text>'
    )


def macro_f1_chart() -> str:
    keys = ["rf", "dup", "xgb", "lgb", "xgb_s", "lgb_s"]
    w, lab, plot_w, row, top = 700, 235, 380, 24, 34
    panels = []
    for i, season in enumerate(SEASONS):
        y0 = i * (top + row * len(keys) + 18)
        parts = [svg_text(0, y0 + 14, season, 13, INK, weight="600")]
        for j, k in enumerate(keys):
            label, d, m, color = ARMS[k]
            v = RF_DUP[season][0] if k == "dup" else summary(d, season, m)[0]
            y = y0 + top + j * row
            bar = v / 0.62 * plot_w
            parts.append(svg_text(lab - 8, y + 12, label, 11, INK, "end"))
            parts.append(f'<rect x="{lab}" y="{y}" width="{bar:.1f}" height="15" rx="3" fill="{color}"/>')
            parts.append(svg_text(lab + bar + 6, y + 12, f"{v:.3f}", 11, INK))
        parts.append(
            f'<line x1="{lab}" y1="{y0 + top - 4}" x2="{lab}" y2="{y0 + top + row * len(keys) - 4}" stroke="{MUTED}"/>'
        )
        panels.append("".join(parts))
    h = 2 * (top + row * len(keys) + 18)
    legend = "".join(
        f'<rect x="{lab + 175 * n}" y="{h - 14}" width="12" height="12" rx="2" fill="{c}"/>'
        + svg_text(lab + 175 * n + 18, h - 4, t, 11, MUTED)
        for n, (t, c) in enumerate(
            [("Random Forest", BLUE), ("Weighted boosting", ORANGE), ("Boosting + SMOTE", AQUA)]
        )
    )
    return f'<svg viewBox="0 0 {w} {h + 6}" width="100%" font-family="Helvetica, Arial, sans-serif">{"".join(panels)}{legend}</svg>'


def per_class_chart() -> str:
    w, lab, plot_w, row = 700, 120, 230, 17
    cols = []
    for ci, season in enumerate(SEASONS):
        a = class_table(BOOST, season, "lightgbm")
        b = class_table(SQRT, season, "lightgbm")
        d = (b.f1 - a.f1)[(a.support < RARE_BELOW) & (a.index != "other")]
        sup = a.support[d.index]
        order = sup.sort_values().index
        x0 = ci * 350
        mid = x0 + lab + plot_w / 2
        scale = (plot_w / 2 - 28) / 0.08
        parts = [svg_text(x0, 14, f"{season}  (rarest at top)", 13, INK, weight="600")]
        for j, c in enumerate(order):
            y = 30 + j * row
            v = float(d[c])
            length = abs(v) * scale
            x = mid if v >= 0 else mid - length
            color = BLUE if v >= 0 else ORANGE
            parts.append(svg_text(x0 + lab - 6, y + 11, f"{c} ({int(sup[c])})", 10, INK, "end"))
            parts.append(
                f'<rect x="{x:.1f}" y="{y}" width="{max(length, 1):.1f}" height="12" rx="2" fill="{color}"/>'
            )
            lx = mid + length + 4 if v >= 0 else mid - length - 4
            parts.append(svg_text(lx, y + 10, f"{v:+.3f}", 9.5, MUTED, "start" if v >= 0 else "end"))
        n = len(order)
        parts.append(f'<line x1="{mid}" y1="26" x2="{mid}" y2="{30 + n * row}" stroke="{MUTED}"/>')
        cols.append("".join(parts))
    n_max = max(((class_table(BOOST, s, "lightgbm").support < RARE_BELOW).sum() for s in SEASONS))
    h = 36 + n_max * row + 22
    legend = (
        f'<rect x="120" y="{h - 16}" width="12" height="12" rx="2" fill="{BLUE}"/>'
        + svg_text(138, h - 6, "SMOTE better", 11, MUTED)
        + f'<rect x="250" y="{h - 16}" width="12" height="12" rx="2" fill="{ORANGE}"/>'
        + svg_text(268, h - 6, "SMOTE worse", 11, MUTED)
    )
    return f'<svg viewBox="0 0 {w} {h}" width="100%" font-family="Helvetica, Arial, sans-serif">{"".join(cols)}{legend}</svg>'


# ---------- tables ----------
def results_table(season: str) -> str:
    rows = []
    for k, (label, d, m, _c) in ARMS.items():
        if k == "dup":
            f1, kap, acc = RF_DUP[season]
            cells = [f"{f1:.3f}", "-", f"{kap:.3f}", f"{acc:.3f}", "n/a", "n/a"]
        else:
            f1, sd, kap, acc = summary(d, season, m)
            p, r = rare_means(d, season, m)
            cells = [f"{f1:.3f}", f"{sd:.3f}", f"{kap:.3f}", f"{acc:.3f}", f"{p:.2f}", f"{r:.2f}"]
        hi = ' class="hi"' if k == "lgb_s" else ""
        rows.append(f"<tr{hi}><td>{label}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    head = "<tr><th>Configuration</th><th>Macro-F1</th><th>± std</th><th>Kappa</th><th>Accuracy</th><th>Rare precision</th><th>Rare recall</th></tr>"
    return f"<table>{head}{''.join(rows)}</table>"


def key_class_table() -> str:
    picks = [
        ("Rabi", "Chickpea"),
        ("Rabi", "Berseem"),
        ("Rabi", "Onion"),
        ("Rabi", "Sunflower"),
        ("Rabi", "Coriander"),
        ("Kharif", "Groundnut"),
        ("Kharif", "Sesame"),
        ("Kharif", "Millet"),
        ("Kharif", "Chillies"),
    ]
    rows = []
    for season, cls in picks:
        a, b = class_table(BOOST, season, "lightgbm").loc[cls], class_table(SQRT, season, "lightgbm").loc[cls]
        rows.append(
            f"<tr><td>{season}</td><td>{cls}</td><td>{int(a.support)}</td>"
            f"<td>{a.f1:.3f}</td><td>{b.f1:.3f}</td><td>{b.f1 - a.f1:+.3f}</td>"
            f"<td>{a.precision:.2f} → {b.precision:.2f}</td><td>{a.recall:.2f} → {b.recall:.2f}</td></tr>"
        )
    head = "<tr><th>Season</th><th>Class</th><th>Held-out points</th><th>F1 weighted</th><th>F1 SMOTE</th><th>Change</th><th>Precision</th><th>Recall</th></tr>"
    return f"<table>{head}{''.join(rows)}</table>"


def page() -> str:
    g = {s: fold_gain(s, "lightgbm") for s in SEASONS}
    gx = {s: fold_gain(s, "xgboost") for s in SEASONS}
    rf_rand = {s: summary(CV, s, "rf") for s in SEASONS}  # district numbers; random read below
    rand = {
        s: pd.read_csv(CV / f"{s}_summary.csv", header=[0, 1], index_col=[0, 1]).loc[("random", "rf")][
            ("macro_f1", "mean")
        ]
        for s in SEASONS
    }
    gaps = {s: rand[s] - rf_rand[s][0] for s in SEASONS}
    pos = lambda arr: f"{int((arr > 0).sum())} of {len(arr)}"  # noqa: E731
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 16mm 15mm; }}
body {{ font-family: Helvetica, Arial, sans-serif; color:{INK}; font-size: 10.5pt; line-height: 1.42; }}
h1 {{ font-size: 21pt; margin: 4px 0 4px; }} h2 {{ font-size: 13.5pt; margin: 20px 0 6px; border-bottom: 1px solid {GRID}; padding-bottom: 3px; }}
h3 {{ font-size: 11pt; margin: 12px 0 3px; }}
.kicker {{ color:{MUTED}; font-size: 8.5pt; letter-spacing: .08em; }} .sub {{ color:{MUTED}; margin: 0 0 10px; }}
.box {{ background:#f3f7fd; border-left: 4px solid {BLUE}; padding: 8px 12px; margin: 10px 0; }}
.warn {{ background:#fff6ee; border-left: 4px solid {ORANGE}; padding: 8px 12px; margin: 10px 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: 9pt; margin: 6px 0 4px; }}
th, td {{ text-align: right; padding: 3px 6px; border-bottom: 1px solid {GRID}; }} th:first-child, td:first-child {{ text-align:left; }}
th {{ color:{MUTED}; font-weight: 600; }} tr.hi td {{ background:#eefaf6; font-weight: 600; }}
.note {{ color:{MUTED}; font-size: 9pt; }} ul, ol {{ margin: 4px 0 4px 18px; padding: 0; }} li {{ margin: 3px 0; }}
svg, table, .box, .warn {{ break-inside: avoid; }} h2, h3 {{ break-after: avoid; }} svg {{ margin: 6px 0; }}
</style></head><body>
<div class="kicker">PAKISTAN / CROP CLASSIFICATION · EXPERIMENT REPORT</div>
<h1>SMOTE oversampling with gradient boosting</h1>
<p class="sub">Branch experiment/smote-boosting · district-grouped 5-fold CV · Rabi 43,834 and Kharif 92,930 points · 21 December 2026</p>

<div class="box"><b>In one paragraph.</b> We added synthetic examples of rare crops (SMOTE) to the training data of the gradient
boosters, inside every cross-validation fold. It was the best configuration we have run: LightGBM reached macro-F1
{summary(SQRT, "Rabi", "lightgbm")[0]:.3f} in Rabi and {summary(SQRT, "Kharif", "lightgbm")[0]:.3f} in Kharif, against
{summary(BOOST, "Rabi", "lightgbm")[0]:.3f} and {summary(BOOST, "Kharif", "lightgbm")[0]:.3f} for the weighted booster. It also eased the
over-calling of rare crops a little (rare-class precision up, recall about level). But the gain is small, and it did <b>not</b> reach
the very rarest crops, which is where we hoped it would help.</div>

<h2>1. What we did</h2>
<ul>
<li><b>Starting point.</b> The boosters trained with inverse-frequency sample weights. They found more rare-crop points than Random Forest, but precision fell: many common-crop points were labelled rare.</li>
<li><b>SMOTE step.</b> In each training fold, after the usual merge of tiny classes into <i>other</i>, every class with fewer than 1,500 rows was raised to 1,500 rows. Each synthetic row is a random blend between a real row and one of its 5 nearest neighbours of the same class.</li>
<li><b>Kept fair.</b> (1) SMOTE sees the training rows of one fold only; held-out districts are never touched. (2) The <i>other</i> class is not oversampled, because blending unrelated crops makes meaningless points. (3) SMOTE cannot handle missing months, so neighbours are found on median-filled, standardised copies fitted on the training rows only; each synthetic row then gets the missing-month pattern of a real row of its class, so a tree cannot spot fakes by "no gaps". (4) Same folds, same 193 features and same booster settings as the earlier comparison.</li>
<li><b>Weights.</b> Oversampling and full inverse-frequency weights would correct the imbalance twice, so we tried softer weights (square root of the inverse frequency, <i>sqrt</i>) and no weights.</li>
<li><b>Code.</b> <code>crop.oversampling.smote_rows</code>, options <code>--smote-target</code> and <code>--weighting</code> in <code>scripts/05_train_cv.py</code>, 4 unit tests. Results in <code>results/cv/district_lightgbm_xgboost_catboost_smote1500_*</code>.</li>
</ul>

<h2>2. Results against the other experiments</h2>
<p>District-grouped CV, mean of 5 folds. "Rare" means classes with fewer than {RARE_BELOW:,} held-out points, excluding <i>other</i> (15 classes in Rabi, 10 in Kharif); rare precision and recall are the average over those classes from the pooled confusion matrix.</p>
{macro_f1_chart()}
<h3>Rabi</h3>{results_table("Rabi")}
<h3>Kharif</h3>{results_table("Kharif")}
<p class="note">CatBoost was run too and is worse than the other two boosters with or without SMOTE (Rabi 0.534, Kharif 0.499 with SMOTE + sqrt); it is left out of the charts. "RF + duplicated" is the earlier experiment on branch experiment/rare-crop-oversampling (one crop per season duplicated, rare precision/recall not recorded there).</p>

<h2>3. Is the gain real?</h2>
<p>Fold-to-fold spread is about 0.03 macro-F1, which is larger than the gain, so the means alone prove nothing. The better test is paired: on the same fold, does SMOTE beat the weighted booster?
For LightGBM + SMOTE (sqrt) the answer was yes in <b>{pos(g["Rabi"])}</b> Rabi folds (mean +{g["Rabi"].mean():.3f}) and <b>{pos(g["Kharif"])}</b> Kharif folds (mean +{g["Kharif"].mean():.3f}); for XGBoost {pos(gx["Rabi"])} and {pos(gx["Kharif"])} (mean +{gx["Rabi"].mean():.3f} and +{gx["Kharif"].mean():.3f}).
So the improvement is small but consistent, not a fluke of one fold. With only 5 folds we cannot put a proper confidence interval on it. Without any weights the Kharif result is not consistent (LightGBM mean {pd.read_csv(NONE / "Kharif_folds.csv").query("model=='lightgbm'").macro_f1.mean() - pd.read_csv(BOOST / "Kharif_folds.csv").query("model=='lightgbm'").macro_f1.mean():+.3f}), so softer weights are the better setting.</p>

<h2>4. Where the gain came from</h2>
<p>Change in per-class F1 for LightGBM, SMOTE (sqrt) minus weighted, for all non-<i>other</i> classes below {RARE_BELOW:,} held-out points. Held-out size in brackets.</p>
{per_class_chart()}
{key_class_table()}
<div class="warn"><b>Main finding.</b> The gains are in classes that already had a few hundred to a thousand points (Chickpea, Berseem, Groundnut, Sesame). The rarest ones did not move: Coriander stays at 0, Chillies and Millet are unchanged, and Sunflower got slightly worse. SMOTE helped crops that the model could already half-learn; it did not rescue the ones it cannot learn.</div>

<h2>5. Why it did not improve more</h2>
<p>These are our explanations. The first three are supported by the saved results; the rest are plausible but <b>not tested yet</b>.</p>
<ol>
<li><b>The main problem is district shift, not too few examples. (Supported.)</b> For plain Random Forest, random CV gives macro-F1 {rand["Rabi"]:.3f} (Rabi) and {rand["Kharif"]:.3f} (Kharif), against {rf_rand["Rabi"][0]:.3f} and {rf_rand["Kharif"][0]:.3f} under district CV, a gap of {gaps["Rabi"]:.2f} and {gaps["Kharif"]:.2f}. A crop looks different in a district the model has not seen. SMOTE only creates points between existing training points, so it adds no information about how the crop looks elsewhere. Extra copies of known districts cannot fix a new-district error.</li>
<li><b>Some of the rare crops look like other crops. (Supported.)</b> From the pooled confusion matrices: Millet is predicted as Maize 26% of the time and as Sorghum 15%, versus 21% correct; Chillies are called Cotton 54% of the time; Coriander goes to mustard (29%) and Berseem (24%). When the signal itself is similar, more examples of the rare class just move the boundary, and precision drops if it moves too far.</li>
<li><b>Weights already did most of the correcting. (Supported.)</b> The weighted boosters already raised rare-class recall; what SMOTE added was a gentler, more precise version of the same effect, which is why precision improved while recall stayed roughly flat.</li>
<li><b>One target for every class. (Not tested.)</b> Raising everything to 1,500 inflates a class with about 200 training points seven-fold, so synthetic rows outnumber real ones and the booster mostly learns the few real points it started with.</li>
<li><b>Neighbours in 193 correlated features are weak. (Not tested.)</b> Distances in a space with many overlapping monthly bands and season statistics, filled with medians where months are missing, are not very meaningful, so some blends may fall near other crops.</li>
<li><b>Few districts per rare crop. (Not tested.)</b> If a crop is surveyed in only a handful of districts, synthetic points copy a very narrow range of conditions.</li>
<li><b>No tuning. (Not tested.)</b> Booster settings (60 rounds, depth 5) were fixed from the first comparison; with more synthetic rows these may over- or under-fit.</li>
</ol>

<h2>6. Next steps</h2>
<p>Ordered by expected return for the effort. None of these needs new satellite data.</p>
<ol>
<li><b>Class-wise decision thresholds, fitted inside the fold.</b> Rescale each class's predicted probability by a factor chosen on an inner validation split (split by district) to maximise macro-F1. This targets the precision/recall trade-off directly, which weights and SMOTE only move indirectly. Add probability calibration (isotonic or temperature scaling) first so the thresholds mean something.</li>
<li><b>Per-district normalisation of features.</b> Standardise each feature using the district's own feature statistics (features only, no labels). This attacks the district shift of point 1 above, the biggest reason for the gap.</li>
<li><b>Features that carry over between districts.</b> Phenology (green-up month, peak month, season length, month of maximum NDVI), red-edge indices, and radar/optical ratios; they depend less on the calendar than raw monthly values.</li>
<li><b>Two-stage model.</b> First separate broad groups (cereals, cash crops, orchards, non-crop), then separate crops inside each group. Millet vs Maize/Sorghum and Chillies vs Cotton would each get a model built for that decision.</li>
<li><b>SMOTE variants as a short ablation.</b> Targets of 800 and 3,000 instead of 1,500; a cap on how many times a class may be multiplied (for example 3x); BorderlineSMOTE, which builds points near the class boundary; SMOTE only for classes with at least 200 training points, where it helped.</li>
<li><b>Booster tuning with a district-grouped inner split.</b> Shallower trees, larger minimum leaf size, stronger regularisation, early stopping.</li>
<li><b>Soft-vote ensemble</b> of LightGBM, XGBoost and Random Forest, which usually improves precision at no cost in recall.</li>
<li><b>Merge crops that cannot be separated.</b> Decide inside the fold and log it in DECISIONS.md.</li>
<li><b>Better evidence.</b> Repeat the district split with several seeds and report bootstrap intervals, since rare classes have only tens of held-out points per fold.</li>
</ol>

<h2>7. Limits of this experiment</h2>
<ul>
<li>One SMOTE target (1,500) and one set of booster settings; the result may differ with other values.</li>
<li>Five district folds; per-class numbers for classes with under 100 held-out points (Coriander, Sunflower, Chillies) are noisy.</li>
<li>Rare precision and recall are averages of per-class values from pooled predictions, not an official metric. The headline metrics remain macro-F1 and Cohen's kappa under district CV.</li>
<li>All results use 193 features for the fused season series; nothing here changes the answers to the research questions on fusion or single-date images.</li>
<li>Macro-F1 above 0.60 under district CV would still be a reason to check for leakage first; these values are well below that.</li>
</ul>
</body></html>"""


def main() -> None:
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise SystemExit("Google Chrome or Chromium is needed to print the PDF")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "report.html"
        src.write_text(page(), encoding="utf-8")
        subprocess.run(
            [
                chrome,
                "--headless",
                "--no-sandbox",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={OUT}",
                src.as_uri(),
            ],
            check=True,
            capture_output=True,
        )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
