"""Build docs/final_report.pdf and docs/final_report.docx from saved results only (never trains anything).

Reads results/rq/runs/*, results/rq/hypotheses.csv (scripts/06_compare.py),
results/rq/shap/* (scripts/07_shap.py) and the processed tables (for crop profiles).
Writes tables to results/report/tables/, figures to results/report/figures/, then the PDF via headless Chrome
and the Word version via python-docx.

The written discussion lives in docs/report_text.md. Numbers in it are placeholders filled from the results:
  {{H1a.Kharif.delta}} {{H1a.Kharif.ci}} {{H1a.Kharif.p}} {{H1a.Kharif.p_holm}} {{H1a.Kharif.verdict}}
  {{H1b.both.delta}} ... (hypothesis id . season . field, from hypotheses.csv)
  {{run.Kharif_lightgbm_fused_series_district.f1}} / .f1_sd / .kappa / .acc   (fold mean / std)
  {{class.Kharif_lightgbm_fused_series_district.Maize}}                       (pooled F1 of a class)
  {{hit.<run>.Millet}} {{n.<run>.Millet}} {{prec.<run>.Millet}} {{cm.<run>.<true>.<pred>}}  (pooled)
Layout blocks (each on its own line):
  {{figure:name|caption|width %}}  {{table:name|caption}}  {{authors:text}}  {{pagebreak}}
Figures and tables are numbered in order; {{ref:figure:name}} / {{ref:table:name}} refer to them.
A placeholder whose result does not exist yet renders as "[pending]", so the report can be built at any time.
"""

import argparse
import base64
import calendar
import html
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crop.config import PROCESSED, ROOT  # noqa: E402
from crop.gee_features import month_windows  # noqa: E402
from crop.report_docx import write_docx  # noqa: E402
from crop.runs import RQ_RESULTS  # noqa: E402

SEASONS = ["Rabi", "Kharif"]
RUNS = RQ_RESULTS / "runs"
OUT = ROOT / "results" / "report"
FIG, TAB = OUT / "figures", OUT / "tables"
TEXT = ROOT / "docs" / "report_text.md"
PDF = ROOT / "docs" / "final_report.pdf"
DOCX = ROOT / "docs" / "final_report.docx"

# Validated default palette (dataviz skill, light surface). Colour follows the entity, never its rank.
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
SENSOR_COLOR = {"fused": "#257de0", "s2": "#f47230", "s1": "#00b894"}
SENSOR_NAME = {"fused": "Radar + optical", "s2": "Optical only", "s1": "Radar only"}
MODEL_COLOR = {"rf": "#257de0", "lightgbm": "#f47230", "xgboost": "#00b894", "catboost": "#f2a600"}
MODEL_NAME = {"rf": "Random Forest", "lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost"}
CROP_COLOR = {"Maize": "#257de0", "Sugarcane": "#f47230"}
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
PENDING = "[pending]"
CLASS_NAME = {"builtup": "Built-up", "Rapeseed mustard": "Rapeseed/mustard"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "figure.dpi": 150,
    }
)


# ---------------------------------------------------------------- reading results


def nice(name: str) -> str:
    """Class name as shown in the report."""
    return CLASS_NAME.get(name, name[:1].upper() + name[1:])


def run_id(season, model, sensors="fused", temporal="series", scheme="district") -> str:
    return f"{season}_{model}_{sensors}_{temporal}_{scheme}"


def exists(rid: str) -> bool:
    return (RUNS / rid / "folds.csv").exists()


def summary(rid: str) -> dict | None:
    if not exists(rid):
        return None
    folds = pd.read_csv(RUNS / rid / "folds.csv")
    return {
        "f1": folds.macro_f1.mean(),
        "f1_sd": folds.macro_f1.std(),
        "kappa": folds.kappa.mean(),
        "kappa_sd": folds.kappa.std(),
        "acc": folds.accuracy.mean(),
        "fit_s": folds.fit_seconds.mean() if "fit_seconds" in folds else np.nan,
    }


def pooled_class_f1(rid: str) -> pd.Series | None:
    """F1 per class from the pooled confusion matrix (rows = truth)."""
    if not exists(rid):
        return None
    m = pd.read_csv(RUNS / rid / "confusion.csv", index_col=0)
    diag = np.diag(m.to_numpy())
    f1 = 2 * diag / (m.sum(axis=1).to_numpy() + m.sum(axis=0).to_numpy())
    return pd.Series(f1, index=m.index)


def support(rid: str) -> pd.Series | None:
    if not exists(rid):
        return None
    return pd.read_csv(RUNS / rid / "confusion.csv", index_col=0).sum(axis=1)


def hypotheses() -> pd.DataFrame:
    path = RUNS.parent / "hypotheses.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["hypothesis", "season", "status"])


# ---------------------------------------------------------------- placeholders


def placeholder_values() -> dict[str, str]:
    values: dict[str, str] = {}
    for r in hypotheses().itertuples():
        if r.status != "done":
            continue
        key = f"{r.hypothesis}.{r.season}"
        values[f"{key}.delta"] = f"{r.macro_f1_delta:+.3f}"
        values[f"{key}.size"] = f"{abs(r.macro_f1_delta):.3f}"
        values[f"{key}.ci"] = f"[{r.macro_f1_ci_low:+.3f}, {r.macro_f1_ci_high:+.3f}]"
        values[f"{key}.p"] = fmt_p(r.macro_f1_p)
        values[f"{key}.p_holm"] = fmt_p(r.p_holm) if pd.notna(r.p_holm) else "n/a"
        values[f"{key}.verdict"] = r.verdict
        if hasattr(r, "kappa_delta") and pd.notna(r.kappa_delta):
            values[f"{key}.kappa_delta"] = f"{r.kappa_delta:+.3f}"
    for folder in RUNS.glob("*/"):
        s = summary(folder.name)
        if s:
            for field in ("f1", "f1_sd", "kappa", "acc"):
                values[f"run.{folder.name}.{field}"] = f"{s[field]:.3f}"
            values[f"run.{folder.name}.fit_s"] = f"{s['fit_s']:.0f}"
            for name, f1 in pooled_class_f1(folder.name).items():
                values[f"class.{folder.name}.{name}"] = f"{f1:.2f}"
            m = pd.read_csv(RUNS / folder.name / "confusion.csv", index_col=0)
            for true in m.index:
                values[f"n.{folder.name}.{true}"] = f"{m.loc[true].sum():,}"
                values[f"hit.{folder.name}.{true}"] = f"{m.loc[true, true]:,}"
                values[f"prec.{folder.name}.{true}"] = f"{m.loc[true, true] / max(m[true].sum(), 1):.0%}"
                for pred in m.columns:
                    values[f"cm.{folder.name}.{true}.{pred}"] = f"{m.loc[true, pred]:,}"
    return values


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def fill(text: str, values: dict[str, str]) -> str:
    """Fill {{key}} placeholders; layout blocks and references are left for parse_blocks."""

    def value(m: re.Match) -> str:
        key = m.group(1)
        if key == "pagebreak" or key.startswith(("figure:", "table:", "ref:", "authors:")):
            return m.group(0)
        return values.get(key, PENDING)

    return re.sub(r"\{\{\s*([^}]+?)\s*\}\}", value, text)


def parse_blocks(text: str) -> list[dict]:
    """Report text -> blocks shared by the PDF and Word writers; numbers figures and tables in order."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    labels: dict[str, str] = {}
    for kind in ("figure", "table"):
        for i, name in enumerate(re.findall(r"\{\{" + kind + r":([\w.-]+)", text), 1):
            labels[f"{kind}:{name}"] = f"{kind.capitalize()} {i}"
    # A reference to a missing figure or table is a mistake in the text, so it fails with a KeyError.
    text = re.sub(r"\{\{ref:([\w:.-]+)\}\}", lambda m: labels[m.group(1)], text)
    blocks = []
    for raw in re.split(r"\n\s*\n", text.strip()):
        block = raw.strip()
        special = re.fullmatch(r"\{\{(\w+)(?::(.*))?\}\}", block, flags=re.S)
        if not block:
            continue
        if special and special.group(1) in ("figure", "table"):
            kind, parts = special.group(1), special.group(2).split("|")
            name, caption = parts[0], parts[1]
            entry = {"kind": kind, "caption": caption, "label": labels[f"{kind}:{name}"]}
            path = FIG / f"{name}.png" if kind == "figure" else TAB / f"{name}.csv"
            if not path.exists():
                blocks.append({"kind": "text", "text": f"{entry['label']} ({name}): {PENDING}"})
                continue
            if kind == "figure":
                entry |= {"path": path, "width": int(parts[2]) if len(parts) > 2 else 100}
            else:
                entry["frame"] = pd.read_csv(path, dtype=str).fillna("")
            blocks.append(entry)
        elif special:
            blocks.append({"kind": special.group(1), "text": special.group(2) or ""})
        elif heading := re.match(r"(#+) ", block):
            level = len(heading.group(1)) - 1
            kind = "heading" if level else "title"
            blocks.append({"kind": kind, "level": level, "text": block[level + 2 :]})
        elif all(line.startswith("- ") for line in block.splitlines()):
            blocks.append({"kind": "bullets", "items": [line[2:] for line in block.splitlines()]})
        else:
            blocks.append({"kind": "text", "text": " ".join(block.splitlines())})
    return blocks


def inline_html(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    text = re.sub(r"(https://[^\s)]+)", r"<a href='\1'>\1</a>", text)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", text)


def blocks_to_html(blocks: list[dict]) -> str:
    out = []
    for b in blocks:
        kind = b["kind"]
        if kind in ("figure", "table"):
            caption = f"<b>{b['label']}.</b> {inline_html(b['caption'])}"
        if kind == "figure":
            data = base64.b64encode(b["path"].read_bytes()).decode()
            image = f"<img style='width:{b['width']}%' src='data:image/png;base64,{data}'/>"
            out.append(f"<figure>{image}<figcaption>{caption}</figcaption></figure>")
        elif kind == "table":
            long = " class='long'" if len(b["frame"]) > 30 else ""
            out.append(f"<table{long}><caption>{caption}</caption>{table_html(b['frame'])}</table>")
        elif kind == "title":
            out.append(f"<h1>{inline_html(b['text'])}</h1>")
        elif kind == "heading":
            out.append(f"<h{b['level'] + 1}>{inline_html(b['text'])}</h{b['level'] + 1}>")
        elif kind == "bullets":
            out.append("<ul>" + "".join(f"<li>{inline_html(i)}</li>" for i in b["items"]) + "</ul>")
        elif kind == "pagebreak":
            out.append("<div class='break'></div>")
        else:
            css = " class='authors'" if kind == "authors" else ""
            out.append(f"<p{css}>{inline_html(b['text'])}</p>")
    return "\n".join(out)


def table_html(table: pd.DataFrame) -> str:
    def cell(value: str) -> str:
        css = " class='short'" if len(value) <= 22 else ""
        return f"<td{css}>{html.escape(value)}</td>"

    head = "".join(f"<th>{html.escape(c)}</th>" for c in table.columns)
    rows = "".join("<tr>" + "".join(cell(v) for v in row) + "</tr>" for row in table.to_numpy())
    return f"<thead><tr>{head}</tr></thead><tbody>{rows}</tbody>"


# ---------------------------------------------------------------- tables


def fmt(s: dict | None, key: str) -> str:
    if s is None:
        return PENDING
    return f"{s[key]:.3f} ± {s[key + '_sd']:.3f}" if key + "_sd" in s else f"{s[key]:.3f}"


def hypothesis_table() -> None:
    h = hypotheses()
    if h.empty or "macro_f1_delta" not in h:
        return
    done = h[h.status == "done"].copy()
    rows = []
    for r in done.itertuples():
        rows.append(
            {
                "Hypothesis": r.hypothesis,
                "Season": r.season,
                "Primary": "yes" if r.primary else "",
                "Comparison": r.description,
                "Δ macro-F1": f"{r.macro_f1_delta:+.3f}",
                "95% CI (districts)": f"[{r.macro_f1_ci_low:+.3f}, {r.macro_f1_ci_high:+.3f}]",
                "p": fmt_p(r.macro_f1_p),
                "p (Holm)": fmt_p(r.p_holm) if pd.notna(r.p_holm) else "",
                "Verdict": r.verdict,
            }
        )
    pending = h[h.status != "done"]
    for r in pending.itertuples():
        rows.append(
            {
                "Hypothesis": r.hypothesis,
                "Season": r.season,
                "Comparison": r.description,
                "Verdict": "pending",
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(TAB / "hypotheses_all.csv", index=False)
    comparison = {
        "H1a": ("RQ1", "Radar + optical vs optical only"),
        "H1b": ("RQ1", "Fusion gain, Kharif vs Rabi"),
        "H2": ("RQ2", "Full season vs single image"),
        "H3": ("RQ3", "Random vs district validation"),
        "H4a": ("RQ4", "LightGBM vs Random Forest, tuned"),
    }
    primary = frame[frame.Primary == "yes"].sort_values("Hypothesis", kind="stable")
    pd.DataFrame(
        {
            "RQ": primary.Hypothesis.map(lambda h: comparison[h][0]),
            "Comparison": primary.Hypothesis.map(lambda h: comparison[h][1]),
            "Season": primary.Season.replace("both", "Both"),
            "Δ macro-F1": primary["Δ macro-F1"],
            "95% CI": primary["95% CI (districts)"],
            "p (Holm)": primary["p (Holm)"],
            "Result": primary.Verdict.map(nice),
        }
    ).to_csv(TAB / "hypotheses_primary.csv", index=False)
    models = {"H4a": "LightGBM", "H4-xgb": "XGBoost", "H4-cat": "CatBoost"}
    out = []
    for season in SEASONS:
        for hid, name in models.items():
            r = done[(done.hypothesis == hid) & (done.season == season)]
            if len(r):
                r = r.iloc[0]
                out.append(
                    {
                        "Season": season,
                        "Model": name,
                        "Δ macro-F1": f"{r.macro_f1_delta:+.3f}",
                        "95% CI": f"[{r.macro_f1_ci_low:+.3f}, {r.macro_f1_ci_high:+.3f}]",
                        "Δ accuracy": f"{r.accuracy_delta:+.3f}",
                        "Result": nice(r.verdict),
                    }
                )
    pd.DataFrame(out).to_csv(TAB / "rq4_tests.csv", index=False)


def data_tables() -> None:
    rows = []
    for season, window, dates in (
        ("Rabi (winter)", "Nov 2022 – Apr 2023", "Mar 2023"),
        ("Kharif (monsoon)", "May – Oct 2023", "Aug – Sep 2023"),
    ):
        table = pd.read_parquet(PROCESSED / f"{season.split()[0]}.parquet", columns=["district"])
        rows.append(
            {
                "Season": season,
                "Satellite window": window,
                "Survey dates": dates,
                "Points": f"{len(table):,}",
                "Districts": table.district.nunique(),
            }
        )
    pd.DataFrame(rows).to_csv(TAB / "dataset.csv", index=False)
    groups = [
        ("Monthly optical values", "13 bands and indices × 6 months", 78),
        ("Monthly radar values", "3 bands × 6 months", 18),
        ("Season statistics", "16 bands × 6 (min, max, mean, SD, amplitude, slope)", 96),
        ("Local variation", "Spread of NDVI within the 20 m circle", 1),
    ]
    pd.DataFrame(groups, columns=["Group", "Content", "Features"]).to_csv(TAB / "features.csv", index=False)


def all_runs_table() -> None:
    sensors = {"fused": "Radar + optical", "s2": "Optical", "s1": "Radar"}
    windows = {"series": "Full season", "month": "Survey month", "single": "Single image"}
    rows = []
    for r in pd.read_csv(RQ_RESULTS / "matrix.csv").itertuples():
        model = r.model + ("-tuned" if r.tuned else "")
        row = {
            "Model": MODEL_NAME[r.model] + (" (tuned)" if r.tuned else ""),
            "Sensors": sensors[r.sensors],
            "Window": windows.get(r.temporal, f"First {r.temporal[-1]} mo."),
            "Folds": r.scheme.capitalize(),
        }
        for season in SEASONS:
            s = summary(run_id(season, model, r.sensors, r.temporal, r.scheme))
            row[f"{season} F1"] = fmt(s, "f1")
            row[f"{season} κ"] = PENDING if s is None else f"{s['kappa']:.3f}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(TAB / "all_runs.csv", index=False)


def model_table(name: str, rows: list[tuple[str, str]]) -> None:
    """rows: (label, run id template with {season})."""
    out = []
    for label, template in rows:
        entry = {"Setting": label}
        for season in SEASONS:
            s = summary(template.format(season=season))
            entry[f"{season} macro-F1"] = fmt(s, "f1")
            entry[f"{season} kappa"] = fmt(s, "kappa")
        out.append(entry)
    pd.DataFrame(out).to_csv(TAB / f"{name}.csv", index=False)


def all_tables() -> None:
    sensors = SENSOR_NAME
    model_table(
        "rq1_sensors",
        [
            (f"{MODEL_NAME[m]}, {sensors[s].lower()}", "{season}_" + m + "_" + s + "_series_district")
            for m in ("lightgbm", "rf")
            for s in ("s1", "s2", "fused")
        ],
    )
    model_table(
        "rq2_temporal",
        [
            (f"{sensors[s]}, {label}", "{season}_lightgbm_" + s + "_" + t + "_district")
            for s in ("s2", "fused")
            for t, label in (
                ("single", "single image"),
                ("month", "survey month"),
                ("series", "full season"),
            )
        ],
    )
    model_table(
        "rq3_schemes",
        [
            ("LightGBM, random folds", "{season}_lightgbm_fused_series_random"),
            ("LightGBM, district folds", "{season}_lightgbm_fused_series_district"),
            ("LightGBM, leave one province out", "{season}_lightgbm_fused_series_province"),
            ("Random Forest, random folds", "{season}_rf_fused_series_random"),
            ("Random Forest, district folds", "{season}_rf_fused_series_district"),
        ],
    )
    rows = []
    for m in MODEL_NAME:
        rows.append((f"{MODEL_NAME[m]}, fixed", "{season}_" + m + "_fused_series_district"))
        rows.append((f"{MODEL_NAME[m]}, tuned", "{season}_" + m + "-tuned_fused_series_district"))
    model_table("rq4_models", rows)
    hypothesis_table()
    final_class_table()
    data_tables()
    all_runs_table()


def final_model(season: str) -> str:
    tuned = run_id(season, "lightgbm-tuned")
    return tuned if exists(tuned) else run_id(season, "lightgbm")


def final_class_table() -> None:
    """Pooled F1 per class of the four tuned models."""
    for season in SEASONS:
        n = support(final_model(season))
        if n is None:
            continue
        table = pd.DataFrame({"Class": n.index.map(nice), "Points": n.map("{:,}".format)}, index=n.index)
        for m, label in MODEL_NAME.items():
            f1 = pooled_class_f1(run_id(season, f"{m}-tuned"))
            table[label] = PENDING if f1 is None else f1.reindex(n.index).map("{:.2f}".format)
        order = n.sort_values(ascending=False).index
        table.loc[order].to_csv(TAB / f"final_per_class_{season}.csv", index=False)


# ---------------------------------------------------------------- figures


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", facecolor="white", dpi=220)
    plt.close(fig)


def bar_panel(ax, labels, values, errors, colors, title):
    x = np.arange(len(labels))
    ax.bar(
        x,
        values,
        yerr=errors,
        color=colors,
        width=0.62,
        capsize=3,
        error_kw={"elinewidth": 1, "ecolor": MUTED},
        edgecolor="white",
        linewidth=1.5,
    )
    for xi, v, e in zip(x, values, errors, strict=True):
        if not np.isnan(v):
            ax.text(xi, v + e + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, labels)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_ylim(0, 1)


def fig_rq1() -> None:
    order = ["s1", "s2", "fused"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    have = False
    for ax, season in zip(axes, SEASONS, strict=True):
        stats = [summary(run_id(season, "lightgbm", s)) for s in order]
        have |= any(stats)
        bar_panel(
            ax,
            [SENSOR_NAME[s] for s in order],
            [s["f1"] if s else np.nan for s in stats],
            [s["f1_sd"] if s else 0 for s in stats],
            [SENSOR_COLOR[s] for s in order],
            season,
        )
    axes[0].set_ylabel("Macro-F1 (district folds, mean ± sd)")
    if have:
        save(fig, "rq1_sensors")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4.0))
    have = False
    for ax, season in zip(axes, SEASONS, strict=True):
        a, b = pooled_class_f1(run_id(season, "lightgbm")), pooled_class_f1(run_id(season, "lightgbm", "s2"))
        if a is None or b is None:
            ax.set_visible(False)
            continue
        have = True
        delta = (a - b).dropna().sort_values().rename(index=nice)
        colors = [SENSOR_COLOR["fused"] if d >= 0 else SENSOR_COLOR["s2"] for d in delta]
        ax.barh(delta.index, delta.to_numpy(), color=colors, height=0.65)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{season}", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Change in F1")
    fig.tight_layout()
    if have:
        save(fig, "rq1_per_class")
    plt.close(fig)


def fig_rq2() -> None:
    temporal = [("single", "Single image"), ("month", "Survey month"), ("series", "Season series")]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
    have = False
    width = 0.26
    for ax, season in zip(axes, SEASONS, strict=True):
        x = np.arange(len(temporal))
        for i, sensors in enumerate(["s2", "fused"]):
            stats = [summary(run_id(season, "lightgbm", sensors, t)) for t, _ in temporal]
            have |= any(stats)
            values = [s["f1"] if s else np.nan for s in stats]
            ax.bar(
                x + (i - 0.5) * width * 1.08,
                values,
                width,
                color=SENSOR_COLOR[sensors],
                label=SENSOR_NAME[sensors],
                edgecolor="white",
                linewidth=1.5,
                yerr=[s["f1_sd"] if s else 0 for s in stats],
                capsize=2,
                error_kw={"elinewidth": 1, "ecolor": MUTED},
            )
        ax.set_xticks(x, [label for _, label in temporal])
        ax.set_title(season, color=INK, fontsize=10, loc="left")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Macro-F1 (district folds)")
    axes[1].legend(loc="upper left")
    if have:
        save(fig, "rq2_temporal")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    have = False
    for ax, season in zip(axes, SEASONS, strict=True):
        tags = [tag for tag, _, _ in month_windows(season)]
        for sensors in ["s2", "fused"]:
            values = []
            for k in range(1, 7):
                rid = run_id(season, "lightgbm", sensors, "series" if k == 6 else f"first{k}")
                s = summary(rid)
                values.append(s["f1"] if s else np.nan)
            have |= not np.all(np.isnan(values))
            ax.plot(
                range(1, 7),
                values,
                color=SENSOR_COLOR[sensors],
                linewidth=2,
                marker="o",
                markersize=5,
                label=SENSOR_NAME[sensors],
            )
        survey = {"Rabi": ["m03"], "Kharif": ["m08", "m09"]}[season]
        for tag in survey:
            ax.axvline(tags.index(tag) + 1, color=MUTED, linestyle=":", linewidth=1)
        ax.text(tags.index(survey[0]) + 1, 0.93, "survey ", color=MUTED, fontsize=8, ha="right")
        ax.set_xticks(range(1, 7), [t.replace("m", "") for t in tags])
        ax.set_xlabel("Last month used (calendar month)")
        ax.set_title(season, color=INK, fontsize=10, loc="left")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Macro-F1 (district folds)")
    axes[1].legend(loc="lower right")
    if have:
        save(fig, "rq2_progress")
    plt.close(fig)


def fig_rq3() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    have = False
    for ax, season in zip(axes, SEASONS, strict=True):
        dist, rand = run_id(season, "lightgbm"), run_id(season, "lightgbm", scheme="random")
        a, b = pooled_class_f1(rand), pooled_class_f1(dist)
        if a is None or b is None:
            ax.set_visible(False)
            continue
        have = True
        preds = pd.read_parquet(RUNS / dist / "predictions.parquet")
        spread = preds.groupby("y_true").district.nunique()
        gap = (a - b).dropna()
        ax.scatter(
            spread.reindex(gap.index),
            gap,
            s=40,
            color=SENSOR_COLOR["fused"],
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
        )
        for name, g in gap.items():
            ax.annotate(
                name,
                (spread.get(name, np.nan), g),
                fontsize=7,
                color=MUTED,
                xytext=(3, 2),
                textcoords="offset points",
            )
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xlabel("Number of districts the class occurs in")
        ax.set_title(season, color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("F1 random folds − F1 district folds")
    if have:
        save(fig, "rq3_class_gap")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    have = False
    for ax, season in zip(axes, SEASONS, strict=True):
        rid = run_id(season, "lightgbm")
        if not exists(rid):
            ax.set_visible(False)
            continue
        have = True
        preds = pd.read_parquet(RUNS / rid / "predictions.parquet")
        table = pd.read_parquet(PROCESSED / f"{season}.parquet", columns=["point_id", "lat", "lon"])
        preds = preds.merge(table, on="point_id").assign(ok=lambda t: t.y_true == t.y_pred)
        by = preds.groupby("district").agg(
            acc=("ok", "mean"),
            n=("y_true", "size"),
            lat=("lat", "median"),
            lon=("lon", "median"),
        )
        bins = [0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
        level = np.digitize(by.acc, bins[1:-1])
        ax.scatter(
            by.lon,
            by.lat,
            s=np.sqrt(by.n) * 2.2,
            c=[BLUES[min(i + 1, 6)] for i in level],
            edgecolor="white",
            linewidth=1.5,
        )
        for name, r in by[by.n >= 30].nsmallest(3, "acc").iterrows():
            ax.annotate(
                f"{name} ({r.acc:.2f})",
                (r.lon, r.lat),
                fontsize=7,
                color=INK,
                xytext=(22, 9 if r.lat > by.lat.median() else -5),
                textcoords="offset points",
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.7},
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.8},
            )
        ax.set_title(f"{season}", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Longitude")
        ax.grid(axis="both", color=GRID)
    axes[0].set_ylabel("Latitude")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=BLUES[min(i + 1, 6)], markersize=7)
        for i in range(len(bins) - 1)
    ]
    labels = ["< 0.5", "0.5–0.6", "0.6–0.7", "0.7–0.8", "0.8–0.9", "≥ 0.9"]
    if have:
        fig.legend(handles, labels, title="Accuracy", loc="center right", bbox_to_anchor=(1.07, 0.5))
        save(fig, "rq3_district_map")
    plt.close(fig)


def fig_rq4() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
    have = False
    width = 0.36
    for ax, season in zip(axes, SEASONS, strict=True):
        models = list(MODEL_NAME)
        x = np.arange(len(models))
        for i, (suffix, label, alpha) in enumerate(
            [("", "fixed settings", 0.45), ("-tuned", "tuned in folds", 1.0)]
        ):
            stats = [summary(run_id(season, m + suffix)) for m in models]
            have |= any(stats)
            ax.bar(
                x + (i - 0.5) * width * 1.08,
                [s["f1"] if s else np.nan for s in stats],
                width,
                color=[MODEL_COLOR[m] for m in models],
                alpha=alpha,
                edgecolor="white",
                linewidth=1.5,
                yerr=[s["f1_sd"] if s else 0 for s in stats],
                capsize=2,
                error_kw={"elinewidth": 1, "ecolor": MUTED},
                label=label,
            )
        ax.set_xticks(x, [MODEL_NAME[m] for m in models])
        ax.set_title(season, color=INK, fontsize=10, loc="left")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Macro-F1 (S1 + S2 series, district folds)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=a) for a in (0.45, 1.0)]
    axes[1].legend(handles, ["fixed settings (lighter)", "tuned in folds"], loc="upper left")
    if have:
        save(fig, "rq4_models")
    plt.close(fig)


def feature_name(column: str) -> str:
    """s2_ndvi_m08 -> 'NDVI, Aug'; s2_b12_mean -> 'B12, season mean'."""
    sensor, rest = column.split("_", 1)
    band, stat = rest.rsplit("_", 1)
    months = dict(zip("01 02 03 04 05 06 07 08 09 10 11 12".split(), calendar.month_abbr[1:], strict=True))
    period = months.get(stat[1:], "") if re.fullmatch(r"m\d\d", stat) else f"season {stat}"
    band = {"vh_vv": "VH − VV", "ndvi_buffer": "NDVI in circle"}.get(band, band.upper())
    return f"{band}, {period}"


def fig_shap() -> None:
    shap_dir = RQ_RESULTS / "shap"
    for season in SEASONS:
        path = shap_dir / f"{season}_importance.csv"
        if not path.exists():
            continue
        imp = pd.read_csv(path)
        tags = [tag for tag, _, _ in month_windows(season)]
        # band x month heatmaps for maize and sugarcane
        crops = [c for c in ("Maize", "Sugarcane", "Rice", "Wheat") if c in set(imp["class"])][:3]
        fig, axes = plt.subplots(1, len(crops), figsize=(3.2 * len(crops), 4.2), sharey=True)
        axes = np.atleast_1d(axes)
        monthly = imp[imp.period.isin(tags)]
        top = monthly.value.max()
        for ax, crop in zip(axes, crops, strict=True):
            grid = (
                monthly[monthly["class"] == crop]
                .assign(name=lambda t: t.sensor + "_" + t.band)
                .pivot_table(index="name", columns="period", values="value")
                .reindex(columns=tags)
            )
            from matplotlib.colors import LinearSegmentedColormap

            cmap = LinearSegmentedColormap.from_list("blues", ["#ffffff", *BLUES])
            ax.imshow(grid.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=top)
            ax.set_xticks(range(len(tags)), [t[1:] for t in tags])
            ax.set_yticks(range(len(grid)), grid.index)
            ax.set_title(crop, color=INK, fontsize=10, loc="left")
            ax.grid(False)
            ax.set_xlabel("Month")
        fig.suptitle(
            f"{season}: mean |SHAP| of monthly features (darker = more used)",
            x=0.02,
            ha="left",
            fontsize=10,
            color=INK,
        )
        save(fig, f"shap_heatmap_{season}")

        # sensor share per class
        share = imp.groupby(["class", "sensor"]).value.sum().unstack(fill_value=0)
        share = share.div(share.sum(axis=1), axis=0).sort_values("s1")
        share = share.rename(columns={"s1": "Sentinel-1 share", "s2": "Sentinel-2 share"})
        share.index.name = f"Class ({season})"
        share.round(2).to_csv(TAB / f"shap_sensor_share_{season}.csv")

        contrast_path = shap_dir / f"{season}_contrast.csv"
        if contrast_path.exists():
            contrast = pd.read_csv(contrast_path).head(15).iloc[::-1]
            fig, ax = plt.subplots(figsize=(5.5, 4))
            colors = [
                SENSOR_COLOR["s1"] if f.startswith("s1_") else SENSOR_COLOR["s2"] for f in contrast.feature
            ]
            ax.barh(contrast.feature.map(feature_name), contrast.value, color=colors, height=0.65)
            ax.grid(axis="x", color=GRID)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("Mean |SHAP difference| (log-odds, sugarcane vs maize)")
            ax.set_title(f"{season}", color=INK, fontsize=10, loc="left")
            shown = [s for s in ("s2", "s1") if contrast.feature.str.startswith(s).any()]
            names = {"s2": "Sentinel-2", "s1": "Sentinel-1"}
            handles = [plt.Rectangle((0, 0), 1, 1, color=SENSOR_COLOR[s]) for s in shown]
            ax.legend(handles, [names[s] for s in shown], loc="lower right")
            save(fig, f"shap_maize_sugarcane_{season}")


def fig_profiles() -> None:
    """Median and inter-quartile range of monthly NDVI, red-edge B05 and VH for maize and sugarcane."""
    bands = [("s2_ndvi", "NDVI"), ("s2_b05", "Red edge (B05)"), ("s1_vh", "VH backscatter (dB)")]
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.2))
    for row, season in enumerate(SEASONS):
        path = PROCESSED / f"{season}.parquet"
        if not path.exists():
            continue
        tags = [tag for tag, _, _ in month_windows(season)]
        cols = [f"{b}_{t}" for b, _ in bands for t in tags]
        table = pd.read_parquet(path, columns=["label", *cols])
        for col, (band, title) in enumerate(bands):
            ax = axes[row, col]
            for crop in ("Maize", "Sugarcane"):
                values = table.loc[table.label == crop, [f"{band}_{t}" for t in tags]]
                q = values.quantile([0.25, 0.5, 0.75])
                x = np.arange(len(tags))
                ax.fill_between(x, q.loc[0.25], q.loc[0.75], color=CROP_COLOR[crop], alpha=0.18, linewidth=0)
                ax.plot(
                    x, q.loc[0.5], color=CROP_COLOR[crop], linewidth=2, label=f"{crop} (n={len(values):,})"
                )
            ax.set_xticks(range(len(tags)), [t[1:] for t in tags])
            ax.set_title(f"{season}: {title}", color=INK, fontsize=9, loc="left")
            if col == 0:
                ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    save(fig, "profiles_maize_sugarcane")


def fig_single_date_offsets() -> None:
    """How far the single images were from the survey date, and how many points lacked one."""
    from crop.runs import load_single_date

    rows = []
    for season in SEASONS:
        try:
            sd = load_single_date(season, dev=False)
        except FileNotFoundError:
            continue
        rows.append(
            {
                "Season": season,
                "Points": len(sd),
                "S2 missing (no clear image ±15 d)": f"{sd.s2_ndvi_sd.isna().mean():.1%}",
                "S2 days from survey (median, IQR)": iqr_text(sd.s2_sd_days),
                "S1 missing (no image ±6 d)": f"{sd.s1_vh_sd.isna().mean():.1%}",
                "S1 days from survey (median, IQR)": iqr_text(sd.s1_sd_days),
            }
        )
    if rows:
        pd.DataFrame(rows).to_csv(TAB / "rq2_single_date_coverage.csv", index=False)


def iqr_text(values: pd.Series) -> str:
    q = values.dropna().quantile([0.25, 0.5, 0.75])
    return f"{q[0.5]:.1f} ({q[0.25]:.1f}–{q[0.75]:.1f})"


def fig_confusion() -> None:
    for season in SEASONS:
        rid = final_model(season)
        if not exists(rid):
            continue
        m = pd.read_csv(RUNS / rid / "confusion.csv", index_col=0)
        share = m.div(m.sum(axis=1), axis=0).fillna(0).rename(index=nice, columns=nice)
        from matplotlib.colors import LinearSegmentedColormap

        fig, ax = plt.subplots(figsize=(6.4, 5.6))
        ax.imshow(
            share.to_numpy(), cmap=LinearSegmentedColormap.from_list("b", ["#ffffff", *BLUES]), vmin=0, vmax=1
        )
        ax.set_xticks(range(len(share)), share.columns, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(share)), share.index, fontsize=7)
        for i in range(len(share)):
            for j in range(len(share)):
                v = share.iat[i, j]
                if v >= 0.05:
                    ax.text(
                        j,
                        i,
                        f"{v:.2f}",
                        ha="center",
                        va="center",
                        fontsize=5.5,
                        color="white" if v > 0.5 else INK,
                    )
        ax.grid(False)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True (row share)")
        ax.set_title(season, color=INK, fontsize=10, loc="left")
        save(fig, f"confusion_{season}")


# ---------------------------------------------------------------- page


CSS = f"""
@page {{ size: A4; margin: 18mm 22mm;
  @bottom-center {{ content: counter(page); font: 9pt Carlito, Calibri; }} }}
body {{ font-family: Carlito, Calibri, Arial, sans-serif; color: {INK}; font-size: 11pt; line-height: 1.33; }}
h1 {{ font-size: 20pt; line-height: 1.2; text-align: center; margin: 0 0 10px; }}
h2 {{ font-size: 15pt; color: #1757ac; margin: 20px 0 6px; }}
h3 {{ font-size: 12.5pt; color: #1757ac; margin: 15px 0 4px; }}
h2, h3 {{ break-after: avoid; }}
p, li {{ margin: 0 0 7px; orphans: 2; widows: 2; }} ul {{ padding-left: 20px; margin: 0 0 8px; }}
.authors {{ text-align: center; margin: 0 0 3px; }} .break {{ break-after: page; }}
figure {{ margin: 10px 0 14px; text-align: center; break-inside: avoid; }}
figcaption, caption {{ font-size: 9.5pt; color: #555555; }}
figcaption {{ margin-top: 4px; }} caption {{ text-align: left; margin-bottom: 4px; break-after: avoid; }}
table {{ border-collapse: collapse; width: 100%; font-size: 9pt; margin: 10px 0 14px; break-inside: avoid; }}
table.long {{ font-size: 8pt; break-inside: auto; }} tr {{ break-inside: avoid; }}
th, td {{ border-bottom: 1px solid #dddddd; padding: 3px 6px; text-align: left; }}
.short {{ white-space: nowrap; }}
.long td, .long th {{ padding: 2px 4px; white-space: nowrap; }}
thead tr:first-child th {{ border-top: 1.2px solid #555555; border-bottom: 1.2px solid #555555; }}
tbody tr:last-child td {{ border-bottom: 1.2px solid #555555; }}
code {{ font-size: 9.5pt; }} a {{ color: #1757ac; text-decoration: none; overflow-wrap: anywhere; }}
"""


def build_blocks() -> list[dict]:
    return parse_blocks(fill(TEXT.read_text(), placeholder_values()))


def build_page(blocks: list[dict]) -> str:
    title = html.escape(next(b["text"] for b in blocks if b["kind"] == "title"))
    head = f"<head><meta charset='utf-8'><title>{title}</title><style>{CSS}</style></head>"
    return f"<!DOCTYPE html><html lang='en'>{head}<body>{blocks_to_html(blocks)}</body></html>"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--html-only",
        action="store_true",
        help="write results/report/report.html, skip the PDF and Word files",
    )
    parser.add_argument("--dev", action="store_true", help="test the layout on the development-sample runs")
    args = parser.parse_args()
    global RUNS, OUT, FIG, TAB, PDF, DOCX
    if args.dev:
        RUNS = RQ_RESULTS / "dev" / "runs"
        OUT = RQ_RESULTS / "dev" / "report"
        FIG, TAB, PDF = OUT / "figures", OUT / "tables", OUT / "report_dev.pdf"
        DOCX = OUT / "report_dev.docx"
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    all_tables()
    for make in (
        fig_rq1,
        fig_rq2,
        fig_rq3,
        fig_rq4,
        fig_shap,
        fig_profiles,
        fig_single_date_offsets,
        fig_confusion,
    ):
        make()
    blocks = build_blocks()
    page = build_page(blocks)
    (OUT / "report.html").write_text(page)
    pending = page.count(PENDING)
    if args.html_only:
        print(f"wrote {OUT / 'report.html'} ({pending} pending values)")
        return
    # File metadata lists the names only: lines with registration numbers, numbers removed.
    names = [b["text"] for b in blocks if b["kind"] == "authors" and re.search(r"\(\d+\)", b["text"])]
    authors = re.sub(r" \(\d+\)", "", " · ".join(names))
    write_docx(blocks, DOCX, next(b["text"] for b in blocks if b["kind"] == "title"), authors)
    print(f"wrote {DOCX}")
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise SystemExit("needs google-chrome or chromium for the PDF; use --html-only")
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "report.html"
        source.write_text(page)
        subprocess.run(
            [
                chrome,
                "--headless",
                "--no-sandbox",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={PDF}",
                source.as_uri(),
            ],
            check=True,
            capture_output=True,
        )
    print(f"wrote {PDF} ({pending} pending values)")


if __name__ == "__main__":
    main()
