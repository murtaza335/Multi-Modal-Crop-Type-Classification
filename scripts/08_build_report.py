"""Build docs/final_report.pdf from saved results only (never trains anything).

Reads results/rq/runs/*, results/rq/hypotheses.csv (scripts/06_compare.py),
results/rq/shap/* (scripts/07_shap.py) and the processed tables (for crop profiles).
Writes tables to results/report/tables/, figures to results/report/figures/, then the PDF via headless Chrome.

The written discussion lives in docs/report_text.md. Numbers in it are placeholders filled from the results:
  {{H1a.Kharif.delta}} {{H1a.Kharif.ci}} {{H1a.Kharif.p}} {{H1a.Kharif.p_holm}} {{H1a.Kharif.verdict}}
  {{H1b.both.delta}} ... (hypothesis id . season . field, from hypotheses.csv)
  {{run.Kharif_lightgbm_fused_series_district.f1}} / .f1_sd / .kappa / .acc   (fold mean / std)
  {{class.Kharif_lightgbm_fused_series_district.Maize}}                       (pooled F1 of a class)
A placeholder whose result does not exist yet renders as "[pending]", so the report can be built at any time.
"""

import argparse
import base64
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
from crop.runs import RQ_RESULTS  # noqa: E402

SEASONS = ["Rabi", "Kharif"]
RUNS = RQ_RESULTS / "runs"
OUT = ROOT / "results" / "report"
FIG, TAB = OUT / "figures", OUT / "tables"
TEXT = ROOT / "docs" / "report_text.md"
PDF = ROOT / "docs" / "final_report.pdf"

# Validated default palette (dataviz skill, light surface). Colour follows the entity, never its rank.
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
SENSOR_COLOR = {"fused": "#257de0", "s2": "#f47230", "s1": "#00b894"}
SENSOR_NAME = {"fused": "S1 + S2", "s2": "S2 only", "s1": "S1 only"}
MODEL_COLOR = {"rf": "#257de0", "lightgbm": "#f47230", "xgboost": "#00b894", "catboost": "#f2a600"}
MODEL_NAME = {"rf": "Random Forest", "lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost"}
CROP_COLOR = {"Maize": "#257de0", "Sugarcane": "#f47230"}
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
PENDING = "[pending]"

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
    return values


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def fill(text: str, values: dict[str, str]) -> str:
    """Fill {{key}} placeholders; {{figure:x}} and {{table:x}} are left for markdown_to_html."""

    def value(m: re.Match) -> str:
        key = m.group(1)
        if key.startswith(("figure:", "table:")):
            return m.group(0)
        return values.get(key, PENDING)

    return re.sub(r"\{\{\s*([^}]+?)\s*\}\}", value, text)


def markdown_to_html(text: str) -> str:
    """Small converter for the report text: ## headings, paragraphs, '- ' bullets, **bold**, {{figure:x}}."""
    blocks, out = re.split(r"\n\s*\n", text.strip()), []
    for block in blocks:
        block = block.strip()
        if block.startswith("<!--"):
            continue
        figure = re.fullmatch(r"\{\{figure:([\w.-]+)\}\}", block)
        table = re.fullmatch(r"\{\{table:([\w.-]+)\}\}", block)
        if figure:
            out.append(figure_html(figure.group(1)))
            continue
        if table:
            out.append(table_html(table.group(1)))
            continue
        inline = html.escape(block)
        inline = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", inline)
        inline = re.sub(r"`(.+?)`", r"<code>\1</code>", inline)
        if inline.startswith("# "):
            out.append(f"<h1>{inline[2:]}</h1>")
        elif inline.startswith("## "):
            out.append(f"<h2>{inline[3:]}</h2>")
        elif inline.startswith("### "):
            out.append(f"<h3>{inline[4:]}</h3>")
        elif all(line.startswith("- ") for line in inline.splitlines()):
            items = "".join(f"<li>{line[2:]}</li>" for line in inline.splitlines())
            out.append(f"<ul>{items}</ul>")
        else:
            out.append(f"<p>{inline}</p>")
    return "\n".join(out)


def figure_html(name: str) -> str:
    path = FIG / f"{name}.png"
    if not path.exists():
        return f"<p class='pending'>Figure {html.escape(name)}: {PENDING}</p>"
    data = base64.b64encode(path.read_bytes()).decode()
    return f"<figure><img src='data:image/png;base64,{data}'/></figure>"


def table_html(name: str) -> str:
    path = TAB / f"{name}.csv"
    if not path.exists():
        return f"<p class='pending'>Table {html.escape(name)}: {PENDING}</p>"
    table = pd.read_csv(path).fillna("")
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in table.columns)
    rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>" for row in table.to_numpy()
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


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
    frame[frame.Primary == "yes"].to_csv(TAB / "hypotheses_primary.csv", index=False)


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
    model_table(
        "rq1_sensors",
        [(f"LightGBM, {SENSOR_NAME[s]}", "{season}_lightgbm_" + s + "_series_district") for s in SENSOR_NAME]
        + [
            (f"Random Forest, {SENSOR_NAME[s]}", "{season}_rf_" + s + "_series_district") for s in SENSOR_NAME
        ],
    )
    model_table(
        "rq2_temporal",
        [
            (f"{SENSOR_NAME[s]}, {label}", "{season}_lightgbm_" + s + "_" + t + "_district")
            for s in ("fused", "s2", "s1")
            for t, label in (
                ("single", "single image"),
                ("month", "survey-month composite"),
                ("series", "season series"),
            )
        ],
    )
    model_table(
        "rq3_schemes",
        [
            ("LightGBM S1 + S2, district folds", "{season}_lightgbm_fused_series_district"),
            ("LightGBM S1 + S2, random folds", "{season}_lightgbm_fused_series_random"),
            ("LightGBM S1 + S2, leave one province out", "{season}_lightgbm_fused_series_province"),
            ("LightGBM S2 only, district folds", "{season}_lightgbm_s2_series_district"),
            ("LightGBM S2 only, random folds", "{season}_lightgbm_s2_series_random"),
            ("Random Forest S1 + S2, district folds", "{season}_rf_fused_series_district"),
            ("Random Forest S1 + S2, random folds", "{season}_rf_fused_series_random"),
        ],
    )
    rows = []
    for m in MODEL_NAME:
        rows.append((f"{MODEL_NAME[m]}, fixed settings", "{season}_" + m + "_fused_series_district"))
        rows.append((f"{MODEL_NAME[m]}, tuned in folds", "{season}_" + m + "-tuned_fused_series_district"))
    model_table("rq4_models", rows)
    hypothesis_table()
    final_class_table()


def final_model(season: str) -> str:
    tuned = run_id(season, "lightgbm-tuned")
    return tuned if exists(tuned) else run_id(season, "lightgbm")


def final_class_table() -> None:
    for season in SEASONS:
        rid = final_model(season)
        if not exists(rid):
            continue
        classes = pd.read_csv(RUNS / rid / "per_class.csv")
        pooled = pooled_class_f1(rid)
        n = support(rid)
        table = (
            classes.groupby("class")[["precision", "recall"]]
            .mean()
            .assign(f1=pooled, support=n)
            .dropna(subset=["support"])
            .sort_values("support", ascending=False)
        )
        table = table.reset_index().rename(
            columns={
                "class": "Class",
                "f1": "F1 (pooled)",
                "precision": "Precision (fold mean)",
                "recall": "Recall (fold mean)",
                "support": "Points",
            }
        )
        for c in ("F1 (pooled)", "Precision (fold mean)", "Recall (fold mean)"):
            table[c] = table[c].map("{:.2f}".format)
        table["Points"] = table["Points"].astype(int)
        table[["Class", "Points", "F1 (pooled)", "Precision (fold mean)", "Recall (fold mean)"]].to_csv(
            TAB / f"final_per_class_{season}.csv", index=False
        )


# ---------------------------------------------------------------- figures


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", facecolor="white")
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

    fig, axes = plt.subplots(1, 2, figsize=(8, 4.6))
    have = False
    for ax, season in zip(axes, SEASONS, strict=True):
        a, b = pooled_class_f1(run_id(season, "lightgbm")), pooled_class_f1(run_id(season, "lightgbm", "s2"))
        if a is None or b is None:
            ax.set_visible(False)
            continue
        have = True
        delta = (a - b).dropna().sort_values()
        colors = [SENSOR_COLOR["fused"] if d >= 0 else SENSOR_COLOR["s2"] for d in delta]
        ax.barh(delta.index, delta.to_numpy(), color=colors, height=0.65)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{season}: F1 change from adding S1", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("F1 (S1 + S2) − F1 (S2 only)")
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
        ax.text(tags.index(survey[0]) + 1, 0.04, " survey", color=MUTED, fontsize=8)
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
            s=np.sqrt(by.n) * 4,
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
                xytext=(4, -8),
                textcoords="offset points",
            )
        ax.set_title(f"{season}: accuracy per held-out district", color=INK, fontsize=10, loc="left")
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
            ax.barh(contrast.feature, contrast.value, color=colors, height=0.65)
            ax.grid(axis="x", color=GRID)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("Mean |SHAP difference| (log-odds, sugarcane vs maize)")
            ax.set_title(
                f"{season}: features that separate maize from sugarcane", color=INK, fontsize=10, loc="left"
            )
            ax.legend(
                handles=[plt.Rectangle((0, 0), 1, 1, color=SENSOR_COLOR[s]) for s in ("s2", "s1")],
                labels=["Sentinel-2", "Sentinel-1"],
                loc="lower right",
            )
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
        share = m.div(m.sum(axis=1), axis=0).fillna(0)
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
        ax.set_title(f"{season}: confusion matrix, {rid}", color=INK, fontsize=9, loc="left")
        save(fig, f"confusion_{season}")


# ---------------------------------------------------------------- page


CSS = f"""
@page {{ size: A4; margin: 16mm 15mm; }}
body {{ font-family: Helvetica, Arial, sans-serif; color: {INK}; font-size: 10pt; line-height: 1.45; }}
h1 {{ font-size: 20pt; margin: 0 0 4px; }} h2 {{ font-size: 14pt; margin: 22px 0 6px; padding-bottom: 3px;
  border-bottom: 1px solid {GRID}; page-break-after: avoid; }} h3 {{ font-size: 11pt; margin: 14px 0 4px; }}
p, li {{ margin: 0 0 7px; }} ul {{ padding-left: 18px; }}
figure {{ margin: 8px 0 12px; page-break-inside: avoid; }} img {{ max-width: 100%; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.3pt; margin: 6px 0 12px;
  page-break-inside: avoid; }}
th, td {{ border-bottom: 1px solid {GRID}; padding: 3px 5px; text-align: left; }}
th {{ color: {MUTED}; font-weight: 600; }} code {{ font-size: 8.5pt; }} .pending {{ color: {MUTED}; }}
"""


def build_page() -> str:
    text = TEXT.read_text() if TEXT.exists() else "# Report\n\nWrite docs/report_text.md."
    body = markdown_to_html(fill(text, placeholder_values()))
    head = f"<head><meta charset='utf-8'><style>{CSS}</style></head>"
    return f"<!DOCTYPE html><html>{head}<body>{body}</body></html>"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--html-only", action="store_true", help="write results/report/report.html, skip the PDF"
    )
    parser.add_argument("--dev", action="store_true", help="test the layout on the development-sample runs")
    args = parser.parse_args()
    global RUNS, OUT, FIG, TAB, PDF
    if args.dev:
        RUNS = RQ_RESULTS / "dev" / "runs"
        OUT = RQ_RESULTS / "dev" / "report"
        FIG, TAB, PDF = OUT / "figures", OUT / "tables", OUT / "report_dev.pdf"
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
    page = build_page()
    (OUT / "report.html").write_text(page)
    pending = page.count(PENDING)
    if args.html_only:
        print(f"wrote {OUT / 'report.html'} ({pending} pending values)")
        return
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
