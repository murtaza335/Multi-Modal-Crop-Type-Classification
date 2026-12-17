"""Build eda_workbook.xlsx from the raw survey file. Run: uv run python scripts/eda_workbook.py"""

import datetime as dt
import io
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from openpyxl import Workbook
from openpyxl.drawing.image import Image
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/survey_2022_23.xlsx"
OUT = ROOT / "eda_workbook.xlsx"

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#b4b2ac"
SEASONS = {"Rabi": BLUE, "Kharif": ORANGE}
SEQ = LinearSegmentedColormap.from_list("blue", ["#eef5fc", "#86b6ef", "#2a78d6", "#0d366b"])
EARTH_KM = 6371.0
plt.rcParams.update(
    {
        "figure.dpi": 100,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c3c2b7",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)

# ---------------------------------------------------------------- load and clean

# Spelling variants only; anything not listed keeps its (title-cased) text.
SYNONYMS = {
    "maize (corn)": "Maize",
    "barren": "Barren land",
    "barrenland": "Barren land",
    "fallow (agriculture)": "Fallow",
    "fallowland": "Fallow",
    "builtup": "Built-up",
    "chikoo": "Sapodilla (Chikoo)",
    "sapodila (chikko)": "Sapodilla (Chikoo)",
    "euclyptus": "Eucalyptus",
    "euclayptus": "Eucalyptus",
    "orange (citrus)": "Citrus",
    "berseem": "Barseem",
    "alfalfa (lucerne)": "Alfalfa",
    "mungbean": "Mung bean",
    "mong bean": "Mung bean",
    "lady finger": "Okra",
    "bittergourd": "Bitter gourd",
    "pea": "Peas",
    "datepalm": "Dates",
    "mott grass": "Mott grass",
    "rhodes grass": "Rhodes grass",
    "rhode grass": "Rhodes grass",
    "rose flower": "Rose",
}
MIXED = re.compile(r"^mix\b|^mixed\b|%|&|,| and | with |intercrop|\d+\s*[:-]\s*\d+", re.I)
STAGES = {
    "Vegetative": "Vegetation",
    "initial stage with canopy cover 20%": "Initial",
    "Don’t know": "Don't know",
}


def clean_label(text: str) -> str:
    t = " ".join(str(text).split())
    if MIXED.search(t):
        return "Mixed / intercrop"
    return SYNONYMS.get(t.lower(), t[:1].upper() + t[1:].lower())


def excel_date(v) -> pd.Timestamp:
    if isinstance(v, dt.datetime):
        return pd.Timestamp(v)
    return pd.to_datetime(v, format="%d/%m/%Y")


def date_from_id(i: str):
    if "T" in i:  # the ID is itself a timestamp
        return pd.to_datetime(i[:10], format="%Y-%m-%d", errors="coerce")
    parts = i.split("-")
    return pd.to_datetime(parts[4], format="%d%m%Y", errors="coerce") if len(parts) > 4 else pd.NaT


def load() -> pd.DataFrame:
    d = pd.read_excel(RAW)
    d["date"] = d["ID"].map(date_from_id)
    d["date_as_written"] = d["Date"].map(excel_date)
    d["land"] = d["Land"].str.strip().replace({"Shrubs": "Shrub"})
    d["label"] = d["Description"].map(clean_label)
    d["stage"] = d["Stage"].str.strip().replace(STAGES).fillna("(blank)")
    return d


# ---------------------------------------------------------------- workbook helpers

HEAD_FILL = PatternFill("solid", fgColor="1F3A5F")


class Sheet:
    """A sheet written top to bottom: title, notes, then tables with charts to their right."""

    def __init__(self, wb, name, title, intro):
        self.ws = wb.create_sheet(name)
        self.ws.sheet_view.showGridLines = False
        self.ws["A1"] = title
        self.ws["A1"].font = Font(size=16, bold=True, color="1F3A5F")
        self.ws["A2"] = intro
        self.ws["A2"].font = Font(italic=True, color="52514E")
        self.row = 4

    def note(self, text):
        self.ws.cell(self.row, 1, text).font = Font(color="1F3A5F")
        self.row += 1

    def table(self, title, df, index=True, heat=False, pct_cols=(), chart=None):
        ws, top = self.ws, self.row
        ws.cell(top, 1, title).font = Font(size=12, bold=True)
        if index:
            df = df.reset_index()
        head = top + 1
        for j, c in enumerate(df.columns, 1):
            cell = ws.cell(head, j, str(c))
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = HEAD_FILL
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        for i, rec in enumerate(df.itertuples(index=False), head + 1):
            for j, v in enumerate(rec, 1):
                v = v.item() if isinstance(v, np.generic) else v
                v = None if isinstance(v, float) and np.isnan(v) else v
                cell = ws.cell(i, j, v)
                if df.columns[j - 1] in pct_cols:
                    cell.number_format = "0.0%"
                elif isinstance(v, int):
                    cell.number_format = "#,##0"
                elif isinstance(v, float):
                    cell.number_format = "0.000"
        end = head + len(df)
        if heat and len(df):
            first = 2 if index else 1
            ref = f"{get_column_letter(first)}{head + 1}:{get_column_letter(len(df.columns))}{end}"
            ws.conditional_formatting.add(
                ref,
                ColorScaleRule(start_type="min", start_color="FFFFFF", end_type="max", end_color="5598E7"),
            )
        for j, c in enumerate(df.columns, 1):
            letter = get_column_letter(j)
            longest = max([len(str(c))] + [len(str(v)) for v in df.iloc[:200, j - 1]])
            width = min(max(longest + 2, 11), 42)
            ws.column_dimensions[letter].width = max(ws.column_dimensions[letter].width or 0, width)
        bottom = end
        if chart is not None:
            bottom = max(bottom, self._place(chart, f"{get_column_letter(len(df.columns) + 2)}{top}", top))
        self.row = bottom + 3

    def chart(self, fig):
        self.row = self._place(fig, f"A{self.row}", self.row) + 3

    def _place(self, fig, anchor, top):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
        plt.close(fig)
        buf.seek(0)
        img = Image(buf)
        self.ws.add_image(img, anchor)
        return top + int(img.height / 20) + 1


# ---------------------------------------------------------------- chart helpers


def barh(series, title, color=BLUE, width=7.5, log=False):
    s = series.iloc[::-1]
    fig, ax = plt.subplots(figsize=(width, max(2.4, 0.28 * len(s) + 1)))
    ax.barh(s.index.astype(str), s.values, color=color, height=0.7, log=log)
    for y, v in enumerate(s.values):
        ax.text(v, y, f" {v:,.0f}", va="center", fontsize=8)
    ax.set_title(title)
    ax.margins(x=0.14)
    return fig


def stacked(tab, title, colors, width=8.0, share=False):
    t = tab.div(tab.sum(axis=1), axis=0) if share else tab
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(width, max(2.8, 0.28 * len(t) + 1.4)))
    left = np.zeros(len(t))
    for col, c in zip(t.columns, colors, strict=False):
        ax.barh(
            t.index.astype(str),
            t[col],
            left=left,
            color=c,
            label=col,
            height=0.72,
            edgecolor="white",
            linewidth=0.8,
        )
        left += t[col].to_numpy()
    ax.set_title(title)
    ax.legend(
        frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.4 / fig.get_size_inches()[1])
    )
    return fig


def heatmap(tab, title, fmt=None, log=False, cbar=""):
    tab = tab.loc[:, tab.sum() > 0]
    v = tab.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * tab.shape[1] + 3), max(3, 0.3 * tab.shape[0] + 1.8)))
    norm = LogNorm(1, v.max()) if log else None
    shown = np.ma.masked_where(v == 0, v)
    im = ax.imshow(shown, cmap=SEQ, aspect="auto", norm=norm)
    ax.set_xticks(range(tab.shape[1]), [str(c) for c in tab.columns], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(tab.shape[0]), [str(c) for c in tab.index], fontsize=8)
    if fmt:
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                if v[i, j]:
                    dark = im.norm(v[i, j]) > 0.55
                    ax.text(
                        j,
                        i,
                        fmt.format(v[i, j]),
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if dark else "black",
                    )
    fig.colorbar(im, ax=ax, shrink=0.6, label=cbar)
    ax.set_title(title)
    return fig


def small_maps(d, column, values, title, ncol=4):
    nrow = int(np.ceil(len(values) / ncol))
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(3.2 * ncol, 3.2 * nrow), sharex=True, sharey=True, squeeze=False
    )
    base = d.iloc[::6]
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, v in zip(axes.flat, values, strict=False):
        ax.set_visible(True)
        sub = d[d[column] == v]
        ax.scatter(base.Longitude, base.Latitude, s=1, color="#dddcd6", rasterized=True)
        ax.scatter(sub.Longitude, sub.Latitude, s=1.5, color=BLUE, rasterized=True)
        ax.set_title(f"{v} ({len(sub):,})", fontsize=9)
        ax.set_aspect(1 / np.cos(np.radians(29.5)))
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def counts(series, name="points"):
    c = series.value_counts()
    return pd.DataFrame({name: c, "share": c / c.sum()})


# ---------------------------------------------------------------- analysis


def neighbours(d):
    """Distance to, and agreement with, each point's nearest neighbour in the same season."""
    out = []
    for _, g in d.groupby("Season"):
        xy = np.radians(g[["Latitude", "Longitude"]].to_numpy())
        dist, idx = BallTree(xy, metric="haversine").query(xy, k=6)
        lab, land, dist_name = g["label"].to_numpy(), g["land"].to_numpy(), g["District"].to_numpy()
        out.append(
            pd.DataFrame(
                {
                    "nn_m": dist[:, 1] * EARTH_KM * 1000,
                    "same_label": lab[idx[:, 1]] == lab,
                    "same_land": land[idx[:, 1]] == land,
                    "five_share": (lab[idx[:, 1:]] == lab[:, None]).mean(axis=1),
                    "same_district": dist_name[idx[:, 1]] == dist_name,
                },
                index=g.index,
            )
        )
    return pd.concat(out).sort_index()


def build():
    d = load()
    n = len(d)
    nb = neighbours(d)
    d = d.join(nb)
    wb = Workbook()
    wb.remove(wb.active)

    crop = d[d.land == "Cropland"]
    season_n = d.Season.value_counts()
    land_order = d.land.value_counts().index
    top_labels = d.label.value_counts()

    # ---------- summary
    summary = Sheet(
        wb,
        "Summary",
        "Field survey 2022-23: exploratory data analysis",
        f"Source: {RAW.name}. Every number and chart here comes from that file.",
    )

    # ---------- data quality
    q = Sheet(
        wb, "Data quality", "Data quality", "Completeness, consistency and problems to fix before modelling."
    )
    raw_cols = [
        "ID",
        "Season",
        "Province",
        "District",
        "Date",
        "Latitude",
        "Longitude",
        "Code",
        "Land",
        "Description",
        "Stage",
    ]
    q.table(
        "Columns",
        pd.DataFrame(
            {
                "column": raw_cols,
                "stored type": [
                    ", ".join(sorted(d[c].dropna().map(lambda v: type(v).__name__).unique()))
                    for c in raw_cols
                ],
                "missing": [int(d[c].isna().sum()) for c in raw_cols],
                "missing share": [d[c].isna().mean() for c in raw_cols],
                "distinct values": [int(d[c].nunique()) for c in raw_cols],
                "example": [str(d[c].dropna().iloc[0]) for c in raw_cols],
            }
        ),
        index=False,
        pct_cols=("missing share",),
    )

    is_text = d.Date.map(lambda v: isinstance(v, str))
    has_id = d.date.notna()
    agree = d.date == d.date_as_written
    swapped = pd.Series(
        [
            w.day <= 12 and pd.Timestamp(w.year, w.day, w.month) == i
            for w, i in zip(d.date_as_written, d.date, strict=True)
        ],
        index=d.index,
    )
    q.table(
        "Date column checked against the date inside the ID",
        pd.DataFrame(
            {
                "check": [
                    "Stored as text (dd/mm/yyyy)",
                    "Stored as an Excel date",
                    "ID holds a readable date",
                    "Date column matches the ID",
                    "Date column has day and month swapped",
                    "Neither",
                ],
                "rows": [
                    int(is_text.sum()),
                    int((~is_text).sum()),
                    int(has_id.sum()),
                    int(agree.sum()),
                    int((swapped & ~agree).sum()),
                    int((~agree & ~swapped).sum()),
                ],
            }
        ).assign(share=lambda t: t.rows / n),
        index=False,
        pct_cols=("share",),
    )
    q.note("All date analysis in this workbook uses the date inside the ID, not the Date column.")
    q.row += 1

    med = d.groupby("District")[["Latitude", "Longitude"]].transform("median")
    d["km_from_district_centre"] = 111 * np.hypot(
        d.Latitude - med.Latitude, (d.Longitude - med.Longitude) * np.cos(np.radians(d.Latitude))
    )
    out = d[d.km_from_district_centre > 100]
    dup_xy = d[d.duplicated(["Latitude", "Longitude"], keep=False)]
    dup_id = d[d.ID.duplicated(keep=False)]
    checks = pd.DataFrame(
        [
            ["Rows", n],
            ["Exact duplicate rows", int(d[raw_cols].astype(str).duplicated().sum())],
            ["Rows sharing an ID", len(dup_id)],
            ["Rows sharing identical coordinates", len(dup_xy)],
            ["Rows within 10 m of another point (same season)", int((d.nn_m < 10).sum())],
            ["Rows more than 100 km from their district's median point", len(out)],
            [
                "Coordinates outside Pakistan's bounding box (23-37.5 N, 60.5-78 E)",
                int((~(d.Latitude.between(23, 37.5) & d.Longitude.between(60.5, 78))).sum()),
            ],
            [
                "Land = Cropland but label is a non-crop word",
                int(crop.label.isin(["Built-up", "Water", "Barren land", "Forest"]).sum()),
            ],
            ["Mixed / intercrop descriptions", int((d.label == "Mixed / intercrop").sum())],
            [
                "Missing growth stage on cropland rows",
                int(((d.land == "Cropland") & (d.stage == "(blank)")).sum()),
            ],
        ],
        columns=["check", "rows"],
    )
    q.table("Integrity checks", checks, index=False)
    show = ["ID", "Season", "District", "Latitude", "Longitude", "Land", "Description"]
    q.table("Repeated IDs and coordinates", pd.concat([dup_id, dup_xy]).drop_duplicates()[show], index=False)
    q.table(
        "Possible location errors (over 100 km from district median; large districts can be genuine)",
        out.sort_values("km_from_district_centre", ascending=False)[show + ["km_from_district_centre"]].head(
            200
        ),
        index=False,
    )
    q.table("Coordinate statistics", d[["Latitude", "Longitude"]].describe().T)

    # ---------- label cleaning
    lc = Sheet(
        wb,
        "Label cleaning",
        "Raw descriptions and the cleaned label used here",
        "Only spelling variants are merged; mixtures are grouped as 'Mixed / intercrop'. Review before modelling.",
    )
    mapping = d.groupby(["Land", "Description", "label"]).size().rename("rows").reset_index()
    mapping.columns = ["Land", "Description (raw)", "cleaned label", "rows"]
    lc.table(
        f"{d.Description.nunique()} raw descriptions become {d.label.nunique()} labels",
        mapping.sort_values(["Land", "rows"], ascending=[True, False]),
        index=False,
    )

    # ---------- land cover
    land = Sheet(wb, "Land cover", "Land cover classes (level 1)", "Class balance overall and per season.")
    lt = counts(d.land).rename_axis("land")
    land.table("All points", lt, pct_cols=("share",), chart=barh(lt.points, "Points per land cover class"))
    ls = pd.crosstab(d.land, d.Season).loc[land_order, list(SEASONS)]
    land.table("By season", ls, chart=stacked(ls, "Land cover by season", SEASONS.values()))
    share = ls / ls.sum()
    share["Kharif minus Rabi"] = share.Kharif - share.Rabi
    land.table("Share within each season", share, pct_cols=tuple(share.columns))
    imb = pd.DataFrame(
        {
            "largest class share": lt.share.max(),
            "smallest class share": lt.share.min(),
            "largest / smallest": lt.points.max() / lt.points.min(),
            "effective number of classes": np.exp(-(lt.share * np.log(lt.share)).sum()),
        },
        index=["land cover"],
    )
    land.table("Imbalance", imb, pct_cols=("largest class share", "smallest class share"))

    # ---------- crops
    cr = Sheet(
        wb,
        "Crops",
        "Crops and other labels (level 2)",
        "Which crops exist, in which season, and how rare the tail is.",
    )
    by_s = pd.crosstab(crop.label, crop.Season).reindex(columns=list(SEASONS), fill_value=0)
    by_s["total"] = by_s.sum(axis=1)
    by_s = by_s.sort_values("total", ascending=False)
    cr.table(
        "Top 20 cropland labels",
        by_s.head(20),
        chart=stacked(by_s.head(20)[list(SEASONS)], "Top 20 crops by season", SEASONS.values()),
    )
    for s, c in SEASONS.items():
        t = counts(crop[crop.Season == s].label).head(15).rename_axis("crop")
        cr.table(f"{s}: top 15 crops", t, pct_cols=("share",), chart=barh(t.points, f"{s} crops", color=c))
    orch = counts(d[d.land == "Orchard"].label).head(20).rename_axis("orchard label")
    cr.table("Orchard: top 20", orch, pct_cols=("share",), chart=barh(orch.points, "Orchard types"))
    rare = []
    for s in SEASONS:
        c = crop[crop.Season == s].label.value_counts()
        for lim in (20, 50, 100, 500, 1000):
            rare.append(
                [
                    s,
                    f"fewer than {lim}",
                    int((c < lim).sum()),
                    int(c[c < lim].sum()),
                    c[c < lim].sum() / c.sum(),
                ]
            )
    cr.table(
        "Long tail: how much is in rare crops",
        pd.DataFrame(rare, columns=["season", "class size", "classes", "points", "share of season crops"]),
        index=False,
        pct_cols=("share of season crops",),
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    for s, c in SEASONS.items():
        v = crop[crop.Season == s].label.value_counts().to_numpy()
        ax.plot(np.arange(1, len(v) + 1), v, color=c, lw=2, label=s)
    ax.set(yscale="log", xlabel="crop rank", ylabel="points (log scale)", title="Long tail of crop classes")
    ax.legend(frameon=False)
    cr.chart(fig)
    cr.table("Every label by season", pd.crosstab([d.land, d.label], d.Season).reset_index(), index=False)

    # ---------- geography
    geo = Sheet(
        wb, "Provinces", "Provinces", "How the sample is spread and how land use differs between provinces."
    )
    pt = (
        d.groupby("Province")
        .agg(
            points=("ID", "size"),
            districts=("District", "nunique"),
            crops=("label", "nunique"),
            lat_min=("Latitude", "min"),
            lat_max=("Latitude", "max"),
            lon_min=("Longitude", "min"),
            lon_max=("Longitude", "max"),
        )
        .sort_values("points", ascending=False)
    )
    geo.table("Overview", pt, chart=barh(pt.points, "Points per province"))
    ps = pd.crosstab(d.Province, d.Season)[list(SEASONS)]
    geo.table("Season by province", ps, chart=stacked(ps, "Season by province", SEASONS.values()))
    pl = pd.crosstab(d.Province, d.land)[land_order]
    geo.table("Land cover by province (points)", pl, heat=True)
    plp = pl.div(pl.sum(axis=1), axis=0)
    geo.table("Land cover share within province", plp, pct_cols=tuple(plp.columns), heat=True)
    geo.chart(heatmap(plp * 100, "Land cover share within province (%)", fmt="{:.1f}", cbar="%"))
    for s in SEASONS:
        c = crop[crop.Season == s]
        t = pd.crosstab(c.Province, c.label)[c.label.value_counts().head(12).index]
        pct = t.div(c.Province.value_counts(), axis=0).fillna(0) * 100
        geo.table(
            f"{s}: top 12 crops by province",
            t,
            heat=True,
            chart=heatmap(pct, f"{s}: share of province's cropland points (%)", fmt="{:.0f}", cbar="%"),
        )

    # ---------- districts
    ds = Sheet(
        wb, "Districts", "Districts", "Districts are the grouping unit for spatially honest cross-validation."
    )
    g = d.groupby(["Province", "District"])
    info = g.agg(
        points=("ID", "size"),
        labels=("label", "nunique"),
        days=("date", "nunique"),
        first_date=("date", "min"),
        last_date=("date", "max"),
    )
    info["cropland share"] = g.land.apply(lambda s: (s == "Cropland").mean())
    info["top label"] = g.label.agg(lambda s: s.value_counts().index[0])
    info["top label share"] = g.label.agg(lambda s: s.value_counts(normalize=True).iloc[0])
    info["label entropy (bits)"] = g.label.agg(
        lambda s: float(-(p := s.value_counts(normalize=True)).mul(np.log2(p)).sum())
    )
    for s in SEASONS:
        info[f"{s} points"] = g.Season.apply(lambda x, s=s: int((x == s).sum()))
    info = info.reset_index().sort_values("points", ascending=False)
    for c in ("first_date", "last_date"):
        info[c] = info[c].dt.strftime("%Y-%m-%d")
    ds.table(f"All {len(info)} districts", info, index=False, pct_cols=("cropland share", "top label share"))
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(info.points, bins=25, color=BLUE, edgecolor="white")
    ax.set(title="District sample sizes", xlabel="points per district", ylabel="districts")
    ds.chart(fig)
    dl = pd.crosstab(d.District, d.land)[land_order]
    dl = dl.loc[info.District]
    ds.chart(
        stacked(
            dl,
            "Land cover mix per district (ordered by sample size)",
            ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948", GRAY],
            width=11,
            share=True,
        )
    )
    for s in SEASONS:
        c = crop[crop.Season == s]
        t = pd.crosstab(c.District, c.label)[c.label.value_counts().head(12).index]
        ds.table(
            f"{s}: top 12 crops by district",
            t,
            heat=True,
            chart=heatmap(t, f"{s}: crop points per district (log colour)", log=True, cbar="points"),
        )

    # ---------- class coverage across districts
    cov = Sheet(
        wb,
        "Class coverage",
        "How widely each class is spread",
        "A class found in only a few districts is hard to learn and test when whole districts are held out.",
    )
    for s in SEASONS:
        c = d[d.Season == s]
        t = c.groupby("label").agg(
            points=("ID", "size"), districts=("District", "nunique"), provinces=("Province", "nunique")
        )
        t["largest district share"] = c.groupby("label").District.agg(
            lambda x: x.value_counts(normalize=True).iloc[0]
        )
        t = t.sort_values("points", ascending=False)
        t = t[t.points >= 50]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(t.points, t.districts, s=40, color=SEASONS[s], edgecolor="white")
        placed = []
        fig.canvas.draw()
        for name, r in t.head(14).iterrows():
            px, py = ax.transData.transform((r.points, r.districts))
            dy = 2
            for dy in (2, -10, 13, -22, 25, -34):
                box = (px + 5, py + dy * 1.4, px + 5 + len(name) * 6.5, py + dy * 1.4 + 12)
                if not any(
                    box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed
                ):
                    break
            placed.append(box)
            ax.annotate(name, (r.points, r.districts), fontsize=8, xytext=(5, dy), textcoords="offset points")
        ax.set(
            xscale="log",
            xlabel="points (log scale)",
            ylabel="districts containing the class",
            title=f"{s}: size vs spread",
        )
        cov.table(f"{s}: labels with at least 50 points", t, pct_cols=("largest district share",), chart=fig)

    # ---------- dates
    tm = Sheet(wb, "Survey dates", "Survey timing", "Dates are taken from the ID.")
    daily = pd.crosstab(d.date, d.Season).reindex(columns=list(SEASONS), fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (s, c) in zip(axes, SEASONS.items(), strict=True):
        v = daily[s][daily[s] > 0]
        ax.bar(v.index, v.values, color=c)
        ax.set_title(f"{s}: points per day")
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
        ax.tick_params(axis="x", rotation=45)
    tm.chart(fig)
    tm.table(
        "Date range per season",
        d.groupby("Season")
        .date.agg(["min", "max", "nunique"])
        .assign(
            min=lambda t: t["min"].dt.strftime("%Y-%m-%d"), max=lambda t: t["max"].dt.strftime("%Y-%m-%d")
        ),
    )
    dp = pd.crosstab(d.date.dt.strftime("%Y-%m-%d"), d.Province)
    tm.table(
        "Points per day and province",
        dp,
        heat=True,
        chart=heatmap(dp, "Survey calendar (log colour)", log=True, cbar="points"),
    )
    hours = pd.to_datetime(d.ID.where(d.ID.str.contains("T")), errors="coerce").dt.hour.dropna().astype(int)
    if len(hours):
        h = hours.value_counts().sort_index().rename_axis("hour").to_frame("points")
        tm.table(
            "Time of day (only the rows whose ID is a timestamp)",
            h,
            chart=barh(h.points, "Points by hour of day"),
        )

    # ---------- growth stage
    st = Sheet(
        wb,
        "Growth stage",
        "Growth stage at survey time",
        "Useful for understanding the data; do not use it as a model input, it won't exist for new areas.",
    )
    stt = counts(d.stage).rename_axis("stage")
    st.table("All points", stt, pct_cols=("share",), chart=barh(stt.points, "Growth stage"))
    ml = (
        d.groupby("land")
        .stage.apply(lambda s: (s == "(blank)").mean())
        .loc[land_order]
        .to_frame("share with blank stage")
    )
    st.table("Missing stage by land cover", ml, pct_cols=("share with blank stage",))
    for s in SEASONS:
        c = crop[crop.Season == s]
        t = pd.crosstab(c.label, c.stage).loc[c.label.value_counts().head(12).index]
        pct = t.div(t.sum(axis=1), axis=0) * 100
        st.table(
            f"{s}: stage by crop",
            t,
            heat=True,
            chart=heatmap(pct, f"{s}: stage mix per crop (%)", fmt="{:.0f}", cbar="%"),
        )

    # ---------- maps
    mp = Sheet(
        wb, "Maps", "Where the points are", "Longitude/latitude plots; no basemap or borders are in the file."
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
    for ax, (s, c) in zip(axes, SEASONS.items(), strict=True):
        sub = d[d.Season == s]
        ax.scatter(sub.Longitude, sub.Latitude, s=1, color=c, rasterized=True)
        ax.set_title(f"{s} ({len(sub):,})")
        ax.set_aspect(1 / np.cos(np.radians(29.5)))
    mp.chart(fig)
    fig, ax = plt.subplots(figsize=(8, 7))
    hb = ax.hexbin(d.Longitude, d.Latitude, gridsize=70, cmap=SEQ, mincnt=1, norm=LogNorm())
    fig.colorbar(hb, ax=ax, label="points per cell (log)", shrink=0.7)
    ax.set_title("Sampling density")
    ax.set_aspect(1 / np.cos(np.radians(29.5)))
    mp.chart(fig)
    mp.chart(small_maps(d, "land", list(land_order), "Land cover classes, both seasons"))
    for s in SEASONS:
        sub = d[d.Season == s]
        top = list(sub[sub.land == "Cropland"].label.value_counts().head(8).index)
        mp.chart(small_maps(sub, "label", top, f"{s}: top 8 crops"))

    # ---------- spatial structure
    sp = Sheet(
        wb,
        "Spatial structure",
        "Spatial clustering",
        "Nearby points usually share a label, so a random train/test split would look better than reality.",
    )
    q_ = d.groupby("Season").nn_m.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
    sp.table("Distance to nearest neighbour (metres)", q_)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.logspace(0, 5, 60)
    for s, c in SEASONS.items():
        ax.hist(d[d.Season == s].nn_m.clip(1, 1e5), bins=bins, histtype="step", lw=2, color=c, label=s)
    ax.set(xscale="log", xlabel="metres (log scale)", ylabel="points", title="Nearest-neighbour distance")
    ax.legend(frameon=False)
    sp.chart(fig)
    agg = d.groupby("Season")[["same_label", "same_land", "five_share", "same_district"]].mean()
    chance = d.groupby("Season").label.agg(lambda s: (s.value_counts(normalize=True) ** 2).sum())
    agg["same label by chance"] = chance
    agg.columns = [
        "nearest has same label",
        "nearest has same land cover",
        "same label among 5 nearest",
        "nearest is in same district",
        "same label by chance",
    ]
    sp.table("Neighbour agreement", agg, pct_cols=tuple(agg.columns))
    cls = d.groupby(["Season", "label"]).agg(
        points=("ID", "size"), agreement=("same_label", "mean"), median_nn_m=("nn_m", "median")
    )
    cls = cls[cls.points >= 300].reset_index().sort_values(["Season", "agreement"], ascending=[True, False])
    cls.columns = ["season", "label", "points", "nearest has same label", "median neighbour m"]
    sp.table("Agreement by label (300+ points)", cls, index=False, pct_cols=("nearest has same label",))

    # ---------- code column
    cd = Sheet(
        wb,
        "Code column",
        "Numeric Code column vs text labels",
        "If Code were reliable, each code would map to one label.",
    )
    ct = pd.crosstab(d.Code, d.land)[land_order]
    cd.table(
        "Code by land cover",
        ct,
        heat=True,
        chart=heatmap(ct, "Code vs land cover (log colour)", log=True, cbar="points"),
    )
    purity = d.groupby("Code").label.agg(
        points="size",
        labels="nunique",
        top=lambda s: s.value_counts().index[0],
        purity=lambda s: s.value_counts(normalize=True).iloc[0],
    )
    cd.table("Each code's most common label", purity, pct_cols=("purity",))

    # ---------- summary content
    km = agg["nearest has same label"]
    findings = [
        [
            "Size",
            f"{n:,} points, {d.Province.nunique()} provinces, {d.District.nunique()} districts, "
            f"{d.date.min():%d %b %Y} to {d.date.max():%d %b %Y}.",
        ],
        ["Seasons", ", ".join(f"{s}: {season_n[s]:,} ({season_n[s] / n:.0%})" for s in SEASONS) + "."],
        [
            "Imbalance",
            f"Cropland is {(d.land == 'Cropland').mean():.0%} of points; the smallest land class is "
            f"{lt.index[-1]} ({lt.points.iloc[-1]:,}).",
        ],
        [
            "Main crops",
            "; ".join(
                f"{s}: "
                + ", ".join(
                    f"{k} {v:.0%}"
                    for k, v in crop[crop.Season == s].label.value_counts(normalize=True).head(3).items()
                )
                for s in SEASONS
            )
            + " (share of that season's cropland points).",
        ],
        [
            "Labels",
            f"{d.Description.nunique()} raw descriptions reduce to {d.label.nunique()} labels; "
            f"{int((top_labels < 50).sum())} of those have fewer than 50 points. Merge or drop rare ones.",
        ],
        [
            "Dates",
            f"The Date column disagrees with the ID on {int((has_id & ~agree).sum()):,} rows, "
            f"{int((swapped & ~agree).sum()):,} of them by swapping day and month. Use the ID.",
        ],
        [
            "Code column",
            f"{int((purity.labels > 1).sum())} of {len(purity)} codes cover more than one label. Use the text labels.",
        ],
        ["Growth stage", f"Blank on {(d.stage == '(blank)').mean():.0%} of rows."],
        [
            "Clustering",
            f"The nearest point has the same label {km['Rabi']:.0%} of the time in Rabi and "
            f"{km['Kharif']:.0%} in Kharif. Hold out whole districts when evaluating.",
        ],
        [
            "Location checks",
            f"{len(out):,} points lie over 100 km from their district's median; see Data quality.",
        ],
    ]
    summary.table("Key findings", pd.DataFrame(findings, columns=["topic", "finding"]), index=False)
    summary.ws.column_dimensions["B"].width = 120
    for r in summary.ws.iter_rows(min_row=6):
        for cell in r:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    summary.ws.cell(summary.row, 1, "Sheets (click to open)").font = Font(size=12, bold=True)
    for k, ws in enumerate(wb.worksheets[1:], 1):
        cell = summary.ws.cell(summary.row + k, 1, ws.title)
        cell.hyperlink = f"#'{ws.title}'!A1"
        cell.font = Font(color="2A78D6", underline="single")
        summary.ws.cell(summary.row + k, 2, ws["A2"].value)

    for ws in wb.worksheets:
        ws.freeze_panes = "A4"
    wb.save(OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
    for f in findings:
        print(*f, sep=": ")


if __name__ == "__main__":
    build()
