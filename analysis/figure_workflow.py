"""Figure 1: study design, nested validation and evaluation workflow.

All counts are read from the saved flow table and analytic file.
Writes a vector PDF and a 600 DPI PNG to ``outputs/figures/final``.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

from analysis.config import DATA_DIR, FIGURES, LGBM_GRID, TABLES
from analysis.sensitivity import recalibration_split

FINAL = FIGURES / "final"
INK = "#14263F"
EDGE = "#2B3A4F"
CREAM, GREEN, BLUE = "#F5E8CF", "#D3E0CC", "#C6DBF2"
PURPLE, SALMON, TEAL, GOLD = "#D5CAEA", "#E8BBAE", "#AFCDD5", "#F1DBA4"
SIDE = "#F4F4F4"
ORDER = ["Burkina Faso", "Gambia", "Mali", "Mauritania", "Niger", "Nigeria", "Senegal"]
SHORT = ["Burkina\nFaso", "The\nGambia", "Mali", "Maurit-\nania", "Niger", "Nigeria", "Senegal"]


def counts() -> dict:
    ids = {"survey_year": str, "recode": str}
    flow = pd.read_csv(TABLES / "table2_flow.csv", dtype=ids)
    waves = pd.read_csv(TABLES / "table2_afebrile.csv", dtype=ids)
    keys = ["country", "survey_year", "recode"]
    inc = flow.merge(waves[keys], on=keys)
    step = inc.groupby("step")["n"].sum()
    a = pd.read_parquet(DATA_DIR / "analytic.parquet")
    preds = pd.read_parquet(DATA_DIR / "predictions_primary.parquet")
    ev, tr = a[a["eval_sample"]], a[a["train_sample"]]
    cal_n = eval_n = 0
    cal_psu: set[str] = set()
    for _, g, mask in recalibration_split(preds):
        cal_n += int(mask.sum())
        eval_n += int((~mask).sum())
        cal_psu |= set(g.loc[mask, "psu"].astype(str))
    half = ev[~ev["psu"].astype(str).isin(cal_psu)]
    unknown = ev.shape[0]
    h22 = a.loc[a["in_age"] & a["rdt"].notna(), "h22"]
    return {
        "waves": len(waves),
        "kr": int(step["0_kr_rows"]),
        "age": int(step["1_age_6_59"]),
        "rdt": int(step["2_valid_rdt"]),
        "known": unknown,
        "dk": int((h22 == 8).sum()),
        "fever": int((ev["fever"] == 1).sum()),
        "afebrile": int((ev["fever"] == 0).sum()),
        "train": len(tr),
        "train_pos": int((tr["rdt"] == 1).sum()),
        "by_country": tr.groupby("country").size().to_dict(),
        "waves_by_country": waves.groupby("country").size().to_dict(),
        "cal_n": cal_n,
        "eval_n": eval_n,
        "half_all": len(half),
        "senegal_test": int(((tr["country"] == "Senegal") & tr["survey_year"].astype(str).str.contains("2020")).sum()),
    }


def box(ax, x, y, w, h, color, title, body="", *, fs=8.0, dashed=False, align="center"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y - h), w, h, boxstyle="round,pad=0,rounding_size=1.1",
            linewidth=1.0, edgecolor=EDGE, facecolor=color, linestyle="--" if dashed else "-",
        )
    )
    tx = x + w / 2 if align == "center" else x + 1.4
    if not body:
        ax.text(tx, y - h / 2, title, ha=align, va="center", fontsize=fs, color=INK, fontweight="bold", linespacing=1.35)
        return
    ax.text(tx, y - 1.0, title, ha=align, va="top", fontsize=fs, color=INK, fontweight="bold", linespacing=1.3)
    ax.text(tx, y - 1.0 - 2.1 * (title.count("\n") + 1), body, ha=align, va="top", fontsize=fs - 0.8, color=INK, linespacing=1.4)


def arrow(ax, x0, y0, x1, y1, dashed=False):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.1, shrinkA=0, shrinkB=0, linestyle="--" if dashed else "-"),
    )


def draw() -> None:
    c = counts()
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    # Data units: 100 wide. Page text width is about 6.3 in.
    W, H = 6.9, 9.4
    top = 100 * H / W
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, top)
    ax.axis("off")

    ax.text(50, top - 1.4, "Figure 1. Study design, model development and evaluation workflow",
            ha="center", va="top", fontsize=10, fontweight="bold", color=INK)

    # ---- cohort flow (left) with exclusions (right)
    xm, wm, xs, ws = 3, 55, 63, 34
    mid = xm + wm / 2
    y = top - 4.6
    rows = [
        (CREAM, 6.6, "27 DHS/MIS survey waves, 7 Sahelian countries", "Child (KR), household (HR) and GPS files"),
        (GREEN, 8.0, f"{c['waves']} eligible waves: {c['kr']:,} child records",
         "Child recode merged with household RDT result (hml35;\nsh212 in Senegal 2008-09) on cluster, household, line"),
        (BLUE, 5.0, f"Aged 6-59 months: {c['age']:,}", ""),
        (BLUE, 5.0, f"Valid RDT result: {c['rdt']:,}", ""),
        (BLUE, 7.4, f"Known fever status: {c['known']:,}",
         f"Febrile (h22 = 1): {c['fever']:,}\nAfebrile (h22 = 0): {c['afebrile']:,}"),
    ]
    excl = [
        ("4 waves excluded", "Mali 2010: no child recode\nNigeria 2010: no usable age\nSenegal 2018, 2019: no RDT"),
        (f"Not aged 6-59 months: {c['kr'] - c['age']:,}", ""),
        (f"No valid RDT: {c['age'] - c['rdt']:,}", ""),
        (f"Fever status unknown: {c['rdt'] - c['known']:,}", f"(including {c['dk']} \"don't know\")"),
        ("Not used to train or test models",
         f"Febrile: {c['fever']:,}\nRecent antimalarial: {c['afebrile'] - c['train']} (0.15%)\nBoth enter decision curves"),
    ]
    gap = 3.4
    for i, (color, h, title, body) in enumerate(rows):
        box(ax, xm, y, wm, h, color, title, body)
        y_next = y - h - gap
        arrow(ax, mid, y - h, mid, y_next)
        ymid = y - h - gap / 2
        et, eb = excl[i]
        eh = 3.4 if not eb else 3.5 + 1.9 * (eb.count("\n") + 1)
        if i == 0:
            eh = 9.8
        arrow(ax, mid, ymid, xs, ymid)
        box(ax, xs, ymid + eh / 2, ws, eh, SIDE, et, eb, fs=7.4)
        y = y_next
    box(ax, xm, y, wm, 7.6, GOLD, f"Analysis sample: {c['train']:,} afebrile children",
        f"{c['train_pos']:,} RDT-positive (outcome). Predictors need no blood\ntest: child, household, geography, survey month")
    y_an = y - 7.6
    arrow(ax, mid, y_an, mid, y_an - 2.6)

    # ---- nested leave-one-country-out panel
    y = y_an - 2.6
    ph = 36.5
    box(ax, 3, y, 94, ph, "#FBFBFB", "", "")
    ax.text(50, y - 1.0, "Nested validation: 7 outer leave-one-country-out folds", ha="center", va="top",
            fontsize=8.6, fontweight="bold", color=INK)
    gx, gy, cw, rh = 12.5, y - 9.0, 6.2, 2.75
    for j, (name, short) in enumerate(zip(ORDER, SHORT)):
        ax.text(gx + cw * j + cw / 2, gy + 0.5, short, ha="center", va="bottom", fontsize=6.3, color=INK, linespacing=1.05)
    for i in range(7):
        ax.text(gx - 0.8, gy - rh * i - rh / 2, f"Fold {i + 1}", ha="right", va="center", fontsize=6.6, color=INK)
        for j in range(7):
            test = i == j
            ax.add_patch(Rectangle((gx + cw * j + 0.2, gy - rh * (i + 1) + 0.2), cw - 0.4, rh - 0.4,
                                   facecolor="#B5533C" if test else TEAL, edgecolor="white", lw=0.5))
            if test:
                ax.text(gx + cw * j + cw / 2, gy - rh * i - rh / 2, "test", ha="center", va="center",
                        fontsize=6.3, color="white", fontweight="bold")
    base = gy - rh * 7
    for j, name in enumerate(ORDER):
        ax.text(gx + cw * j + cw / 2, base - 0.4, f"{c['by_country'][name]:,}\n({c['waves_by_country'][name]} w)",
                ha="center", va="top", fontsize=6.0, color=INK)
    ax.text(gx - 0.8, base - 0.4, "children\n(waves)", ha="right", va="top", fontsize=6.0, color=INK)

    bx, bw = 59.5, 35.5
    box(ax, bx, y - 4.6, bw, 17.6, SALMON, "Inside each fold: inner tuning",
        "Among the 6 training countries,\nleave one out in turn (6 inner\nsplits). Choose 1 of "
        f"{len(LGBM_GRID)} LightGBM\nsettings by mean weighted AUC.\nElastic net fixed (C = 1,\nl1 ratio = 0.5)",
        fs=7.8)
    arrow(ax, bx + bw / 2, y - 22.2, bx + bw / 2, y - 23.8)
    box(ax, bx, y - 23.8, bw, 11.9, TEAL, "Refit and test",
        "Refit on all 6 training countries;\napply once to the held-out\ncountry. Its labels are never\nused for tuning",
        fs=7.8)

    # ---- three evaluation branches
    y_panel = y - ph
    yb = y_panel - 5.2
    xs3, w3 = [3, 35.3, 67.6], 29.4
    arrow(ax, xs3[0] + w3 / 2, y_panel, xs3[0] + w3 / 2, yb)
    arrow(ax, xs3[1] + w3 / 2, y_panel, xs3[1] + w3 / 2, yb)
    ax.text(xs3[0] + w3 / 2 + 1, y_panel - 2.4, "as predicted", fontsize=7, color=INK, va="center")
    ax.text(xs3[1] + w3 / 2 + 1, y_panel - 2.4, "50/50 split by cluster,\nwithin each held-out country",
            fontsize=7, color=INK, va="center")

    box(ax, xs3[0], yb, w3, 17.6, PURPLE, "Transport performance\n(primary)",
        f"All {c['train']:,} afebrile\nAUC, O/E, slope, intercept\n500 cluster bootstraps\nCalibration plots\nWealth and urban/rural\nsubgroups", fs=7.6)
    box(ax, xs3[1], yb, w3, 8.6, CREAM, "Calibration half",
        f"{c['cal_n']:,} afebrile\nFit intercept (and Platt)", fs=7.6)
    arrow(ax, xs3[1] + w3 / 2, yb - 8.6, xs3[1] + w3 / 2, yb - 10.6)
    box(ax, xs3[1], yb - 10.6, w3, 16.2, GREEN, "Evaluation half",
        f"AUC, O/E: {c['eval_n']:,} afebrile\n\nDecision curves (5-40%):\n{c['half_all']:,} children aged\n6-59 months, febrile and\nafebrile", fs=7.6)

    # SHAP and temporal validation: separate models, taken from the analysis sample.
    box(ax, xs3[2], yb, w3, 14.6, SIDE, "Separate: SHAP",
        f"One pooled LightGBM on\nall {c['train']:,} children\n(fixed setting; not a\nLOCO model). 4,000\nrandom rows explained",
        fs=7.6, dashed=True)
    box(ax, xs3[2], yb - 16.6, w3, 10.2, SIDE, "Separate: temporal",
        f"Senegal 2008-17 models\ntested on Senegal\n2020-21 (n = {c['senegal_test']:,})",
        fs=7.6, dashed=True)
    xr = 98.6
    ya = y_an + 3.8
    ax.plot([xm + wm, xr, xr], [ya, ya, yb - 21.7], color=EDGE, lw=1.0, ls="--")
    arrow(ax, xr, yb - 7.3, xs3[2] + w3, yb - 7.3, dashed=True)
    arrow(ax, xr, yb - 21.7, xs3[2] + w3, yb - 21.7, dashed=True)

    FINAL.mkdir(parents=True, exist_ok=True)
    fig.savefig(FINAL / "figure1_workflow.pdf", facecolor="white")
    fig.savefig(FINAL / "figure1_workflow.png", dpi=600, facecolor="white")
    plt.close(fig)
    print("lowest box edge (data units):", round(yb - 26.8, 1))


if __name__ == "__main__":
    draw()
