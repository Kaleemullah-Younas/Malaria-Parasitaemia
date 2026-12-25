"""Published (accepted-version) figures, Table 1, supplementary tables and captions.

Figures go to ``outputs/figures/final`` with the numbering used in the article.
"""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

from analysis.config import DATA_DIR, FIGURES, REPORTS, TABLES, ensure_dirs
from analysis.dca_recalibrated import recalibrated_evaluation_half, run_recalibrated_dca
from analysis.figure_workflow import draw
from analysis.figures_tables import figure2_dca, figure4_subgroup_dca

PUBLISHED = FIGURES / "final"
TABLE1_COUNTRIES = ["Burkina Faso", "Gambia", "Mali", "Mauritania", "Niger", "Nigeria", "Senegal"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def table1_main(analytic: pd.DataFrame) -> pd.DataFrame:
    """Every primary predictor with percentage missing, afebrile sample, by country."""
    df = analytic.loc[analytic["train_sample"]]
    groups = {c: df[df["country"] == c] for c in TABLE1_COUNTRIES}
    rows: list[dict] = []

    def add(label: str, fn, section: bool = False) -> None:
        rows.append({"Characteristic": label, "section": int(section), **{c: fn(g) for c, g in groups.items()}})

    def wmean(g: pd.DataFrame, values: pd.Series) -> float:
        ok = values.notna()
        return float(np.average(values[ok].astype(float), weights=g.loc[ok, "weight"]))

    def numeric(col: str, scale: float = 1.0, digits: int = 1):
        def f(g):
            v = pd.to_numeric(g[col], errors="coerce")
            return f"{scale * wmean(g, v):.{digits}f} [{100 * v.isna().mean():.1f}]"

        return f

    def share(col: str, level):
        def f(g):
            s = g[col]
            return f"{100 * wmean(g, (s == level).astype(float).where(s.notna())):.1f}"

        return f

    def missing(col: str):
        def f(g):
            s = g[col]
            gone = s.isna() | (s.astype(str) == "missing")
            return f"{100 * wmean(g, gone.astype(float)):.1f}"

        return f

    add("Afebrile children, n", lambda g: f"{len(g):,}")
    add("RDT-positive, n", lambda g: f"{int((g['rdt'] == 1).sum()):,}")
    add("RDT positivity, %", lambda g: f"{100 * wmean(g, g['rdt']):.1f}")
    add("Child", lambda g: "", True)
    add("Age, months", numeric("age_months"))
    add("Female, %", numeric("female", 100))
    add("Household", lambda g: "", True)
    add("Wealth quintile, mean", numeric("wealth", digits=2))
    add("Urban residence, %", numeric("urban", 100))
    add("Household members, mean", numeric("hhsize"))
    add("Improved water, %", numeric("water_improved", 100))
    add("Improved sanitation, %", numeric("toilet_improved", 100))
    add("Owns a bed-net, %", numeric("net_own", 100))
    add("Child slept under net, %", numeric("net_used", 100))
    add("Maternal education, %", lambda g: "", True)
    for code, label in enumerate(["None", "Primary", "Secondary", "Higher"]):
        add(f"  {label}", share("educ", code))
    add("  Missing", missing("educ"))
    for col, title in [("floor_grp", "Floor"), ("wall_grp", "Wall"), ("roof_grp", "Roof")]:
        add(f"{title} material, %", lambda g: "", True)
        for level in ["natural", "rudimentary", "finished", "other"]:
            add(f"  {level.capitalize()}", share(col, level))
        add("  Missing", missing(col))
    add("Latitude band, %", lambda g: "", True)
    for level in ["sahel", "sudan", "guinean"]:
        add(f"  {level.capitalize()}", share("lat_band", level))
    add("  Missing", missing("lat_band"))
    add("Nigeria Sahel band, %", numeric("sahel_nigeria", 100))
    add("Survey month, %", lambda g: "", True)
    for number, label in enumerate(MONTHS, start=1):
        add(f"  {label}", share("month", number))
    add("  Missing", missing("month"))
    add("Month sine, mean", numeric("month_sin", digits=2))
    add("Month cosine, mean", numeric("month_cos", digits=2))

    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "table1_main.csv", index=False)
    return out


def write_captions(half: pd.DataFrame) -> None:
    text = f"""# Figure captions (accepted version)

**Figure 1.** Study design, model development and evaluation. Side boxes give exclusions. Each of the seven outer folds holds out one country; hyperparameters are tuned by leaving out one of the six training countries at a time. Decision curves use the evaluation half after recalibration. SHAP and temporal validation use separate models.

**Figure 2.** Calibration of the primary LightGBM model in leave-one-country-out validation (predictions before recalibration).

**Figure 3.** Decision curves after intercept-only recalibration, on the evaluation half of each held-out country (all children aged 6-59 months with a valid RDT, febrile and afebrile; total n = {len(half):,}).

**Figure 4.** Calibration by wealth quintile, pooled leave-one-country-out predictions before recalibration.

**Figure 5.** Decision curves by wealth quintile (A) and urban/rural residence (B), afebrile children in the evaluation half, recalibrated predictions.

**Figure 6.** SHAP attribution for the separate pooled training LightGBM (A, bar; B, beeswarm).

**Supplementary Figure S1.** Decision curves using predictions before recalibration, all children in each held-out country.
"""
    REPORTS.joinpath("figure_captions.md").write_text(text, encoding="utf-8")


def run_final_outputs() -> None:
    ensure_dirs()
    PUBLISHED.mkdir(parents=True, exist_ok=True)
    analytic = pd.read_parquet(DATA_DIR / "analytic.parquet")
    table1_main(analytic)
    curves, _ = run_recalibrated_dca(analytic)
    half, _ = recalibrated_evaluation_half(analytic)
    draw()
    main = curves[curves["scores"] == "recalibrated"]
    figure2_dca(main, analytic=half.assign(eval_sample=True), stem="final/figure3_dca")
    recal = half[half["train_sample"]].assign(p_lgb=lambda d: d["p_recal"])
    figure4_subgroup_dca(analytic, recal, name="final/figure5_subgroup_dca.png")
    copies = {
        "figure1_calibration_a.png": "figure2_calibration_a.png",
        "figure1_calibration_b.png": "figure2_calibration_b.png",
        "figure3_wealth_calibration.png": "figure4_wealth_calibration.png",
        "figure5_shap_bar.png": "figure6_shap_bar.png",
        "figure5_shap_beeswarm.png": "figure6_shap_beeswarm.png",
        "figure2_dca_a.png": "figure_s1_dca_uncalibrated_a.png",
        "figure2_dca_b.png": "figure_s1_dca_uncalibrated_b.png",
    }
    for source, target in copies.items():
        shutil.copyfile(FIGURES / source, PUBLISHED / target)
    for extra in ("figure3_dca.png", "figure3_dca_legend.png"):
        (PUBLISHED / extra).unlink(missing_ok=True)
    write_captions(half)


if __name__ == "__main__":
    run_final_outputs()
