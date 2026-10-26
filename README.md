# Sahel afebrile malaria case-finding

Survey-weighted, leave-one-country-out models to identify malaria RDT-positive children among those a fever-based testing rule would not test (DHS/MIS, seven Sahelian countries).

## Environment

```bash
uv venv .venv --python 3.11
uv sync
uv run python -m ipykernel install --user --name sahel-malaria --display-name "Python (sahel-malaria)"
```

Jupyter kernel: **`sahel-malaria`** (the project `.venv`). Select it in both notebooks.

## Run

Data are not in this repository. Register at the DHS Program, download the KR, HR, and GPS files for the seven countries into `DHS_clean/`, and do not ship those files with the code.

Phase 1 only (dataset lock and the afebrile sample-size table):

```bash
uv run python -m analysis.run_phase1
```

Full pipeline (seed 42). If `outputs/tables/metrics_loco_primary.csv` already exists, that primary leave-one-country-out fit is kept. The same command then writes the equal-country-weight table, the recalibration table, and redraws Figures 1–5 from the saved predictions. Figure S1 is left in place if `outputs/figures/figure_s1_workflow.png` already exists (the deposited file is hand-drawn).

```bash
uv run python -m analysis.run_all
```

The revision entry point writes the new tables without refitting Table 2:

```bash
uv run python -m analysis.revision
```

Notebooks use the `sahel-malaria` kernel. `notebooks/reproduce.ipynb` imports `analysis.*`. `notebooks/full_pipeline.ipynb` has the module source inlined; rebuild it with `uv run python notebooks/_build_full_pipeline.py` after editing `analysis/`. A top-to-bottom notebook run refits equal-country-weight, Senegal temporal validation, microscopy, haemoglobin, fever don't-know, and SHAP. It does not overwrite the primary metrics file and it does not replace the hand-drawn Figure S1. Those refits are the slow steps. This check did not re-time them.

Pinned packages are in `pyproject.toml` and exact versions in `uv.lock` (Python 3.11+, LightGBM, scikit-learn, NumPy, pandas, SHAP).

| Output | Writer |
| --- | --- |
| Cohort flow, 23 waves, small-event flags | `analysis.study_population` → `table2_flow.csv`, `table2_afebrile.csv` |
| Table 1 and predictor missingness | `analysis.figures_tables.table1_characteristics`, `table1_expanded` |
| Table 2, calibration bins, decision curves, subgroup metrics | `analysis.models_loco.run_loco` (`tag=primary`; not overwritten once written) |
| Equal-country-weight table | `analysis.sensitivity.equal_country_weight_loco` |
| Recalibration table | `analysis.sensitivity.recalibration_sensitivity` |
| Senegal 2020–21 temporal row | `analysis.models_loco.run_senegal_temporal` |
| Microscopy, haemoglobin, fever don't-know, >20% missingness | `analysis.sensitivity.run_sensitivity` |
| SHAP table and Figure 5 | `analysis.shap_explain.run_shap` |
| Figures 1–4 | `analysis.figures_tables.run_figures(regenerate_primary=True)` |
| Figure S1 | Hand-drawn file. Code draws a stand-in only if that file is absent |
| 17-of-28 count, decision-curve advantage range, excluded surveys | `analysis.figures_tables.write_reported_contrasts` |

Outputs: `outputs/tables`, `outputs/figures` (300 DPI). Child-level files do not keep GPS latitude or longitude; location enters the model only as a latitude band.
