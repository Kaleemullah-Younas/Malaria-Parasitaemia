# Malaria case finding among afebrile children in the Sahel

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
[![DOI](https://zenodo.org/badge/github/1342760359.svg)](https://doi.org/10.5281/zenodo.25634087)

Analysis code for the article accepted by the *Journal of Precision Medicine and Artificial Intelligence*:

> **Case Finding for Malaria RDT Positivity Among Children a Fever-Based Testing Rule Would Not Test: Leave-One-Country-Out Validation and Local Recalibration of a Prediction Model in Sahelian DHS and MIS Surveys**
> Kaleemullah Younas

## Overview

Malaria testing is usually triggered by fever, so children who are rapid diagnostic test (RDT)-positive without a reported fever are not tested. This project asks whether household, socioeconomic, geographic and seasonal information can rank those children for extra testing, on top of the fever rule.

- **Data:** 23 DHS and MIS survey waves from Burkina Faso, The Gambia, Mali, Mauritania, Niger, Nigeria and Senegal; 93,196 afebrile children aged 6-59 months with a valid RDT.
- **Models:** survey-weighted LightGBM (primary) and elastic-net logistic regression (comparator).
- **Validation:** leave-one-country-out, with hyperparameters tuned only inside the training countries.
- **Evaluation:** discrimination, calibration, recalibration, decision-curve net benefit, wealth and urban/rural subgroups, SHAP.

## Main findings

| Question | Result |
| --- | --- |
| Can the model rank afebrile children? | Moderately. LightGBM AUC 0.56 to 0.71 across held-out countries. |
| Does calibration transfer between countries? | No. Observed-to-expected ratio from 0.08 (Senegal) to 2.28 (Burkina Faso). |
| Does local recalibration help? | An intercept shift brought observed-to-expected close to 1 without changing AUC. |
| Is there net benefit over the fever rule? | After local recalibration: at thresholds of 5-40% in Burkina Faso, Mali and Nigeria, and 5-24% in Niger. Not in Senegal, The Gambia or Mauritania. |

The outcome is RDT positivity, not confirmed parasitaemia. Recalibration needs labelled local data. The model is a research tool for programme case finding, **not a clinical diagnostic**, and it has not been tested in operational use.

## Study design

![Study design, model development and evaluation workflow](outputs/figures/final/figure1_workflow.png)

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or later.

```bash
git clone https://github.com/Kaleemullah-Younas/Malaria-Parasitaemia.git
cd Malaria-Parasitaemia
uv sync
```

The survey files are not included. Get them from the DHS Program and place them in `DHS_clean/` as described in [DATA.md](DATA.md). Then run the full pipeline (random seed 42):

```bash
uv run python -m analysis.run_all
```

The first run fits and tunes every model, so it takes a while. Later runs reuse the saved primary fit.

| Command | Purpose |
| --- | --- |
| `uv run python -m analysis.run_all` | Everything, from DHS files to published figures |
| `uv run python -m analysis.study_population` | Survey inventory, merge and cohort counts only |
| `uv run python -m analysis.revision` | Sensitivity analyses and published figures, without refitting the primary model |

### Notebooks

```bash
uv run python -m ipykernel install --user --name sahel-malaria --display-name "Python (sahel-malaria)"
```

- [`notebooks/reproduce.ipynb`](notebooks/reproduce.ipynb) imports the `analysis` package.
- [`notebooks/full_pipeline.ipynb`](notebooks/full_pipeline.ipynb) has the source inlined. Rebuild it with `uv run python notebooks/_build_full_pipeline.py` after editing `analysis/`.

## Repository layout

```text
analysis/          Pipeline source (data loading, models, sensitivity analyses, figures)
notebooks/         Reproduction notebooks
outputs/figures/   Published figures (in final/), numbered as in the article
outputs/tables/    Aggregate results behind the tables and figures
reports/           Dataset lock record, figure captions, DHS acknowledgement
DATA.md            How to obtain the survey data
```

## Where each result comes from

| Article item | Code | Output |
| --- | --- | --- |
| Figure 1, study design | `analysis/figure_workflow.py` | `figures/final/figure1_workflow.pdf`, `.png` |
| Table 1, predictors and missingness | `analysis/final_outputs.py` | `tables/table1_main.csv` |
| Table 2, leave-one-country-out performance | `analysis/models_loco.py` | `tables/metrics_loco_primary.csv` |
| Figure 2, calibration | `analysis/figures_tables.py` | `figures/final/figure2_calibration_*.png` |
| Figures 3 and 5, decision curves | `analysis/dca_recalibrated.py` | `figures/final/figure3_dca_*.png`, `figure5_subgroup_dca.png`, `tables/dca_recalibrated*.csv` |
| Figure 4, calibration by wealth | `analysis/figures_tables.py` | `figures/final/figure4_wealth_calibration.png` |
| Figure 6, SHAP | `analysis/shap_explain.py` | `figures/final/figure6_shap_*.png`, `tables/shap_importance.csv` |
| Subgroup metrics | `analysis/figures_tables.py` | `tables/table_s3_subgroup_metrics.csv` |
| Recalibration, equal country weights | `analysis/sensitivity.py` | `tables/sensitivity_recalibration.csv`, `metrics_loco_equal_country_weight.csv` |
| Microscopy, haemoglobin, fever "don't know" | `analysis/sensitivity.py` | `tables/sensitivity_*.csv` |
| Senegal temporal validation | `analysis/models_loco.py` | `tables/senegal_temporal.csv` |

Paths in the last column are under `outputs/`.

## Data and ethics

This is a secondary analysis of de-identified DHS Program files. The surveys were approved by the ICF Institutional Review Board and host-country ethics bodies. No survey records are included here; see [DATA.md](DATA.md).

## Citation

Please cite the article and this repository. Citation metadata is in [CITATION.cff](CITATION.cff) (GitHub shows it under "Cite this repository"). The version of the code used in the article (v1.0.0) is archived at [doi.org/10.5281/zenodo.25634088](https://doi.org/10.5281/zenodo.25634088).

## License

Code is released under the [MIT License](LICENSE). The license does not cover DHS Program data, which remain subject to the DHS terms of use. For questions, open a GitHub issue.
