"""Sensitivity analyses plus published figures and tables. Does not refit primary Table 2."""

from __future__ import annotations

from analysis.config import DATA_DIR, ensure_dirs
from analysis.figures_tables import run_figures
from analysis.final_outputs import run_final_outputs
from analysis.sensitivity import run_revision_sensitivities


def main() -> None:
    ensure_dirs()
    analytic = None
    path = DATA_DIR / "analytic.parquet"
    if path.exists():
        import pandas as pd

        analytic = pd.read_parquet(path)
    print("=== Sensitivities (equal-country weight, recalibration, antimalarial n) ===")
    run_revision_sensitivities(analytic)
    print("=== Tables, published figures and captions ===")
    run_figures(regenerate_primary=False)
    run_final_outputs()
    print("Outputs written. Primary metrics_loco_primary.csv was not overwritten.")


if __name__ == "__main__":
    main()
