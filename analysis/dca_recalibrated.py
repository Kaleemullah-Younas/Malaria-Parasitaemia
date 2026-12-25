"""Decision curves after within-country intercept-only recalibration.

Each held-out country is split 50/50 by survey cluster (same halves as
``sensitivity.recalibration_sensitivity``). The intercept is fitted on afebrile
children in one half; net benefit is computed on all children aged 6-59 months
(febrile and afebrile) in the other half. LOCO models are not changed.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analysis.config import DATA_DIR, TABLES, ensure_dirs
from analysis.models_loco import CAT_COLS, NUM_COLS, _fit_lgb, _xy, dca_curves
from analysis.sensitivity import _expit, _intercept_recal, _logit, recalibration_split

KEY = ["country", "survey_year", "recode", "caseid", "b16"]


def _afebrile_scores(analytic: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """Evaluation sample with a LOCO LightGBM score on every afebrile child.

    Saved predictions cover the training sample. Afebrile children left out of
    training (recorded antimalarial) are scored by refitting the fold model with
    its saved hyperparameters; the refit must reproduce the saved scores.
    """
    ev = analytic.loc[analytic["eval_sample"]].merge(
        preds[KEY + ["p_lgb"]], on=KEY, how="left", validate="one_to_one"
    )
    metrics = pd.read_csv(TABLES / "metrics_loco_primary.csv")
    params = metrics.loc[metrics["model"] == "lightgbm"].set_index("country")["params"]
    train = analytic.loc[analytic["train_sample"]]
    for country, g in ev.groupby("country"):
        need = g.index[g["fever"].eq(0) & g["p_lgb"].isna()]
        if len(need) == 0:
            continue
        tr = train[train["country"] != country]
        Xtr, ytr, wtr = _xy(tr)
        num = [c for c in NUM_COLS if c in tr.columns]
        cat = [c for c in CAT_COLS if c in tr.columns]
        model = _fit_lgb(Xtr, ytr, wtr, num, cat, json.loads(params[country]))
        saved = preds[preds["country"] == country]
        gap = np.abs(model.predict_proba(_xy(saved)[0])[:, 1] - saved["p_lgb"].to_numpy()).max()
        if gap > 1e-6:
            raise RuntimeError(f"{country}: refit does not reproduce saved scores (max gap {gap:.2e})")
        ev.loc[need, "p_lgb"] = model.predict_proba(_xy(ev.loc[need])[0])[:, 1]
    return ev


def recalibrated_evaluation_half(analytic=None, preds=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (evaluation-half children with raw and recalibrated scores, fitted shifts)."""
    if analytic is None:
        analytic = pd.read_parquet(DATA_DIR / "analytic.parquet")
    if preds is None:
        preds = pd.read_parquet(DATA_DIR / "predictions_primary.parquet")
    ev = _afebrile_scores(analytic, preds)
    frames, shifts = [], []
    for country, g, cal_mask in recalibration_split(preds):
        cal = g.loc[cal_mask]
        shift = _intercept_recal(cal["rdt"].to_numpy(), _logit(cal["p_lgb"].to_numpy()), cal["weight"].fillna(0).to_numpy())
        half = ev[(ev["country"] == country) & ~ev["psu"].astype(str).isin(set(cal["psu"].astype(str)))].copy()
        half["p_raw"] = half["p_lgb"]
        half["p_recal"] = np.where(half["p_raw"].notna(), _expit(_logit(half["p_raw"].fillna(0.5).to_numpy()) + shift), np.nan)
        frames.append(half)
        shifts.append({"country": country, "intercept_shift": shift, "n_eval_all": len(half), "rdt_pos_eval_all": int((half["rdt"] == 1).sum())})
    return pd.concat(frames, ignore_index=True), pd.DataFrame(shifts)


def run_recalibrated_dca(analytic=None, preds=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dirs()
    half, shifts = recalibrated_evaluation_half(analytic, preds)
    curves, summary = [], []
    for country, g in half.groupby("country"):
        for label, col in [("recalibrated", "p_recal"), ("uncalibrated", "p_raw")]:
            d = dca_curves(g["rdt"].to_numpy(), g["fever"].to_numpy(), g[col].to_numpy(), g["weight"].to_numpy(), g["fever"].eq(0).to_numpy())
            d["country"], d["model"], d["scores"] = country, "lightgbm", label
            curves.append(d)
            gain = d["nb_fever_plus_model"] - d["nb_fever"]
            beat = d.loc[gain > 1e-6, "threshold"]
            best_other = d[["nb_none", "nb_all", "nb_fever"]].max(axis=1)
            top = d.loc[d["nb_fever_plus_model"] - best_other > 1e-6, "threshold"]
            summary.append(
                {
                    "country": country,
                    "scores": label,
                    "n_thresholds_above_fever": len(beat),
                    "above_fever_min": beat.min(),
                    "above_fever_max": beat.max(),
                    "n_thresholds_above_all_strategies": len(top),
                    "above_all_min": top.min(),
                    "above_all_max": top.max(),
                    "max_gain_over_fever": gain.max(),
                    **{f"gain_at_{int(t * 100)}": float(gain[np.isclose(d["threshold"], t)].iloc[0]) for t in (0.05, 0.10, 0.20, 0.30, 0.40)},
                }
            )
    curves = pd.concat(curves, ignore_index=True)
    summary = pd.DataFrame(summary).merge(shifts, on="country")
    curves.to_csv(TABLES / "dca_recalibrated.csv", index=False)
    summary.to_csv(TABLES / "dca_recalibrated_summary.csv", index=False)
    return curves, summary


if __name__ == "__main__":
    print(run_recalibrated_dca()[1].to_string(index=False))
