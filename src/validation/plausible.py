"""Scenario paths that cannot be right: a model that explodes under a scenario far from the history.

A probit or logit target can never leave 0-100%, but a model can still push it to 0.0000% or 100% - inside the
bounds, and absurd. A balance can be forecast to vanish or to grow tenfold in three years. These paths are
flagged (never removed: they show what the model does with that scenario), and the run says so, loudly when the
recommended model is one of them.

Rules (H = the target's history, L = its last value):
  balance (dlog): a forecast below L / 5 or above 5 x L
  rate or other level (probit, logit, diff): a forecast more than 1.5 x the history's range beyond its lowest
      or highest value, or (for a series that is always positive) below a twentieth of its lowest value
"""
import numpy as np
import pandas as pd


def flag(scen, level, form, log=print):
    """Mark implausible paths.

    Args:
        scen: scenario forecasts (model, scenario, date, balance_forecast). level: the target's history.
        form: the target form ('dlog', 'diff', 'probit', 'logit', ...).

    Returns:
        (scen with an 'implausible' column, DataFrame of the flagged model / scenario pairs).
    """
    if scen is None or not len(scen) or "balance_forecast" not in scen:
        return scen, pd.DataFrame(columns=["model", "scenario", "worst", "reason"])
    h = pd.Series(level).dropna().astype(float)
    if not len(h):
        return scen.assign(implausible=False), pd.DataFrame(columns=["model", "scenario", "worst", "reason"])
    v = scen["balance_forecast"].astype(float)
    last, lo_h, hi_h = float(h.iloc[-1]), float(h.min()), float(h.max())
    if str(form) == "dlog" and last > 0:
        lo, hi = last / 5, last * 5
        why = f"outside {lo:,.4g} - {hi:,.4g} (a fifth to five times the last value {last:,.4g})"
    else:
        rng = max(hi_h - lo_h, 1e-12)
        lo, hi = lo_h - 1.5 * rng, hi_h + 1.5 * rng
        if lo_h > 0:
            lo = max(lo, lo_h / 20)
        why = f"outside {lo:.4g} - {hi:.4g} (the history's range {lo_h:.4g} - {hi_h:.4g}, widened 1.5 times)"
    bad = ~np.isfinite(v) | (v < lo) | (v > hi)
    out = scen.assign(implausible=bad.values)
    rows = []
    for (m, s), g in out[out["implausible"]].groupby(["model", "scenario"], sort=False):
        x = g["balance_forecast"].astype(float)
        worst = x.iloc[int(np.nanargmax(np.abs(np.log(np.clip(np.abs(x.values), 1e-300, None) /
                                                        max(abs(last), 1e-300)))))] if len(x) else np.nan
        rows.append({"model": m, "scenario": s, "first_quarter": g["date"].iloc[0], "worst": worst, "reason": why})
    F = pd.DataFrame(rows, columns=["model", "scenario", "first_quarter", "worst", "reason"])
    if len(F):
        log(f"  IMPLAUSIBLE SCENARIO PATHS: {F['model'].nunique()} model(s) go far outside the history in "
            f"{F['scenario'].nunique()} scenario(s) ({why}), e.g. "
            + "; ".join(f"{r.model} in {r.scenario} from {r.first_quarter} (reaches {r.worst:.4g})"
                        for r in F.head(3).itertuples())
            + ". Check those scenarios' values; the paths are marked 'implausible' in comparison/"
              "6_scenario_forecasts.csv and listed in comparison/16_implausible_paths.csv")
    return out, F
