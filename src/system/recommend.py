"""
Which system model to use: judged on all targets together, not target by target.

The targets' errors are in different units (% for balances, percentage points for rates), so each method's error on
a target is divided by the Chain's error on that target (the Chain: every target's own recommended model, fed the
earlier targets' forecasts). A ratio below 1 means better than the Chain on that target. The overall score is the
weighted geometric mean of these ratios across the targets (equal weights by default): 0.95 means 5% smaller errors
on a typical target.

A system model forecasts all targets together, so one model is recommended for the whole system (mixing models
target by target would break the links and identities between them). The rule:
- it must forecast every target (methods for a subset, or that use actual future values, are not candidates);
- it must not be much worse than the Chain on any target (ratio at most 1 + max_worse, default 1.25);
- it must beat the Chain overall by more than the tolerance (default 2%); otherwise the Chain is kept: it is the
  simplest, and each of its equations is the one recommended for that target alone.

The comparison uses the joint backtest: every method forecasts from the same origins. The system's out-of-sample
test covers the Chain only; when it exists, the gap between its out-of-sample and backtest errors is reported.

Settings (system.recommend): weights ({target: weight}), tolerance (0.02), max_worse (0.25).
"""
import json
import os

import numpy as np
import pandas as pd

NOT_CANDIDATES = {"Chain, actual inputs", "Total model"}
BASE = "Chain"
DESCRIBE = {
    "Chain": "each target's own recommended model, the targets forecast in order, each fed the earlier targets' forecasts",
    "Chain, reconciled": "the Chain with the parts adjusted so they add up to the separately forecast totals",
    "SUR chain": "the Chain's equations estimated jointly (seemingly unrelated regressions), using the correlation "
                 "of their surprises",
    "Selected structure (SUR)": "each target chooses drivers from the macro data and the other targets' past values; "
                                "the chosen equations estimated jointly and forecast together",
    "BVARX (all targets)": "a Bayesian VAR of all targets with macro drivers, cross-target effects shrunk toward zero",
    "BVARX": "a Bayesian VAR of all targets with macro drivers, cross-target effects shrunk toward zero",
    "VECM": "an error-correction model: long-run relations between the targets' levels pull them back together",
}


def defaults(scfg):
    r = (scfg or {}).get("recommend") or {}
    return {"weights": r.get("weights") or {}, "tolerance": float(r.get("tolerance", 0.02)),
            "max_worse": float(r.get("max_worse", 0.25))}


def recommend(LB, targets, scfg=None):
    """The overall comparison of the system models and the recommended one.

    Args:
        LB: the system leaderboard (target, method, test, units, avg_1_h..., ranked_on).
        targets: the system's target names (identity totals are not scored).
        scfg: system settings (recommend block).

    Returns:
        (table: one row per method, with its ratio on each target and the overall score; dict: the choice).
    """
    s = defaults(scfg)
    if LB is None or LB.empty:
        return pd.DataFrame(), {}
    col = LB["ranked_on"].iloc[0]
    hcols = [c for c in LB.columns if c.startswith("avg_1_")]
    bt = LB[(LB["test"] == "backtest") & LB["target"].isin(targets)]
    W = bt.pivot_table(index="method", columns="target", values=col, aggfunc="first")
    if BASE not in W.index:
        return pd.DataFrame(), {}
    if "Chain, reconciled" in W.index:                # targets it does not adjust keep the Chain's forecast
        W.loc["Chain, reconciled"] = W.loc["Chain, reconciled"].fillna(W.loc[BASE])
    tg = [t for t in targets if t in W.columns]
    R = W[tg].div(W.loc[BASE, tg], axis=1)
    w = np.array([float(s["weights"].get(t, 1.0)) for t in tg])
    rows = []
    for m in R.index:
        r = R.loc[m]
        full = r.notna().all() and m not in NOT_CANDIDATES
        score = float(np.exp(np.nansum(w * np.log(r.values)) / w[r.notna().values].sum())) if r.notna().any() else np.nan
        worst_t = r.idxmax() if r.notna().any() and m != BASE else ""
        row = {"method": m, "overall_vs_chain": score, "targets_scored": int(r.notna().sum()),
               "better_than_chain_on": int((r < 1).sum()), "worst_target": worst_t,
               "worst_ratio": float(r.max()) if r.notna().any() else np.nan,
               **{f"ratio_{t}": float(r[t]) if pd.notna(r[t]) else np.nan for t in tg},
               **{f"error_{t}": float(W.loc[m, t]) if pd.notna(W.loc[m, t]) else np.nan for t in tg}}
        if not full:
            row["eligible"], row["reason"] = False, ("uses the actual values of earlier targets (not available when "
                                                     "forecasting)" if m == "Chain, actual inputs" else
                                                     f"forecasts {int(r.notna().sum())} of {len(tg)} targets")
        elif m != BASE and r.max() > 1 + s["max_worse"]:
            row["eligible"], row["reason"] = False, (f"{(r.max() - 1) * 100:.0f}% worse than the Chain on {worst_t} "
                                                     f"(limit {s['max_worse'] * 100:.0f}%)")
        else:
            row["eligible"], row["reason"] = True, ""
        rows.append(row)
    T = pd.DataFrame(rows).sort_values(["eligible", "overall_vs_chain"], ascending=[False, True]).reset_index(drop=True)
    T.insert(0, "rank", range(1, len(T) + 1))
    el = T[T["eligible"]]
    best = el.iloc[0] if len(el) else None
    if best is not None and best["method"] != BASE and best["overall_vs_chain"] < 1 - s["tolerance"]:
        pick = best["method"]
        why = (f"{pick} has {(1 - best['overall_vs_chain']) * 100:.1f}% smaller errors than the Chain on a typical "
               f"target (better on {int(best['better_than_chain_on'])} of {len(tg)}), and is at most "
               f"{max(0.0, (best['worst_ratio'] - 1) * 100):.0f}% worse on any target.")
    else:
        pick = BASE
        if best is not None and best["method"] != BASE:
            why = (f"No system model beats the Chain overall by more than {s['tolerance'] * 100:.0f}% (the best, "
                   f"{best['method']}, is {(1 - best['overall_vs_chain']) * 100:.1f}% better on a typical target): the "
                   "Chain is kept, the simplest, with each target's own recommended model.")
        else:
            why = "The Chain is the most accurate system model overall."
    oos = LB[(LB["test"] == "oos") & (LB["method"] == BASE) & LB["target"].isin(tg)].set_index("target")[col]
    gap = {t: float(oos[t] / W.loc[BASE, t]) for t in tg if t in oos.index and W.loc[BASE, t] > 0}
    T["recommended"] = T["method"] == pick
    info = {"recommended": pick, "why": why, "basis": f"joint backtest, {col.replace('avg_1_', 'average error over 1-')} "
                                                     "quarters, relative to the Chain on each target",
            "metric": col, "targets": tg, "weights": {t: float(x) for t, x in zip(tg, w)},
            "tolerance": s["tolerance"], "max_worse": s["max_worse"],
            "description": DESCRIBE.get(pick, ""), "chain_oos_vs_backtest": gap,
            "best_per_target": {t: str(W[t].drop([m for m in NOT_CANDIDATES if m in W.index]).idxmin())
                                for t in tg if W[t].notna().any()},
            "horizons": hcols}
    return T, info


def write(sd, LB, targets, scfg=None, log=print):
    """Write system/1b_system_recommendation.csv and system/recommended.json. Returns (table, info)."""
    T, info = recommend(LB, targets, scfg)
    if len(T):
        T.round(4).to_csv(os.path.join(sd, "1b_system_recommendation.csv"), index=False)
        with open(os.path.join(sd, "recommended.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=1)
        log(f"System: recommended model {info['recommended']} - {info['why']}")
    return T, info


def load(sd, raw=None):
    """The recommendation of a finished run; computed from its leaderboard when an older run did not write it."""
    f = os.path.join(sd, "recommended.json")
    t = os.path.join(sd, "1b_system_recommendation.csv")
    if os.path.exists(f) and os.path.exists(t):
        with open(f, encoding="utf-8") as fh:
            return pd.read_csv(t), json.load(fh)
    lb = os.path.join(sd, "1_system_leaderboard.csv")
    if not os.path.exists(lb):
        return pd.DataFrame(), {}
    LB = pd.read_csv(lb)
    ch = os.path.join(sd, "0_chain.csv")
    tg = list(pd.read_csv(ch)["target"]) if os.path.exists(ch) else sorted(set(LB["target"]))
    return recommend(LB, tg, (raw or {}).get("system"))
