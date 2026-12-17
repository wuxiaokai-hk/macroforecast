"""
Does each model have enough data? A model is judged on the smallest sample it is trained on: in the rolling backtest
the first origin's window (estimation start to the first backtest origin), which is shorter than the full history.

Minimum quarters (settings data_needs.minimum override them by family):
- linear models (ARDL, error-correction, auto-ARDL, literature, hybrid, data-driven): at least
  data_needs.per_coefficient (5) quarters for every coefficient estimated (constant, own lags, drivers and their lags,
  one-off dummies), and never fewer than 20;
- Statistical time series (Theta, ARIMA, ETS): as linear models, never fewer than 16; benchmarks: 12;
- machine learning: 60 (and 10 per input); regime switching: 60; deep learning: 80;
- AI foundation models: 12 (pre-trained: they only need a context window);
- combinations that learn weights from past errors: as many backtest origins as their window (16 by default);
  horizon combinations: 8 origins.

data_needs.mode: flag (default) - every model runs; one short of data is flagged in the model comparison
("enough_data", "data_note") and not recommended (recommend.allow_data_hungry: true to allow it); skip - such models
are not run at all (judged before fitting, from their drivers).
"""
import numpy as np
import pandas as pd

FAMILY_MIN = {"Benchmark": 12, "Statistical time series": 16, "AI foundation model": 12, "Machine learning": 60,
              "Deep learning": 80, "Regime switching": 60, "Literature": 20, "Data-driven": 20, "Hybrid": 20,
              "Explanatory": 20, "Horizon combination": 0, "Censored (zeros)": 24, "Financial (direct)": 24}
LINEAR = {"Benchmark", "Literature", "Data-driven", "Hybrid", "Explanatory", "Statistical time series", "Auto ARDL",
          "Censored (zeros)", "Financial (direct)", ""}


def settings(cfg):
    d = cfg.get("data_needs") or {}
    return {"mode": str(d.get("mode", "flag")).lower(), "per_coefficient": float(d.get("per_coefficient", 5)),
            "minimum": {**FAMILY_MIN, **(d.get("minimum") or {})}}


def sample_sizes(ctx):
    """(full estimation sample, smallest training sample = up to the first backtest origin, backtest origins)."""
    from ..modelling.search import backtest_origins
    full = int(ctx.end - ctx.est0 + 1)
    pos = backtest_origins(ctx)
    first = int(pos[0] - ctx.est0 + 1) if len(pos) else full
    return full, max(0, first), len(pos)


def coefficients(m, n_dummies=0, dummy_names=()):
    """Coefficients a model estimates, not counting one-off dummies (each uses up only its own quarter): counted
    after fitting (linear models), else estimated from its drivers."""
    p = getattr(m, "params", None)
    if isinstance(p, pd.Series) and len(p):
        return int(sum(1 for k in p.index if str(k) not in set(map(str, dummy_names))))
    feats = getattr(m, "features", None)
    if feats is None and hasattr(m, "drivers"):
        try:
            feats = m.drivers()
        except Exception:
            feats = None
    if feats is None:
        return None
    return 2 + len(list(feats))


def need(m, st, n_dummies=0, origins_needed=False, dummy_names=()):
    """(quarters needed, what drives the requirement) for a model. One-off dummies add one quarter each."""
    fam = getattr(m, "family", "") or ""
    base = int(st["minimum"].get(fam, 20))
    if hasattr(m, "window") and hasattr(m, "members"):            # learns weights from past errors
        return int(m.window), f"{m.window} backtest origins to learn its weights", True
    if fam == "Horizon combination":
        return 8, "8 backtest origins to choose per horizon", True
    k = coefficients(m, n_dummies, dummy_names)
    if fam in LINEAR or k and fam not in ("Machine learning", "Deep learning", "AI foundation model",
                                          "Regime switching"):
        if k:
            nk = int(np.ceil(st["per_coefficient"] * k)) + int(n_dummies)
            if nk > base:
                return nk, (f"{k} coefficients x {st['per_coefficient']:g} quarters each"
                            + (f" + {n_dummies} one-off quarters" if n_dummies else "")), False
        return base, f"at least {base} quarters", False
    if fam == "Machine learning":
        nf = len(getattr(m, "features", []) or [])
        n = max(base, 10 * nf)
        return n, f"machine learning: at least {base} quarters" + (f" (10 per input, {nf} inputs)" if 10 * nf > base else ""), False
    return base, f"{fam.lower() or 'this model'}: at least {base} quarters", False


def assess(cfg, ctx, models, log=print):
    """One row per model: coefficients, quarters needed, the smallest training sample, enough data or not."""
    st = settings(cfg)
    full, first, n_or = sample_sizes(ctx)
    dn = list(ctx.dummies.columns) if hasattr(ctx, "dummies") else []
    nd = len(dn)
    rows = []
    for name, m in models.items():
        n, why, by_origins = need(m, st, nd, dummy_names=dn)
        have = n_or if by_origins else first
        ok = have >= n
        rows.append({"model": name, "family": getattr(m, "family", ""), "coefficients": coefficients(m, nd, dn),
                     "needs": n, "has": have, "unit": "backtest origins" if by_origins else "quarters",
                     "enough_data": bool(ok),
                     "data_note": "" if ok else f"needs {n} {'backtest origins' if by_origins else 'quarters'} ({why}); "
                                                f"has {have}" + ("" if by_origins else
                                                                 f" in its smallest training sample ({full} in all)")})
    T = pd.DataFrame(rows)
    if len(T) and (~T["enough_data"]).any():
        bad = T[~T["enough_data"]]
        log(f"  data needs: smallest training sample {first} quarters ({full} in all, {n_or} backtest origins). "
            f"{len(bad)} model(s) short of data, flagged and not recommended: "
            + "; ".join(f"{r.model} ({r.data_note.split(' (')[0]})" for r in bad.head(8).itertuples()))
    return T


def skip(cfg, ctx, models, log=print):
    """data_needs.mode skip: the models short of data are left out before fitting. Returns the models kept."""
    st = settings(cfg)
    if st["mode"] != "skip":
        return models
    full, first, n_or = sample_sizes(ctx)
    dn = list(ctx.dummies.columns) if hasattr(ctx, "dummies") else []
    keep, out = [], []
    for m in models:
        n, why, by_origins = need(m, st, len(dn), dummy_names=dn)
        (keep if (n_or if by_origins else first) >= n else out).append((m, n, why))
    if out:
        log(f"  data needs (skip): {len(out)} model(s) not run, too little data (smallest training sample {first} "
            f"quarters): " + "; ".join(f"{m.name} (needs {n})" for m, n, _ in out[:10]))
    return [m for m, _, _ in keep]
