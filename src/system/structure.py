"""
Selected structure: each target chooses its drivers from the macro variables AND the other targets' past values;
the chosen equations are then estimated jointly (SUR) and forecast together, like a small structural model.

1. Selection, one target at a time. The candidate pool is the target's own macro candidates plus every other
   target's level history as a series "SYS.<NAME>", offered only at lags of one quarter or more (its past
   values, never the same quarter). The selection approach is the same as the target's chain model (screen
   first, elastic net first, Bayesian first, factors first or stable first; screen first when the chain model
   is not data-driven). A cross-target driver's expected sign is the config's `uses` sign where one is given
   (the other target -> this one), otherwise the sign found in the data (the pairwise test of links.py).
   Selection decides which other targets enter, and at which lag; feedback both ways is allowed.
2. Estimation. Every chosen equation (constant, own last-quarter change, chosen drivers, dummies) is estimated
   jointly by feasible GLS (Zellner's SUR), as in the SUR chain: the targets' surprises in the same quarter are
   correlated, and the joint estimate uses that.
3. Forecast. All targets are stepped forward together, one quarter at a time: a target's cross-target drivers
   in quarter t use the other targets' levels up to t-1 (actual up to the origin, then their forecasts), and its
   macro drivers come from the scenario. With past values only, every quarter is determined by the previous ones,
   so there is no simultaneity to solve and no identification problem.

The chain's own inputs from earlier targets (SYS.* columns, spreads included) are taken out of the pool and
replaced by the plain SYS.<NAME> levels above, which the forecast updates every quarter.

The drivers are chosen once, on all history, so the structure's backtest has the usual look-ahead in the choice
of drivers (as each target's own backtest has); the coefficients are re-estimated at every refit origin.

Settings (system.structure): enabled (true), lags of the other targets offered ([1, 2, 4]: past values only;
a 0 is ignored).
"""
import copy

import numpy as np
import pandas as pd

from ..features.transforms import all_features, candidate_forms, feature_matrix, parse_feature
from ..modelling.search import backtest_origins, refit_flags
from ..utils import target as tg
from . import joint
from .links import _granger

APPROACH_OF = [("screen_first", "screen first"), ("en_first", "elastic net first"),
               ("bayes_first", "bayesian first"), ("factors_first", "factors first"), ("stable_first", "stable first")]


def sysname(name):
    return "SYS." + str(name).upper()


def approach_of(best):
    """The selection approach behind a chain model's name, e.g. 'Auto-ARDL: screen first drivers' -> screen_first."""
    b = str(best).lower()
    for key, label in APPROACH_OF:
        if label in b:
            return key, f"same as the chain model ({best})"
    return "screen_first", f"screen first (the chain model, {best}, does not select drivers from the data)"


def _pipelines():
    from ..pipelines import bayes_first, en_first, factors_first, screen_first, stable_first
    return {"screen_first": screen_first, "en_first": en_first, "bayes_first": bayes_first,
            "factors_first": factors_first, "stable_first": stable_first}


def _aug(frame, members, me, levels=None):
    """A macro frame with every other target's level as SYS.<NAME> (history, or `levels` where given)."""
    out = frame.drop(columns=[c for c in frame.columns if str(c).startswith("SYS.")])   # the chain's own inputs
    for o in members:
        if o.name == me.name:
            continue
        s = (levels or {}).get(o.name, o.ctx.level)
        out[sysname(o.name)] = s.reindex(out.index).values
    return out


def _changes(m):
    tg.set_form(m.form)
    return tg.growth(m.ctx.level)


def select_one(me, members, scfg, log=print):
    """Choose one target's drivers from its macro pool plus the other targets' past values.

    Returns:
        (features, info dict for the equations table)
    """
    st = scfg.get("structure") or {}
    lags = sorted({int(x) for x in (st.get("lags") or [1, 2, 4]) if int(x) >= 1})
    cfg = copy.deepcopy(me.cfg)
    c = copy.copy(me.ctx)
    c.cfg = cfg
    c.hist = _aug(me.ctx.hist, members, me)
    c.base = _aug(me.ctx.base, members, me)
    meta = me.ctx.meta.copy()
    meta = meta[~meta.index.astype(str).str.startswith("SYS.")]      # the chain's inputs: replaced by the rows below
    geo = (cfg["features"].get("allowed_geographies") or [""])[0]
    declared = {u["target"]: int(u.get("sign", 0)) for u in me.t.get("uses") or []}
    dq = [pd.Period(str(q), freq="Q") for q in (cfg["sample"].get("dummy_quarters") or [])]
    sign_src = {}
    for o in members:
        if o.name == me.name:
            continue
        sg = declared.get(o.name, 0)
        src = "config"
        if not sg:
            ya, yb = _changes(o).align(_changes(me), join="inner")
            p, sg, _ = _granger(yb, ya, 2, dq)
            src = f"data (pairwise test p {p:.3f})" if p == p else "data"
        sign_src[sysname(o.name)] = (sg, src)
        meta.loc[sysname(o.name)] = {"description": f"{o.name} (system target, its own level)", "geography": geo,
                                     "theme": f"System: {o.name}", "transform": "dlog" if o.form == "dlog" else "diff",
                                     "expected_sign": int(sg)}
    c.meta = meta
    # the other targets only at the allowed lags (past values): add their lags, then drop their lag 0
    cfg["features"]["lags"] = sorted(set(cfg["features"].get("lags") or range(cfg["features"]["max_lag"] + 1))
                                     | set(lags))
    forms = candidate_forms(cfg, c.hist, c.meta)
    F = all_features(cfg, c, forms)
    keep = [f for f in F.columns if not (f.startswith("SYS.") and parse_feature(f)[2] not in lags)]
    F = F[keep]
    key, how = approach_of(me.best)
    r = _pipelines()[key].run(cfg, c, F, forms)
    feats = list(r["features"])
    cross = [f for f in feats if f.startswith("SYS.")]
    log(f"  {me.name}: {key} -> {len(feats)} drivers; from other targets: {', '.join(cross) or 'none'}")
    return feats, {"target": me.name, "selection": how, "drivers": ", ".join(feats),
                   "from_other_targets": ", ".join(cross) or "none",
                   "cross_target_signs": "; ".join(f"{k}: {'+' if v[0] > 0 else '-' if v[0] < 0 else '?'} ({v[1]})"
                                                   for k, v in sign_src.items())}


def select_all(members, scfg, log=print):
    """Every target's drivers. Returns ({name: features}, equations table)."""
    feats, rows = {}, []
    for m in members:
        f, info = select_one(m, members, scfg, log)
        feats[m.name], rows = f, rows + [info]
    return feats, pd.DataFrame(rows)


class SURStructure(joint.SURChain):
    """The selected equations, estimated jointly and forecast together (see the module docstring)."""
    name = "Selected structure (SUR)"

    def __init__(self, members, feats):
        self.members = members
        self.feats = {m.name: list(feats.get(m.name) or []) for m in members}
        self.defl = {m.name: m.cfg["features"].get("deflator") for m in members}
        self.F = {m.name: feature_matrix(_aug(m.ctx.base, members, m), self.feats[m.name], self.defl[m.name])
                  if self.feats[m.name] else pd.DataFrame(index=m.ctx.base.index) for m in members}

    def forecast(self, origin, H, base_of=None, shocks=None):
        """Every target from `origin`, stepped forward together: {name: (changes, level path Series)}.

        A target not reported up to `origin` yet: all targets start at the last quarter every target has, and the
        quarters a target already has use its actual change (only its later quarters are returned)."""
        own_end = {m.name: m.ctx.level.dropna().index[-1] for m in self.members if len(m.ctx.level.dropna())}
        given = origin
        if own_end and origin > min(own_end.values()) and all(origin >= e for e in own_end.values()):
            origin = min(own_end.values())
        ms = [m for m in self.members if origin in m.ctx.level.index
              and origin in (base_of[m.name] if base_of else m.ctx.base).index]
        if not ms:
            return {}
        bases = {m.name: (base_of[m.name] if base_of else m.ctx.base) for m in ms}
        p = {m.name: bases[m.name].index.get_loc(origin) for m in ms}
        h = min([H] + [len(bases[m.name]) - p[m.name] - 1 for m in ms])
        if h <= 0:
            return {}
        levels = {m.name: m.ctx.level.loc[:origin].astype(float).copy() for m in self.members}
        yl = {m.name: float(m.ctx.y.loc[origin]) for m in ms}
        g = {m.name: np.zeros(h) for m in ms}
        idx = {m.name: self.members.index(m) for m in ms}
        for s in range(h):
            new = {}
            for m in ms:
                t = bases[m.name].index[p[m.name] + 1 + s]
                c, k = self.coef[m.name], len(self.feats[m.name])
                if k:
                    fr = _aug(bases[m.name].loc[:t], self.members, m, levels)
                    x = feature_matrix(fr, self.feats[m.name], self.defl[m.name]).iloc[-1].values
                    x = np.nan_to_num(x.astype(float))
                v = c[0] + c[1] * yl[m.name] + (x @ c[2:2 + k] if k else 0.0)
                if shocks is not None:
                    v += shocks[s, idx[m.name]]
                if t <= given and t in m.ctx.y.index and np.isfinite(m.ctx.y.loc[t]):
                    v = float(m.ctx.y.loc[t])     # already reported: its actual change
                new[m.name] = (t, v)
            for m in ms:                          # all targets move together: update after everyone has stepped
                t, v = new[m.name]
                g[m.name][s], yl[m.name] = v, v
                last = float(levels[m.name].iloc[-1])
                levels[m.name].loc[t] = joint._step(m.form, last, v)
        out = {}
        for m in ms:
            dates = bases[m.name].index[p[m.name] + 1:p[m.name] + 1 + h]
            keep = (dates > own_end.get(m.name, origin)) if given != origin else np.ones(len(dates), bool)
            out[m.name] = (g[m.name][keep], levels[m.name].loc[dates[keep]])
        return out

    def equations(self):
        """The cross-target part of each equation: which other targets, at which lag, with what effect."""
        T = self.table()
        return T[T["term"].astype(str).str.startswith("SYS.")].reset_index(drop=True)


def backtest(members, feats, H, covid, rows_fn, keep=None):
    """The structure's backtest: drivers fixed, coefficients re-estimated (jointly) at every refit origin."""
    c0 = members[0].ctx
    pos = backtest_origins(c0)
    origins, flags = [c0.idx[o] for o in pos], refit_flags(c0, pos)
    start = min(pd.Period(m.cfg["sample"]["estimation_start"], freq="Q") for m in members)   # each from its own
    model = SURStructure(members, feats)
    rows = []
    for o, fl in zip(origins, flags):
        if fl:
            model.fit(start, o)
            if keep is not None:
                keep[str(o)] = {"coef": {k: v.copy() for k, v in model.coef.items()}, "Sigma": model.Sigma.copy()}
        rows += joint._res_rows(members, model.forecast(o, H), o, SURStructure.name, "backtest", covid, rows_fn)
    model.fit(start, c0.idx[c0.end])
    return pd.DataFrame(rows), model
