"""
Your financial variables (financial.columns: other series of the bank file): which of them explain the target
beyond the macro drivers, and by how much. An analysis, not a forecast: nothing here feeds a forecast, the model
comparison, the recommendation or the scenarios (the forecasts use the macro data only).

The equation is the screen-first ARDL itself (the target's growth on its growth last quarter, the screen-first
macro drivers at their lags, the one-off dummies), with the financial variables added as lagged terms:

    y_t = c + a y_{t-1} + b' macro_t + g' fin_{t-l} (l >= 1) + dummies_t + e_t

The financial terms are selected the way the macro drivers are (financial.select, default on):
    1. candidates: each variable's quarterly change ('chg'; 'yoy', the change over four quarters, can be added in
       financial.forms) at lags 1..financial.max_lag (4): lagged terms only;
    2. screen: each candidate alone in the ARDL, Newey-West t (4 lags, as the ARDL); kept if p <= financial.screen_p
       (0.05) for the variable as a whole (financial.per_variable: its lags share the 5%, Bonferroni);
    3. best lag (and form) per variable: the largest |t|;
    4. clusters: of two survivors correlated above financial.cluster_corr (0.75), the stronger;
    5. significant together: all survivors in the ARDL; the weakest dropped while any |t| < financial.t_min (1.96).
    Every variable that stays significant is kept (financial.max_selected caps it).
In the one-off quarters (sample.dummy_quarters), where the target has a dummy, the financial variables get their
median, so a few extreme quarters do not decide what is kept.

How much they add: the fit (adjusted R2, BIC) with and without them on the whole history, and a one-quarter-ahead
backtest (each origin: the selection redone and both equations re-estimated on the data up to it, then the next
quarter predicted with the actual macro drivers and the known lagged financial values).

Outputs (comparison/): 15_financial_value.csv (with / without: fit and one-quarter error), 15b_financial_selection
.csv (per variable: kept, lag, coefficient, t, effect, how often kept in the backtest windows), 15c_financial_funnel
.csv (candidates -> screened -> best lag -> clusters -> significant), 15d_financial_equations.csv (both equations).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from ..modelling.ardl import make_panel

NW_LAGS = 4                                          # as the ARDL's standard errors


def _hac(X, y, lags=NW_LAGS):
    """OLS coefficients, Newey-West (Bartlett) t-values, standard errors and residuals."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    u = X * e[:, None]
    S = u.T @ u
    for l in range(1, int(lags) + 1):
        w = 1 - l / (lags + 1)
        G = u[l:].T @ u[:-l]
        S += w * (G + G.T)
    n, k = X.shape
    cov = XtX_inv @ S @ XtX_inv * n / max(1, n - k)
    se = np.sqrt(np.clip(np.diag(cov), 1e-300, None))
    return b, b / se, se, e


def settings(cfg):
    f = cfg.get("financial") or {}
    return {"select": f.get("select", True), "forms": list(f.get("forms") or ["chg"]),
            "max_lag": max(1, int(f.get("max_lag", 4))), "screen_p": float(f.get("screen_p", 0.05)),
            "per_variable": f.get("per_variable", True), "cluster_corr": float(f.get("cluster_corr", 0.75)),
            "t_min": float(f.get("t_min", 1.96)), "max_selected": f.get("max_selected")}


def panel(ctx, features, fin, st):
    """The ARDL's panel (target, dummies, macro drivers on the base scenario) plus every financial candidate."""
    P = make_panel(ctx, ctx.base, features)
    one_off = pd.PeriodIndex([pd.Period(d[2:], freq="Q") for d in P.columns if d.startswith("D_")], freq="Q")
    cands = []
    for c in fin.columns:
        base = fin[c].reindex(P.index)
        base = base.where(~base.index.isin(one_off), base.median())
        form = {"chg": base, "yoy": base.rolling(4, min_periods=4).sum()}
        for f in st["forms"]:
            for l in range(1, st["max_lag"] + 1):
                P[f"{c}|{f}|L{l}"] = form[f].shift(l)
                cands.append(f"{c}|{f}|L{l}")
    return P, cands


def design(P, features):
    X = pd.DataFrame({"const": 1.0, "y_lag1": P["y"].shift(1)}, index=P.index)
    for f in features:
        X[f] = P[f]
    for c in [c for c in P.columns if c.startswith("D_")]:
        X[c] = P[c]
    return X


def choose(X, F, y, st):
    """Steps 2-5 of the module docstring on one sample: (kept, screen t, joint t, funnel)."""
    fun = {"candidates": F.shape[1]}
    if not st["select"]:
        keep = [c for c in F.columns if c.endswith("|chg|L1")]
        return keep, {}, {}, {**fun, "screened": len(keep), "best_lag": len(keep), "clustered": len(keep),
                              "significant": len(keep)}
    m = len(st["forms"]) * st["max_lag"] if st["per_variable"] else 1
    crit = norm.ppf(1 - st["screen_p"] / (2 * m))
    tt = {}
    for c in F.columns:
        if np.std(F[c].values) == 0 or len(y) < X.shape[1] + 6:
            continue
        _, t, _, _ = _hac(np.column_stack([X.values, F[c].values]), y)
        tt[c] = float(t[-1])
    passed = {c: t for c, t in tt.items() if abs(t) >= crit}
    fun["screened"] = len(passed)
    best = {}
    for c, t in passed.items():
        v = c.split("|")[0]
        if v not in best or abs(t) > abs(passed[best[v]]):
            best[v] = c
    kept = sorted(best.values(), key=lambda c: -abs(passed[c]))
    fun["best_lag"] = len(kept)
    cl = []
    for c in kept:
        if all(abs(np.corrcoef(F[c].values, F[k].values)[0, 1]) <= st["cluster_corr"] for k in cl):
            cl.append(c)
    fun["clustered"] = len(cl)
    jt = {}
    cap = int(st["max_selected"]) if st["max_selected"] else None
    while cl:
        if len(y) < X.shape[1] + len(cl) + 6:
            cl.pop()
            continue
        _, t, _, _ = _hac(np.column_stack([X.values] + [F[c].values for c in cl]), y)
        jt = dict(zip(cl, t[X.shape[1]:]))
        worst = min(cl, key=lambda c: abs(jt[c]))
        if abs(jt[worst]) >= st["t_min"] and (cap is None or len(cl) <= cap):
            break
        cl.remove(worst)
    fun["significant"] = len(cl)
    return cl, tt, {c: float(jt[c]) for c in cl}, fun


def _sample(P, X, cands, start, end):
    Xs, F, y = X.loc[start:end], P[cands].loc[start:end], P["y"].loc[start:end]
    F = F.loc[:, F.notna().mean() >= 0.9]
    ok = Xs.notna().all(axis=1) & F.notna().all(axis=1) & y.notna()
    Xs, F, y = Xs[ok], F[ok], y[ok]
    Xs = Xs.loc[:, (Xs.std() > 0) | (Xs.columns == "const")]
    F = F.loc[:, F.std() > 0]
    return Xs, F, y


def analyse(ctx, features, cfg, log=print):
    """Run the analysis. Returns {table name: DataFrame} (empty without financial variables)."""
    fin = getattr(ctx, "financial", pd.DataFrame())
    if fin is None or not len(fin.columns):
        return {}
    st = settings(cfg)
    P, cands = panel(ctx, features, fin, st)
    X = design(P, features)
    s0 = pd.Period(str(cfg["sample"]["estimation_start"]), freq="Q")
    end = pd.Period(str(cfg["sample"]["hist_end"]), freq="Q")
    bt0 = pd.Period(str(cfg["sample"]["backtest_start"]), freq="Q")
    Xs, F, y = _sample(P, X, cands, s0, end)
    if len(y) < Xs.shape[1] + 8:
        log("  financial variables: too few quarters for the analysis")
        return {}
    keep, tt, jt, fun = choose(Xs, F, y.values, st)
    # the two equations on the whole history
    eq_rows, fit = [], {}
    meas = (getattr(fin, "attrs", {}) or {}).get("measured", {})
    for lab, cols in (("Screen-first ARDL (macro only)", []), ("Screen-first ARDL + financial", keep)):
        Z = pd.concat([Xs, F[cols]], axis=1)
        b, t, se, e = _hac(Z.values, y.values)
        n, k = Z.shape
        rss, tss = float(e @ e), float(((y - y.mean()) ** 2).sum())
        fit[lab] = {"quarters": n, "coefficients": k, "r2": 1 - rss / tss,
                    "adj_r2": 1 - (rss / (n - k)) / (tss / (n - 1)), "bic": n * np.log(rss / n) + k * np.log(n)}
        for term, bb, tv, s in zip(Z.columns, b, t, se):
            role = ("constant" if term == "const" else "target's growth last quarter" if term == "y_lag1" else
                    "one-off dummy" if term.startswith("D_") else
                    "financial variable" if term.split("|")[0] in fin.columns else "macro driver")
            eq_rows.append({"model": lab, "term": term.replace("FIN.", ""), "role": role, "coef": float(bb),
                            "std_err": float(s), "t": float(tv)})
    # one quarter ahead, honest: the selection and both equations redone on the data up to each origin
    errs, kept_count, n_orig = {"macro": [], "fin": []}, {}, 0
    dummies = {str(c)[2:] for c in P.columns if c.startswith("D_")}
    form = str(getattr(ctx, "target_form", "dlog"))
    for o in pd.period_range(bt0 - 1, end - 1, freq="Q"):
        if str(o + 1) in dummies or o + 1 not in X.index:
            continue
        Xo, Fo, yo = _sample(P, X, cands, s0, o)
        if len(yo) < Xo.shape[1] + 8:
            continue
        k_o, _, _, _ = choose(Xo, Fo, yo.values, st)
        nxt = pd.concat([X.loc[[o + 1], Xo.columns], P.loc[[o + 1], k_o]], axis=1)
        if nxt.isna().any(axis=None) or pd.isna(P["y"].get(o + 1)):
            continue
        n_orig += 1
        for c in k_o:
            kept_count[c.split("|")[0]] = kept_count.get(c.split("|")[0], 0) + 1
        for lab, cols in (("macro", []), ("fin", k_o)):
            Z = pd.concat([Xo, Fo[cols]], axis=1)
            b = np.linalg.lstsq(Z.values, yo.values, rcond=None)[0]
            yhat = float(pd.concat([X.loc[[o + 1], Xo.columns], P.loc[[o + 1], cols]], axis=1).values[0] @ b)
            e = yhat - float(P["y"][o + 1])
            errs[lab].append(abs(np.expm1(e)) * 100 if form == "dlog" else abs(e))
    unit = "%" if form == "dlog" else "pp"
    V = pd.DataFrame([{"equation": lab, **fit[lab],
                       "error_1q": float(np.mean(errs[key])) if errs[key] else np.nan, "units": unit,
                       "backtest_origins": n_orig}
                      for lab, key in (("Screen-first ARDL (macro only)", "macro"),
                                       ("Screen-first ARDL + financial", "fin"))])
    # per variable
    crit = norm.ppf(1 - st["screen_p"] / (2 * (len(st["forms"]) * st["max_lag"] if st["per_variable"] else 1)))
    E = pd.DataFrame(eq_rows)
    Ew = E[E["model"] == "Screen-first ARDL + financial"].set_index("term")
    rows = []
    for c in fin.columns:
        v = c.replace("FIN.", "")
        k = next((x for x in keep if x.split("|")[0] == c), None)
        bt_ = max((abs(t) for x, t in tt.items() if x.split("|")[0] == c), default=np.nan)
        coef = float(Ew.loc[k.replace("FIN.", ""), "coef"]) if k else np.nan
        tj = float(Ew.loc[k.replace("FIN.", ""), "t"]) if k else np.nan
        rows.append({"variable": v, "kept": bool(k), "form": k.split("|")[1] if k else "",
                     "lag": int(k.split("|L")[-1]) if k else np.nan, "coef": coef, "t": tj,
                     "effect_pp": (coef * 100 if form == "dlog" else coef) if k else np.nan,
                     "measured_as": meas.get(c, "growth"), "best_screen_abs_t": bt_,
                     "passed_screen": bool(bt_ == bt_ and bt_ >= crit),
                     "kept_in_backtest_windows": f"{kept_count.get(c, 0)} of {n_orig}"})
    S = pd.DataFrame(rows)
    Fn = pd.DataFrame([{**fun, "kept": ", ".join(k.replace("FIN.", "") for k in keep),
                        "screen_p": st["screen_p"], "per_variable": st["per_variable"], "t_min": st["t_min"]}])
    if S["kept"].any():
        log("  financial variables that explain the target beyond the macro drivers (analysis only, not in the "
            "forecasts): " + "; ".join(f"{r.variable} (lag {int(r.lag)}, {r.effect_pp:+.2f} pp per 1%, t = {r.t:.1f})"
                                       for r in S[S["kept"]].itertuples())
            + (f"; not significant: {', '.join(S.loc[~S['kept'], 'variable'])}" if (~S["kept"]).any() else ""))
    else:
        log(f"  financial variables: none significant beyond the macro drivers ({', '.join(S['variable'])})")
    a, b_ = V["error_1q"].values
    if a == a and b_ == b_:
        log(f"  financial variables, one quarter ahead: error {a:.3f}{unit} without, {b_:.3f}{unit} with "
            f"({abs(b_ - a) / a * 100:.1f}% {'smaller' if b_ < a else 'larger'})")
    return {"15_financial_value": V, "15b_financial_selection": S, "15c_financial_funnel": Fn,
            "15d_financial_equations": E}
