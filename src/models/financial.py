"""
Direct forecasts with the financial variables of the bank file (financial.columns): what your institution's other
series add beyond the macro data.

The financial variables have no scenario paths, so they are used only at the forecast origin. One regression per
horizon h (direct forecasting, e.g. Marcellino, Stock and Watson 2006):

    y_{t+h} = c_h + a_h y_t + b_h' fin_{t-l} + d_h' macro_{t+h} + one-off dummies_{t+h} + e,

y = the target's quarterly change, fin_{t-l} = the financial variables at the origin or before it (known when
forecasting, so the out-of-sample test is honest), macro_{t+h} = the macro drivers in the forecast quarter (the
scenario path, as in every other model).

Three versions, so the comparison isolates what the financial variables add (family "Financial (direct)"):
    Direct: <approach> drivers             the macro drivers in direct form (the baseline)
    Direct: <approach> drivers + financial the same with the selected financial variables
    Direct: own history + financial        no macro drivers
They are benchmarks: not recommended unless financial.recommend: true (the macro model drives the scenarios).

The financial variables are selected the way the macro drivers are (financial.select, default on), for each
horizon and on each estimation window only, so the backtest stays honest:
    1. candidates: each variable in each form (financial.forms: its quarterly change 'chg', the default; 'yoy',
       its change over four quarters, can be added, but it is persistent and lets more noise through) at each lag
       0..financial.max_lag before the origin;
    2. screen: each candidate added alone to the equation (with the target's change, the macro drivers and the
       dummies), Newey-West t; kept if p <= financial.screen_p (0.05) for the variable as a whole
       (financial.per_variable, default on: the 5% is shared by its forms and lags, Bonferroni, so a variable that
       adds nothing passes about 5% of the time rather than about 40% with 10 tries);
    3. best form: per variable, the form and lag with the largest |t|;
   (the one-off quarters, sample.dummy_quarters, get each variable's median: the target has a dummy there);
    4. clusters: of two survivors correlated above financial.cluster_corr (0.75), the stronger is kept;
    5. significant together: all survivors in one equation; the least significant is dropped while any has
       |t| < financial.t_min (1.96), so every variable kept is significant in the joint model. No other limit
       (financial.max_selected: a number to cap it).
A horizon where none is kept uses the macro drivers only. comparison/15b_financial_selection.csv (per variable)
and 15c_financial_funnel.csv (per horizon) show the result of the final fit on the whole sample.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from ..modelling.ardl import make_panel

FAMILY = "Financial (direct)"


def candidates(fin, forms=("chg",), max_lag=4):
    """Candidate columns '<var>|<form>|L<lag>' for each financial variable."""
    return [f"{c}|{f}|L{l}" for c in fin for f in forms for l in range(int(max_lag) + 1)]


def _hac_t(X, y, lags):
    """OLS coefficients and Newey-West (Bartlett) t-values."""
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
    return b, b / se, se


class DirectFinancial:
    """One least-squares equation per horizon (see the module docstring)."""
    kind = "Direct"
    family = FAMILY

    def __init__(self, name, features, fin_cols, H, family=FAMILY, note="", select=True, max_selected=None,
                 screen_p=0.05, t_min=1.96, cluster_corr=0.75, forms=("chg",), max_lag=4, min_t=None,
                 per_variable=True):
        self.name, self.features, self.fin = name, list(features), list(fin_cols)
        self.H, self.family, self.note = int(H), family, note
        self.select = bool(select)
        self.max_selected = int(max_selected) if max_selected else None
        self.screen_p, self.t_min, self.cluster_corr = float(screen_p), float(t_min), float(cluster_corr)
        self.forms, self.max_lag = tuple(forms), int(max_lag)
        self.per_variable = bool(per_variable)
        self.cands = candidates(self.fin, self.forms, self.max_lag) if self.select else \
            [f"{c}|chg|L0" for c in self.fin]
        self.params, self.eq, self.selected, self.screen_t, self.joint_t, self.funnel = None, {}, {}, {}, {}, {}

    def panel(self, ctx, mdf):
        """Part of the model interface (see src/models/zoo.py): target, dummies, macro drivers, and the financial
        variables in every candidate form and lag (values at the origin or before it)."""
        P = make_panel(ctx, mdf, self.features)
        fin = getattr(ctx, "financial", pd.DataFrame())
        one_off = pd.PeriodIndex([pd.Period(d[2:], freq="Q") for d in P.columns if d.startswith("D_")], freq="Q")
        for c in self.fin:
            base = fin[c].reindex(P.index) if c in fin else pd.Series(np.nan, index=P.index)
            # the one-off quarters (sample.dummy_quarters): the target has a dummy there, the financial variables
            # get their median, so a few extreme quarters (COVID) do not decide which variable or lag is kept
            base = base.where(~base.index.isin(one_off), base.median())
            form = {"chg": base, "yoy": base.rolling(4, min_periods=4).sum()}   # changes: 4 quarters summed
            for f in self.forms:
                for l in range(self.max_lag + 1):
                    P[f"{c}|{f}|L{l}"] = form[f].shift(l)
        return P

    def drivers(self):
        return list(self.features) + list(self.fin)

    def spec(self):
        return {"class": "DirectFinancial", "name": self.name, "features": self.features, "fin": self.fin,
                "H": self.H, "family": self.family, "select": self.select, "max_selected": self.max_selected,
                "screen_p": self.screen_p, "t_min": self.t_min, "cluster_corr": self.cluster_corr,
                "forms": list(self.forms), "max_lag": self.max_lag, "per_variable": self.per_variable}

    def screen_crit(self):
        """The screen's |t| threshold. per_variable: screen_p for each variable as a whole (Bonferroni over its
        forms and lags), so a variable with nothing to add passes about screen_p of the time, as with one form."""
        m = len(self.forms) * (self.max_lag + 1) if self.per_variable else 1
        return float(norm.ppf(1 - self.screen_p / (2 * m)))

    # ------------------------------------------------------------------------------------------ selection
    def _choose(self, X, F, y, h):
        """The candidates kept for one horizon (module docstring, steps 2-5) and the funnel counts."""
        nw = max(1, h)                                  # overlapping h-step errors: Newey-West with h lags
        fun = {"candidates": F.shape[1]}
        if not self.select:
            return list(F.columns), {}, {}, {**fun, "screened": F.shape[1], "best_form": F.shape[1],
                                             "clustered": F.shape[1], "significant": F.shape[1]}
        tt = {}
        for c in F.columns:
            if np.std(F[c].values) == 0 or len(y) < X.shape[1] + 6:
                continue
            _, t, _ = _hac_t(np.column_stack([X.values, F[c].values]), y, nw)
            tt[c] = float(t[-1])
        crit = self.screen_crit()
        passed = {c: t for c, t in tt.items() if abs(t) >= crit}                     # 2. screen
        fun["screened"] = len(passed)
        best = {}
        for c, t in passed.items():                                                 # 3. best form and lag
            v = c.split("|")[0]
            if v not in best or abs(t) > abs(passed[best[v]]):
                best[v] = c
        kept = sorted(best.values(), key=lambda c: -abs(passed[c]))
        fun["best_form"] = len(kept)
        cl = []                                                                      # 4. clusters
        for c in kept:
            if all(abs(np.corrcoef(F[c].values, F[k].values)[0, 1]) <= self.cluster_corr for k in cl):
                cl.append(c)
        fun["clustered"] = len(cl)
        jt = {}
        while cl:                                                                    # 5. significant together
            if len(y) < X.shape[1] + len(cl) + 6:
                cl.pop()                                # the weakest screen t: too few quarters for all
                continue
            _, t, _ = _hac_t(np.column_stack([X.values] + [F[c].values for c in cl]), y, nw)
            jt = dict(zip(cl, t[X.shape[1]:]))
            worst = min(cl, key=lambda c: abs(jt[c]))
            if abs(jt[worst]) >= self.t_min and (self.max_selected is None or len(cl) <= self.max_selected):
                break
            cl.remove(worst)
        fun["significant"] = len(cl)
        return cl, tt, {c: float(jt[c]) for c in cl}, fun

    def selection(self):
        """Per financial variable: the horizons where it was kept, in which form and lag (the last fit)."""
        rows = []
        for v in self.fin:
            hs = [h for h, k in sorted(self.selected.items()) if any(c.split("|")[0] == v for c in k)]
            used = [c for h in hs for c in self.selected[h] if c.split("|")[0] == v]
            forms = pd.Series([c.split("|", 1)[1] for c in used]).value_counts()
            scr = [h for h, tt in self.screen_t.items()
                   if any(abs(t) >= self.screen_crit() for c, t in tt.items() if c.split("|")[0] == v)]
            jt = [abs(self.joint_t[h][c]) for h in hs for c in self.selected[h] if c.split("|")[0] == v]
            rows.append({"variable": v, "selected_at_horizons": _ranges(hs), "horizons_selected": len(hs),
                         "horizons": len(self.selected), "form_lag": forms.index[0] if len(forms) else "",
                         "passed_screen_at": len(scr), "median_abs_t_joint": float(np.median(jt)) if jt else np.nan})
        return pd.DataFrame(rows)

    def funnel_table(self):
        """Per horizon: candidates -> screened -> best form -> clusters -> significant together."""
        crit = self.screen_crit()
        rows = []
        for h, f in sorted(self.funnel.items()):
            scr = sorted({c.split("|")[0] for c, t in self.screen_t.get(h, {}).items() if abs(t) >= crit})
            rows.append({"horizon": h, **f, "kept": ", ".join(self.selected.get(h, [])),
                         "kept_t": ", ".join(f"{c}:{t:.2f}" for c, t in self.joint_t.get(h, {}).items()),
                         "kept_b": ", ".join(f"{c}:{float(self.eq[h][0][c]):.6g}" for c in self.selected.get(h, [])
                                             if h in self.eq and c in self.eq[h][0]),
                         "passed_screen": ", ".join(scr)})
        return pd.DataFrame(rows)

    # ---------------------------------------------------------------------------------------- estimation
    @staticmethod
    def _ols(X, y):
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ b
        dof = max(1, len(e) - X.shape[1])
        cov = (e @ e / dof) * np.linalg.pinv(X.T @ X)
        return b, np.sqrt(np.clip(np.diag(cov), 0, None))

    def fit(self, P, start, end, fast=False):
        dcols = [c for c in P.columns if c.startswith("D_")]
        idx = P.index
        s0, s1 = idx.get_loc(start), idx.get_loc(end)
        self.eq, self.selected, self.screen_t, self.joint_t, self.funnel = {}, {}, {}, {}, {}
        cands = [c for c in self.cands if c in P]
        for h in range(1, self.H + 1):
            t = np.arange(s0, s1 - h + 1)                   # origins whose h-ahead quarter is inside the window
            if len(t) < 8:
                break
            X = pd.DataFrame({"const": 1.0, "y_now": P["y"].values[t]}, index=idx[t])
            for f in self.features:
                X[f] = P[f].values[t + h]
            for c in dcols:
                X[c] = P[c].values[t + h]
            y = pd.Series(P["y"].values[t + h], index=idx[t])
            ok = X.notna().all(axis=1) & y.notna()
            F = pd.DataFrame({c: P[c].values[t] for c in cands}, index=idx[t])[ok]
            F = F.loc[:, F.notna().mean() >= 0.9]           # a candidate with too short a history is not tried
            ok2 = F.notna().all(axis=1)
            X, F, yv = X[ok][ok2], F[ok2], y[ok][ok2].values
            X = X.loc[:, (X.std() > 0) | (X.columns == "const")]
            F = F.loc[:, F.std() > 0]
            if len(X) < X.shape[1] + 4:
                break
            keep, tt, jt, fun = self._choose(X, F, yv, h)   # on this window only: the backtest stays honest
            self.selected[h], self.screen_t[h], self.joint_t[h], self.funnel[h] = keep, tt, jt, fun
            Z = pd.concat([X, F[keep]], axis=1)
            b, _, se = _hac_t(Z.values, yv, max(1, h))     # Newey-West standard errors, as in the selection
            self.eq[h] = (pd.Series(b, index=Z.columns), pd.Series(se, index=Z.columns))
        if self.eq:                                     # the one-quarter equation: for the tables and data checks
            self.params, self.bse = self.eq[min(self.eq)]
            self.tvalues = self.params / self.bse.replace(0, np.nan)
        return self

    def forecast(self, P, origin, H):
        pos = P.index.get_loc(origin)
        H = min(H, len(P) - pos - 1)
        out = np.full(H, np.nan)
        now = P.iloc[pos]
        last = None
        for h in range(1, H + 1):
            p = self.eq.get(h)
            if p is None:                               # beyond the horizons with enough data: hold the last
                out[h - 1] = last if last is not None else 0.0
                continue
            b = p[0]
            row = P.iloc[pos + h]
            v = b.get("const", 0.0) + b.get("y_now", 0.0) * float(np.nan_to_num(now["y"]))
            v += sum(b[c] * float(np.nan_to_num(now[c])) for c in self.selected.get(h, []) if c in b)
            v += sum(b[f] * float(np.nan_to_num(row[f])) for f in self.features if f in b)
            out[h - 1] = last = v
        return out


def _ranges(hs):
    """[1, 2, 3, 5] -> '1-3, 5'."""
    if not hs:
        return "none"
    out, a = [], hs[0]
    for p, q in zip(hs, hs[1:] + [None]):
        if q != p + 1:
            out.append(f"{a}" if a == p else f"{a}-{p}")
            a = q
    return ", ".join(out)
