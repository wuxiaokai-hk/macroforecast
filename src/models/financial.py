"""
Direct forecasts with the financial variables of the bank file (financial.columns): what your institution's other
series add beyond the macro data.

The financial variables have no scenario paths, so they are used only at the forecast origin. One regression per
horizon h (direct forecasting, e.g. Marcellino, Stock and Watson 2006):

    y_{t+h} = c_h + a_h y_t + b_h' fin_t + d_h' macro_{t+h} + one-off dummies_{t+h} + e,

y = the target's quarterly change, fin_t = the financial variables' changes at the origin (known when forecasting:
at least h quarters before the forecast quarter, so the out-of-sample test is honest), macro_{t+h} = the macro
drivers in the forecast quarter (the scenario path, as in every other model).

Three versions, so the comparison isolates what the financial variables add (family "Financial (direct)"):
    Direct: <approach> drivers             the macro drivers in direct form (the baseline)
    Direct: <approach> drivers + financial the same with the financial variables
    Direct: own history + financial        no macro drivers
They are benchmarks: not recommended unless financial.recommend: true (the macro model drives the scenarios).

The financial variables are selected, not all used (financial.select, default on), for each horizon and on each
estimation window only (so the backtest stays honest):
    1. screen: each financial variable added alone to the equation (with the target's change, the macro drivers
       and the dummies); kept if |t| >= financial.min_t (default 1.96);
    2. forward selection by BIC among those kept: the one that lowers the BIC most is added, then the next, while
       the BIC falls, up to financial.max_selected (default 3) variables.
A horizon where none is selected uses the macro drivers only. Which were selected: comparison/
15b_financial_selection.csv (the final fit on the whole sample).
"""
import numpy as np
import pandas as pd

from ..modelling.ardl import make_panel

FAMILY = "Financial (direct)"


class DirectFinancial:
    """One least-squares equation per horizon (see the module docstring)."""
    kind = "Direct"
    family = FAMILY

    def __init__(self, name, features, fin_cols, H, family=FAMILY, note="", select=True, max_selected=3, min_t=1.96):
        self.name, self.features, self.fin = name, list(features), list(fin_cols)
        self.H, self.family, self.note = int(H), family, note
        self.select, self.max_selected, self.min_t = bool(select), int(max_selected), float(min_t)
        self.params, self.eq, self.selected, self.screen_t = None, {}, {}, {}

    def panel(self, ctx, mdf):
        """Part of the model interface (see src/models/zoo.py): target, dummies, macro drivers, financial variables."""
        P = make_panel(ctx, mdf, self.features)
        fin = getattr(ctx, "financial", pd.DataFrame())
        for c in self.fin:
            P[c] = fin[c].reindex(P.index) if c in fin else np.nan
        return P

    def drivers(self):
        return list(self.features) + list(self.fin)

    def spec(self):
        return {"class": "DirectFinancial", "name": self.name, "features": self.features, "fin": self.fin,
                "H": self.H, "family": self.family, "select": self.select, "max_selected": self.max_selected,
                "min_t": self.min_t}

    @staticmethod
    def _ols(X, y):
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ b
        n, k = X.shape
        dof = max(1, n - k)
        cov = (e @ e / dof) * np.linalg.pinv(X.T @ X)
        bic = n * np.log(max(e @ e / n, 1e-300)) + k * np.log(n)
        return b, np.sqrt(np.clip(np.diag(cov), 0, None)), bic

    def _choose(self, X, F, y):
        """The financial variables kept for one horizon: screen by |t|, then forward selection by BIC."""
        if not self.select or F.shape[1] == 0:
            return list(F.columns), {}
        tt = {}
        for c in F.columns:
            Z = np.column_stack([X.values, F[c].values])
            if np.std(F[c].values) == 0 or len(y) < Z.shape[1] + 4:
                continue
            b, se, _ = self._ols(Z, y)
            tt[c] = float(b[-1] / se[-1]) if se[-1] > 0 else 0.0
        cand = sorted([c for c, t in tt.items() if abs(t) >= self.min_t], key=lambda c: -abs(tt[c]))
        chosen, best = [], self._ols(X.values, y)[2]
        while cand and len(chosen) < self.max_selected:
            trial = {c: self._ols(np.column_stack([X.values] + [F[k].values for k in chosen + [c]]), y)[2]
                     for c in cand if len(y) >= X.shape[1] + len(chosen) + 5}
            if not trial:
                break
            c = min(trial, key=trial.get)
            if trial[c] >= best:
                break
            chosen.append(c)
            best = trial[c]
            cand.remove(c)
        return chosen, tt

    def selection(self):
        """Which financial variable was selected at which horizon (the last fit): one row per variable."""
        rows = []
        for c in self.fin:
            hs = [h for h, v in sorted(self.selected.items()) if c in v]
            ts = [self.screen_t.get(h, {}).get(c) for h in sorted(self.screen_t)]
            ts = [t for t in ts if t is not None]
            rows.append({"variable": c, "selected_at_horizons": _ranges(hs), "horizons_selected": len(hs),
                         "horizons": len(self.selected), "median_abs_t_alone": float(np.median(np.abs(ts))) if ts
                         else np.nan})
        return pd.DataFrame(rows)

    def fit(self, P, start, end, fast=False):
        dcols = [c for c in P.columns if c.startswith("D_")]
        idx = P.index
        s0, s1 = idx.get_loc(start), idx.get_loc(end)
        self.eq = {}
        for h in range(1, self.H + 1):
            t = np.arange(s0, s1 - h + 1)                   # origins whose h-ahead quarter is inside the window
            if len(t) < 8:
                break
            X = pd.DataFrame({"const": 1.0, "y_now": P["y"].values[t]}, index=idx[t])
            for f in self.features:
                X[f] = P[f].values[t + h]
            for c in dcols:
                X[c] = P[c].values[t + h]
            F = pd.DataFrame({c: P[c].values[t] for c in self.fin}, index=idx[t])
            y = pd.Series(P["y"].values[t + h], index=idx[t])
            ok = X.notna().all(axis=1) & F.notna().all(axis=1) & y.notna()
            X, F, yv = X[ok], F[ok], y[ok].values
            X = X.loc[:, (X.std() > 0) | (X.columns == "const")]
            F = F.loc[:, F.std() > 0]
            if len(X) < X.shape[1] + 4:
                break
            keep, tt = self._choose(X, F, yv)               # on this window only: the backtest stays honest
            self.selected[h], self.screen_t[h] = keep, tt
            X = pd.concat([X, F[keep]], axis=1)
            if len(X) < X.shape[1] + 4:
                X = X.drop(columns=keep)
                self.selected[h] = []
            b, se, _ = self._ols(X.values, yv)
            self.eq[h] = (pd.Series(b, index=X.columns), pd.Series(se, index=X.columns))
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
            v += sum(b[c] * float(np.nan_to_num(now[c])) for c in self.fin if c in b)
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
