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
"""
import numpy as np
import pandas as pd

from ..modelling.ardl import make_panel

FAMILY = "Financial (direct)"


class DirectFinancial:
    """One least-squares equation per horizon (see the module docstring)."""
    kind = "Direct"
    family = FAMILY

    def __init__(self, name, features, fin_cols, H, family=FAMILY, note=""):
        self.name, self.features, self.fin = name, list(features), list(fin_cols)
        self.H, self.family, self.note = int(H), family, note
        self.params, self.eq = None, {}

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
                "H": self.H, "family": self.family}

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
            for c in self.fin:
                X[c] = P[c].values[t]
            for f in self.features:
                X[f] = P[f].values[t + h]
            for c in dcols:
                X[c] = P[c].values[t + h]
            y = pd.Series(P["y"].values[t + h], index=idx[t])
            ok = X.notna().all(axis=1) & y.notna()
            X = X[ok]
            X = X.loc[:, (X.std() > 0) | (X.columns == "const")]
            if len(X) < X.shape[1] + 4:
                break
            b, *_ = np.linalg.lstsq(X.values, y[ok].values, rcond=None)
            e = y[ok].values - X.values @ b
            dof = max(1, len(e) - X.shape[1])
            cov = (e @ e / dof) * np.linalg.pinv(X.values.T @ X.values)
            self.eq[h] = (pd.Series(b, index=X.columns), pd.Series(np.sqrt(np.clip(np.diag(cov), 0, None)),
                                                                     index=X.columns))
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
