"""
Panel direct forecasts with each bank's own financial variables (financial.columns: other columns of the panel file):
what they add beyond the macro drivers, as in a single-target run (src/models/financial.py), pooled across banks.

One regression per horizon h, every bank and quarter stacked, a bank intercept (fixed effects) and common slopes:

    y_i,t+h = a_i,h + rho_h y_i,t + b_h' fin_i,t + d_h' x_t+h + one-off dummies_t+h + e,

fin_i,t = bank i's financial variables' changes at the origin (known when forecasting), x_t+h = the macro drivers in
the forecast quarter (the scenario path). Pooling gives the financial effects every bank's quarters.

Three versions (kind "direct"): the macro drivers (baseline), + financial, financial only. Benchmarks: not chosen
as a bank's best model unless financial.recommend: true.
"""
import numpy as np
import pandas as pd

from .estimate import of_bank

FAMILY = "Financial (direct)"


class PanelDirect:
    """Pooled direct model (see the module docstring); same interface as estimate.PanelModel."""
    kind = "direct"

    def __init__(self, features, fin_cols, H, name, min_obs=20):
        self.features, self.fin, self.H, self.name = list(features), list(fin_cols), int(H), name
        self.min_obs = int(min_obs)
        self.coef, self.se, self.eq, self.share = {}, {}, {}, {}
        self.pooled_table, self.weights, self.total = None, None, None     # as estimate.PanelModel
        self.family = FAMILY

    def _fin(self, pn, bank, t):
        F = (getattr(pn, "fin", {}) or {}).get(bank)
        q = pn.dates[t]
        if F is None or q not in F.index:
            return np.full(len(self.fin), np.nan)
        return np.array([float(F.at[q, c]) if c in F.columns else np.nan for c in self.fin])

    def fit(self, pn, X, start, end):
        a = pn.pos(start) if not isinstance(start, (int, np.integer)) else int(start)
        z = pn.pos(end) if not isinstance(end, (int, np.integer)) else int(end)
        banks = [b for b in pn.banks]
        self.eq, self.coef = {}, {}
        for h in range(1, self.H + 1):
            rows, ys, bk = [], [], []
            for bi, b in enumerate(banks):
                Xb = of_bank(pn, X, b)
                yb = pn.ys[b]
                for t in range(max(a, 1), z - h + 1):
                    q, qh = pn.dates[t], pn.dates[t + h]
                    y0, y1 = yb.get(q, np.nan), yb.get(qh, np.nan)
                    if pd.isna(y0) or pd.isna(y1):
                        continue
                    xr = [y0] + list(self._fin(pn, b, t)) + (list(Xb[t + h]) if Xb.shape[1] else []) + list(pn.Dm[t + h])
                    if np.isnan(xr).any():
                        continue
                    rows.append(xr)
                    ys.append(y1)
                    bk.append(bi)
            if len(ys) < max(self.min_obs, 10):
                break
            R, Y, B = np.array(rows, float), np.array(ys, float), np.array(bk)
            seen = sorted(set(B))
            FE = np.column_stack([(B == i).astype(float) for i in seen])
            Z = np.column_stack([FE, R])
            keep = np.r_[np.ones(FE.shape[1], bool), R.std(0) > 0]
            Z = Z[:, keep]
            b_, *_ = np.linalg.lstsq(Z, Y, rcond=None)
            e = Y - Z @ b_
            dof = max(1, len(Y) - Z.shape[1])
            cov = (e @ e / dof) * np.linalg.pinv(Z.T @ Z)
            full = np.zeros(len(keep))
            full[keep] = b_
            sef = np.zeros(len(keep))
            sef[keep] = np.sqrt(np.clip(np.diag(cov), 0, None))
            nfe = FE.shape[1]
            names = ["y_now"] + self.fin + self.features + list(pn.dummy_names)
            self.eq[h] = {"a": {banks[i]: full[j] for j, i in enumerate(seen)},
                          "b": pd.Series(full[nfe:], index=names), "se": pd.Series(sef[nfe:], index=names), "n": len(Y)}
        if self.eq:
            e1 = self.eq[min(self.eq)]
            self.coef = {b: {"a": e1["a"][b], "rho": float(e1["b"]["y_now"]), "beta": np.zeros(0)} for b in e1["a"]}
            self.pooled_table = pd.DataFrame({"term": e1["b"].index, "coef": e1["b"].values, "std_err_dk": e1["se"].values,
                                              "t_dk": e1["b"].values / np.where(e1["se"].values > 0, e1["se"].values, np.nan)})
        return self

    def forecast(self, pn, X, bank, origin, H, y_hist=None):
        Xb = of_bank(pn, X, bank)
        H = min(H, Xb.shape[0] - origin - 1)
        if H <= 0 or not self.eq:
            return np.zeros(0)
        hist = Xb.shape[0] == len(pn.dates)                 # backtest: rows are the history; scenario: its path
        t0 = origin if hist else pn.pos(pn.cfg["sample"]["hist_end"])
        fin = self._fin(pn, bank, t0)
        y0 = float(y_hist["bank"]) if y_hist else float(pn.ys[bank].get(pn.dates[t0], np.nan))
        out, last = np.zeros(H), 0.0
        for h in range(1, H + 1):
            e = self.eq.get(h)
            if e is None or bank not in e["a"]:
                out[h - 1] = last
                continue
            b = e["b"]
            v = e["a"][bank] + b["y_now"] * y0
            v += sum(b[c] * np.nan_to_num(fin[j]) for j, c in enumerate(self.fin))
            if Xb.shape[1]:
                v += sum(b[f] * np.nan_to_num(Xb[origin + h, j]) for j, f in enumerate(self.features))
            out[h - 1] = last = float(v)
        return out

    def fitted(self, pn, X, bank, t):
        """In-sample one-quarter-ahead fit at position t (the h = 1 equation, origin t - 1)."""
        e = self.eq.get(1)
        if e is None or bank not in e["a"] or t < 1:
            return np.nan
        Xb = of_bank(pn, X, bank)
        y0 = pn.ys[bank].get(pn.dates[t - 1], np.nan)
        fin = self._fin(pn, bank, t - 1)
        b = e["b"]
        v = e["a"][bank] + b["y_now"] * y0 + sum(b[c] * fin[j] for j, c in enumerate(self.fin))
        if Xb.shape[1]:
            v += sum(b[f] * Xb[t, j] for j, f in enumerate(self.features))
        v += sum(b[d] * pn.Dm[t, j] for j, d in enumerate(pn.dummy_names) if d in b)
        return float(v)

    def coefficient_rows(self):
        rows = []
        if self.pooled_table is not None:
            for r in self.pooled_table.itertuples():
                rows.append({"model": self.name, "bank": "(common, 1 quarter ahead)", "term": r.term, "coef": r.coef,
                             "std_err": r.std_err_dk, "t": r.t_dk})
        for b, c in self.coef.items():
            rows.append({"model": self.name, "bank": b, "term": "constant (1 quarter ahead)", "coef": float(c["a"])})
        return rows
