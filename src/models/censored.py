"""
Models for a target with many zeros (quarters with no balance or no activity): the level cannot go below zero, and
a zero is an outcome, not a missing value. Built when the target is zero-heavy (src/utils/zeros.py).

TobitARDL (censored regression, Tobin 1958) - one process decides both whether the level is zero and how large it is:
    L*_t = c + rho L_{t-1} + X_t b + one-off dummies + e_t,  e_t ~ N(0, s^2),   L_t = max(0, L*_t).
    Estimated by maximum likelihood (zeros contribute P(L* <= 0), positive quarters the normal density). Forecast: the
    expected level E[L_t] = Phi(m/s) m + s phi(m/s), m = c + rho E[L_{t-1}] + X_t b, so it never goes below zero.

TwoPart (hurdle, Cragg 1971) - whether the level is zero and how large it is when positive can have different drivers:
    P(L_t > 0) = logistic(a + g 1[L_{t-1} > 0] + X_t d)          (logit)
    E[L_t | L_t > 0] = c + rho L_{t-1} + X_t b + dummies          (least squares on the positive quarters)
    E[L_t] = P(L_t > 0) x max(E[L_t | L_t > 0], 0).

Both use the level of the organic target (diff form) and return quarterly changes like every model. Heckman's
selection model is not used: it is for outcomes that are unobserved, not for outcomes that are zero.

FractionalResponse (Papke and Wooldridge 1996) - for a rate between 0 and 1 (or 0-100%), zeros included:
    E[p_t | x_t] = G(c + rho p_{t-1} + X_t b + dummies),   G = normal cdf (probit) or logistic (logit)
    Estimated by Bernoulli quasi-maximum likelihood (a GLM with a fractional outcome, robust standard errors): exact
    0 and 1 need no adjustment. Forecast: p_t = G(...) with p_{t-1} the previous forecast, so it stays within 0-1.
    Built for probit / logit targets, and for a rate (0-1 or 0-100%) that is modelled as diff and has many zeros.
    Returns changes in the target's form (rate changes for diff, z changes for probit / logit).
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats

from ..modelling.ardl import make_panel

FAMILY = "Censored (zeros)"


class _Levels:
    """Shared parts: the level panel and the design."""
    family = FAMILY

    def __init__(self, name, features, family=FAMILY, note=""):
        self.name, self.features, self.family, self.note = name, list(features), family, note
        self.params, self.signs = None, {}

    def panel(self, ctx, mdf):
        """Part of the model interface (see src/models/zoo.py): target, dummies, drivers and the level L."""
        P = make_panel(ctx, mdf, self.features)
        P["__L"] = ctx.logL.reindex(P.index)              # diff form: the organic level itself
        return P

    def drivers(self):
        return list(self.features)

    def spec(self):
        return {"class": type(self).__name__, "name": self.name, "features": self.features, "family": self.family}

    def _X(self, P, lagged, dummies=True):
        X = pd.DataFrame({"const": 1.0}, index=P.index)
        X["L_lag1"] = lagged
        for f in self.features:
            X[f] = P[f]
        if dummies:
            for c in [c for c in P.columns if c.startswith("D_")]:
                X[c] = P[c]
        return X


class TobitARDL(_Levels):
    """Censored-at-zero regression of the level on its lag and the drivers (see the module docstring)."""
    kind = "Tobit"

    def fit(self, P, start, end, fast=False):
        W = P.loc[start:end]
        X = self._X(P, P["__L"].shift(1)).loc[start:end]
        y = W["__L"]
        X = X.loc[:, (X.std() > 0) | (X.columns == "const")]
        ok = X.notna().all(axis=1) & y.notna()
        Xv, yv = X[ok].values.astype(float), y[ok].values.astype(float)
        cens = yv <= 0
        b0, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
        s0 = max(np.std(yv - Xv @ b0), 1e-6)

        def nll(th):
            b, ls = th[:-1], th[-1]
            s = np.exp(ls)
            m = Xv @ b
            ll = np.where(cens, stats.norm.logcdf(-m / s), stats.norm.logpdf((yv - m) / s) - ls)
            return -np.sum(ll)
        r = optimize.minimize(nll, np.r_[b0, np.log(s0)], method="BFGS")
        th = r.x if np.isfinite(r.fun) else np.r_[b0, np.log(s0)]
        self.params = pd.Series(th[:-1], index=X.columns)
        self.sigma = float(np.exp(th[-1]))
        try:
            se = np.sqrt(np.clip(np.diag(r.hess_inv)[:-1], 0, None))
        except Exception:
            se = np.full(len(self.params), np.nan)
        self.bse = pd.Series(se, index=X.columns)
        self.tvalues = self.params / self.bse.replace(0, np.nan)
        self.zero_share = float(cens.mean())
        self.nobs = int(len(yv))
        return self

    def forecast(self, P, origin, H):
        """Expected level path from origin (never below zero); returns its quarterly changes."""
        pos = P.index.get_loc(origin)
        H = min(H, len(P) - pos - 1)
        prev = float(P["__L"].iloc[pos])
        out = np.zeros(H)
        p, s = self.params, self.sigma
        for h in range(1, H + 1):
            t = P.index[pos + h]
            m = p.get("const", 0.0) + p.get("L_lag1", 0.0) * prev
            for f in self.features:
                m += p.get(f, 0.0) * float(np.nan_to_num(P.at[t, f]))
            for c in [c for c in p.index if c.startswith("D_")]:
                m += p[c] * float(P.at[t, c]) if c in P.columns else 0.0
            z = m / s
            e = stats.norm.cdf(z) * m + s * stats.norm.pdf(z)
            out[h - 1] = e - prev
            prev = e
        return out


class TwoPart(_Levels):
    """Logit for 'positive or zero' times least squares for the positive level (see the module docstring)."""
    kind = "Two-part"

    def fit(self, P, start, end, fast=False):
        import statsmodels.api as sm
        W = P.loc[start:end]
        L, Ll = W["__L"], P["__L"].shift(1).loc[start:end]
        d, dl = (L > 0).astype(float), (Ll > 0).astype(float)
        Xp = self._X(P, (P["__L"].shift(1) > 0).astype(float), dummies=False).loc[start:end]
        Xp = Xp.loc[:, (Xp.std() > 0) | (Xp.columns == "const")]
        ok = Xp.notna().all(axis=1) & L.notna() & Ll.notna()
        self.p_all = None
        if d[ok].nunique() < 2:                       # never zero (or never positive) in the window
            self.p_all = float(d[ok].mean()) if ok.any() else 1.0
            self.logit = pd.Series(dtype=float)
        else:
            try:
                self.logit = sm.Logit(d[ok], Xp[ok]).fit(disp=0, method="bfgs", maxiter=200).params
            except Exception:
                self.p_all, self.logit = float(d[ok].mean()), pd.Series(dtype=float)
        Xa = self._X(P, P["__L"].shift(1)).loc[start:end]
        Xa = Xa.loc[:, (Xa.std() > 0) | (Xa.columns == "const")]
        oka = Xa.notna().all(axis=1) & L.notna() & (L > 0)
        r = sm.OLS(L[oka], Xa[oka]).fit()
        self.amount = r.params
        self.params = pd.concat([self.logit.add_prefix("p:"), self.amount.add_prefix("a:")])
        self.bse = pd.concat([pd.Series(np.nan, index=self.logit.index).add_prefix("p:"), r.bse.add_prefix("a:")])
        self.tvalues = self.params / self.bse.replace(0, np.nan)
        self.zero_share = float((L[ok] <= 0).mean()) if ok.any() else 0.0
        self.nobs = int(ok.sum())
        return self

    def forecast(self, P, origin, H):
        pos = P.index.get_loc(origin)
        H = min(H, len(P) - pos - 1)
        prev = float(P["__L"].iloc[pos])
        p_prev = 1.0 if prev > 0 else 0.0
        out = np.zeros(H)
        for h in range(1, H + 1):
            t = P.index[pos + h]
            x = {"const": 1.0, **{f: float(np.nan_to_num(P.at[t, f])) for f in self.features}}
            for c in [c for c in P.columns if c.startswith("D_")]:
                x[c] = float(P.at[t, c])
            if self.p_all is not None:
                pr = self.p_all
            else:
                z = sum(v * (p_prev if k == "L_lag1" else x.get(k, 0.0)) for k, v in self.logit.items())
                pr = 1 / (1 + np.exp(-z))
            a = sum(v * (prev if k == "L_lag1" else x.get(k, 0.0)) for k, v in self.amount.items())
            e = pr * max(a, 0.0)
            out[h - 1] = e - prev
            prev, p_prev = e, pr
        return out


class FractionalResponse(_Levels):
    """Fractional probit / logit of the rate on its lag and the drivers (see the module docstring)."""
    kind = "Fractional response"

    def __init__(self, name, features, link="probit", scale=1.0, family="Fractional response (rate)", note=""):
        super().__init__(name, features, family, note)
        self.link, self.scale = link, float(scale)

    def spec(self):
        return {**super().spec(), "link": self.link, "scale": self.scale}

    def panel(self, ctx, mdf):
        """The usual panel plus the rate p in 0-1 (organic level in the data's units / scale)."""
        from ..utils import target as tg
        P = make_panel(ctx, mdf, self.features)
        lv = tg.from_state(ctx.logL)                        # organic level in the data's units
        P["__L"] = lv.reindex(P.index)
        P["__R"] = (lv / self.scale).clip(0, 1).reindex(P.index)
        return P

    def _G(self, z):
        return stats.norm.cdf(z) if self.link == "probit" else 1 / (1 + np.exp(-z))

    def fit(self, P, start, end, fast=False):
        import statsmodels.api as sm
        W = P.loc[start:end]
        X = self._X(P, P["__R"].shift(1)).loc[start:end]
        X = X.loc[:, (X.std() > 0) | (X.columns == "const")]
        y = W["__R"]
        ok = X.notna().all(axis=1) & y.notna()
        link = sm.families.links.Probit() if self.link == "probit" else sm.families.links.Logit()
        fam = sm.families.Binomial(link=link)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")              # a fractional outcome in a Binomial GLM: expected
            r = sm.GLM(y[ok].astype(float), X[ok].astype(float), family=fam).fit(cov_type="HC0", maxiter=200)
        self.params, self.bse = r.params, r.bse
        self.tvalues = self.params / self.bse.replace(0, np.nan)
        self.zero_share = float((y[ok] <= 0).mean()) if ok.any() else 0.0
        self.nobs = int(ok.sum())
        return self

    def forecast(self, P, origin, H):
        """Rate path from origin (inside 0-1); returns its quarterly changes in the target's form."""
        from ..utils import target as tg
        pos = P.index.get_loc(origin)
        H = min(H, len(P) - pos - 1)
        prev_p = float(P["__R"].iloc[pos])
        prev_L = float(P["__L"].iloc[pos])
        p = self.params
        out = np.zeros(H)
        for h in range(1, H + 1):
            t = P.index[pos + h]
            z = p.get("const", 0.0) + p.get("L_lag1", 0.0) * prev_p
            for f in self.features:
                z += p.get(f, 0.0) * float(np.nan_to_num(P.at[t, f]))
            for c in [c for c in p.index if c.startswith("D_")]:
                z += p[c] * float(P.at[t, c]) if c in P.columns else 0.0
            new_p = float(self._G(z))
            new_L = new_p * self.scale
            out[h - 1] = float(tg.change(np.float64(new_L), np.float64(prev_L)))
            prev_p, prev_L = new_p, new_L
        return out
