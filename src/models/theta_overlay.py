"""Theta baseline + macro overlay.

The Theta method gives the baseline path for target growth. The macro drivers only move the forecast away from
that baseline, by how far each driver is from its *own* Theta extrapolation:

    g_hat(o+h) = theta_y(o+h | o) + sum_j beta_j * [ x_j(o+h) - theta_xj(o+h | o) ]
                 \\_______________/   \\____________________________________________/
                  Theta baseline         macro overlay (zero when every driver stays on its own trend)

where o is the forecast origin, theta_y(. | o) is Theta fitted to target growth up to o (COVID / dummy quarters
replaced by the average, as in the plain Theta model), and theta_xj(. | o) is Theta fitted to driver j's own
history up to o.

How beta is estimated (no look-ahead in the forecasts)
    e_t    = g_t - theta_y(t | t-1)              target's one-quarter-ahead Theta surprise
    u_jt   = x_jt - theta_xj(t | t-1)            driver j's one-quarter-ahead Theta surprise
    e_t    = [c] + sum_j beta_j * u_jt + error   least squares with Newey-West standard errors,
                                                 dummy quarters and the first `warm` quarters left out
The one-step Theta forecasts use the smoothing weight alpha from the estimation window and re-estimate the drift
b0 at every quarter on data up to t-1 only. No constant by default, so the baseline stays exactly Theta's.

Expected signs (metadata or literature workbook): a driver whose beta has the wrong sign is dropped and the rest
re-estimated (settings: drop_wrong_sign). With no driver left the model is Theta itself.

Why this form: the baseline keeps Theta's accuracy in ordinary times, the scenario response comes only from the
macro paths (a scenario that keeps every driver on its trend gives the Theta forecast), and every forecast quarter
is a sum of named pieces: the Theta baseline plus one overlay term per driver (`parts()`).

Settings (config models.theta_overlay): on: [core, screen_first] (which driver sets get a model),
constant: false, drop_wrong_sign: true, warm: 12 (quarters before the first surprise is used).
"""
import warnings

import numpy as np
import pandas as pd

from ..modelling.ardl import make_panel


def _dummies(P):
    """Dummy columns of a panel."""
    return [c for c in P.columns if c.startswith("D_")]


def theta_params(y):
    """Smoothing weight alpha and drift b0 of the standard Theta method (statsmodels ThetaModel, theta = 2).

    Args:
        y: 1-d array without missing values.

    Returns:
        (alpha, b0), or None when the series is too short or constant.
    """
    y = np.asarray(y, float)
    if len(y) < 4 or np.nanstd(y) == 0:
        return None
    from statsmodels.tsa.forecasting.theta import ThetaModel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = ThetaModel(pd.Series(y), period=4, deseasonalize=False).fit()
        except Exception:
            return None
    a, b = float(r.params["alpha"]), float(r.params["b0"])
    if not (np.isfinite(a) and np.isfinite(b)):
        return None
    return min(max(a, 1e-4), 1.0), b


def theta_forecast(y, H):
    """Theta forecasts 1..H quarters after the end of y (theta = 2, no seasonality).

    Args:
        y: 1-d array without missing values. H: quarters ahead.

    Returns:
        array of H forecasts (the last value repeated if Theta cannot be fitted).
    """
    y = np.asarray(y, float)
    p = theta_params(y)
    if p is None:
        return np.full(H, y[-1] if len(y) else 0.0)
    a, b0 = p
    level = y[0]
    for v in y[1:]:                                   # simple exponential smoothing, initial level = first value
        level = a * v + (1 - a) * level
    T = len(y)
    h = np.arange(1, H + 1)
    return level + 0.5 * b0 * (h - 1 + 1 / a - (1 - a) ** T / a)


def one_step(y, alpha, warm):
    """One-quarter-ahead Theta forecasts f[t] of y[t], using y[0..t-1] only (alpha fixed, drift re-estimated).

    Args:
        y: 1-d array without missing values. alpha: smoothing weight. warm: first t with a forecast.

    Returns:
        array like y, NaN before warm.
    """
    y = np.asarray(y, float)
    n = len(y)
    f = np.full(n, np.nan)
    level = y[0] if n else 0.0
    for t in range(1, n):
        if t > 1:
            level = alpha * y[t - 1] + (1 - alpha) * level
        if t >= max(warm, 3):
            tt = np.arange(t, dtype=float)
            b0 = np.polyfit(tt, y[:t], 1)[0]           # drift: slope of a trend line on y[0..t-1]
            f[t] = level + 0.5 * b0 * (1 / alpha - (1 - alpha) ** t / alpha)
    return f


class ThetaOverlay:
    """Theta baseline for target growth plus a macro overlay: beta x (driver - driver's own Theta path)."""
    family = "Statistical time series"
    kind = "ThetaOverlay"

    def __init__(self, name, features, constant=False, drop_wrong_sign=True, warm=12,
                 family="Statistical time series", note=""):
        """Create the model (nothing is estimated yet).

        Args:
            name: display name. features: driver feature names. constant: add a constant to the overlay
            (a fixed correction to Theta's growth). drop_wrong_sign: drop drivers whose beta has the wrong sign.
            warm: quarters at the start of the window used only to start the one-step Theta forecasts.
            family, note: as for ARDL.
        """
        self.name, self.features = name, list(features)
        self.constant, self.drop_wrong_sign, self.warm = bool(constant), bool(drop_wrong_sign), int(warm)
        self.family, self.note = family, note
        self.signs = {}
        self.params, self.res, self.dropped = None, None, []
        self.start = None

    # ------------------------------------------------------------------ interface
    def spec(self):
        """Part of the model interface (see src/models/zoo.py): the settings that define the model.

        Returns:
            dict.
        """
        return {"class": "ThetaOverlay", "features": self.features, "constant": self.constant,
                "drop_wrong_sign": self.drop_wrong_sign, "warm": self.warm, "signs": self.signs}

    def drivers(self):
        """Part of the model interface (see src/models/zoo.py): the overlay drivers.

        Returns:
            list of feature names.
        """
        return list(self.features)

    def panel(self, ctx, mdf):
        """Part of the model interface (see src/models/zoo.py): target, dummies and drivers for one scenario.

        Args:
            ctx: Context. mdf: macro DataFrame (history or a scenario).

        Returns:
            DataFrame.
        """
        return make_panel(ctx, mdf, self.features)

    @staticmethod
    def _target(W):
        """Target growth with dummy quarters replaced by the average of the others, and the dummy mask."""
        y = W["y"].astype(float).copy()
        dmy = _dummies(W)
        busy = (W[dmy].sum(axis=1) > 0).values if dmy else np.zeros(len(W), bool)
        if busy.any():
            y[busy] = y[~busy].mean()
        return y.values, busy

    def _surprises(self, W):
        """Target surprise e and driver surprises U (one-step Theta errors) on the window W.

        Returns:
            (e array, U DataFrame, usable-row mask).
        """
        y, busy = self._target(W)
        n = len(y)
        e = np.full(n, np.nan)
        p = theta_params(y)
        if p is not None:
            e = y - one_step(y, p[0], self.warm)
        U = pd.DataFrame(index=W.index)
        for f in self.features:
            x = W[f].astype(float).values
            u = np.full(n, np.nan)
            ok = np.isfinite(x)
            if ok.any():
                i0 = int(np.argmax(ok))
                xs = x[i0:]
                if np.isfinite(xs).all():
                    px = theta_params(xs)
                    if px is not None:
                        u[i0:] = xs - one_step(xs, px[0], self.warm)
            U[f] = u
        use = np.isfinite(e) & ~busy & np.isfinite(U.values).all(axis=1)
        return e, U, use

    def fit(self, P, start, end, fast=False):
        """Part of the model interface (see src/models/zoo.py): estimate beta on Theta surprises in [start, end].

        Args:
            P: panel. start, end: estimation window (Periods). fast: plain least squares, no standard errors.

        Returns:
            self.
        """
        import statsmodels.api as sm
        self.start = start
        W = P.loc[start:end]
        e, U, use = self._surprises(W)
        feats = [f for f in self.features if np.isfinite(U[f].values[use]).any() and np.nanstd(U[f].values[use]) > 0]
        self.dropped = [f for f in self.features if f not in feats]
        self.res = None
        while True:
            cols = (["const"] if self.constant else []) + feats
            if not cols or use.sum() < len(cols) + 8:
                self.params = pd.Series(0.0, index=self.features)       # no usable driver: Theta itself
                self.res, self._cols = None, []
                return self
            X = pd.DataFrame({f: U[f].values for f in feats}, index=W.index)
            if self.constant:
                X.insert(0, "const", 1.0)
            Xu, eu = X.values[use], e[use]
            if fast:
                b = np.linalg.lstsq(Xu, eu, rcond=None)[0]
                prm, tv, res = pd.Series(b, index=cols), None, None
            else:
                res = sm.OLS(eu, Xu).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
                prm, tv = pd.Series(res.params, index=cols), pd.Series(res.tvalues, index=cols)
            wrong = [f for f in feats if self.drop_wrong_sign and self.signs.get(f, 0)
                     and np.sign(prm[f]) == -np.sign(self.signs[f]) and prm[f] != 0]
            if not wrong:
                break
            score = {f: abs(tv[f]) if tv is not None else abs(prm[f]) for f in wrong}
            worst = max(score, key=score.get)              # most clearly wrong-signed driver goes first
            feats.remove(worst)
            self.dropped.append(worst)
        self.params = prm.reindex((["const"] if self.constant else []) + self.features).fillna(0.0)
        self.res = res
        self._cols = cols
        return self

    def parts(self, P, origin, H):
        """The forecast from an origin as named pieces: the Theta baseline, an optional constant, one overlay term
        per driver. Their sum is forecast(P, origin, H).

        Args:
            P: panel (actual drivers in the backtest, the scenario path in scenario forecasts).
            origin: last known quarter (Period). H: quarters ahead.

        Returns:
            DataFrame with H rows (forecast quarters) and one column per piece.
        """
        pos = P.index.get_loc(origin)
        H = min(H, len(P) - pos - 1)
        idx = P.index[pos + 1:pos + 1 + max(H, 0)]
        out = pd.DataFrame(index=idx)
        if H <= 0:
            return out
        W = P.loc[self.start if self.start is not None else P.index[0]:origin]
        y, _ = self._target(W)
        out["Theta baseline"] = theta_forecast(y, H)
        prm = self.params if self.params is not None else pd.Series(dtype=float)
        if self.constant and prm.get("const", 0.0):
            out["overlay constant"] = prm["const"]
        for f in self.features:
            b = float(prm.get(f, 0.0))
            if b == 0.0:
                continue
            x = W[f].astype(float).values
            ok = np.isfinite(x)
            if not ok.any():
                continue
            xs = x[int(np.argmax(ok)):]
            xs = xs[np.isfinite(xs)]
            trend = theta_forecast(xs, H)
            actual = P[f].astype(float).values[pos + 1:pos + 1 + H]
            dev = np.where(np.isfinite(actual), actual - trend, 0.0)
            out[f"overlay: {f}"] = b * dev
        return out

    def forecast(self, P, origin, H):
        """Part of the model interface (see src/models/zoo.py): Theta baseline + overlay, H quarterly log changes.

        Args:
            P: panel. origin: last known quarter. H: quarters ahead.

        Returns:
            array of up to H forecasts.
        """
        pc = self.parts(P, origin, H)
        return pc.sum(axis=1).values if len(pc) else np.zeros(0)

    def detail_rows(self, ctx, P):
        """Driver table rows: Theta's alpha and drift for the target, then beta of every driver (Newey-West t),
        its expected sign, and drivers dropped for a wrong sign or no variation.

        Args:
            ctx: Context. P: panel.

        Returns:
            list of dict rows.
        """
        rows = []
        if self.start is not None:
            W = P.loc[self.start:ctx.idx[ctx.end]]
            p = theta_params(self._target(W)[0])
            if p is not None:
                rows += [{"model": self.name, "term": "alpha", "coef": p[0],
                          "reading": "Theta baseline: weight on the latest quarter in the smoothing"},
                         {"model": self.name, "term": "b0", "coef": p[1],
                          "reading": "Theta baseline: drift (trend slope of the theta line)"}]
        res = self.res
        cols = getattr(self, "_cols", [])
        for i, c in enumerate(cols):
            row = {"model": self.name, "term": c, "coef": float(self.params.get(c, 0.0))}
            if res is not None:
                row.update(se_hac=float(res.bse[i]), t=float(res.tvalues[i]), p=float(res.pvalues[i]))
            if c == "const":
                row["reading"] = "overlay constant: fixed correction to Theta's quarterly growth"
            else:
                es = int(self.signs.get(c, 0))
                row.update(expected_sign=es, sign_ok=bool(es == 0 or np.sign(row["coef"]) == es),
                           reading="effect on growth of the driver's gap from its own Theta path")
            rows.append(row)
        for f in self.dropped:
            rows.append({"model": self.name, "term": f, "coef": 0.0,
                         "reading": "dropped: wrong sign or no variation; not in the overlay"})
        return rows
