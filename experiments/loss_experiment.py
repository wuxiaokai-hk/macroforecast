"""
Loss-function experiment 1: does changing WHAT the ARDL minimises improve its multi-quarter forecasts?

Same model, same drivers, same backtest. Only the loss changes:

  A. OLS (current)        min  sum_t (y_t - yhat_t|t-1)^2
                          one-step errors: the equation is judged on 1-quarter-ahead fit,
                          but it is USED iterated 8 quarters ahead.

  B. Multi-horizon        min  sum_t sum_{h=1..H} (y_{t+h} - yhat_{t+h|t})^2 / (n*H)
                          yhat iterated exactly as in forecasting: y_lag1 replaced by its own forecast.
                          The training loss now matches how the model is used. Nonlinear in rho
                          (rho appears as rho^h), so it is minimised numerically, starting from OLS.

  C. Ridge                min  sum_t (y_t - yhat_t|t-1)^2 + lam * sum_j b_j^2      (drivers only, standardised)
                          closed form: b = (X'X + lam*Pen)^-1 X'y.
                          Shrinks driver coefficients toward 0: less variance, some bias.
                          lam chosen at every origin on the last VAL quarters of the training window only.

  D. Multi-horizon + ridge  B's loss + C's penalty (same lam as C).

Scoring is the walkthrough's: balance error after h quarters, exp(cum forecast - cum actual) - 1, paths through the
dummy (COVID) quarters not scored. Keep a variant only if it beats A out of sample.

Run:  python experiments/loss_experiment.py                         (config/example_config.yaml)
      python experiments/loss_experiment.py --config config/your_config.yaml --drivers "A|dlog|L1" "B|diff|L2"
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.config import load_config   # noqa: E402
from src.utils.io import Context           # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/example_config.yaml")
ap.add_argument("--drivers", nargs="*", default=["FHPI.ION|dlog|L1", "FYPD.ION|dlog|L1",
                                                  "FRMORT5Y.IC|diff|L2", "FLBR.ION|diff|L1"])
ap.add_argument("--horizon", type=int, default=8)
ap.add_argument("--first-origin", default="2012Q4")
ap.add_argument("--out", default="outputs/loss_experiment")
args = ap.parse_args()

H = args.horizon
LAMBDAS = [0.0, 0.1, 0.3, 1, 3, 10, 30, 100]   # ridge grid (penalty on standardised driver coefficients)
VAL = 12                                       # quarters at the end of each training window used to pick lam

cfg = load_config(args.config)
ctx = Context(cfg)
y = ctx.y
START = pd.Period(cfg["sample"]["estimation_start"], freq="Q")
DUMMY_Q = {pd.Period(q, freq="Q") for q in (cfg["sample"].get("dummy_quarters") or [])}
last_q = y.index[-1]


# ----------------------------------------------------------------------------------------------------------------
# Data: y, y_lag1, drivers. Dummy quarters are not dummied here: they are simply left out of every loss (a quarter
# in DUMMY_Q never appears as a target, an origin or inside a multi-step training path). Same effect as a dummy for
# the one-step fit, and the only clean option for multi-step paths.
# ----------------------------------------------------------------------------------------------------------------
def make_driver(macro, feature):
    code, transform, lag = feature.split("|")
    x = macro[code].astype(float)
    if transform == "dlog":
        x = np.log(x).diff()
    elif transform == "diff":
        x = x.diff()
    elif transform == "diff4":
        x = x.diff(4)
    elif transform == "yoy":
        x = np.log(x).diff(4)
    return x.shift(int(lag[1:]))


T = pd.DataFrame(index=ctx.hist.index)
T["y"] = y.reindex(T.index)
for f in args.drivers:
    T[f] = make_driver(ctx.hist, f)
T = T.loc[START:]
D = list(args.drivers)
k = len(D)                                    # parameters: [const, rho, b_1..b_k]


def one_step_rows(start, end):
    """Rows usable for one-step fitting: target, its lag and drivers known; no dummy quarter involved."""
    W = T.loc[start:end].copy()
    W["y_lag1"] = T["y"].shift(1).loc[start:end]
    bad = W.index.isin(DUMMY_Q) | (W.index - 1).isin(DUMMY_Q)
    W = W[~bad].dropna()
    X = np.column_stack([np.ones(len(W)), W["y_lag1"].values, W[D].values])
    return X, W["y"].values


YA = T["y"].values                            # numpy copies: the optimiser calls path() thousands of times
XA = T[D].values
POS = {q: i for i, q in enumerate(T.index)}


def path(theta, origin, h):
    """Iterated forecast of h quarters from 'origin', exactly as the ARDL forecasts: y_lag1 is the actual growth at
    the origin, then each quarter's forecast becomes the next quarter's y_lag1. Drivers are actual values."""
    c, rho, b = theta[0], theta[1], theta[2:]
    pos = POS[origin]
    contrib = XA[pos + 1:pos + 1 + h] @ b        # driver part of each quarter, computed at once
    prev = YA[pos]
    out = np.empty(h)
    for j in range(h):
        prev = c + rho * prev + contrib[j]
        out[j] = prev
    return out


def train_origins(start, end):
    """Origins inside the window whose whole H-quarter path is in the window and avoids dummy quarters."""
    idx = T.loc[start:end].index
    keep = []
    for o in idx:
        if o + H > end:
            break
        qs = pd.period_range(o, periods=H + 1, freq="Q")
        if any(q in DUMMY_Q for q in qs) or T.loc[qs, ["y"] + D].isna().any().any():
            continue
        keep.append(o)
    return keep


# ----------------------------------------------------------------------------------------------------------------
# The losses. Each takes the parameter vector theta = [const, rho, b_1..b_k].
# ----------------------------------------------------------------------------------------------------------------
def scale(start, end):
    """Driver standard deviations in the window: the ridge penalty is on standardised coefficients b_j * sd_j."""
    return T.loc[start:end, D].std().values


def penalty(theta, sd, lam):
    return lam * np.sum((theta[2:] * sd) ** 2)


def fit_ols(start, end):
    X, yv = one_step_rows(start, end)
    return np.linalg.lstsq(X, yv, rcond=None)[0]


def fit_ridge(start, end, lam):
    """Closed form. Pen is diag(0, 0, sd_1^2, .., sd_k^2): constant and rho are not shrunk.
    The penalty is scaled by n so lam means the same for long and short windows."""
    X, yv = one_step_rows(start, end)
    n = len(yv)
    Pen = np.diag(np.r_[0.0, 0.0, scale(start, end) ** 2])
    return np.linalg.solve(X.T @ X / n + lam * Pen, X.T @ yv / n)


def multi_horizon_loss(theta, origins, sd, lam):
    """Errors in percentage points (x100). The minimum is the same, but a loss of ~1e-5 (growth in decimals) is below
    the optimiser's stopping tolerance, so it would stop at the starting point (OLS) without moving."""
    err = [YA[POS[o] + 1:POS[o] + 1 + H] - path(theta, o, H) for o in origins]
    return 1e4 * (np.mean(np.square(err)) + penalty(theta, sd, lam))


def fit_multi(start, end, lam=0.0):
    origins = train_origins(start, end)
    sd = scale(start, end)
    theta0 = fit_ridge(start, end, lam) if lam else fit_ols(start, end)
    if len(origins) < 8:
        return theta0
    # keep rho inside (-0.99, 0.99): an explosive rho can lower in-sample error and blow up forecasts
    bounds = [(None, None), (-0.99, 0.99)] + [(None, None)] * k
    r = minimize(multi_horizon_loss, theta0, args=(origins, sd, lam), method="L-BFGS-B", bounds=bounds)
    return r.x if r.fun < multi_horizon_loss(theta0, origins, sd, lam) else theta0


def pick_lambda(start, end):
    """Fit on start..end-VAL, score one-step errors on the last VAL quarters; nothing after 'end' is used."""
    cut = end - VAL
    Xv, yv = one_step_rows(cut + 1, end)
    if len(yv) < 4:
        return 0.0
    scores = [np.mean((yv - Xv @ fit_ridge(start, cut, lam)) ** 2) for lam in LAMBDAS]
    return LAMBDAS[int(np.argmin(scores))]


# ----------------------------------------------------------------------------------------------------------------
# Backtest: refit every variant at every origin with data up to the origin only.
# ----------------------------------------------------------------------------------------------------------------
VARIANTS = ["A. OLS (current)", "B. Multi-horizon", "C. Ridge", "D. Multi-horizon + ridge"]
first = pd.Period(args.first_origin, freq="Q")
origins = [o for o in y.index if first <= o <= last_q - H]
rows, chosen = [], []
for o in origins:
    window = pd.period_range(o + 1, periods=H, freq="Q")
    if any(q in DUMMY_Q for q in window) or o in DUMMY_Q:
        continue
    lam = pick_lambda(START, o)
    thetas = {VARIANTS[0]: fit_ols(START, o), VARIANTS[1]: fit_multi(START, o),
              VARIANTS[2]: fit_ridge(START, o, lam), VARIANTS[3]: fit_multi(START, o, lam)}
    chosen.append({"origin": str(o), "lambda": lam, **{f"rho {v[:2]}": t[1] for v, t in thetas.items()}})
    actual = y.loc[window].values
    for v, th in thetas.items():
        err = np.exp(np.cumsum(path(th, o, H)) - np.cumsum(actual)) - 1
        for h in range(1, H + 1):
            rows.append({"origin": str(o), "variant": v, "h": h, "error_pct": err[h - 1] * 100})

E = pd.DataFrame(rows)
L = pd.DataFrame(chosen)
absE = E.assign(abs=E["error_pct"].abs())
by_h = absE.pivot_table(index="variant", columns="h", values="abs").loc[VARIANTS]
summary = pd.DataFrame({
    "avg 1-4q": by_h.loc[:, 1:4].mean(axis=1),
    f"avg 1-{H}q": by_h.mean(axis=1),
    f"at {H}q": by_h[H],
    "vs A (1-%dq)" % H: by_h.mean(axis=1) / by_h.mean(axis=1).iloc[0] - 1,
    "bias at %dq" % H: E[E["h"] == H].groupby("variant")["error_pct"].mean().loc[VARIANTS],
})

# Which origins does B win? A win rate guards against one lucky period driving the average.
pv = absE[absE["h"] == H].pivot_table(index="origin", columns="variant", values="abs")
win = {v: float((pv[v] < pv[VARIANTS[0]]).mean()) for v in VARIANTS[1:]}

# Final coefficients on all history, to see WHAT each loss changes
lam_all = pick_lambda(START, last_q)
final = {VARIANTS[0]: fit_ols(START, last_q), VARIANTS[1]: fit_multi(START, last_q),
         VARIANTS[2]: fit_ridge(START, last_q, lam_all), VARIANTS[3]: fit_multi(START, last_q, lam_all)}
coefs = pd.DataFrame(final, index=["const", "rho (y_lag1)"] + D).T

os.makedirs(args.out, exist_ok=True)
E.to_csv(f"{args.out}/errors_by_origin.csv", index=False)
L.to_csv(f"{args.out}/lambda_and_rho_by_origin.csv", index=False)
summary.to_csv(f"{args.out}/summary.csv")
coefs.to_csv(f"{args.out}/coefficients_all_history.csv")

pd.set_option("display.width", 200)
print(f"Target {cfg['data']['bank']['target_column']}: {len(y)} quarters to {last_q}; drivers: {', '.join(D)}")
print(f"Backtest: {E['origin'].nunique()} origins from {origins[0]}, horizon {H}; COVID paths not scored\n")
print("Average absolute balance error (%), lower is better:")
print(summary.round(3).to_string())
print(f"\nShare of origins where the variant beats A at {H}q: " + ", ".join(f"{v[:2]} {w:.0%}" for v, w in win.items()))
print(f"\nRidge lambda picked per origin: {L['lambda'].value_counts().sort_index().to_dict()}  (all history: {lam_all})")
print("\nCoefficients on all history:")
print(coefs.round(4).to_string())
print(f"\nFiles in {args.out}/")
