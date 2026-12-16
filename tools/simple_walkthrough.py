"""
A plain, top-to-bottom version of what the pipeline does, for learning.

The real pipeline (run_pipeline.py) runs dozens of models, several targets, caching and an app from shared
pieces, which makes it general but hard to follow. This script does the same core steps for THREE models, in
order, with no caching, no config layers and no classes:

    1. load the data
    2. build the driver columns by hand
    3. fit the models                      (AR(1) benchmark, literature ARDL, Theta)
    4. backtest: refit at every origin, forecast 8 quarters, compare with what happened
    5. compare the errors
    6. forecast every macro scenario with the model estimated on all history
    7. one driver's effect after 8 quarters (driver path vs driver held flat)

Each step says which part of the real pipeline does the same thing, so you can find it there afterwards.

Run:  python tools/simple_walkthrough.py            (uses config/example_config.yaml)
      python tools/simple_walkthrough.py --config config/your_config.yaml
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.forecasting.theta import ThetaModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.config import load_config   # noqa: E402  (reads the YAML on top of the defaults)
from src.utils.io import Context           # noqa: E402  (loads target, macro history and scenarios)

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/example_config.yaml")
args = ap.parse_args()

# ======================================================================================================
# Settings. In the real pipeline these all come from the config file.
# ======================================================================================================
# The literature core drivers, written as "series|transform|Llag". In the real pipeline they come from the
# literature master (the model marked core = yes, concepts mapped to series): zoo.py, core = ... (line ~241).
# These four are the example data's core; replace them with your own target's.
DRIVERS = ["HPI.ON|dlog|L1",       # house prices, log change, 1 quarter earlier
           "HH_DISP_INC.ON|dlog|L1",       # disposable income, log change, 1 quarter earlier
           "RATE_MORT5Y.CA|diff|L2",    # 5-year mortgage rate, change, 2 quarters earlier
           "UNEMP_RATE.ON|diff|L1"]       # unemployment rate, change, 1 quarter earlier
H = 8                                # forecast horizon in quarters (the pipeline uses report_horizons)
FIRST_ORIGIN = "2012Q4"              # first backtest origin (the pipeline: sample.backtest_start)

cfg = load_config(args.config)
START = pd.Period(cfg["sample"]["estimation_start"], freq="Q")
DUMMY_Q = [pd.Period(q, freq="Q") for q in (cfg["sample"].get("dummy_quarters") or [])]

# ======================================================================================================
# Step 1. Load the data.            Real pipeline: run_pipeline.py line ~101, ctx = Context(cfg)
# ======================================================================================================
ctx = Context(cfg)
y = ctx.y                     # target: organic quarterly log growth of the balance (one-offs removed)
macro_hist = ctx.hist         # macro history: one column per series, quarterly
scenarios = ctx.macro         # {"Baseline": DataFrame, "Severe": ...}: history + the scenario's future path
last_q = y.index[-1]          # last quarter with an actual target value
last_level = ctx.level.iloc[-1]
print(f"Target: {len(y)} quarters, {y.index[0]}..{last_q}; last balance {last_level:,.0f}")
print(f"Scenarios: {list(scenarios)}; dummy quarters: {[str(q) for q in DUMMY_Q] or 'none'}")


# ======================================================================================================
# Step 2. Build the driver columns by hand.   Real pipeline: features/transforms.py, feature_series()
# ======================================================================================================
def make_driver(macro, feature):
    """One driver column from a macro frame, e.g. 'HH_DISP_INC.ON|dlog|L1' -> log change of HH_DISP_INC.ON, lagged 1."""
    code, transform, lag = feature.split("|")
    x = macro[code].astype(float)
    if transform == "dlog":
        x = np.log(x).diff()          # quarterly log change (growth)
    elif transform == "diff":
        x = x.diff()                  # quarterly change (for rates)
    # "lvl" would leave x as it is
    return x.shift(int(lag[1:]))      # L1 -> the value one quarter earlier


def make_table(macro):
    """The regression table: target, its own lag, the drivers and one dummy per dummy quarter.

    macro can be the history (for estimation) or a scenario frame (history + future path, for forecasting).
    """
    T = pd.DataFrame(index=macro.index)
    T["y"] = y.reindex(T.index)                     # NaN in the future quarters
    T["y_lag1"] = T["y"].shift(1)
    for f in DRIVERS:
        T[f] = make_driver(macro, f)
    for q in DUMMY_Q:
        T[f"D_{q}"] = (T.index == q).astype(float)  # 1 in that quarter, 0 elsewhere (also 0 in the future)
    return T


table = make_table(macro_hist)
DUMMIES = [c for c in table if c.startswith("D_")]
print(f"\nRegression table: {table.shape[1]} columns; last rows:\n{table.tail(3).round(4).to_string()}")


# ======================================================================================================
# Step 3. The three models: how to fit and how to forecast each.
#         Real pipeline: zoo.build() creates the model objects, each model's fit()/forecast() does this.
# ======================================================================================================
def fit_ols(T, start, end, regressors):
    """OLS of y on a constant and the regressors, using only start..end (nothing after 'end' is seen)."""
    W = T.loc[start:end, ["y"] + regressors].dropna()
    # a dummy for a quarter after 'end' is all zeros in this window and cannot be estimated: leave it out
    use = [r for r in regressors if not (r.startswith("D_") and W[r].abs().sum() == 0)]
    return sm.OLS(W["y"], sm.add_constant(W[use])).fit()


def forecast_ols(res, T, origin, h, regressors):
    """Forecast h quarters after 'origin', one quarter at a time (each forecast feeds the next quarter's y_lag1).

    The drivers' values in the forecast quarters come from T: actual values in the backtest, the scenario's path
    when forecasting a scenario. Dummies are 0 in the future.
    """
    b = res.params
    prev = T.loc[origin, "y"]                       # last actual growth, the first y_lag1
    out = []
    for q in pd.period_range(origin + 1, periods=h, freq="Q"):
        g = b["const"]
        for r in regressors:
            if r == "y_lag1":
                g += b[r] * prev
            elif not r.startswith("D_"):            # dummies are 0 in the future
                g += b[r] * T.loc[q, r]
        out.append(g)
        prev = g
    return np.array(out)


def fit_theta(start, end):
    """Theta on the target's own growth; dummy quarters replaced by the average (as the framework does)."""
    s = y.loc[start:end].copy()
    busy = s.index.isin(DUMMY_Q)
    s[busy] = s[~busy].mean()
    s.index = s.index.to_timestamp()
    return ThetaModel(s, period=4, deseasonalize=False).fit()


AR1 = ["y_lag1"] + DUMMIES                       # AR(1) benchmark: own lag only
ARDL = ["y_lag1"] + DRIVERS + DUMMIES            # literature ARDL: own lag + the drivers


def forecast_model(name, T, origin, h):
    """Fit model 'name' on START..origin and forecast h quarters. The same three steps for every model."""
    if name == "AR(1) benchmark":
        return forecast_ols(fit_ols(T, START, origin, AR1), T, origin, h, AR1)
    if name == "Literature ARDL":
        return forecast_ols(fit_ols(T, START, origin, ARDL), T, origin, h, ARDL)
    if name == "Theta":
        return np.asarray(fit_theta(START, origin).forecast(h))
    raise ValueError(name)


MODELS = ["AR(1) benchmark", "Literature ARDL", "Theta"]

# ======================================================================================================
# Step 4. Backtest: at each origin, refit with data up to the origin only, forecast H quarters, compare.
#         Real pipeline: evaluate.py, backtest()
# ======================================================================================================
origins = [q for q in y.index if pd.Period(FIRST_ORIGIN, freq="Q") <= q <= last_q - H]
rows = []
for origin in origins:
    window = pd.period_range(origin + 1, periods=H, freq="Q")
    if any(q in DUMMY_Q for q in window):            # paths through the COVID quarters are not scored
        continue
    actual = y.loc[window].values
    for name in MODELS:
        fc = forecast_model(name, table, origin, H)
        # level error after h quarters: forecast balance / actual balance - 1 (both from cumulated log growth)
        err = np.exp(np.cumsum(fc) - np.cumsum(actual)) - 1
        for h in range(1, H + 1):
            rows.append({"origin": str(origin), "model": name, "h": h, "error_pct": err[h - 1] * 100})
E = pd.DataFrame(rows)
print(f"\nBacktest: {E['origin'].nunique()} origins from {origins[0]} (paths through dummy quarters skipped)")

# ======================================================================================================
# Step 5. Compare: average absolute balance error by horizon.   Real pipeline: comparison/1_model_comparison
# ======================================================================================================
mape = E.assign(abs_err=E["error_pct"].abs()).pivot_table(index="model", columns="h", values="abs_err")
summary = pd.DataFrame({f"avg 1-{h}q": mape.loc[:, 1:h].mean(axis=1) for h in (4, H)}).sort_values(f"avg 1-{H}q")
print("\nAverage absolute error of the balance (%), lower is better:")
print(summary.round(2).to_string())

# ======================================================================================================
# Step 6. Scenario forecasts with the model estimated on ALL history.   Real pipeline: scenario_forecasts()
# ======================================================================================================
final = fit_ols(table, START, last_q, ARDL)
print("\nLiterature ARDL on all history (coefficients, robust t-statistics not shown here):")
print(final.params.drop([c for c in final.params.index if c.startswith("D_")]).round(4).to_string())
paths = {}
for sname, smacro in scenarios.items():
    T = make_table(smacro)                          # same columns, now with the scenario's future driver values
    g = forecast_ols(final, T, last_q, H, ARDL)
    paths[sname] = last_level * np.exp(np.cumsum(g))  # growth -> balance
P = pd.DataFrame(paths, index=[str(q) for q in pd.period_range(last_q + 1, periods=H, freq="Q")])
print(f"\nBalance under each scenario (literature ARDL), from {last_level:,.0f} in {last_q}:")
print(P.round(0).to_string())

# ======================================================================================================
# Step 7. One driver's effect after 8 quarters: driver on its baseline path vs held at its last value.
#         Real pipeline: evaluate.py, driver_sensitivity() -> balance_effect_pct_8q in 3_drivers.csv
# ======================================================================================================
base_macro = scenarios["Baseline"] if "Baseline" in scenarios else next(iter(scenarios.values()))
T_base = make_table(base_macro)
g_base = forecast_ols(final, T_base, last_q, H, ARDL)
print("\nEach driver's effect on the balance after 8 quarters (baseline path vs held flat):")
for f in DRIVERS:
    T_flat = T_base.copy()
    code, transform, lag = f.split("|")
    flat_macro = base_macro.copy()
    flat_macro.loc[flat_macro.index > last_q, code] = base_macro.loc[last_q, code]   # freeze the series
    T_flat[f] = make_driver(flat_macro, f)
    g_flat = forecast_ols(final, T_flat, last_q, H, ARDL)
    effect = (np.exp(g_base.sum() - g_flat.sum()) - 1) * 100
    print(f"  {f:<22s} coefficient {final.params[f]:+.3f}   effect after {H}q {effect:+.2f}%")
