"""True out-of-sample tests for every model family.

The standard backtest in evaluate.py re-estimates the coefficients at every origin, but the drivers were
chosen once with ALL the data, so it is optimistic. Here, at each forecast origin, the whole pipeline is re-run
using only data up to that origin: stationarity tests, candidate features, both selection approaches, the
final search, the hybrid searches and the construction of every model in the zoo (models/zoo.py). Each model
is then estimated on data up to the origin and forecasts the next 1..H quarters.

Results:
  1. errors by horizon for every model, summarised at the report horizons (default 4, 8 and 12 quarters):
     average error over 1..h and error at h;
  2. the data-driven approaches with drivers fixed from the full sample (shows the look-ahead optimism);
  3. Diebold-Mariano tests (Harvey-Leybourne-Newbold small-sample correction) against the AR(1) benchmark;
  4. which drivers each data-driven and hybrid model chose at each origin, and how stable they were;
  5. a holdout test: everything selected and estimated on data up to hist_end - holdout_quarters;
  6. a window check (oos.window_check): every model re-estimated at each origin on only the most recent
     quarters (or, with a rolling window, on the full sample), with the same drivers. It shows whether the
     older history still helps or now hurts, i.e. whether the relationships have changed.

Forecasts use the realised macro values (conditional forecasts), so they measure model error, not the
error of the macro scenario itself. With oos.macro_vintages (src/validation/vintages.py) every origin also
forecasts with the macro forecast available at the time, which shows the error a user would really have had.
"""
import contextlib
import copy
import io

import numpy as np
import pandas as pd
from scipy import stats

from ..features.transforms import all_features, candidate_forms
from ..modelling.ardl import ARDL
from ..models import zoo
from ..utils import target as tg
from ..utils.cache import hash_code, hash_frame, hash_obj
from ..utils.io import log
from ..features.transforms import split_drivers

CODE = ["features/transforms.py", "selection/screening.py", "selection/clustering.py", "selection/elastic_net.py",
        "modelling/search.py", "modelling/ardl.py", "pipelines/screen_first.py", "pipelines/en_first.py",
        "validation/oos.py", "models/zoo.py", "selection/double_selection.py", "pipelines/focus_first.py",
        "features/factors.py", "pipelines/factors_first.py", "selection/stability.py"]
PRETTY = zoo.APPROACH_NAMES


def inner_window(cfg, ctx, end_pos):
    """The backtest window used for selection at an origin. The configured window (sample.backtest_start to
    backtest_end) is kept if the origin is past it; otherwise a window of the same length ending at the origin
    is used (it must start at least 5 years after estimation_start), so early origins can still rank drivers."""
    s = cfg["sample"]
    start = pd.Period(s["backtest_start"], freq="Q")
    last = ctx.idx[end_pos - 1]
    end = pd.Period(s["backtest_end"], freq="Q") if s.get("backtest_end") else last
    if end <= last:
        return cfg
    length = max(end.ordinal - start.ordinal, 8)
    earliest = pd.Period(s["estimation_start"], freq="Q") + 20
    new_start = max(min(start, last - length), earliest)
    c = dict(cfg)
    c["sample"] = {**s, "backtest_start": str(new_start), "backtest_end": str(last)}
    return c


def truncated(ctx, end_pos, cfg):
    """A copy of the context that only 'knows' data up to end_pos (and, for a rolling window, from start)."""
    c = copy.copy(ctx)
    c.cfg = inner_window(cfg, ctx, end_pos)
    c.end = end_pos
    o = cfg["oos"]
    if o["window"] == "rolling":
        c.est0 = max(ctx.est0, end_pos - int(o["window_length"]) + 1)
    if getattr(ctx, "factor_specs", None):           # theme factors re-estimated with data up to the origin
        from ..features import factors
        factors.attach(c.cfg, c, lambda *a, **k: None)
        factors.activate(ctx.factor_specs)            # the full-sample ones stay active elsewhere
    return c


def select_at(cfg, ctx, approach_mod, end_pos, cache, approach):
    """Run one approach using data up to end_pos only. Cached by the truncated data + settings + code.

    Args:
        approach_mod: the approach's pipeline module.
    """
    c = truncated(ctx, end_pos, cfg)
    comp = {"target": hash_frame(ctx.y.iloc[:end_pos + 1]), "macro": hash_frame(ctx.hist.iloc[:end_pos + 1]),
            "metadata": hash_frame(ctx.meta), "end": str(ctx.idx[end_pos]), "est0": str(ctx.idx[c.est0]),
            "config": hash_obj({**{k: cfg.get(k) for k in ("features", approach, "final_model", "sample")},
                                "impact": cfg.get("impact") if approach == "focus_first" else None,
                                "factors": cfg.get("factors"), "stability": cfg.get("stability"),
                                "literature": cfg["literature"].get("models") if approach == "focus_first" else None,
                                "window": cfg["oos"]["window"], "window_length": cfg["oos"]["window_length"]}),
            "code": hash_code(*CODE)}

    def work():
        with contextlib.redirect_stdout(io.StringIO()):       # keep the per-origin logs quiet
            return _work()

    def _work():
        forms = candidate_forms(cfg, ctx.hist.iloc[:end_pos + 1], ctx.meta)      # ADF on data up to the origin
        F = all_features(cfg, c, forms)
        if F.shape[1] == 0:
            raise RuntimeError("no candidate drivers with a complete history up to this origin")
        r = approach_mod.run(cfg, c, F, forms)
        return {**zoo.selection_info(approach, r), "est_start": str(ctx.idx[c.est0])}
    return cache.run(f"oos:{approach}:{ctx.idx[end_pos]}", comp, work, lambda *_: None)


def models_at(cfg, ctx, approaches, end_pos, cache, full_sample_drivers=None, info=None):
    """Every model, specified with data up to end_pos only (plus the look-ahead variants, if given).

    Args:
        full_sample_drivers: drivers chosen with all data, for the look-ahead variants (None = none).
        info: optional dict; receives "twins" (the tested-twin outcome of each model at this origin) and
            "not_run" (models that could not be built), so a model missing at some origins can be explained.
    """
    sel, skipped = {}, []
    for ap, mod in approaches.items():                 # an approach with nothing to select at this origin: left out
        try:
            sel[ap] = select_at(cfg, ctx, mod, end_pos, cache, ap)
        except Exception as ex:
            skipped.append(f"{ap} ({str(ex).split(':')[0] if isinstance(ex, RuntimeError) else type(ex).__name__})")
    if info is not None and skipped:
        info["approaches_skipped"] = skipped
    c = truncated(ctx, end_pos, cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        models, notes, extra_ = zoo.build(cfg, c, {ap: {k: v for k, v in s.items() if k != "est_start"}
                                                   for ap, s in sel.items()}, log=lambda *_: None)
    if info is not None:
        info["twins"] = extra_.get("tested_twins")
        info["not_run"] = extra_.get("models_not_run")
    keep_check = any(m.family == "Data-driven" for m in models)     # the check compares against data-driven models
    present = {m.name for m in models}
    for ap, feats in ((full_sample_drivers or {}).items() if keep_check else []):
        if PRETTY[ap] in present:                  # only for the data-driven models that are in this run
            models.append(ARDL(f"{PRETTY[ap]} (full-sample drivers)", feats, family="Look-ahead check"))
    est = next(iter(sel.values()))["est_start"] if sel else str(ctx.idx[c.est0])
    return models, sel, est


def forecast_errors(ctx, model, origin_pos, H, est_start, detail=False, mdf=None):
    """Fit on est_start..origin and forecast H quarters; return level % errors (organic balance).

    Args:
        origin_pos: position of the forecast origin. est_start: first estimation quarter.
        detail: also return the forecast and actual log growth. mdf: macro frame (default ctx.base).

    Returns:
        errors (fractions), or (errors, forecast growth, actual growth) with detail=True.
    """
    P = model.panel(ctx, ctx.base if mdf is None else mdf).loc[:ctx.idx[ctx.end]]
    model.fit(P, pd.Period(est_start, freq="Q"), ctx.idx[origin_pos])
    fc = model.forecast(P, ctx.idx[origin_pos], H)
    act = ctx.y.values[origin_pos + 1:origin_pos + 1 + len(fc)]
    e = tg.error(np.cumsum(fc), np.cumsum(act), s0=ctx.logL.values[origin_pos])
    return (e, np.asarray(fc, dtype=float), np.asarray(act, dtype=float)) if detail else e


def dm_test(e_model, e_bench, h):
    """Diebold-Mariano on squared level errors, HAC variance with h-1 lags, HLN correction. Negative = model better.

    Args:
        e_model: model errors. e_bench: benchmark errors. h: horizon.
    """
    d = np.asarray(e_model) ** 2 - np.asarray(e_bench) ** 2
    d = d[~np.isnan(d)]
    n = len(d)
    if n < h + 3:                              # too few origins for this horizon: no reliable test
        return np.nan, np.nan, n
    corr = n + 1 - 2 * h + h * (h - 1) / n
    if corr <= 0:
        return np.nan, np.nan, n
    dbar = d.mean()
    gam = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(min(h, n - 1))]
    var = (gam[0] + 2 * sum(gam[1:])) / n
    if var <= 0:
        var = gam[0] / n
    if not var > 0:                            # identical errors: nothing to test
        return np.nan, np.nan, n
    dm = dbar / np.sqrt(var)
    stat = dm * np.sqrt(corr / n)
    return stat, 2 * stats.t.sf(abs(stat), df=n - 1), n


def forecast_with(ctx, model, origin_pos, H, mdf):
    """Forecast H quarters from the origin with an already fitted model and another macro frame; level % errors."""
    P = model.panel(ctx, mdf).loc[:ctx.idx[ctx.end]]
    fc = np.asarray(model.forecast(P, ctx.idx[origin_pos], H), dtype=float)
    act = ctx.y.values[origin_pos + 1:origin_pos + 1 + len(fc)]
    return tg.error(np.cumsum(fc), np.cumsum(act), s0=ctx.logL.values[origin_pos]), fc, act


WINDOW_SKIP = ("Deep learning", "AI foundation model", "Look-ahead check")   # slow, or not a real model


def window_alternatives(cfg, ctx):
    """The estimation windows compared with the configured one in the window check.

    Returns:
        list of (label, length in quarters or None for the full sample). With an expanding window: one entry
        per oos.window_check.recent_quarters; with a rolling window: the full sample as well.
    """
    w = cfg["oos"].get("window_check") or {}
    if not w.get("enabled", True):
        return []
    out = [(f"last {int(n)} quarters", int(n)) for n in (w.get("recent_quarters") or [])]
    if cfg["oos"]["window"] == "rolling":
        out = [a for a in out if a[1] != int(cfg["oos"]["window_length"])] + [("full sample", None)]
    return out


def base_window_label(cfg):
    """Name of the configured estimation window."""
    o = cfg["oos"]
    return "full sample" if o["window"] == "expanding" else f"last {int(o['window_length'])} quarters"


def run_oos(cfg, ctx, approaches, full_sample_drivers, cache, store=None, vintage_out=None, window_out=None):
    """Out-of-sample test: at each origin, re-run selection and re-estimate every model with data up to
    the origin only, then forecast 1..H quarters.

    Args:
        cfg: configuration (oos). ctx: Context. approaches: name -> pipeline module.
        full_sample_drivers: drivers chosen with all data (for the look-ahead check). cache: StepCache.
        store: optional dict, filled with {origin: {model name: pickle bytes}} (each model as estimated at that
            origin) and store["__coefficients__"]: list of coefficient rows by origin.
        vintage_out: optional dict; with oos.macro_vintages it receives "errors" (the same rows forecast with the
            macro forecast of each origin's time) and "coverage" (vintage used and drivers not covered).
        window_out: optional dict; receives "errors": every model re-estimated at each origin on the other
            estimation windows of oos.window_check (same drivers, so only the length of history differs).

    Returns:
        (errors by model/origin/horizon, drivers picked at each origin, horizon).
    """
    o = cfg["oos"]
    H = int(o["horizon"] or cfg["sample"]["horizon"])
    first = pd.Period(o["first_origin"], freq="Q")
    origins = [i for i, p in enumerate(ctx.idx) if p >= first and i < ctx.end][::int(o["step"])]
    if not origins:
        raise RuntimeError("oos.first_origin is after the last usable quarter")
    dq = [pd.Period(q, freq="Q") for q in cfg["sample"]["dummy_quarters"]]
    a, b = (min(dq), max(dq)) if dq else (None, None)
    rows, picks, failed = [], [], {}
    from . import vintages as vt
    vints = vt.load(cfg, log) if vintage_out is not None else {}
    vrows, vcov, wrows = [], [], []
    twin_rows, fail_rows = [], []                    # why a model is missing at an origin
    alts = window_alternatives(cfg, ctx) if window_out is not None else []
    log(f"Out-of-sample: {len(origins)} origins {ctx.idx[origins[0]]}..{ctx.idx[origins[-1]]}, step {o['step']}, "
        f"horizon {H}, {o['window']} window" +
        (f"; window check: {base_window_label(cfg)} vs {', '.join(a[0] for a in alts)}" if alts else ""))
    for k, op in enumerate(origins):
        lab = ctx.idx[op]
        info = {}
        models, sel, est = models_at(cfg, ctx, approaches, op, cache, full_sample_drivers, info)
        tw = info.get("twins")
        if isinstance(tw, pd.DataFrame) and len(tw):
            twin_rows.append(tw.assign(origin=str(lab)))
        est_full = cfg["sample"]["estimation_start"] if o["window"] == "expanding" else est
        # macro frame with the theme factors as estimated at this origin (their weights use data up to it)
        base_at = truncated(ctx, op, cfg).base if getattr(ctx, "factor_specs", None) else ctx.base
        V, vinfo = vt.frame_at(ctx if base_at is ctx.base else _with_base(ctx, base_at), vints, lab, cfg) \
            if vints else (None, {"vintage": None})
        for m in models:
            try:
                e, fc, act = forecast_errors(ctx, m, op, H, est_full, detail=True, mdf=base_at)
            except Exception as ex:                          # one model failing must not stop the test
                failed[m.name] = f"{type(ex).__name__}: {ex}"
                fail_rows.append({"origin": str(lab), "model": m.name, "family": m.family,
                                  "error": f"{type(ex).__name__}: {str(ex)[:300]}"})
                continue
            if V is not None:                                # the same model, forecasting with the macro forecast
                try:
                    e2, fc2, _ = forecast_with(ctx, m, op, H, V)
                    L0_ = float(ctx.level.loc[lab]) if lab in ctx.level.index else np.nan
                    cov, out_ = vt.coverage(m, vinfo)
                    vcov.append({"origin": str(lab), "model": m.name, "vintage": vinfo["vintage"],
                                 "age_quarters": vinfo["age_quarters"], "drivers_from_vintage": cov,
                                 "drivers_not_in_vintage": ", ".join(out_)})
                    for h, v in enumerate(e2, 1):
                        win = ctx.idx[op + 1:op + h + 1]
                        vrows.append({"origin": str(lab), "model": m.name, "family": m.family, "horizon_q": h,
                                      "error": v, "error_pct": v * 100, "date": str(ctx.idx[op + h]),
                                      "covid_window": bool(a is not None and ((win >= a) & (win <= b)).any()),
                                      "vintage": vinfo["vintage"], "drivers": ", ".join(m.drivers()),
                                      "forecast_growth_pct": float(tg.growth_display(fc2[h - 1])),
                                      "actual_growth_pct": float(tg.growth_display(act[h - 1])),
                                      "balance_at_origin": L0_,
                                      "forecast_balance": tg.level_after(L0_, np.cumsum(fc2)[h - 1]),
                                      "actual_balance_organic": tg.level_after(L0_, np.cumsum(act)[h - 1]),
                                      "actual_balance_reported": float(ctx.level.get(ctx.idx[op + h], np.nan))})
                except Exception as ex:
                    failed[f"{m.name} (macro forecast)"] = f"{type(ex).__name__}: {ex}"
            if store is not None:
                from ..modelling.evaluate import freeze
                store.setdefault(str(lab), {})[m.name] = freeze(ctx, m)
                prm = getattr(m, "params", None)
                if isinstance(prm, pd.Series):
                    store.setdefault("__coefficients__", []).extend(
                        {"origin": str(lab), "model": m.name, "family": m.family, "term": t_, "coef": float(v_)}
                        for t_, v_ in prm.items())
            if m.family in ("Data-driven", "Hybrid"):
                picks.append({"origin": str(lab), "model": m.name, "family": m.family, "drivers": ", ".join(m.drivers())})
            L0 = float(ctx.level.loc[lab]) if lab in ctx.level.index else np.nan
            cf, ca = np.cumsum(fc), np.cumsum(act)
            for h, v in enumerate(e, 1):
                win = ctx.idx[op + 1:op + h + 1]
                covid = bool(a is not None and ((win >= a) & (win <= b)).any())
                d = ctx.idx[op + h]
                rows.append({"origin": str(lab), "model": m.name, "family": m.family, "horizon_q": h, "error": v,
                             "covid_window": covid, "date": str(d), "drivers": ", ".join(m.drivers()),
                             "forecast_growth_pct": float(tg.growth_display(fc[h - 1])),
                             "actual_growth_pct": float(tg.growth_display(act[h - 1])),
                             "balance_at_origin": L0, "forecast_balance": tg.level_after(L0, cf[h - 1]),
                             "actual_balance_organic": tg.level_after(L0, ca[h - 1]),
                             "actual_balance_reported": float(ctx.level.get(d, np.nan)), "error_pct": v * 100})
            if m.family in WINDOW_SKIP:
                continue
            for wlab, n in alts:                     # the same model and drivers, estimated on another window
                start = ctx.est0 if n is None else op - n + 1
                if start < ctx.est0 or pd.Period(ctx.idx[start]) == pd.Period(est_full, freq="Q"):
                    continue                         # not enough history yet, or the same window as the main one
                try:
                    e3 = forecast_errors(ctx, copy.deepcopy(m), op, H, str(ctx.idx[start]), mdf=base_at)
                except Exception as ex:
                    failed[f"{m.name} ({wlab})"] = f"{type(ex).__name__}: {ex}"
                    continue
                for h, v in enumerate(e3, 1):
                    win = ctx.idx[op + 1:op + h + 1]
                    wrows.append({"origin": str(lab), "model": m.name, "family": m.family, "window": wlab,
                                  "est_start": str(ctx.idx[start]), "horizon_q": h, "error": v, "error_pct": v * 100,
                                  "covid_window": bool(a is not None and ((win >= a) & (win <= b)).any())})
        log(f"  origin {lab} ({k + 1}/{len(origins)}): " +
            "; ".join(f"{PRETTY[ap]}: {', '.join(s['features'])}" for ap, s in sel.items()))
    for m, why in failed.items():
        log(f"  {m}: left out of the test ({why[:200]})")
    if vintage_out is not None:
        vintage_out["errors"], vintage_out["coverage"] = pd.DataFrame(vrows), pd.DataFrame(vcov)
        if vints and not vrows:
            log("  macro vintages: no origin had a vintage within oos.macro_vintages.max_age quarters")
    if window_out is not None:
        window_out["errors"] = pd.DataFrame(wrows)
        window_out["twins_by_origin"] = pd.concat(twin_rows, ignore_index=True) if twin_rows else None
        window_out["failed_by_origin"] = pd.DataFrame(fail_rows) if fail_rows else None
    return pd.DataFrame(rows), pd.DataFrame(picks), H


def window_check(E, W, cfg, horizons):
    """Does the older history help or hurt? Compares, model by model, the errors with the configured estimation
    window against the same model re-estimated on the other windows, at the same origins only.

    Args:
        E: main errors (run_oos). W: window_out["errors"]. cfg: configuration. horizons: report horizons.

    Returns:
        (one row per model and alternative window, one summary row per alternative window), or (None, None).
    """
    if W is None or not len(W):
        return None, None
    base = base_window_label(cfg)
    hmax = max(horizons)
    Ex = E[~E["covid_window"]][["origin", "model", "horizon_q", "error"]]
    rows = []
    for (m, fam, wl), g in W[~W["covid_window"]].groupby(["model", "family", "window"], sort=False):
        j = g.merge(Ex[Ex["model"] == m], on=["origin", "model", "horizon_q"], suffixes=("_alt", "_base"))
        if j.empty:
            continue
        r = {"model": m, "family": fam, "main_window": base, "other_window": wl,
             "origins_compared": j["origin"].nunique()}
        for h in horizons:
            s = j[j["horizon_q"] <= h]
            r[f"main_avg_1_{h}_pct"] = s["error_base"].abs().mean() * 100
            r[f"other_avg_1_{h}_pct"] = s["error_alt"].abs().mean() * 100
        r["change_pct"] = (r[f"other_avg_1_{hmax}_pct"] / r[f"main_avg_1_{hmax}_pct"] - 1) * 100 \
            if r[f"main_avg_1_{hmax}_pct"] else np.nan
        # test on each origin's root-mean-square error over 1..hmax; origins overlap for ceil(hmax/step) of them
        po = j[j["horizon_q"] <= hmax].groupby("origin")[["error_alt", "error_base"]].apply(
            lambda x: np.sqrt((x ** 2).mean()))
        lag = max(1, int(np.ceil(hmax / max(int(cfg["oos"]["step"]), 1))))
        s_, p_, _ = dm_test(po["error_alt"], po["error_base"], lag)
        r["DM_stat"], r["p_value"] = s_, p_
        winner = wl if r["change_pct"] < 0 else base
        if not np.isnan(p_) and p_ < 0.10:
            r["verdict"] = f"{winner} better (significant)"
        elif abs(r["change_pct"]) < 5:
            r["verdict"] = "about the same"
        else:
            r["verdict"] = f"{winner} better (not significant)"
        rows.append(r)
    D = pd.DataFrame(rows)
    if D.empty:
        return None, None
    summ = []
    for wl, d in D.groupby("other_window", sort=False):
        summ.append({"main_window": base, "other_window": wl, "models": len(d),
                     "origins_compared": int(d["origins_compared"].max()),
                     f"other_window_better_1_{hmax}": int((d["change_pct"] < 0).sum()),
                     "significant_either_way": int((d["p_value"] < 0.10).sum()),
                     "median_change_pct": float(d["change_pct"].median()),
                     "best_model_main": d.loc[d[f"main_avg_1_{hmax}_pct"].idxmin(), "model"],
                     "best_error_main_pct": float(d[f"main_avg_1_{hmax}_pct"].min()),
                     "best_model_other": d.loc[d[f"other_avg_1_{hmax}_pct"].idxmin(), "model"],
                     "best_error_other_pct": float(d[f"other_avg_1_{hmax}_pct"].min())})
    return D.sort_values(["other_window", "change_pct"]), pd.DataFrame(summ)


def _with_base(ctx, base):
    """A shallow copy of ctx with another base macro frame."""
    c = copy.copy(ctx)
    c.base = base
    return c


def summarise(E, picks, H, horizons, min_share=0.8):
    """Summarise out-of-sample errors: MAPE, RMSE, bias and Theil's U by horizon, and the averages
    over 1..h for each comparison horizon.

    Args:
        E: errors from run_oos. picks: drivers by origin. H: horizon. horizons: comparison horizons.
        min_share: a model scored at fewer than this share of the AR(1) benchmark's origins is flagged
            (complete_origins False) and not ranked: its average covers a different, shorter period. This happens
            when a model only exists at some origins, e.g. a tested twin that has no passing driver elsewhere.

    Returns:
        (summary per model, errors by horizon).
    """
    Ex = E[~E["covid_window"]]
    g = Ex.groupby(["model", "family", "horizon_q"], sort=False)["error"]
    by_h = pd.DataFrame({"MAPE_pct": g.apply(lambda x: x.abs().mean() * 100),
                         "RMSE_pct": g.apply(lambda x: np.sqrt((x ** 2).mean()) * 100),
                         "bias_pct": g.mean() * 100, "n": g.size()}).reset_index()
    bench = by_h[by_h["model"] == "AR(1) benchmark"].set_index("horizon_q")["RMSE_pct"]
    by_h["theil_U_vs_AR"] = by_h.apply(lambda r: r["RMSE_pct"] / bench.get(r["horizon_q"], np.nan), axis=1)
    rows = []
    for (m, fam), d in by_h.groupby(["model", "family"], sort=False):
        d = d.set_index("horizon_q")
        r = {"model": m, "family": fam}
        for h in horizons:
            r[f"avg_1_{h}_pct"] = d["MAPE_pct"].loc[:h].mean()
        for h in horizons:
            r[f"at_{h}q_pct"] = d["MAPE_pct"].get(h, np.nan)
        r[f"theil_U_1_{H}"] = d["theil_U_vs_AR"].mean()
        r[f"bias_1_{H}_pct"] = d["bias_pct"].mean()
        r[f"origins_at_{max(horizons)}q"] = int(d["n"].get(max(horizons), 0))
        rows.append(r)
    summ = pd.DataFrame(rows)
    b = summ.set_index("model").loc["AR(1) benchmark"] if "AR(1) benchmark" in set(summ["model"]) else None
    if b is not None:
        for h in horizons:
            summ[f"vs_AR_1_{h}_pct"] = (1 - summ[f"avg_1_{h}_pct"] / b[f"avg_1_{h}_pct"]) * 100
    # coverage: a model scored on fewer origins than the benchmark is averaged over a different period
    hm = max(horizons)
    n_or = Ex.groupby("model")["origin"].nunique()
    nb = n_or.get("AR(1) benchmark", n_or.max() if len(n_or) else 0)
    summ["origins_scored"] = summ["model"].map(n_or).fillna(0).astype(int)
    summ["share_of_benchmark_origins"] = summ["origins_scored"] / nb if nb else np.nan
    summ["complete_origins"] = summ["share_of_benchmark_origins"] >= min_share
    # each model against AR(1) on exactly the origins the model was scored on (a fair comparison either way)
    ar = Ex[Ex["model"] == "AR(1) benchmark"].set_index(["origin", "horizon_q"])["error"].abs()
    same = []
    for m in summ["model"]:
        e = Ex[(Ex["model"] == m) & (Ex["horizon_q"] <= hm)].set_index(["origin", "horizon_q"])["error"].abs()
        j = pd.concat([e, ar], axis=1, keys=["m", "ar"], join="inner").dropna()
        same.append((1 - j["m"].mean() / j["ar"].mean()) * 100 if len(j) and j["ar"].mean() else np.nan)
    summ[f"vs_AR_same_origins_1_{hm}_pct"] = same
    ok = summ["complete_origins"]
    summ[f"rank_1_{hm}"] = summ[f"avg_1_{hm}_pct"].where(ok).rank(method="min").astype("Int64")
    # Diebold-Mariano vs benchmark at the report horizons
    dm = []
    piv = Ex.pivot_table(index=["origin", "horizon_q"], columns="model", values="error")
    for m in summ["model"]:
        if m == "AR(1) benchmark" or "AR(1) benchmark" not in piv:
            continue
        for h in horizons:
            if h not in piv.index.get_level_values("horizon_q"):
                continue
            sub = piv.xs(h, level="horizon_q")[[m, "AR(1) benchmark"]].dropna()
            s, p, n = dm_test(sub[m], sub["AR(1) benchmark"], h)
            dm.append({"model": m, "horizon_q": h, "n_origins": n, "DM_stat": s, "p_value": p,
                       "better_than_benchmark_at_5pct": bool(s < 0 and p < 0.05) if not np.isnan(s) else False})
    dm = pd.DataFrame(dm)
    # driver stability
    stab = []
    for m, g in (picks.groupby("model", sort=False) if len(picks) and "model" in picks else []):
        sets = [set(split_drivers(x)) - {""} for x in g["drivers"]]
        jac = [len(s1 & s2) / max(len(s1 | s2), 1) for s1, s2 in zip(sets[:-1], sets[1:])]
        stab.append({"model": m, "family": g["family"].iloc[0], "distinct_driver_sets": len({frozenset(s) for s in sets}),
                     "avg_overlap_with_previous_origin": float(np.mean(jac)) if jac else np.nan,
                     "most_common_drivers": ", ".join(pd.Series([d for s in sets for d in s]).value_counts().head(4).index)})
    return by_h, summ, dm, pd.DataFrame(stab)


def holdout(cfg, ctx, approaches, cache):
    """Select and estimate every model on data up to hist_end - holdout_quarters; forecast the held-out quarters."""
    q = int(cfg["oos"]["holdout_quarters"])
    if q <= 0:
        return None
    op = ctx.end - q
    models, _, est = models_at(cfg, ctx, approaches, op, cache)
    est_full = cfg["sample"]["estimation_start"] if cfg["oos"]["window"] == "expanding" else est
    level0 = ctx.level.iloc[op]
    act = ctx.y.values[op + 1:op + 1 + q]
    out = []
    for m in models:
        try:
            P = m.panel(ctx, ctx.base).loc[:ctx.idx[ctx.end]]
            m.fit(P, pd.Period(est_full, freq="Q"), ctx.idx[op])
            fc = m.forecast(P, ctx.idx[op], q)
        except Exception as ex:
            log(f"  holdout: {m.name} left out ({type(ex).__name__}: {str(ex)[:150]})")
            continue
        for h in range(len(fc)):
            out.append({"model": m.name, "family": m.family, "drivers": ", ".join(m.drivers()) or "(none)",
                        "train_end": str(ctx.idx[op]), "date": str(ctx.idx[op + 1 + h]),
                        "forecast": tg.level_after(level0, np.cumsum(fc)[h]),
                        "actual_organic": tg.level_after(level0, np.cumsum(act)[h]),
                        "error_pct": float(tg.error(np.cumsum(fc)[h], np.cumsum(act)[h], s0=tg.state(level0))) * 100})
    return pd.DataFrame(out)
