"""
Macro-driver forecasting pipeline - entry point.

    python run_pipeline.py                                   # uses config/example_config.yaml
    python run_pipeline.py --config config/my_portfolio.yaml
    python run_pipeline.py --config config/my_portfolio.yaml --approach en_first

Everything specific to a data set (file names, sheet names, column names, dates, settings) is in the
config file, so the same code runs on any portfolio by pointing it at another config.

Folders
  config/            run configurations (one YAML per data set)
  data/              input files (simulated example data)
  src/utils/         config loading, package set-up, reading files
  src/features/      transformations, stationarity, candidate features
  src/selection/     univariate screen, clustering, Elastic Net (+ stability selection)
  src/modelling/     ARDL model, shared final search, backtest / diagnostics / scenarios
  src/pipelines/     screen_first.py (approach A), en_first.py (approach B)
  src/reporting/     tables, charts, summary
  tools/             simulate_data.py (makes the example data)
  outputs/<run_name>/screen_first, en_first, comparison
"""
import argparse
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from src.utils.env import ensure_packages  # noqa: E402

ensure_packages()

import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.features.transforms import all_features, candidate_forms  # noqa: E402
from src.modelling.ardl import ARDL  # noqa: E402
from src.modelling.evaluate import evaluate, horizon_summary  # noqa: E402
from src.models import horizon, zoo  # noqa: E402
from src.pipelines import en_first, focus_first, screen_first  # noqa: E402
from src.reporting import formula, report  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.cache import StepCache, hash_code, hash_frame, hash_obj  # noqa: E402
from src.utils.io import Context, log  # noqa: E402
from src.utils import docs, safe, saved  # noqa: E402
from src.utils.preflight import preflight  # noqa: E402

warnings.filterwarnings("ignore")
APPROACHES = {"screen_first": screen_first, "en_first": en_first, "focus_first": focus_first}


def financial_value(comp, cfg, log=print):
    """What the financial variables of the bank file add: the direct model with and without them, the financial
    variables alone, the best macro model and the best benchmark (backtest errors). Empty without financial variables."""
    fam = comp["family"].astype(str) if "family" in comp else pd.Series(dtype=str)
    D = comp[fam == "Financial (direct)"]
    if D.empty:
        return pd.DataFrame()
    col = f"avg_1_{cfg['sample']['horizon']}_pct" if f"avg_1_{cfg['sample']['horizon']}_pct" in comp else \
        [c for c in comp.columns if c.startswith("avg_1_") and c.endswith("_pct")][-1]
    base = D[~D["model"].str.contains("financial") & D["model"].str.startswith("Direct:")]
    withf = D[D["model"].str.contains(r"drivers \+ financial")]
    alone = D[D["model"].str.contains(r"own history \+ financial")]
    rest = comp[~fam.isin(["Financial (direct)", "Look-ahead check"])]
    bench = rest[rest["family"].astype(str) == "Benchmark"].sort_values(col).head(1)
    best = rest.sort_values(col).head(1)
    rows = []
    for lab, t in (("Macro drivers, direct (baseline)", base), ("Macro drivers + financial, direct", withf),
                   ("Financial only (own history + financial), direct", alone), ("Best model overall (no financial)", best),
                   ("Best benchmark", bench)):
        if len(t):
            rows.append({"comparison": lab, "model": t["model"].iloc[0], "error": float(t[col].iloc[0])})
    T = pd.DataFrame(rows)
    T["metric"] = col
    if len(base) and len(withf):
        b0, b1 = float(base[col].iloc[0]), float(withf[col].iloc[0])
        T.attrs["gain_pct"] = (b0 - b1) / b0 * 100 if b0 else float("nan")
        log(f"  financial variables: direct error {b0:.3f} with the macro drivers, {b1:.3f} adding the financial "
            f"variables ({abs(b0 - b1) / b0 * 100:.1f}% {'smaller' if b1 < b0 else 'larger'} error); financial only {float(alone[col].iloc[0]) if len(alone) else float('nan'):.3f}; "
            f"best model without them {float(best[col].iloc[0]):.3f} ({best['model'].iloc[0]})")
    return T


def financial_selection(all_fitted, cfg, out, log=print, ctx=None):
    """comparison/15b_financial_selection.csv (per variable: kept at which horizons, in which form and lag) and
    15c_financial_funnel.csv (per horizon: candidates -> screen -> best form -> clusters -> significant together),
    from the final fit on the whole sample."""
    rows, fun = [], []
    for k, m in all_fitted.items():
        if getattr(m, "family", "") == "Financial (direct)" and getattr(m, "fin", None) and hasattr(m, "selection"):
            T = m.selection()
            T.insert(0, "model", k)
            rows.append(T)
            if hasattr(m, "funnel_table"):
                Fn = m.funnel_table()
                Fn.insert(0, "model", k)
                fun.append(Fn)
    if not rows:
        return None
    eqs = []                                            # every horizon's full equation, for the three models
    for k, m in all_fitted.items():
        if getattr(m, "family", "") != "Financial (direct)" or not getattr(m, "eq", None):
            continue
        for h, (bb, se) in sorted(m.eq.items()):
            for term in bb.index:
                t = str(term)
                role = ("constant" if t == "const" else "target's own change (at the origin)" if t == "y_now" else
                        "one-off dummy" if t.startswith("D_") else "financial variable" if t.startswith("FIN.") else
                        "macro driver (in the forecast quarter)")
                eqs.append({"model": k, "horizon": h, "term": t.replace("FIN.", ""), "role": role,
                            "coef": float(bb[term]), "std_err": float(se[term]),
                            "t": float(bb[term] / se[term]) if se[term] else np.nan})
    S = pd.concat(rows, ignore_index=True)
    meas = (getattr(getattr(ctx, "financial", None), "attrs", {}) or {}).get("measured", {}) if ctx is not None else {}
    S["measured_as"] = S["variable"].map(lambda v: meas.get(v, ""))
    S["variable"] = S["variable"].astype(str).str.replace("FIN.", "", regex=False)
    tabs = {"15b_financial_selection": S}
    if eqs:
        tabs["15d_financial_equations"] = pd.DataFrame(eqs)
    if fun:
        Fn = pd.concat(fun, ignore_index=True)
        for c in ("kept", "kept_t", "kept_b", "passed_screen"):
            if c in Fn:
                Fn[c] = Fn[c].fillna("").astype(str).str.replace("FIN.", "", regex=False)
        tabs["15c_financial_funnel"] = Fn
    report.write_tables(os.path.join(out, "comparison"), tabs)
    fsel = cfg.get("financial") or {}
    w = S[S["model"].str.contains(r"drivers \+ financial")]
    w = w if len(w) else S
    used = w.loc[w["horizons_selected"] > 0]
    if not fsel.get("select", True):
        log(f"  financial variables: all used (financial.select: false): {list(w['variable'])}")
    else:
        log("  financial variables selected like the macro drivers (screen p <= "
            f"{float(fsel.get('screen_p', 0.05)):g}, best form, clusters, all significant together at |t| >= "
            f"{float(fsel.get('t_min', 1.96)):g}): "
            + (", ".join(f"{r.variable} ({r.form_lag}, horizons {r.selected_at_horizons})" for r in used.itertuples())
               or "none")
            + (f"; left out: {', '.join(w.loc[w['horizons_selected'] == 0, 'variable'])}"
               if (w["horizons_selected"] == 0).any() else ""))
    return S


def main():
    """Command line entry: parse arguments, load the config, check it and run the pipeline."""
    ap = argparse.ArgumentParser(description="Macro-driver forecasting pipeline")
    ap.add_argument("--config", default=os.path.join(HERE, "config", "example_config.yaml"))
    ap.add_argument("--approach", choices=["both", "all", "screen_first", "en_first"], default=None,
                    help="overrides 'approaches' in the config")
    ap.add_argument("--force", action="store_true", help="recompute every step (ignore the cache)")
    ap.add_argument("--force-step", action="append", default=[],
                    help="recompute one step: features, screen_first, en_first or evaluate (repeatable)")
    ap.add_argument("--no-cache", action="store_true", help="do not read or write the cache")
    ap.add_argument("--skip-check", action="store_true", help="do not stop on errors found by the pre-flight check")
    args = ap.parse_args()

    cfg = load_config(args.config)
    preflight(cfg, log, strict=not args.skip_check)         # names, files and dates checked in seconds
    try:
        run(cfg, args)
    finally:
        safe.step("function reference", lambda: docs.refresh(cfg, log), log)   # if the code changed
        safe.write_problems(cfg["out_dir"], log)


def run(cfg, args):
    """The full pipeline: data -> features -> both selection approaches -> model zoo -> backtest,
    diagnostics and scenarios for every model -> tables, charts and summary.

    Args:
        cfg: configuration. args: parsed command-line arguments.
    """
    if args.approach is None:
        approaches = list(cfg["approaches"])
    else:
        approaches = ["screen_first", "en_first"] if args.approach == "both" else \
            list(APPROACHES) if args.approach == "all" else [args.approach]
    out = cfg["out_dir"]
    os.makedirs(out, exist_ok=True)
    log(f"Run '{cfg['run_name']}' -> {out}")

    c = cfg["cache"]
    cache = StepCache(c["dir"], enabled=c["enabled"] and not args.no_cache, force=args.force,
                      force_steps=args.force_step)

    log("Loading data ...")
    ctx = Context(cfg)
    log(f"  target: {cfg['data']['bank']['target_column']}, {ctx.idx[0]}–{ctx.idx[-1]} ({len(ctx.idx)} quarters); "
        f"{ctx.base.shape[1]} macro columns; {len(ctx.macro)} scenarios")

    # ---- fingerprints of the inputs (content, not file names) ----
    h_y, h_level, h_meta = hash_frame(ctx.y), hash_frame(ctx.level), hash_frame(ctx.meta)
    h_hist = hash_frame(ctx.hist)
    h_scen = {k: hash_frame(v) for k, v in ctx.macro.items()}
    cs = {k: hash_obj(cfg[k]) for k in ("sample", "features", "screen_first", "en_first", "final_model")}
    cs["focus_first"] = hash_obj({k: cfg["impact"].get(k) for k in ("focus", "max_controls", "control_corr", "controls_same_theme", "excluded_control_themes", "control_t")}
                                 | {"literature": cfg["literature"].get("models")})
    log("Steps (cached = loaded because nothing it depends on changed):")
    cache.run("data", {"target": h_y, "balance": h_level, "metadata": h_meta, "macro_history": h_hist,
                       "scenarios": hash_obj(h_scen)}, lambda: True, log)

    def build_features():
        forms_ = candidate_forms(cfg, ctx.hist, ctx.meta)
        if forms_.empty:
            raise RuntimeError("No candidate variables left: check allowed_geographies / excluded_themes / metadata")
        return forms_, all_features(cfg, ctx, forms_)
    feat_comp = {"macro_history": h_hist, "metadata": h_meta, "config.features": cs["features"],
                 "config.sample": cs["sample"], "code": hash_code("features/transforms.py", "utils/io.py")}
    forms, F = cache.run("features", feat_comp, build_features, log)
    h_feat = hash_obj(feat_comp)
    log(f"  {forms['mnemonic'].nunique()} variables, {int(forms['stationary'].sum())} stationary forms, "
        f"{F.shape[1]} features (with lags)")
    report.write_tables(os.path.join(out, "common"), {"stationarity_tests": forms})

    code_files = {
        "screen_first": ["selection/screening.py", "selection/clustering.py", "modelling/search.py",
                         "modelling/ardl.py", "pipelines/screen_first.py"],
        "en_first": ["selection/elastic_net.py", "selection/screening.py", "selection/clustering.py",
                     "modelling/search.py", "modelling/ardl.py", "pipelines/en_first.py"],
        "focus_first": ["selection/double_selection.py", "pipelines/focus_first.py"],
    }
    results, skipped = [], []
    for a in approaches:
        comp_a = {"features": h_feat, "target": h_y, "metadata": h_meta, f"config.{a}": cs[a],
                  "config.final_model": cs["final_model"], "config.sample": cs["sample"],
                  "code": hash_code(*code_files[a])}
        try:
            if F.shape[1] == 0:
                raise RuntimeError("no candidate drivers with a complete history in the estimation window (a "
                                   "candidate with a gap there is left out: check the macro data's start dates)")
            r = cache.run(a, comp_a, lambda a=a: APPROACHES[a].run(cfg, ctx, F, forms), log)
        except Exception as ex:                       # e.g. no combination passes the rules: skip this approach
            log(f"  SKIPPED - {a}: {ex if isinstance(ex, RuntimeError) else f'{type(ex).__name__}: {ex}'}")
            skipped.append(a)
            continue
        log(f"  {a}: drivers {r['features']}")
        report.write_tables(os.path.join(out, a), r["tables"])
        if "B2_en_stability" in r["tables"]:
            report.chart_stability(os.path.join(out, a, "en_stability.png"), r["tables"]["B2_en_stability"],
                                   cfg["en_first"]["stability"]["threshold"])
        results.append(r)

    log("Building the competing models (benchmarks, data-driven, literature, hybrid, machine learning, AI) ...")
    approaches = [a for a in approaches if a not in skipped]
    if not approaches:
        log("  every data-driven approach was skipped: only the benchmarks, literature and other models run")
    sel = {r_a: zoo.selection_info(r_a, r) for r_a, r in zip(approaches, results)}
    models, notes, extra = zoo.build(cfg, ctx, sel, log)
    from src.models import data_needs
    models = data_needs.skip(cfg, ctx, models, log)      # data_needs.mode skip: models short of data not run
    notes = notes[notes["model"].isin([m.name for m in models])].reset_index(drop=True)
    log(f"  {len(models)} models: " + ", ".join(f"{k} {v}" for k, v in notes["family"].value_counts(sort=False).items()))
    ev_code = hash_code("modelling/ardl.py", "modelling/evaluate.py", "modelling/search.py", "features/transforms.py",
                        "models/ecm.py", "models/ml.py", "models/combination.py", "models/foundation.py",
                        "models/deep.py", "models/regime.py", "models/simple.py", "models/autoardl.py")
    ev, failed = {}, []
    for m in models:
        comp_m = {"model": hash_obj(m.spec()), "target": h_y, "balance": h_level, "metadata": h_meta,
                  "scenarios": hash_obj(h_scen), "config.sample": cs["sample"],
                  "config.deflator": hash_obj(cfg["features"]["deflator"]), "code": ev_code}
        r_ = safe.step(f"model: {m.name}", lambda m=m, c_=comp_m: cache.run(f"evaluate:{m.name}", c_,
                                                                         lambda: evaluate(ctx, m), log), log)
        if r_ is None:                               # this model failed: the others still compete
            failed.append(m.name)
        else:
            ev[m.name] = r_
    if failed:
        models = [m for m in models if m.name not in failed]
        notes = notes[~notes["model"].isin(failed)].reset_index(drop=True)
    if not ev:
        raise RuntimeError("every model failed in the backtest - the data is probably too short or too gappy "
                           "for any model (see the SKIPPED lines above)")
    for k, v in ev.items():                     # lags chosen during estimation (auto-ARDL): update the model list
        if v.get("fitted") is not None and k in set(notes["model"]):
            try:
                m_ = pickle.loads(v["fitted"])
            except Exception:
                continue
            if hasattr(m_, "lag_summary"):
                i_ = notes.index[notes["model"] == k][0]
                notes.loc[i_, "drivers"] = ", ".join(m_.drivers())
                notes.loc[i_, "how it is specified"] = f"{notes.loc[i_, 'how it is specified']}. Chosen on all the " \
                                                       f"data: {m_.lag_summary()}"
    by_h = pd.concat([v["by_horizon"] for v in ev.values()])
    H = cfg["sample"]["horizon"]
    hz = cfg["sample"]["report_horizons"]
    tests = pd.concat([v["test_forecasts"] for v in ev.values() if isinstance(v.get("test_forecasts"), pd.DataFrame)],
                      ignore_index=True)
    # horizon combinations: the best model for each forecast horizon, chosen from errors already known at each origin
    hc_rows, hc_choices = safe.step("horizon combinations", lambda: horizon.combine(
        tests, cfg, H, lambda n: zoo.wanted(cfg, n, horizon.FAMILY)), log, default=(None, None))
    hc_extra = {}
    if hc_rows is not None:
        log(f"Horizon combinations ({', '.join(f'{a}-{z}' for a, z in horizon.buckets(cfg, H))} quarters ahead) ...")
        by_h = pd.concat([by_h, horizon.by_horizon(hc_rows)], ignore_index=True)
        tests = pd.concat([tests, hc_rows.drop(columns=["error", "chosen"])], ignore_index=True)
        B, fch = horizon.final_choice(tests, cfg, H)
        scen_all = pd.concat([v["scenarios"] for v in ev.values()])
        hc_extra["scen"] = horizon.scenarios(scen_all, B, fch, lambda n: zoo.wanted(cfg, n, horizon.FAMILY))
        for k, nm in horizon.NAMES.items():
            if nm in set(hc_rows["model"]):
                txt, drows = horizon.describe(B, fch, k)
                notes = pd.concat([notes, pd.DataFrame([{
                    "model": nm, "family": horizon.FAMILY, "drivers": txt,
                    "how it is specified": ("For each block of quarters ahead, the model with the smallest growth error "
                                            if k == "best" else "For each block of quarters ahead, the best "
                                            f"{cfg['models']['horizon_combination'].get('top_k', 3)} models weighted by "
                                            "1/error ") + "on forecasts already realised at each origin (no look-ahead)",
                    "source": ""}])], ignore_index=True)
                hc_extra.setdefault("drivers", []).append(pd.DataFrame(drows))
                hc_extra.setdefault("diag", []).append({"model": nm, "family": horizon.FAMILY, "note": "combination: "
                                                        "residual tests do not apply; see each member model"})
                log(f"  {nm}: {txt}")
    comp = horizon_summary(by_h, hz)
    comp = comp.merge(notes[["model", "drivers", "how it is specified", "source"]], on="model", how="left")
    comp["avg_bias_1_%d_pct" % H] = by_h.groupby("model", sort=False)["bias_exCOVID_pct"].mean().reindex(comp["model"]).values
    comp = comp.round(3)
    _fit = {}                                            # fitted on all the data: their coefficients can be counted
    for k, v in ev.items():
        try:
            _fit[k] = pickle.loads(v["fitted"]) if v.get("fitted") is not None else None
        except Exception:
            _fit[k] = None
    _byname = {m.name: m for m in models}
    _dm = {k: (_fit.get(k) or _byname.get(k)) for k in comp["model"] if (_fit.get(k) or _byname.get(k)) is not None}
    for k in comp["model"]:
        if k not in _dm and str(comp.loc[comp["model"] == k, "family"].iloc[0]) == horizon.FAMILY:
            _dm[k] = type("HC", (), {"family": horizon.FAMILY, "name": k})()
    DN = safe.step("data-needs check", lambda: data_needs.assess(cfg, ctx, _dm, log), log, default=pd.DataFrame())
    if len(DN):
        comp = comp.merge(DN[["model", "enough_data", "data_note"]], on="model", how="left")
        comp["enough_data"] = comp["enough_data"].fillna(True).astype(bool)
        comp["data_note"] = comp["data_note"].fillna("")
    FV = safe.step("financial-variable check", lambda: financial_value(comp, cfg, log), log, default=pd.DataFrame())
    diag = pd.DataFrame([v["diagnostics"] for v in ev.values()] + hc_extra.get("diag", []))
    drivers = pd.concat([v["drivers"] for v in ev.values()] + hc_extra.get("drivers", []))
    scen = pd.concat([v["scenarios"] for v in ev.values()] + ([hc_extra["scen"]] if len(hc_extra.get("scen", [])) else []))
    _zi = getattr(ctx, "zero_info", {}) or {}
    if _zi.get("nonnegative") and (_zi.get("zero_heavy") or _zi.get("inside")) and "balance_forecast" in scen:
        _neg = scen.groupby("model")["balance_forecast"].min()
        _neg = _neg[_neg < 0]
        if len(_neg):                                # a target that cannot be negative, forecast below zero
            log(f"  {len(_neg)} model(s) forecast the target below zero, which it cannot be: "
                + ", ".join(f"{k} (min {v:.2f})" for k, v in _neg.head(6).items())
                + (" - the censored models (Tobit, two-part) never do" if _zi.get("zero_heavy") else ""))
            comp = comp.assign(below_zero=comp["model"].isin(_neg.index)) if "model" in comp else comp
    from src.validation import plausible
    _pl = safe.step("plausibility of the scenario paths",
                    lambda: plausible.flag(scen, ctx.level, getattr(ctx, "target_form", ""), log), log, default=None)
    implausible = pd.DataFrame()
    if _pl is not None:
        scen, implausible = _pl
        if len(implausible) and "model" in comp:
            comp = comp.assign(implausible_scenarios=comp["model"].map(
                implausible.groupby("model")["scenario"].apply(lambda x: ", ".join(map(str, x)))).fillna(""))
    yearend = scen[scen["date"].str.endswith("Q4")].pivot_table(index=["model", "date"], columns="scenario",
                                                                 values="balance_forecast", sort=False).round(1).reset_index()
    coef_paths = pd.concat([v["coef_path"].assign(model=k).reset_index().rename(columns={"index": "origin"})
                            for k, v in ev.items()])
    overlap = None
    if len(results) == 2:
        overlap = ", ".join(sorted(set(results[0]["features"]) & set(results[1]["features"])))

    cdir = os.path.join(out, "comparison")
    tables = {"1_model_comparison": comp, "2_backtest_by_horizon": by_h.round(4), "3_drivers": drivers,
              "4_diagnostics": diag, "5_scenario_yearend": yearend, "6_scenario_forecasts": scen,
              "7_coefficient_paths": coef_paths, "9_model_list": notes, "12_backtest_forecasts": tests.round(6),
              "14_data_needs": DN, "15_financial_value": FV}
    if len(implausible):
        tables["16_implausible_paths"] = implausible
    if hc_choices is not None:
        tables["13_horizon_choices"] = hc_choices
    for k, v in extra.items():
        tables[f"10_{k}"] = v
    regimes = [v["regimes"] for v in ev.values() if isinstance(v.get("regimes"), pd.DataFrame)]
    if regimes:
        tables["11_regimes"] = pd.concat(regimes).round(4)
    report.write_tables(cdir, tables)
    if regimes:
        safe.step("chart: regimes", lambda: report.chart_regimes(os.path.join(cdir, "regimes.png"),
                                                                tables["11_regimes"], ctx.level), log)
    safe.step("chart: model comparison", lambda: report.chart_family_bars(
        os.path.join(cdir, "model_comparison.png"), comp, hz), log)
    safe.step("chart: backtest by horizon", lambda: report.chart_horizon(
        os.path.join(cdir, "backtest_by_horizon.png"), by_h, report.best_per_family(comp, H)), log)
    safe.step("chart: scenarios", lambda: report.chart_scenarios(
        os.path.join(cdir, "scenarios.png"), scen, ctx.level, report.scenario_models(comp, H)), log)
    safe.step("summary.md", lambda: report.summary_md(os.path.join(out, "summary.md"), cfg, results, comp, diag,
                                                      overlap), log)

    log(f"\nResults (balance error, dummy quarters excluded; average over 1–h quarters):")
    log(f"  {'model':<44s} {'family':<20s} " + " ".join(f"{'1-' + str(h):>7s}" for h in hz))
    for _, r in comp.sort_values(f"avg_1_{H}_pct").iterrows():
        log(f"  {r['model']:<44s} {r['family']:<20s} " + " ".join(f"{r[f'avg_1_{h}_pct']:6.2f}%" for h in hz))
    if cfg["save"].get("fitted_models", True):
        safe.step("saving the fitted models", lambda: saved.save_all(out, ev, ctx, log), log)
    all_fitted = {}
    for k, v in ev.items():
        if v.get("fitted") is not None:
            try:
                all_fitted[k] = pickle.loads(v["fitted"])
            except Exception:
                pass
    safe.step("financial-variable selection", lambda: financial_selection(all_fitted, cfg, out, log, ctx), log)
    if (cfg.get("impact") or {}).get("enabled", True):
        log("\nHow the economy affects the target (impact/) ...")
        try:
            from src.impact import analysis as impact
            impact.run(cfg, ctx, all_fitted, out, log)
        except Exception as ex:
            log(f"  impact analysis not written ({type(ex).__name__}: {ex})")
    log("\nThe recommended model: every model scored on forecasting, interpretation and sensitivity ...")
    order, why_rec = None, None
    try:
        from src.selection import scorecard
        S = scorecard.score(cfg, all_fitted, comp, out, "backtest", log)
        if S is not None:
            order, why_rec = list(S["model"]), scorecard.why_text(S.iloc[0], S.attrs["weights"], S.attrs["col"])
    except Exception as ex:
        log(f"  scorecard not written ({type(ex).__name__}: {ex})")
    if order and len(implausible) and order[0] in set(implausible["model"]):
        sc_ = ", ".join(map(str, implausible.loc[implausible["model"] == order[0], "scenario"]))
        log(f"\n  WARNING: the recommended model ({order[0]}) has an implausible path in: {sc_}. Check those "
            "scenarios' values, or use the next model of the ranking for them (comparison/16_implausible_paths.csv)")
    fitted = {k: m_ for k, m_ in all_fitted.items() if formula.has_formula(m_)}
    try:
        formula.write(cfg, ctx, fitted, comp, "backtest", log, order=order, why_rec=why_rec)
    except Exception as ex:
        log(f"  formula: not written ({type(ex).__name__}: {ex})")
    steps = safe.step("run steps table", lambda: cache.write_manifest(out, log), log)
    if steps is not None:
        report.write_tables(os.path.join(out, "comparison"), {"8_run_steps": steps})
    safe.step("saved-run snapshot", lambda: saved.snapshot(cfg, "pipeline", log), log)
    if "models_not_run" in extra:                # requested models that could not run: say so at the end, not only mid-log
        nr = extra["models_not_run"]
        log("\nREQUESTED BUT NOT RUN (see comparison/10_models_not_run.csv):")
        for reason, g in nr.groupby("reason", sort=False):
            log(f"  {', '.join(g['model'])}: {reason}")
    log(f"\nDone. Outputs in {out}")


if __name__ == "__main__":
    from src.utils import safe as _safe
    _safe.main(main, "run_pipeline.py")
