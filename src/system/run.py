"""System of targets: e.g. a mortgage rate and a deposit rate, mortgage and commercial loans, deposits.

How it works

1. Order. Targets are ordered so that every target comes after the targets it uses: rates first, then the
   loans that respond to them, then the deposits that respond to rates and loans. Which target uses which is
   given in the config ("uses"), found in the data (system.links: auto, a Granger-type test for every pair of
   targets) or both (system.links: both); see src/system/links.py and system/0_target_links.csv.
2. Chain. Each target runs through the complete single-target project (selection, every model family,
   backtest, formula, calculator), with the earlier targets added to its candidate drivers as series
   "SYS.<NAME>" (history = actual values, scenarios = the earlier target's forecast), optionally as a spread
   over a market rate ("SYS.<NAME>_SPREAD"). Their expected signs come from the config. Selection decides
   whether they earn a place.
3. Joint backtest. A target's own backtest uses the ACTUAL path of the earlier targets. The joint backtest
   re-forecasts the whole chain from each origin: the earlier targets' FORECASTS feed the later ones. This is
   the honest accuracy of the system ("chain"), shown next to "chain, actual inputs" (what the single-target
   backtest measures).
4. Out of sample. At each origin, every target's drivers are re-selected with data up to the origin, and the
   chain forecasts itself (optional, system.oos).
5. BVARX challenger. All targets' changes in one VAR(1) with the macro drivers of the chain as exogenous
   inputs; cross-target effects shrunk towards 0 (Minnesota-type prior), own lags and macro effects not shrunk.
6. Reconciliation. For identities such as total loans = mortgage + commercial, the total is also forecast on
   its own and all forecasts are combined so the identity holds (WLS / MinT-diagonal, weights from backtest
   errors).
7. Ratios. E.g. loan-to-deposit under every scenario, against its historical range.

Outputs: outputs/<run>/system/ (tables, charts, summary.md, fitted/) and outputs/<run>/targets/<name>/ (each
target's complete single-target results).
"""
import copy
import json
import os
import pickle

import numpy as np
import pandas as pd
import yaml

from ..features.transforms import feature_matrix, parse_feature
from ..modelling.search import backtest_origins, refit_flags
from ..utils import target as tg
from ..utils.io import Context, add_constructed, drop_undated, read_table, to_number, to_quarters

DEFAULTS = {"presets": "fast", "hyperparameters": {}, "target_oos": False, "oos": True, "reconcile": True,
            "links": "config", "link_lags": 2, "link_alpha": 0.05,
            "structure": {"enabled": True, "lags": [1, 2, 4]},
            "bvarx": {"enabled": True, "lambda": 0.2}, "sur": {"enabled": True, "simulations": 300, "min_overlap": 0.8},
            "vecm": {"enabled": True, "lambda": 0.2, "relations": []},
            "date_column": "date", "identities": [], "ratios": [], "base": None}


def target_options(scfg, t, preset_opts, first=None, log=print):
    """The settings one target runs with: the preset, then (with system.base) your own config's settings, then the
    system's and the target's hyperparameters. With a base config, what belongs to one target only is reset, so a
    target never inherits another's events file, literature workbook or same-growth concepts.

    Args:
        scfg: system settings. t: the target (dict; may have literature, events, hyperparameters).
        preset_opts: the preset's options.

    Returns:
        nested options dict for macroforecast.run.
    """
    import macroforecast as mf
    opts = copy.deepcopy(preset_opts)
    base = scfg.get("_base_cfg")
    if base:
        from macroforecast.api import DATE_KEYS
        keep = {k: v for k, v in (base.get("sample") or {}).items() if k in DATE_KEYS}
        es = keep.get("estimation_start")
        if es and first is not None:                 # your dates only where they fit this target's own history
            need = first + int((base.get("features") or {}).get("max_lag", 4)) + 2
            if pd.Period(str(es), freq="Q") < need:
                log(f"  {t['name']} starts in {first}: your estimation start {es} is before it, so its sample "
                    "dates are inferred from its own history")
                keep = {k: v for k, v in keep.items() if k == "hist_end"}
        if keep:                                     # your sample dates (run() would otherwise re-infer them)
            opts = mf.api._merge(opts, {"sample": keep})
        opts = mf.api._merge(opts, {"data": {"events": {"file": t.get("events")}}})
        if not t.get("literature"):                   # this target has no workbook: no theory-based models
            opts = mf.api._merge(opts, {"literature": {"workbook": None},
                                        "models": {"literature": False, "hybrids": False, "same_growth": []}})
    opts = mf.api._merge(opts, mf.parse_options(scfg.get("hyperparameters")))
    return mf.api._merge(opts, mf.parse_options(t.get("hyperparameters")))


def _known_relations(rels, names):
    """Keep the VECM relations whose targets are all in the system.

    Args:
        rels: relations from system.vecm.relations. names: target names of this system.

    Returns:
        (kept relations, [(relation name, [missing targets])]).
    """
    keep, dropped = [], []
    for r in rels:
        need = (list(r.get("numerator") or []) + list(r.get("denominator") or [])) if r.get("numerator") \
            else [r.get("target")]
        miss = [str(t) for t in need if t not in names]
        (dropped.append((r.get("name", "?"), miss)) if miss else keep.append(r))
    return keep, dropped


def _stage(name, fn, log=print):
    """Run one system stage; if it fails, say where (file and line) and go on without it.

    Returns:
        (fn's result, None) or (None, the error message).
    """
    import traceback
    try:
        from ..utils import safe
        safe._test_failure(f"system: {name}")       # tests: MF_FAIL can make this stage fail
        return fn(), None
    except Exception as ex:
        tb = traceback.extract_tb(ex.__traceback__)
        here = next((f for f in reversed(tb) if "/src/" in f.filename or "/macroforecast/" in f.filename), tb[-1])
        lib = tb[-1]
        where = f"{os.path.basename(here.filename)}:{here.lineno} in {here.name}"
        if lib is not here:
            where += f" (in {os.path.basename(lib.filename)}:{lib.lineno})"
        msg = f"{type(ex).__name__}: {ex} - at {where}"
        log(f"  SKIPPED - {name}: {msg}. The other system models and the Chain still run.")
        from ..utils import safe
        safe.note(f"system: {name}", f"{type(ex).__name__}: {ex}", where)
        return None, msg


def _log_samples(model, log=print):
    """Each equation's estimation sample, and whether the equations were estimated jointly or one by one."""
    sm = getattr(model, "samples", None)
    if not sm:
        return
    log(f"  {model.name}: {model.mode}; samples " + ", ".join(f"{k} {a}-{b} ({n} q)" for k, (a, b, n) in sm.items())
        + (f"; shared quarters {len(model.rows)}" if getattr(model, "rows", None) is not None else ""))
    if model.mode.startswith("per-equation"):
        log(f"  the targets' histories differ a lot (they share {len(model.rows)} quarters): each equation is "
            "estimated on its own full history, and the correlation of their surprises on the shared quarters "
            "(system.sur.min_overlap)")


def sysname(name):
    return "SYS." + str(name).upper()


def order(targets):
    """Targets sorted so every target comes after the ones it uses."""
    by = {t["name"]: t for t in targets}
    done, out = set(), []

    def visit(n, path=()):
        if n in done:
            return
        if n in path:
            raise ValueError(f"system targets use each other in a circle: {' -> '.join(path + (n,))}")
        for u in by[n].get("uses") or []:
            if u["target"] not in by:
                raise KeyError(f"target '{n}' uses '{u['target']}', which is not a system target")
            visit(u["target"], path + (n,))
        done.add(n)
        out.append(by[n])
    for t in targets:
        visit(t["name"])
    return out


def settings(scfg):
    s = copy.deepcopy(DEFAULTS)
    for k, v in scfg.items():
        s[k] = {**s[k], **v} if isinstance(v, dict) and isinstance(s.get(k), dict) else v
    return s


def tr_row(master, target):
    """The target_names row of a target, or None."""
    from ..utils import master as ms
    tr = ms.target_rows(master)
    hit = tr[tr["target"].map(lambda v: ms._match([v], target) is not None)]
    return next(hit.itertuples(), None)


def resolve_master(scfg, t, path_of, folder):
    """One master file for every target (system.master, or a target's metadata / literature pointing at one):
    replace it by this target's own workbook and metadata, extracted to folder (see src/utils/master.py).
    The target's rows are those of t['master_target'] (default: the target's name)."""
    from ..utils import master as ms
    m = path_of(scfg.get("master"))
    if t.get("_no_literature") and t.get("metadata") and not ms.is_master(t["metadata"]):
        return                                       # its own metadata, no literature: nothing from the master
    for k in ("metadata", "literature"):
        if ms.is_master(t.get(k)) or (m and not t.get(k) and not (k == "literature" and t.get("_no_literature"))):
            t["_master"] = t.get(k) if ms.is_master(t.get(k)) else m
    if m:
        t["metadata"] = t.get("metadata") or m
        if ("literature" not in t or t["literature"] is None) and not t.get("_no_literature"):
            t["literature"] = m
    src = t.get("_master") or (t.get("metadata") if ms.is_master(t.get("metadata")) else None)
    if not t.get("master_target") and src:           # the master's target_names: your column -> its target
        tr = ms.target_rows(src)
        yours = {str(y).strip().lower(): tn for tn, y in zip(tr["target"], tr["your_name"]) if y}
        hit = yours.get(str(t.get("column", "")).strip().lower())
        if hit:
            t["master_target"] = hit
    name = t.get("master_target") or t["name"]
    if src and ms.is_master(src):
        x = ms.extract(src, name, folder)
        if x.get("generic"):                         # a target you added without 'like': free signs
            hp = t.setdefault("hyperparameters", {})
            if isinstance(hp, dict):
                hp["features.require_sign_prior"] = False
        if not t.get("form") and not t.get("transform"):
            row = tr_row(src, x["target"])
            if row is not None and row.form:
                t["transform"] = row.form
            if row is not None:
                t.setdefault("units", row.units or None)
                t.setdefault("label", row.label or None)
    if ms.is_master(t.get("metadata")):
        t["metadata"] = ms.resolve(t["metadata"], "metadata", name, folder)
    if ms.is_master(t.get("literature")):
        t["literature"] = ms.extract(t["literature"], name, folder)["workbook"]   # None: no workbook for it
    if not t.get("metadata"):
        raise ValueError(f"system target '{t['name']}' has no metadata (give metadata:, or system.master)")


def apply_names(scfg, base_cfg, path_of, folder):
    """Your macro names (the master's macro_names sheet, or system.names) applied to the system config (uses'
    spread_over, relations' against, ...) and the base config (deflator, constructed series), and passed on to
    every target's run. Returns the map."""
    from ..utils import master as ms
    src = path_of(scfg.get("master")) or next((t.get("_master") for t in scfg["targets"] if t.get("_master")), None)
    names = ms.name_map(src, path_of(scfg.get("names")))
    if not names:
        return names
    for k in ("targets", "vecm", "ratios", "identities"):
        if k in scfg:
            scfg[k] = ms.rename_tree(scfg[k], names)
    ms.rename_config(base_cfg, names)
    hp = scfg.get("hyperparameters") or {}
    if isinstance(hp, dict):
        hp["literature.names"] = ms.write_names(names, folder)
        scfg["hyperparameters"] = hp
    return names


# ------------------------------------------------------------------------------------------------- 1-2 chain
def _augment(base_cfg, t, done, outs, inputs):
    """Macro scenario files and metadata for one target: the base ones plus the earlier targets it uses.

    Returns:
        (macro {scenario: file}, metadata file, extra constructed entries)
    """
    from ..utils.config import load_config  # noqa: F401
    scen = base_cfg["data"]["macro"]["scenarios"]
    meta = read_table(t["metadata"])
    geo = ((base_cfg.get("features") or {}).get("allowed_geographies") or [""])[0] or "System"   # passes the filter
    cons, rows, seen = [], [], set()
    for u in t.get("uses") or []:
        up = done[u["target"]]
        nm = sysname(up["name"])
        sp = u.get("spread_over")
        if sp and f"{nm}_SPREAD" in {c["name"] for c in cons}:
            continue                                  # the same spread twice: once is enough
        if nm in seen:                                # used twice (e.g. as a level and as a spread): one row
            if not sp:
                for r in rows:
                    if r["mnemonic"] == nm and not r["expected_sign"]:
                        r["expected_sign"] = int(u.get("sign", 0))
        else:
            seen.add(nm)
            rows.append({"mnemonic": nm, "description": f"{up.get('label') or up['name']} (system: its own forecast)",
                         "geography": geo, "theme": f"System: {up['name']}",
                         "transform": "dlog" if up["form"] == "dlog" else "diff",   # a rate: its change
                         "expected_sign": 0 if sp else int(u.get("sign", 0))})
        if sp:
            cons.append({"name": f"{nm}_SPREAD", "expression": f"`{nm}` - `{sp}`",
                         "description": f"{up.get('label') or up['name']} minus {sp} (system spread, pp)",
                         "geography": geo, "theme": f"System: {up['name']}", "transform": "diff",
                         "expected_sign": int(u.get("sign", 0))})
    if rows:
        meta = pd.concat([meta, pd.DataFrame(rows)], ignore_index=True)
    mf = os.path.join(inputs, f"metadata_{t['name']}.csv")
    meta.to_csv(mf, index=False)
    files = {}
    for s, f in scen.items():
        dcol = base_cfg["data"]["macro"].get("date_column", "date")
        df = drop_undated(read_table(f), dcol, f"macro file '{s}'")
        q = to_quarters(df[dcol])
        for u in t.get("uses") or []:
            up = done[u["target"]]
            path = outs[up["name"]]["paths"][s] if s in outs[up["name"]]["paths"] else outs[up["name"]]["paths"]["__hist__"]
            df[sysname(up["name"])] = pd.Series(path.reindex(q).values, index=df.index)
        p = os.path.join(inputs, f"macro_{t['name']}_{s}.csv".replace(" ", "_"))
        df.to_csv(p, index=False)
        files[s] = p
    return files, mf, cons


def run_chain(scfg, base_cfg, data, out_dir, log=print):
    """Every target through the single-target project, in order. Returns {name: info}."""
    import macroforecast as mf
    from macroforecast.forecaster import PRESETS
    from .links import resolve as resolve_links      # system.links: config, auto (from the data) or both
    links_tab = resolve_links(scfg, data, (base_cfg.get("sample") or {}).get("dummy_quarters") or [], log)
    targets = order(scfg["targets"])
    inputs = os.path.join(out_dir, "system", "inputs")
    os.makedirs(inputs, exist_ok=True)
    if len(links_tab):
        links_tab.to_csv(os.path.join(out_dir, "system", "0_target_links.csv"), index=False)
    log("System order: " + " -> ".join(t["name"] for t in targets))
    # your financial variables (system.financial, or the base config's financial.columns): each target compares
    # its macro model with and without them (three benchmark models), as a single run does
    fin_cols = list(scfg.get("financial") or (base_cfg.get("financial") or {}).get("columns") or [])
    fin_cols = [c for c in fin_cols if c in data.columns]
    fin_file = None
    if fin_cols:
        fin_file = os.path.join(inputs, "financial_variables.csv")
        data[fin_cols].rename_axis("date").reset_index().assign(date=lambda d: d["date"].astype(str)).to_csv(
            fin_file, index=False)
        log(f"System: financial variables for every target's benchmark check: {fin_cols}")
    done, outs = {}, {}
    for t in targets:
        col = t["column"]
        s = data[col].dropna()
        from ..utils import zeros as _zeros            # as a single-target run: zeros before it starts are not data
        s, _nz = _zeros.trim_leading(s, {"target": {**(base_cfg.get("target") or {}), **(t.get("target") or {})}})
        if _nz:
            log(f"  {t['name']}: {_nz} zero quarter(s) before the series starts are left out (it starts {s.index[0]})")
        form = tg.spec(t.get("transform", "auto"), s, float(t.get("bound_eps", (base_cfg.get("target") or {})
                                                                 .get("bound_eps", 1e-4))))
        t = {**t, "form": form}
        log(f"System: target {t['name']} ({form}){' using ' + ', '.join(u['target'] for u in t.get('uses') or []) if t.get('uses') else ''} ...")
        for u in t.get("uses") or []:                 # an earlier target that starts much later cannot be a driver
            us = data[done[u["target"]]["column"]].dropna()
            if len(us) and len(s) and us.index[0] > s.index[0] + 8:
                log(f"  note: {u['target']} starts in {us.index[0]}, {t['name']} in {s.index[0]}: as a driver it "
                    f"would leave {t['name']} only the quarters from {us.index[0]} on, so it is offered only if "
                    "it covers the estimation sample (candidates with gaps there are left out)")
        macro, meta_f, cons = _augment(base_cfg, t, done, outs, inputs)
        opts = target_options(scfg, t, PRESETS[scfg["presets"]],
                              first=pd.Period(s.index[0], freq="Q") if len(s) else None, log=log)
        opts.setdefault("target", {}).update(transform=form, label=t.get("label") or t["name"],
                                             units=t.get("units") or ("pp" if form == "diff" else None))
        if cons:
            opts.setdefault("data", {})["constructed"] = list(base_cfg["data"].get("constructed") or []) + cons
        if fin_file:                                   # never the target itself
            opts["financial"] = {**(opts.get("financial") or {}), "columns": [c for c in fin_cols if c != col],
                                 "file": fin_file, "date_column": "date"}
        series = s.rename(col)
        series.index = series.index.astype(str)
        src_m = t.get("_master") or scfg.get("_master_path")
        if not src_m:
            raise ValueError(f"system target {t['name']}: no literature master - set system.master (or a target's "
                             "metadata / literature) to your master file")
        opts = mf.api._merge(opts, {"literature": {"master": None, "workbook": t.get("literature"),
                                                   "source_master": src_m},
                                    "data": {"metadata": {"file": meta_f}}})
        res = mf.run(series.rename_axis("date"), None, target_column=col, macro=macro,
                     events=t.get("events"), options=opts, run_name=t["name"], base_config=scfg.get("base"),
                     output_dir=os.path.join(out_dir, "targets"), oos=bool(scfg.get("target_oos")))
        best = (res.best or {}).get("best_model")
        S = res.forecasts
        paths = {"__hist__": series_level(s)}
        for sc, g in S[S["model"] == best].groupby("scenario"):
            fc = pd.Series(g["balance_forecast"].values, index=pd.PeriodIndex(g["date"], freq="Q"))
            paths[sc] = pd.concat([series_level(s), fc])
        outs[t["name"]] = {"results": res, "best": best, "paths": paths, "form": form, "column": col}
        done[t["name"]] = t
        log(f"  {t['name']}: best model {best}")
    if fin_file:
        try:
            financial_summary(targets, out_dir, fin_cols, log)
        except Exception as e:                        # noqa: BLE001 - a summary, never a reason to stop
            log(f"  financial variables: summary not written ({type(e).__name__}: {e})")
    return targets, done, outs


def financial_summary(targets, out_dir, fin_cols, log=print):
    """system/9_financial_value.csv: for every target, the direct model's backtest error with its macro drivers
    alone, adding the financial variables, and with the financial variables alone (from each target's
    comparison/15_financial_value.csv), and the change the financial variables make."""
    rows = []
    for t in targets:
        f = os.path.join(out_dir, "targets", t["name"], "comparison", "15_financial_value.csv")
        if not os.path.exists(f) or not os.path.getsize(f):
            continue
        T = pd.read_csv(f)
        if "comparison" not in T or "error" not in T:
            continue
        g = dict(zip(T["comparison"], T["error"]))
        b0, b1 = g.get("Macro drivers, direct (baseline)"), g.get("Macro drivers + financial, direct")
        sel = "all"
        sf = os.path.join(out_dir, "targets", t["name"], "comparison", "15b_financial_selection.csv")
        if os.path.exists(sf) and os.path.getsize(sf):
            S = pd.read_csv(sf)
            if "horizons_selected" in S:
                S = S[S["model"].astype(str).str.contains(r"drivers \+ financial")]
                sel = ", ".join(f"{r.variable} ({getattr(r, 'form_lag', '')}, h {r.selected_at_horizons})"
                                for r in S.itertuples() if r.horizons_selected > 0) or "none"
        rows.append({"target": t["name"], "financial_variables": ", ".join(c for c in fin_cols if c != t["column"]),
                     "selected": sel,
                     "macro_direct": b0, "macro_plus_financial": b1,
                     "financial_only": g.get("Financial only (own history + financial), direct"),
                     "best_model_no_financial": g.get("Best model overall (no financial)"),
                     "change_pct": (b1 - b0) / b0 * 100 if b0 and b1 is not None and b0 == b0 and b1 == b1 else None,
                     "units": "pp" if t.get("form") == "diff" else "%"})
    if rows:
        R = pd.DataFrame(rows)
        R.to_csv(os.path.join(out_dir, "system", "9_financial_value.csv"), index=False)
        for r in R.itertuples():
            if r.change_pct == r.change_pct and r.change_pct is not None:
                log(f"  financial variables, {r.target}: direct error {r.macro_direct:.3f} -> "
                    f"{r.macro_plus_financial:.3f}{r.units} ({r.change_pct:+.1f}%)")


def series_level(s):
    x = s.copy()
    x.index = pd.PeriodIndex(x.index.astype(str), freq="Q")
    return x


# ------------------------------------------------------------------------------------------------- 3 joint backtest
class Member:
    """One target inside the joint backtest: its Context, chosen model and the targets it uses."""

    def __init__(self, t, info):
        from ..utils.config import load_config
        from ..utils.saved import load_models
        self.t, self.name, self.form = t, t["name"], info["form"]
        self.cfg = load_config(info["results"].config_file)
        tg.set_form(self.form)
        self.ctx = Context(self.cfg)
        self.models = load_models(info["results"].out_dir)
        self.best = info["best"]
        self.model = self.models.get(self.best)
        if self.model is None:                                  # some model types cannot be stored
            dd = [m for m in self.models.values() if getattr(m, "family", "") in ("Data-driven", "Literature")]
            self.model = dd[0] if dd else next(iter(self.models.values()))
            self.best = self.model.name
        self.uses = [u["target"] for u in t.get("uses") or []]
        self.full = pickle.dumps(self.model)              # the model on all history (the backtest re-fits a copy)
        self.model = pickle.loads(self.full)
        self.P = self.model.panel(self.ctx, self.ctx.base)

    def panel_with(self, upstream):
        """The model's panel with the earlier targets replaced by their forecasts after the origin."""
        mdf = self.ctx.base.copy()
        for name, path in upstream.items():
            col = sysname(name)
            if col in mdf.columns:
                v = mdf[col].copy()
                common = path.index.intersection(v.index)
                v.loc[common] = path.loc[common].values
                mdf[col] = v
        scen, _ = add_constructed(self.cfg, {"x": mdf}, self.ctx.meta.copy())
        return self.model.panel(self.ctx, scen["x"])


def joint_forecast(members, origin, H, refit, start_of, models_at=None):
    """Forecast the chain from one origin. Returns {name: (forecast changes, actual changes, level at origin,
    forecast levels Series)} for the chain and for the chain with actual inputs."""
    out, oracle, paths = {}, {}, {}
    for m in members:
        tg.set_form(m.form)
        mod = models_at.get(m.name, m.model) if models_at else m.model
        P = mod.panel(m.ctx, m.ctx.base) if models_at else m.P
        if refit:
            mod.fit(P, start_of(m), origin)
        if origin not in m.ctx.idx:
            continue
        o = m.ctx.idx.get_loc(origin)
        L0 = float(m.ctx.level.iloc[o])
        Pm = (m.panel_with({u: paths[u] for u in m.uses}) if models_at is None else
              _panel_with(m, mod, {u: paths[u] for u in m.uses})) if m.uses else P
        h = min(H, len(m.ctx.idx) - o - 1)
        if h <= 0:
            continue
        fc = np.asarray(mod.forecast(Pm, origin, h), float)
        fo = np.asarray(mod.forecast(P, origin, h), float) if m.uses else fc
        act = m.ctx.y.iloc[o + 1:o + 1 + h].values.astype(float)
        dates = m.ctx.idx[o + 1:o + 1 + h]
        lv = pd.Series(tg.path(L0, fc), index=dates)
        hist = m.ctx.level.iloc[:o + 1]
        paths[m.name] = pd.concat([hist, lv])
        out[m.name] = (fc, act, L0, lv, m.form)
        oracle[m.name] = (fo, act, L0, pd.Series(tg.path(L0, fo), index=dates), m.form)
    return out, oracle


def _panel_with(m, mod, upstream):
    mdf = m.ctx.base.copy()
    for name, path in upstream.items():
        col = sysname(name)
        if col in mdf.columns:
            common = path.index.intersection(mdf.index)
            mdf.loc[common, col] = path.loc[common].values
    scen, _ = add_constructed(m.cfg, {"x": mdf}, m.ctx.meta.copy())
    return mod.panel(m.ctx, scen["x"])


def _rows(res, origin, method, test, covid):
    rows = []
    for name, (fc, act, L0, lv, form) in res.items():
        tg.set_form(form)
        cf, ca = np.cumsum(fc), np.cumsum(act)
        for h in range(1, len(fc) + 1):
            if np.isnan(ca[h - 1]):
                break
            rows.append({"target": name, "method": method, "test": test, "origin": str(origin), "horizon_q": h,
                         "date": str(lv.index[h - 1]), "forecast_level": float(lv.iloc[h - 1]),
                         "actual_level": float(tg.level_after(L0, ca[h - 1])),
                         "error_pct": float(tg.error(cf[h - 1], ca[h - 1], s0=tg.state(L0))) * 100,
                         "units": "%" if form == "dlog" else "pp", "covid_window": covid(origin, h)})
    return rows


def covid_checker(cfg):
    dq = [pd.Period(q, freq="Q") for q in cfg["sample"]["dummy_quarters"]]

    def f(origin, h):
        if not dq:
            return False
        w = pd.period_range(origin + 1, origin + h, freq="Q")
        return bool(((w >= min(dq)) & (w <= max(dq))).any())
    return f


def joint_backtest(members, H, log=print, keep=None):
    """Rolling joint backtest at the first target's origins and re-estimation schedule."""
    c0 = members[0].ctx
    origins = [c0.idx[o] for o in backtest_origins(c0)]
    flags = refit_flags(c0, backtest_origins(c0))
    covid = covid_checker(members[0].cfg)
    start = {m.name: pd.Period(m.cfg["sample"]["estimation_start"], freq="Q") for m in members}
    rows = []
    for o, fl in zip(origins, flags):
        res, ora = joint_forecast(members, o, H, fl, lambda m: start[m.name])
        rows += _rows(res, o, "Chain", "backtest", covid)
        rows += _rows({k: v for k, v in ora.items() if members_by(members)[k].uses}, o, "Chain, actual inputs",
                      "backtest", covid)
        if keep is not None:
            keep[str(o)] = res
        if fl and keep is not None:
            keep.setdefault("__models__", {})[str(o)] = {m.name: pickle.dumps(m.model) for m in members}
    return pd.DataFrame(rows)


def members_by(members):
    return {m.name: m for m in members}


def joint_oos(members, scfg, H, log=print):
    """Out-of-sample: at each origin every target's drivers are re-selected with data up to the origin, then the
    chain forecasts itself."""
    from ..pipelines import en_first, focus_first, screen_first
    from ..utils.cache import StepCache
    from ..validation import oos
    APP = {"screen_first": screen_first, "en_first": en_first, "focus_first": focus_first}
    c0 = members[0].cfg
    first = pd.Period(c0["oos"]["first_origin"], freq="Q")
    end = members[0].ctx.idx[members[0].ctx.end]
    origins = [q for q in members[0].ctx.idx if first <= q < end][::int(c0["oos"].get("step", 4))]
    covid = covid_checker(c0)
    rows, picks = [], []
    for o in origins:
        at = {}
        for m in members:
            tg.set_form(m.form)
            cache = StepCache(m.cfg["cache"]["dir"], enabled=m.cfg["cache"]["enabled"])
            aps = {n: APP[n] for n in m.cfg["approaches"] if n in APP}
            try:
                ms, sel, est = oos.models_at(m.cfg, m.ctx, aps, m.ctx.idx.get_loc(o), cache)
            except Exception as ex:
                log(f"  oos {o} {m.name}: {ex}")
                continue
            pick = next((x for x in ms if x.name == m.best), None) or \
                next((x for x in ms if x.family == "Data-driven"), ms[0])
            at[m.name] = pick
            picks.append({"origin": str(o), "target": m.name, "model": pick.name,
                          "drivers": ", ".join(getattr(pick, "features", []) or [])})
        start = {m.name: pd.Period(m.cfg["sample"]["estimation_start"], freq="Q") for m in members}
        res, ora = joint_forecast(members, o, H, True, lambda m: start[m.name], models_at=at)
        rows += _rows(res, o, "Chain", "oos", covid)
        rows += _rows({k: v for k, v in ora.items() if members_by(members)[k].uses}, o, "Chain, actual inputs",
                      "oos", covid)
        log(f"  system oos origin {o}")
    return pd.DataFrame(rows), pd.DataFrame(picks)


# ------------------------------------------------------------------------------------------------- 5 BVARX
class BVARX:
    """VAR(1) of every target's change with exogenous macro drivers; cross-target lags shrunk towards 0.

    Equation i: y_i,t = c_i + sum_j a_ij y_j,t-1 + b_i' x_t + e_i,t. Prior: a_ij ~ N(0, (lam * s_i / s_j)^2)
    for j != i (s = residual std. dev. of a univariate AR(1)); own lag, constant and macro effects flat.
    The posterior mean is a ridge regression with those penalties.
    """

    def __init__(self, names, forms, exog, lam=0.2):
        self.names, self.forms, self.exog, self.lam = list(names), dict(forms), list(exog), float(lam)
        self.name = "BVARX (all targets)"

    def fit(self, Y, X, rows):
        """Y: DataFrame of changes (columns = targets), X: DataFrame of exogenous features; rows: index labels."""
        n = len(self.names)
        Yv, Xv = Y.loc[rows].values, X.loc[rows].values
        Yl = Y.shift(1).loc[rows].values
        ok = ~np.isnan(Yv).any(1) & ~np.isnan(Yl).any(1) & ~np.isnan(Xv).any(1)
        Yv, Yl, Xv = Yv[ok], Yl[ok], Xv[ok]
        self.rows = pd.Index(rows)[ok]
        s = np.array([np.std(Yv[:, i] - np.polyval(np.polyfit(Yl[:, i], Yv[:, i], 1), Yl[:, i])) for i in range(n)])
        Z = np.column_stack([np.ones(len(Yv)), Yl, Xv])
        self.A, self.c, self.B = np.zeros((n, n)), np.zeros(n), np.zeros((n, Xv.shape[1]))
        for i in range(n):
            pen = np.zeros(Z.shape[1])
            for j in range(n):
                if j != i:
                    pen[1 + j] = (s[i] ** 2) / max((self.lam * s[i] / max(s[j], 1e-12)) ** 2, 1e-18)
            coef = np.linalg.solve(Z.T @ Z + np.diag(pen), Z.T @ Yv[:, i])
            self.c[i], self.A[i], self.B[i] = coef[0], coef[1:1 + n], coef[1 + n:]
        self.n_obs = len(Yv)
        return self

    def forecast(self, y0, Xf):
        """y0: last actual changes (n), Xf: exogenous values for the forecast quarters (H x k)."""
        out, y = [], np.asarray(y0, float)
        for x in Xf:
            y = self.c + self.A @ y + self.B @ x
            out.append(y.copy())
        return np.array(out)

    def table(self):
        rows = []
        for i, nm in enumerate(self.names):
            rows.append({"equation": nm, "term": "constant", "coef": self.c[i]})
            rows += [{"equation": nm, "term": f"{self.names[j]} (lag 1)", "coef": self.A[i, j],
                      "cross": j != i} for j in range(len(self.names))]
            rows += [{"equation": nm, "term": f, "coef": self.B[i, k]} for k, f in enumerate(self.exog)]
        return pd.DataFrame(rows)


def bvarx_inputs(members):
    """Changes of every target and the exogenous macro drivers (non-system) of the chain's models."""
    Y = pd.DataFrame({m.name: m.ctx.y for m in members})
    exog = []
    for m in members:
        for f in getattr(m.model, "features", []) or []:
            try:
                code = parse_feature(f)[0]
            except ValueError:
                continue
            if not code.startswith("SYS.") and f not in exog:
                exog.append(f)
    c0 = members[0]
    X = feature_matrix(c0.ctx.base, exog, c0.cfg["features"].get("deflator")) if exog else \
        pd.DataFrame(index=c0.ctx.base.index)
    return Y, X, exog


def bvarx_backtest(members, lam, H, keep=None):
    Y, X, exog = bvarx_inputs(members)
    forms = {m.name: m.form for m in members}
    c0 = members[0].ctx
    covid = covid_checker(members[0].cfg)
    start = min(pd.Period(m.cfg["sample"]["estimation_start"], freq="Q") for m in members)   # complete rows only
    origins = [c0.idx[o] for o in backtest_origins(c0)]
    flags = refit_flags(c0, backtest_origins(c0))
    bv = BVARX(Y.columns, forms, exog, lam)
    rows = []
    for o, fl in zip(origins, flags):
        if fl:
            bv.fit(Y, X, Y.loc[start:o].index)
            if keep is not None:
                keep[str(o)] = pickle.dumps(bv)
        rows += _bvarx_rows(bv, members, Y, X, o, H, covid, "backtest")
    bv.fit(Y, X, Y.loc[start:c0.idx[c0.end]].index)
    return pd.DataFrame(rows), bv, Y, X


def _bvarx_rows(bv, members, Y, X, o, H, covid, test):
    idx = Y.index
    p = idx.get_loc(o)
    h = min(H, len(idx) - p - 1)
    if h <= 0:
        return []
    Xf = X.reindex(idx[p + 1:p + 1 + h]).values
    if np.isnan(Xf).any() or np.isnan(Y.iloc[p].values).any():
        return []
    F = bv.forecast(Y.iloc[p].values, Xf)
    res = {}
    for i, m in enumerate(members):
        L0 = float(m.ctx.level.loc[o])
        act = Y[m.name].iloc[p + 1:p + 1 + h].values
        tg.set_form(m.form)
        res[m.name] = (F[:, i], act, L0, pd.Series(tg.path(L0, F[:, i]), index=idx[p + 1:p + 1 + h]), m.form)
    return _rows(res, o, "BVARX", test, covid)


# ------------------------------------------------------------------------------------------------- 6 reconciliation
def reconcile_levels(total, parts, var_total, var_parts):
    """WLS (MinT with a diagonal error covariance) for total = sum(parts) at one horizon.

    Args:
        total: base forecast of the total. parts: base forecasts of the parts (array).
        var_total, var_parts: error variances (levels) from the backtest.

    Returns:
        reconciled parts (array); the reconciled total is their sum.
    """
    k = len(parts)
    S = np.vstack([np.ones(k), np.eye(k)])
    W = np.diag(np.r_[var_total, var_parts])
    Wi = np.linalg.inv(W)
    yhat = np.r_[total, parts]
    b = np.linalg.solve(S.T @ Wi @ S, S.T @ Wi @ yhat)
    return b


# ------------------------------------------------------------------------------------------------- summaries
def leaderboard(E, hz):
    if E.empty:
        return pd.DataFrame(), pd.DataFrame()
    Ex = E[~E["covid_window"]]
    by_h = (Ex.assign(a=Ex["error_pct"].abs()).groupby(["target", "method", "test", "horizon_q"], sort=False)
            .agg(MAPE_exCOVID=("a", "mean"), bias_exCOVID=("error_pct", "mean"), n=("a", "size"), units=("units", "first"))
            .reset_index())
    rows = []
    for (t, m, te), d in by_h.groupby(["target", "method", "test"], sort=False):
        d = d.set_index("horizon_q")
        r = {"target": t, "method": m, "test": te, "units": d["units"].iloc[0]}
        for h in hz:
            r[f"avg_1_{h}"] = d["MAPE_exCOVID"].loc[:h].mean() if h in d.index else np.nan
        rows.append(r)
    LB = pd.DataFrame(rows)
    have = [h for h in hz if LB[f"avg_1_{h}"].notna().any()]
    col = f"avg_1_{max(have)}" if have else f"avg_1_{max(hz)}"
    LB = LB.sort_values(["test", "target", col]).reset_index(drop=True)
    LB["ranked_on"] = col
    return by_h, LB


def scenario_paths(members, outs, bv, Y, X, scfg):
    """Every target under every scenario: the chain (each target's best model with the earlier targets'
    scenario forecasts) and the BVARX."""
    rows = []
    for m in members:
        tg.set_form(m.form)
        S = outs[m.name]["results"].forecasts
        d = S[S["model"] == outs[m.name]["best"]]
        rows += [{"target": m.name, "method": "Chain", "scenario": r.scenario, "date": r.date,
                  "level": r.balance_forecast} for r in d.itertuples()]
    if bv is not None:
        c0 = members[0]
        hist_end = Y.dropna().index[-1]              # the last quarter every target has (the VAR's origin)
        for sc, mdf in c0.ctx.macro.items():
            Xs = feature_matrix(mdf, bv.exog, c0.cfg["features"].get("deflator")) if bv.exog else \
                pd.DataFrame(index=mdf.index)
            fut = mdf.index[mdf.index > hist_end]
            if not len(fut):
                continue
            F = bv.forecast(Y.loc[hist_end].values, Xs.reindex(fut).values if bv.exog else np.zeros((len(fut), 0)))
            for i, m in enumerate(members):
                tg.set_form(m.form)
                lv = tg.path(float(m.ctx.level.loc[hist_end]), F[:, i])
                own_end = m.ctx.idx[m.ctx.end]           # a target reported later: only its quarters after that
                rows += [{"target": m.name, "method": "BVARX", "scenario": sc, "date": str(q), "level": float(v)}
                         for q, v in zip(fut, lv) if q > own_end]
    return pd.DataFrame(rows)


def ratio_units_warnings(table, members, ratios):
    """Ratios whose history is implausibly large or small: most likely the targets are in different units
    (e.g. one in $ thousands, the other in $ millions).

    Returns:
        list of messages.
    """
    if table is None or table.empty or "scenario" not in table:
        return []
    out = []
    lv = {m.name: m.ctx.level.dropna() for m in members}
    for r in ratios:
        h = table[(table["ratio"] == r["name"]) & (table["scenario"] == "history")]["value"]
        if h.empty:
            continue
        med = float(h.median())
        if not (0.02 <= abs(med) <= 50):
            size = ", ".join(f"{n} about {lv[n].iloc[-1]:,.0f}" for n in r["numerator"] + r["denominator"] if n in lv)
            out.append(f"ratio {r['name']} is about {med:,.3g} in the history: are its targets in the same units? "
                       f"(latest levels: {size}). Rescale a target in the data, or ignore this for a true ratio of "
                       "that size")
    return out


def ratio_table(paths, members, ratios, method="Chain"):
    """Ratios such as loan-to-deposit, history and every scenario, with the historical range."""
    rows = []
    hist = {m.name: m.ctx.level for m in members}
    for r in ratios:
        num = sum(hist[n] for n in r["numerator"])
        den = sum(hist[n] for n in r["denominator"])
        h = (num / den).dropna()
        lo, hi = float(h.min()), float(h.max())
        rows += [{"ratio": r["name"], "scenario": "history", "date": str(q), "value": float(v), "hist_min": lo,
                  "hist_max": hi, "outside_history": False} for q, v in h.items()]
        for meth in [x for x in ("Chain", "SUR chain", "VECM", "BVARX") if x in set(paths["method"])]:
            P = paths[paths["method"] == meth]
            for sc, g in P.groupby("scenario"):
                w = g.pivot_table(index="date", columns="target", values="level")
                if not set(r["numerator"] + r["denominator"]) <= set(w.columns):
                    continue
                v = (w[r["numerator"]].sum(axis=1, skipna=False) / w[r["denominator"]].sum(axis=1, skipna=False)).dropna()
                rows += [{"ratio": r["name"], "method": meth, "scenario": sc, "date": q, "value": float(x),
                          "hist_min": lo, "hist_max": hi, "outside_history": not (lo <= x <= hi)} for q, x in v.items()]
    return pd.DataFrame(rows)


def _fan_chart(out, fan, members):
    """SUR fan charts: 5-95% and 25-75% bands of every target, baseline and the most severe scenario."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scs = list(dict.fromkeys(fan["scenario"]))
    show = [scs[0]] + ([scs[-1]] if len(scs) > 1 else [])
    n = len(members)
    fig, axs = plt.subplots(n, 1, figsize=(7.5, 2.3 * n), squeeze=False)
    colors = ["#3b5ba5", "#c0504d"]
    for ax, m in zip(axs.ravel(), members):
        h = m.ctx.level.iloc[-20:]
        ax.plot(h.index.to_timestamp(), h.values, color="#222", lw=1.5)
        for col, sc in zip(colors, show):
            d = fan[(fan["target"] == m.name) & (fan["scenario"] == sc)]
            t = pd.PeriodIndex(d["date"], freq="Q").to_timestamp()
            ax.fill_between(t, d["p5"], d["p95"], color=col, alpha=0.12, lw=0)
            ax.fill_between(t, d["p25"], d["p75"], color=col, alpha=0.25, lw=0)
            ax.plot(t, d["p50"], color=col, lw=1.2, label=sc)
        ax.set_title(f"{m.name} (SUR chain: 50%, 90% bands)", fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    axs.ravel()[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "system_fan.png"), dpi=150)
    plt.close(fig)


def links_table(members):
    """How each target responds to the earlier targets in its chosen model (from its driver table)."""
    rows = []
    empty = pd.DataFrame(columns=["target", "model", "feature", "coef", "t", "p_value", "reading"])
    for m in members:
        f = os.path.join(m.cfg["out_dir"], "comparison", "3_drivers.csv")
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        d = d[(d["model"] == m.best) & d["term"].astype(str).str.contains("SYS.", regex=False)]
        for r in d.itertuples():
            rows.append({"target": m.name, "model": m.best, "feature": r.term, "coef": r.coef, "t": r.t,
                         "p_value": r.p, "reading": r.reading})
    return pd.DataFrame(rows) if rows else empty


def _chart(out, paths, members):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(members)
    cols = min(3, n)
    rows_ = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows_, cols, figsize=(4.4 * cols, 2.9 * rows_), squeeze=False)
    for ax, m in zip(axs.ravel(), members):
        h = m.ctx.level.iloc[-24:]
        ax.plot(h.index.to_timestamp(), h.values, color="#222", lw=1.6)
        d = paths[(paths["target"] == m.name) & (paths["method"] == "Chain")]
        for sc, g in d.groupby("scenario", sort=False):
            ax.plot(pd.PeriodIndex(g["date"], freq="Q").to_timestamp(), g["level"].values, lw=1.1, label=sc)
        ax.set_title(f"{m.name}: {m.best}", fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    axs.ravel()[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "system_scenarios.png"), dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------- run
def run(config_path, out_root=None, log=print, no_oos=False):
    """The whole system analysis from a system config (see config/system_example.yaml)."""
    from macroforecast.api import DEFAULT_BASE, PROJECT_ROOT, _abs
    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if (raw.get("system") or {}).get("panel_column"):
        raise ValueError("system.panel_column: panels (several banks) are not part of this version - "
                         "use the 'full' branch of the project for a panel system")
    scfg = settings(raw["system"])
    if no_oos:                                       # a quicker run: no out-of-sample test of the system
        scfg["oos"], scfg["target_oos"] = False, False
    if scfg.get("base") and "presets" not in raw["system"]:
        scfg["presets"] = "full"                     # your own config decides the models
    root = os.path.dirname(os.path.abspath(config_path))
    proj = PROJECT_ROOT
    # as for a single target: a config in the project's config/ folder reads paths from the project folder, one
    # in your own folder from that folder (then the other one, then the current folder)
    own = os.path.normcase(root) not in {os.path.normcase(os.path.abspath(proj)),
                                         os.path.normcase(os.path.abspath(os.path.join(proj, "config")))}

    def path_of(p):
        if p is None:
            return None
        p = os.path.expanduser(str(p))
        if os.path.isabs(p):
            return p
        for b in ((root, proj) if own else (proj, root)) + (os.getcwd(),):
            q = os.path.join(b, p)
            if os.path.exists(q):
                return os.path.abspath(q)
        return os.path.join(root if own else proj, p)
    out_root = out_root or raw.get("output_dir")      # the config's output_dir, as for a single target
    if out_root and not os.path.isabs(str(out_root)) and own:
        out_root = os.path.join(root, str(out_root))
    scfg["_master_path"] = path_of(scfg.get("master") or scfg.get("source_master")) \
        if (scfg.get("master") or scfg.get("source_master")) else None
    for t in scfg["targets"]:
        if str(t.get("literature")).strip().lower() in ("none", "no", "false"):   # no literature models
            t["literature"], t["_no_literature"] = None, True
        for k in ("metadata", "literature", "events"):
            t[k] = path_of(t.get(k))
        resolve_master(scfg, t, path_of, os.path.join(_abs(out_root) if out_root else os.path.join(proj, "outputs"),
                                                      raw.get("run_name", "system"), "inputs", "master"))
    if scfg.get("base"):                             # your own single-target config: its settings for every target
        scfg["base"] = path_of(scfg["base"])
        if not os.path.exists(scfg["base"]):
            raise SystemExit(f"system.base: {scfg['base']} not found")
    with open(scfg.get("base") or DEFAULT_BASE, encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    scfg["_base_cfg"] = copy.deepcopy(base_cfg) if scfg.get("base") else None
    if raw.get("macro"):
        base_cfg["data"]["macro"]["scenarios"] = {k: path_of(v) for k, v in raw["macro"].items()}
    else:
        base_cfg["data"]["macro"]["scenarios"] = {k: os.path.join(proj, v)
                                                   for k, v in base_cfg["data"]["macro"]["scenarios"].items()}
    run_name = raw.get("run_name", "system")
    out_dir = os.path.join(_abs(out_root) if out_root else os.path.join(proj, "outputs"), run_name)
    apply_names(scfg, base_cfg, path_of, os.path.join(out_dir, "inputs", "master"))
    sd = os.path.join(out_dir, "system")
    os.makedirs(sd, exist_ok=True)
    df = drop_undated(read_table(path_of(scfg["data"])), scfg.get("date_column", "date"), "system data file")
    df.index = to_quarters(df.pop(scfg.get("date_column", "date")))
    data = df.apply(lambda c: to_number(c)[0])
    if data.index.duplicated().any():             # a quarter twice (or monthly rows): the last row of each
        log(f"  system data: {int(data.index.duplicated().sum())} repeated quarter row(s): the last of each is used")
        data = data[~data.index.duplicated(keep="last")]

    targets, done, outs = run_chain(scfg, base_cfg, data, out_dir, log)
    log("System: joint backtest (earlier targets' forecasts feed the later ones) ...")
    members = [Member(done[t["name"]], outs[t["name"]]) for t in targets]
    H = int(members[0].cfg["sample"]["horizon"])
    hz = members[0].cfg["sample"]["report_horizons"]
    keep = {}
    E = joint_backtest(members, H, log, keep)
    bv, Y, X, bkeep = None, None, None, {}
    if (scfg.get("bvarx") or {}).get("enabled", True):
        log("System: BVARX challenger ...")
        r, _ = _stage("BVARX", lambda: bvarx_backtest(members, scfg["bvarx"].get("lambda", 0.2), H, bkeep), log)
        if r is not None:
            Eb, bv, Y, X = r
            if len(getattr(bv, "rows", [])):
                log(f"  BVARX: a VAR needs every target in every quarter: {len(bv.rows)} shared quarters "
                    f"({bv.rows[0]}-{bv.rows[-1]})")
            E = pd.concat([E, Eb], ignore_index=True)
    from . import joint
    covid = covid_checker(members[0].cfg)
    start0 = pd.Period(members[0].cfg["sample"]["estimation_start"], freq="Q")
    end0 = members[0].ctx.idx[members[0].ctx.end]
    sur, skeep, fan, sur_pts = None, {}, pd.DataFrame(), pd.DataFrame()
    if (scfg.get("sur") or {}).get("enabled", True):
        log("System: SUR estimation of the chain (equations estimated jointly) ...")
        joint.SURChain.min_overlap = float(scfg["sur"].get("min_overlap", 0.8))

        def _sur():
            Es_, sur_ = joint.sur_backtest(members, H, covid, _rows, skeep)
            _log_samples(sur_, log)
            return Es_, sur_, joint.sur_scenarios(members, sur_, int(scfg["sur"].get("simulations", 300)))
        r, _ = _stage("SUR chain", _sur, log)
        if r is not None:
            Es, sur, (sur_pts, fan) = r
            E = pd.concat([E, Es], ignore_index=True)
    stm, st_eq, st_pts = None, pd.DataFrame(), pd.DataFrame()
    if (scfg.get("structure") or {}).get("enabled", True) and len(members) > 1:
        from . import structure
        log("System: selected structure (each target selects from macro drivers and the other targets' past "
            "values; the chosen equations estimated jointly by SUR and forecast together) ...")

        def _struct():
            f_, eq_ = structure.select_all(members, scfg, log)
            Est_, stm_ = structure.backtest(members, f_, H, covid, _rows)
            _log_samples(stm_, log)
            return eq_, Est_, stm_, joint.sur_scenarios(members, stm_, 0)[0]
        r, _ = _stage("Selected structure", _struct, log)
        if r is not None:
            st_eq, Est, stm, st_pts = r
            E = pd.concat([E, Est], ignore_index=True)
    vm, vkeep, coint, vec_pts = None, {}, pd.DataFrame(), pd.DataFrame()
    rels = (scfg.get("vecm") or {}).get("relations") or []
    names_ = {m.name for m in members}
    rels, dropped = _known_relations(rels, names_)
    for nm_, miss in dropped:
        log(f"  VECM relation '{nm_}' left out: {', '.join(miss)} not a target of this system")
    if (scfg.get("vecm") or {}).get("enabled", True) and rels:
        log("System: VECM challenger (long-run relations between targets) ...")

        def _vecm():
            Y_, X_ = (Y, X) if Y is not None else bvarx_inputs(members)[:2]
            Ev_, vm_ = joint.vecm_backtest(members, rels, scfg["vecm"].get("lambda", 0.2), H, covid, _rows, Y_, X_,
                                           list(X_.columns), vkeep)
            return Ev_, vm_, joint.cointegration_tests(vm_, members[0].ctx.base, start0, end0), \
                joint.vecm_scenarios(members, vm_, Y_)
        r, _ = _stage("VECM", _vecm, log)
        if r is not None:
            Ev, vm, coint, vec_pts = r
            E = pd.concat([E, Ev], ignore_index=True)
    picks = pd.DataFrame()
    if scfg.get("oos"):
        log("System: out-of-sample test (re-selection at every origin, chained) ...")
        r, _ = _stage("Out-of-sample test", lambda: joint_oos(members, scfg, H, log), log)
        if r is not None:
            Eo, picks = r
            E = pd.concat([E, Eo], ignore_index=True)
    rec = pd.DataFrame()
    paths = _stage("Scenario paths", lambda: scenario_paths(members, outs, bv, Y, X, scfg), log)[0]
    paths = paths if paths is not None else pd.DataFrame(columns=["target", "method", "scenario", "date", "level"])
    paths = pd.concat([paths, sur_pts, st_pts, vec_pts], ignore_index=True)
    if scfg.get("reconcile") and scfg.get("identities"):
        log("System: reconciliation to identities ...")
        r, _ = _stage("Reconciliation", lambda: reconcile_all(scfg, base_cfg, data, members, outs, E, paths,
                                                              out_dir, H, log), log)
        if r is not None:
            E, rec, paths = r
    by_h, LB = leaderboard(E, hz)
    ratios = _stage("Ratios", lambda: ratio_table(paths, members, scfg.get("ratios") or []), log)[0]
    for w_ in ratio_units_warnings(ratios, members, scfg.get("ratios") or []):
        log(f"  WARNING - {w_}")
    ratios = ratios if ratios is not None else pd.DataFrame()
    links = links_table(members)
    tables = {"1_system_leaderboard": LB.round(4), "2_by_horizon": by_h.round(4), "3_forecast_paths": E.round(6),
              "4_scenario_paths": paths, "5_ratios": ratios, "6_links": links,
              "7_bvarx_coefficients": bv.table() if bv is not None else pd.DataFrame(),
              "8_reconciliation": rec, "9_oos_choices": picks,
              "4b_sur_fan": fan.round(4) if len(fan) else fan,
              "7b_sur_coefficients": sur.table() if sur is not None else pd.DataFrame(),
              "7c_sur_residual_correlation": sur.correlation().round(3).reset_index().rename(columns={"index": "target"})
              if sur is not None else pd.DataFrame(),
              "7d_vecm_coefficients": vm.table() if vm is not None else pd.DataFrame(),
              "7e_cointegration": coint,
              "7f_structure_equations": st_eq,
              "7g_structure_coefficients": stm.table() if stm is not None else pd.DataFrame(),
              "7h_structure_cross_target_effects": stm.equations() if stm is not None else pd.DataFrame(),
              "0_chain": pd.DataFrame([{"order": i + 1, "target": t["name"], "form": outs[t["name"]]["form"],
                                        "uses": ", ".join(u["target"] + (f" (spread over {u['spread_over']})"
                                                                         if u.get("spread_over") else "")
                                                          for u in t.get("uses") or []),
                                        "best_model": members[i].best,
                                        "drivers": ", ".join(getattr(members[i].model, "features", []) or [])}
                                       for i, t in enumerate(targets)])}
    for k, v in tables.items():
        if isinstance(v, pd.DataFrame):
            (v if len(v.columns) else pd.DataFrame(columns=["note"])).to_csv(os.path.join(sd, f"{k}.csv"), index=False)
    fd = os.path.join(sd, "fitted")
    os.makedirs(fd, exist_ok=True)
    with open(os.path.join(fd, "chain_models.pkl"), "wb") as f:
        pickle.dump({m.name: m.full for m in members}, f)
    with open(os.path.join(fd, "backtest_models.pkl"), "wb") as f:
        pickle.dump(keep.get("__models__", {}), f)
    if bv is not None:
        with open(os.path.join(fd, "bvarx.pkl"), "wb") as f:
            pickle.dump({"final": pickle.dumps(bv), "by_origin": bkeep}, f)
    if sur is not None:
        with open(os.path.join(fd, "sur.pkl"), "wb") as f:
            pickle.dump({"final": pickle.dumps(sur), "by_origin": skeep}, f)
    if stm is not None:
        with open(os.path.join(fd, "structure.pkl"), "wb") as f:
            pickle.dump({"final": pickle.dumps(stm)}, f)
    if vm is not None:
        with open(os.path.join(fd, "vecm.pkl"), "wb") as f:
            pickle.dump({"final": pickle.dumps(vm), "by_origin": vkeep}, f)
    _stage("Scenario chart", lambda: _chart(sd, paths, members), log)
    if len(fan):
        _stage("Fan charts", lambda: _fan_chart(sd, fan, members), log)
    from . import recommend as _rec
    _rt, _ri = _rec.write(sd, LB, [m.name for m in members], scfg, log)
    _summary(sd, run_name, tables, LB, rec=(_rt, _ri))
    with open(os.path.join(fd, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"order": [t["name"] for t in targets], "best": {m.name: m.best for m in members},
                   "forms": {m.name: m.form for m in members}}, f, indent=1)
    log(f"System results in {sd}")
    return {"leaderboard": LB, "folder": sd, "chain": tables["0_chain"], "links": links, "ratios": ratios}


def reconcile_all(scfg, base_cfg, data, members, outs, E, paths, out_dir, H, log):
    """For each identity (total = sum of parts): forecast the total on its own (single-target project, macro
    drivers only), then reconcile the chain's part forecasts with it, horizon by horizon, in the backtest and
    in every scenario."""
    import macroforecast as mf
    from macroforecast.forecaster import PRESETS
    rec_rows, newE, newP = [], [E], [paths]
    for idn in scfg["identities"]:
        parts = idn["sum"]
        tot = sum(data[members_by(members)[p].t["column"]] for p in parts).dropna()
        opts = target_options(scfg, idn, PRESETS[scfg["presets"]])
        opts.setdefault("target", {}).update(transform="dlog", label=idn["name"])
        s = tot.rename(idn["name"])
        s.index = s.index.astype(str)
        meta_ = idn.get("metadata") and os.path.abspath(idn["metadata"]) or members_by(members)[parts[0]].t["metadata"]
        opts = mf.api._merge(opts, {"literature": {"master": None, "workbook": idn.get("literature"),
                                                   "source_master": scfg.get("_master_path")
                                                   or members_by(members)[parts[0]].t.get("_master")},
                                    "data": {"metadata": {"file": meta_}}})
        if not idn.get("literature"):              # the total: macro drivers only, no theory-based models
            opts = mf.api._merge(opts, {"models": {"literature": False, "hybrids": False, "same_growth": []}})
        res = mf.run(s.rename_axis("date"), None, target_column=idn["name"],
                     macro=base_cfg["data"]["macro"]["scenarios"], options=opts, run_name=idn["name"],
                     base_config=scfg.get("base"),
                     output_dir=os.path.join(out_dir, "targets"), oos=False)
        best = (res.best or {}).get("best_model")
        bt = pd.read_csv(os.path.join(res.out_dir, "comparison", "12_backtest_forecasts.csv")) \
            if os.path.exists(os.path.join(res.out_dir, "comparison", "12_backtest_forecasts.csv")) else None
        ch = E[(E["method"] == "Chain") & (E["test"] == "backtest") & (E["target"].isin(parts))]
        if bt is None or ch.empty:
            log(f"  {idn['name']}: no backtest paths to reconcile with")
            continue
        bt = bt[bt["model"] == best]
        tcol = "forecast_balance"
        T = bt.rename(columns={tcol: "total_fc"})[["origin", "horizon_q", "total_fc", "actual_balance_organic"]]
        P = ch.pivot_table(index=["origin", "horizon_q"], columns="target", values="forecast_level")
        A = ch.pivot_table(index=["origin", "horizon_q"], columns="target", values="actual_level")
        J = P.join(T.set_index(["origin", "horizon_q"]), how="inner")
        if J.empty:
            continue
        # weights from mean squared errors (bias counts too), dummy windows left out
        cov = ch.groupby(["origin", "horizon_q"])["covid_window"].any()
        var = {}
        for h in sorted(set(J.index.get_level_values(1))):
            Jh = J.xs(h, level=1)
            Ah = A.xs(h, level=1).reindex(Jh.index)
            ok = ~cov.xs(h, level=1).reindex(Jh.index).fillna(False).astype(bool).values
            if ok.sum() < 3:
                ok[:] = True
            var[h] = (np.nanmean(((Jh["total_fc"] - Ah[parts].sum(axis=1)).values[ok]) ** 2) + 1e-9,
                      np.array([np.nanmean(((Jh[p] - Ah[p]).values[ok]) ** 2) + 1e-9 for p in parts]))
        rows = []
        for (o, h), r in J.iterrows():
            vt, vp = var[h]
            b = reconcile_levels(r["total_fc"], r[parts].values.astype(float), vt, vp)
            for p, v in zip(parts, b):
                a = A.loc[(o, h), p]
                rows.append({"target": p, "method": "Chain, reconciled", "test": "backtest", "origin": o,
                             "horizon_q": h, "forecast_level": v, "actual_level": a,
                             "error_pct": (v / a - 1) * 100, "units": "%",
                             "covid_window": bool(E[(E["origin"] == o) & (E["horizon_q"] == h)]["covid_window"].any())})
        newE.append(pd.DataFrame(rows))
        for h, (vt, vp) in var.items():
            w = 1 / np.r_[vt, vp]
            rec_rows.append({"identity": idn["name"], "horizon_q": h, "total_model": best,
                             **{f"weight_{n}": x / w.sum() for n, x in zip([idn["name"]] + parts, w)}})
        S = res.forecasts
        S = S[S["model"] == best]
        ch_s = paths[paths["method"] == "Chain"]
        for sc, g in S.groupby("scenario"):
            w = ch_s[ch_s["scenario"] == sc].pivot_table(index="date", columns="target", values="level")
            if not set(parts) <= set(w.columns):
                continue
            hzn = 0
            out = []
            for d, tv in zip(g["date"], g["balance_forecast"]):
                hzn += 1
                if d not in w.index:
                    continue
                vt, vp = var.get(min(hzn, max(var)), next(iter(var.values())))
                b = reconcile_levels(tv, w.loc[d, parts].values.astype(float), vt, vp)
                out += [{"target": p, "method": "Chain, reconciled", "scenario": sc, "date": d, "level": float(v)}
                        for p, v in zip(parts, b)]
                out.append({"target": idn["name"], "method": "Total model", "scenario": sc, "date": d, "level": float(tv)})
            newP.append(pd.DataFrame(out))
    return pd.concat(newE, ignore_index=True), pd.DataFrame(rec_rows), pd.concat(newP, ignore_index=True)


def _summary(sd, run_name, tables, LB, rec=None):
    L = [f"# System run: {run_name}", ""]
    if rec and rec[1]:
        T, info = rec
        L += ["## Recommended system model", "", f"**{info['recommended']}**: {info['why']}", "",
              f"Basis: {info['basis']}. Overall = geometric mean of the ratios (below 1 = better than the Chain).", "",
              "| Rank | Method | Overall vs Chain | Better on | Worst target (ratio) | Candidate |", "|---|---|---|---|---|---|"]
        for r in T.itertuples():
            L.append(f"| {r.rank} | {r.method} | {r.overall_vs_chain:.3f} | {r.better_than_chain_on} of "
                     f"{len(info['targets'])} | {r.worst_target or '-'} ({r.worst_ratio:.2f}) | "
                     f"{'yes' if r.eligible else 'no: ' + str(r.reason)} |")
        if info.get("chain_oos_vs_backtest"):
            L += ["", "Chain out of sample / backtest error: " + ", ".join(f"{t} {v:.2f}x" for t, v in
                                                                         info["chain_oos_vs_backtest"].items())]
        L.append("")
    L += ["## Chain (in order)", "",
         "| # | Target | Form | Uses | Best model | Drivers |", "|---|---|---|---|---|---|"]
    for r in tables["0_chain"].itertuples():
        L.append(f"| {r.order} | {r.target} | {r.form} | {r.uses or '-'} | {r.best_model} | {r.drivers} |")
    if len(LB):
        col = LB["ranked_on"].iloc[0]
        L += ["", f"## Accuracy ({col}: average error over 1..h quarters; % for balances, pp for rates)", "",
              "| Test | Target | Method | Error |", "|---|---|---|---|"]
        for r in LB.itertuples():
            L.append(f"| {r.test} | {r.target} | {r.method} | {getattr(r, col):.3f} {r.units} |")
    if len(tables["6_links"]):
        L += ["", "## Links between targets (chosen models)", ""]
        L += [f"- {r.target}: {r.reading}" for r in tables["6_links"].itertuples()]
    C = tables.get("7c_sur_residual_correlation")
    if isinstance(C, pd.DataFrame) and len(C):
        L += ["", "## SUR: correlation of the equations' surprises", "", "| | " + " | ".join(C.columns[1:]) + " |",
              "|---" * len(C.columns) + "|"]
        L += ["| " + " | ".join([str(r[0])] + [f"{v:.2f}" for v in r[1:]]) + " |" for r in C.itertuples(index=False)]
    K = tables.get("7e_cointegration")
    if isinstance(K, pd.DataFrame) and len(K):
        L += ["", "## VECM: long-run relations", ""]
        for r in K.itertuples():
            if r.test == "ADF on the relation":
                L.append(f"- {r.relation}: ADF {r.statistic:.2f} (5% critical {r.crit_5pct:.2f}) -> "
                         f"{'stationary: a long-run anchor' if r.stationary_5pct else 'not stationary at 5%'}")
            elif "estimated number" in str(r.relation):
                L.append(f"- Johansen trace: {int(r.statistic)} long-run relation(s) among the targets' levels")
    R = tables["5_ratios"]
    if len(R):
        out = R[R["outside_history"]]
        L += ["", "## Ratios", "", f"{len(out)} scenario quarters outside the historical range"
              + (": " + ", ".join(sorted(set(out["scenario"] + " " + out["ratio"])))[:400] if len(out) else ".")]
    open(os.path.join(sd, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
