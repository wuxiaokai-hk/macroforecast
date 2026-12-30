"""One call that runs the whole project: give the target series and the literature master file; everything else
has a default and can be changed in `options`. (macroforecast.Forecaster wraps this.)

    import macroforecast as mf

    res = mf.run(target="data/bank_data.csv",                          # date + balance columns (csv or xlsx)
                 master="config/literature_master_example.xlsx")        # macro names + literature of each target
    res.comparison          # every model ranked by backtest error
    res.oos                 # out-of-sample test (re-selection at each origin)
    res.best                # recommended model, its error and the basis
    res.forecasts           # scenario forecasts of the target
    res.out_dir             # all tables, charts, formula and calculator

Anything else goes in `options`: nested ({"sample": {"horizon": 8}}), dotted ({"sample.horizon": 8}) or a list
of "key=value" strings (["sample.horizon=8", "en_first.target_n=8"]). Keys are the same as in the YAML config.
"""
import copy
import glob
import importlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BASE = os.path.join(PROJECT_ROOT, "config", "example_config.yaml")
DATE_KEYS = ("hist_end", "estimation_start", "backtest_start")


# ----------------------------------------------------------------------------------------------- options
def _set(d, dotted, value):
    """Set d["a"]["b"]["c"] = value for dotted = "a.b.c" (creating the levels)."""
    keys = dotted.split(".")
    for k in keys[:-1]:
        if not isinstance(d.get(k), dict):
            d[k] = {}
        d = d[k]
    d[keys[-1]] = value


def _merge(base, over):
    """Recursive merge, `over` wins (lists and values are replaced, dicts merged)."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def parse_options(options):
    """Options in any of the accepted forms -> one nested dict.

    Args:
        options: None, a dict (nested and/or dotted keys), a list of "key=value" strings, or a YAML file path.

    Returns:
        nested dict.
    """
    if options is None:
        return {}
    if isinstance(options, str) and os.path.exists(options):
        with open(options, encoding="utf-8") as f:
            options = yaml.safe_load(f) or {}
    if isinstance(options, (list, tuple)):
        pairs = {}
        for item in options:
            if "=" not in str(item):
                raise ValueError(f"option '{item}' should look like key=value, e.g. sample.horizon=8")
            k, v = str(item).split("=", 1)
            pairs[k.strip()] = yaml.safe_load(v.strip())       # 8 -> int, [a, b] -> list, true -> bool
        options = pairs
    if not isinstance(options, dict):
        raise TypeError("options must be a dict, a list of 'key=value' strings or a YAML file")
    out = {}
    for k, v in options.items():
        if "." in str(k):
            nested = {}
            _set(nested, str(k), v)
            out = _merge(out, nested)
        else:
            out = _merge(out, {k: v})
    return out


def _abs(p):
    """A path given by the user, relative to where they run Python (not the project folder)."""
    return None if p is None else os.path.abspath(os.path.expanduser(str(p)))


# ----------------------------------------------------------------------------------------------- target
def _target_file(target, target_column, date_column, inputs_dir):
    """Accept a file, a pandas Series or a DataFrame; return (file, target_column, date_column).

    A Series or DataFrame is written to <out>/inputs/target.csv so the run is reproducible.
    """
    if isinstance(target, (pd.Series, pd.DataFrame)):
        df = target.to_frame(target.name or target_column or "target") if isinstance(target, pd.Series) \
            else target.copy()
        if date_column is None and "date" in df.columns:
            date_column = "date"
        if date_column is None or date_column not in df.columns:
            df = df.reset_index()
            date_column = df.columns[0] if date_column is None or date_column not in df.columns else date_column
        df[date_column] = df[date_column].astype(str)
        os.makedirs(inputs_dir, exist_ok=True)
        path = os.path.join(inputs_dir, "target.csv")
        df.to_csv(path, index=False)
        target = path
    path = _abs(target)
    if not os.path.exists(path):
        raise FileNotFoundError(f"target file not found: {path}")
    from src.utils.io import read_table
    head = read_table(path)
    if date_column is None:
        date_column = "date" if "date" in head.columns else head.columns[0]
    if date_column not in head.columns:
        raise KeyError(f"date column '{date_column}' not in {path}: columns are {list(head.columns)}")
    if target_column is None:
        num = [c for c in head.columns if c != date_column and pd.api.types.is_numeric_dtype(head[c])]
        if len(num) != 1:
            raise ValueError(f"{path} has {len(num)} numeric columns {num}: say which one with target_column=")
        target_column = num[0]
    if target_column not in head.columns:
        raise KeyError(f"target column '{target_column}' not in {path}: columns are {list(head.columns)}")
    return path, target_column, date_column


def infer_dates(cfg):
    """Sample dates from the data, used for any of hist_end / estimation_start / backtest_start not given.

    hist_end           last quarter with a balance
    estimation_start   first quarter with both a balance and macro data, plus room for lags and 4-quarter changes
    backtest_start     8 years before hist_end, but at least 10 years after estimation_start; with a
                       shorter history, 6+ years to estimate and 2-4 years of backtest

    Returns:
        dict of the inferred dates (strings like 2018Q1).
    """
    from src.utils.io import read_table, to_quarters
    b = cfg["data"]["bank"]
    df = read_table(b["file"], b.get("sheet"))
    s = pd.to_numeric(df[b["target_column"]], errors="coerce")
    s.index = to_quarters(df[b.get("date_column", "date")])
    s = s.dropna().sort_index()
    m = cfg["data"]["macro"]
    base = m["scenarios"][m["base_scenario"]]
    mq = to_quarters(read_table(base, m.get("sheet"))[m.get("date_column", "date")])
    lag = int((cfg.get("features") or {}).get("max_lag", 4))
    first = max(s.index[0], mq.min())
    end = s.index[-1]
    est = first + lag + 5                                   # 4 for year-on-year changes, 1 for the growth rate
    n = (end - est).n + 1                                   # usable quarters
    if n >= 40 + 8:                                         # 10 years to estimate, up to 8 years of backtest
        L = min(32, n - 40)
    elif n >= 24 + 8:                                       # a shorter history (a target that starts late): 6+
        L = min(16, n - 24)
        print(f"  short history ({n} usable quarters from {est}): the models are first estimated on "
              f"{n - L} quarters and backtested on the last {L} (with 13 years of data: 10 and 8 years)", flush=True)
    else:
        raise ValueError(f"only {(end - first).n + 1} quarters of data ({first}-{end}): too short for a backtest. "
                         f"After {lag + 5} quarters for lags and changes, {n} are usable; at least 32 are needed "
                         "(24 to estimate the models, 8 to test them), so about 10 years of data")
    bt = end - L + 1
    return {"hist_end": str(end), "estimation_start": str(est), "backtest_start": str(bt)}


# ----------------------------------------------------------------------------------------------- results
class Results:
    """What a run produced. Tables are read from the output folder when first asked for."""

    def __init__(self, out_dir, config_file, log_lines=None):
        self.out_dir = out_dir
        self.config_file = config_file
        self.log = log_lines or []

    def __repr__(self):
        b = self.best or {}
        return (f"Results({self.out_dir})\n  best: {b.get('best_model', '?')} "
                f"({b.get('best_error_pct', '?')}% {b.get('horizon', '')}, {b.get('basis', '')})\n"
                f"  tables: res.comparison, res.by_horizon, res.oos, res.forecasts, res.drivers, res.formula; "
                f"res.table('<name>'), res.files()")

    def _csv(self, sub, name):
        p = os.path.join(self.out_dir, sub, name)
        return pd.read_csv(p) if os.path.exists(p) else None

    @property
    def config(self):
        with open(self.config_file, encoding="utf-8") as f:
            return yaml.safe_load(f)

    @property
    def comparison(self):
        """Every model ranked by backtest balance error (comparison/1_model_comparison.csv)."""
        return self._csv("comparison", "1_model_comparison.csv")

    @property
    def by_horizon(self):
        return self._csv("comparison", "2_backtest_by_horizon.csv")

    @property
    def drivers(self):
        return self._csv("comparison", "3_drivers.csv")

    @property
    def forecasts(self):
        """Scenario forecasts of the balance for every model (comparison/6_scenario_forecasts.csv)."""
        return self._csv("comparison", "6_scenario_forecasts.csv")

    @property
    def oos(self):
        """Out-of-sample summary (oos/1_oos_summary.csv), or None if the test was not run."""
        return self._csv("oos", "1_oos_summary.csv")

    @property
    def formula(self):
        """The recommended model's terms (formula/1_terms.csv)."""
        return self._csv("formula", "1_terms.csv")

    @property
    def best(self):
        """Most accurate model: out of sample when available, otherwise backtest."""
        from src.utils.saved import _best
        return _best(self.out_dir)

    @property
    def summary(self):
        p = os.path.join(self.out_dir, "summary.md")
        return open(p, encoding="utf-8").read() if os.path.exists(p) else ""

    def files(self, pattern="*"):
        """Output files (not saved runs or the cache), relative to out_dir."""
        hits = glob.glob(os.path.join(self.out_dir, "**", pattern), recursive=True)
        skip = ("saved_runs",)
        return sorted(os.path.relpath(h, self.out_dir) for h in hits
                      if os.path.isfile(h) and not os.path.relpath(h, self.out_dir).startswith(skip))

    def table(self, name):
        """Any CSV of the run by (part of) its name, e.g. res.table('B2_en_stability')."""
        hits = [f for f in self.files("*.csv") if name in os.path.basename(f)]
        if not hits:
            raise KeyError(f"no table matching '{name}'; see res.files('*.csv')")
        return pd.read_csv(os.path.join(self.out_dir, hits[0]))

    def models(self):
        """The fitted models, ready to forecast (see src/utils/saved.py)."""
        from src.utils.saved import load_models
        return load_models(self.out_dir)


# ----------------------------------------------------------------------------------------------- run
def build_config(target, master=None, *, master_target=None, target_column=None, date_column=None, macro=None,
                 base_scenario=None, events=None, options=None, base_config=None, run_name=None,
                 output_dir=None):
    """The configuration a run will use (without running anything).

    Returns:
        (config dict ready to write as YAML, out_dir).
    """
    with open(_abs(base_config) if base_config else DEFAULT_BASE, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    opts = parse_options(options)
    if master_target:                              # which of the master's targets this series is
        opts.setdefault("literature", {})["target"] = str(master_target)
    cfg = _merge(cfg, opts)

    # the example config's same-growth models name mortgage concepts: keep those the workbook has
    if base_config is None and "same_growth" not in (opts.get("models") or {}):
        cfg.setdefault("models", {})
        keep = []
        if master is not None:
            try:
                cs = pd.read_excel(_abs(master), sheet_name="concepts")
                lt = (opts.get("literature") or {}).get("target") or run_name
                if "target" in cs and lt:                      # a master file: this target's concepts
                    k = lambda x: str(x).strip().lower().replace(" ", "_").replace("-", "_")
                    cs = cs[cs["target"].map(k) == k(lt)]
                ids = set(cs["concept_id"].astype(str))
            except Exception:
                ids = set()
            keep = [c for c in cfg["models"].get("same_growth", []) if c in ids]
        cfg["models"]["same_growth"] = keep

    out_root = _abs(output_dir) if output_dir else os.path.join(PROJECT_ROOT, cfg.get("output_dir", "outputs"))
    cfg["output_dir"] = out_root

    d = cfg.setdefault("data", {})
    bank = d.setdefault("bank", {})
    inputs = os.path.join(out_root, run_name or "macroforecast_inputs", "inputs")
    if target is not None:
        f, col, dcol = _target_file(target, target_column or (None if base_config is None else bank.get("target_column")),
                                    date_column, inputs)
        bank.update(file=f, target_column=col, date_column=dcol, sheet=None)
        if events is None and base_config is None:
            d["events"] = {"file": None}
    cfg["run_name"] = run_name or (cfg.get("run_name") if base_config else f"{bank['target_column']}")
    if events is not None:
        d.setdefault("events", {})["file"] = _abs(events)

    if master is not None:                       # the master holds the macro metadata too
        d.setdefault("metadata", {})["file"] = _abs(master)
    if macro is not None:
        scen = {"Baseline": macro} if isinstance(macro, (str, os.PathLike)) else dict(macro)
        d.setdefault("macro", {})["scenarios"] = {k: _abs(v) for k, v in scen.items()}
        d["macro"]["base_scenario"] = base_scenario or next(iter(scen))
    elif base_scenario:
        d["macro"]["base_scenario"] = base_scenario
    else:                                                   # base-config paths are relative to the project
        d["macro"]["scenarios"] = {k: (v if os.path.isabs(v) else os.path.join(PROJECT_ROOT, v))
                                   for k, v in d["macro"]["scenarios"].items()}
    if macro is not None and base_config is None and d.get("constructed"):   # drop built series whose inputs are missing
        import re
        from src.utils.io import read_table
        cols = set(read_table(d["macro"]["scenarios"][d["macro"]["base_scenario"]]).columns)
        d["constructed"] = [c for c in d["constructed"]
                            if set(re.findall(r"`([^`]+)`", c.get("expression", ""))) <= cols]
    for key in ("bank", "events", "metadata"):
        p = (d.get(key) or {}).get("file")
        if p and not os.path.isabs(p):
            d[key]["file"] = os.path.join(PROJECT_ROOT, p)

    lit = cfg.setdefault("literature", {})
    if master is not None:
        lit["master"] = _abs(master)
        if "target" not in (opts.get("literature") or {}):
            lit["target"] = None                     # matched from the target column (not the template's)
    elif lit.get("master") and not os.path.isabs(lit["master"]):
        lit["master"] = os.path.join(PROJECT_ROOT, lit["master"])
    if not lit.get("master") and not lit.get("source_master"):
        raise ValueError("a literature master file is needed (master=...): it names the macro series and gives "
                         "each target's literature - see config/literature_master_example.xlsx")

    given = (opts.get("sample") or {})
    if base_config is None or target is not None:
        cfg.setdefault("sample", {})
        for k in DATE_KEYS:
            if k not in given:
                cfg["sample"].pop(k, None)
        missing = [k for k in DATE_KEYS if k not in cfg["sample"]]
        if missing:
            guess = infer_dates(cfg)
            for k in missing:
                cfg["sample"][k] = guess[k]
            if "backtest_end" not in given:
                cfg["sample"]["backtest_end"] = None
            if "first_origin" not in (opts.get("oos") or {}):
                cfg.setdefault("oos", {})["first_origin"] = None
    return cfg, os.path.join(out_root, cfg["run_name"])


def _script(name):
    """run_pipeline / run_oos imported as modules from the project folder."""
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    return importlib.import_module(name)


def run(target, master=None, *, master_target=None, target_column=None, date_column=None, macro=None,
        base_scenario=None, events=None, options=None, base_config=None, run_name=None, output_dir=None,
        oos=True, deck=False, approach=None, force=False, cache=True, check=True):
    """Run the whole project: selection, every model, backtest, scenarios, formula and (by default) the
    out-of-sample test. Returns a Results object.

    Args:
        target: the series to forecast: a csv/xlsx file with a date column and the balance, or a pandas Series /
            DataFrame indexed by quarter. Inorganic events are not removed unless `events` is given.
        master: the literature master file (.xlsx; required, here or as literature.master in base_config):
            its macro_names give the macro metadata, its target_names / concepts / models this target's
            literature (matched by the column name, or literature.target in options).
        master_target: which of the master's targets this series is (e.g. "mortgage"), when the column name
            is not one of the master's target names.
        target_column / date_column: needed only when the file has several numeric columns / no 'date' column.
        macro: scenario files: {"Baseline": path, "Severe": path, ...} or one path. Default: the example scenario
            files of the base config (data/scenario_*.csv in the project).
        base_scenario: the scenario whose history is used for estimation (default: the first one).
        events: file of inorganic events (date, series, amount), or None.
        options: any other setting, in config keys: dict (nested or dotted), list of "key=value" strings, or a
            YAML file. Example: {"sample.horizon": 8, "en_first.target_n": 8, "models.machine_learning": []}.
            Sample dates not given are taken from the data (see infer_dates).
        base_config: a YAML config to start from instead of config/example_config.yaml.
        run_name: output folder name (default: the target column). output_dir: parent folder (default outputs/).
        oos: also run the out-of-sample test. deck: also build the PowerPoint deck (needs Quarto).
        approach: "screen_first", "en_first" or None (the config's list). force: recompute every step.
        cache: reuse unchanged steps. check: stop on pre-run check errors.

    Returns:
        Results.
    """
    cfg, out_dir = build_config(target, master, master_target=master_target, target_column=target_column,
                                date_column=date_column, macro=macro, base_scenario=base_scenario, events=events,
                                options=options, base_config=base_config, run_name=run_name,
                                output_dir=output_dir)
    os.makedirs(out_dir, exist_ok=True)
    cfg_file = os.path.join(out_dir, "run_config.yaml")
    with open(cfg_file, "w", encoding="utf-8") as f:
        f.write("# Written by macroforecast.run(); rerun with: python run_pipeline.py --config <this file>\n")
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    from src.utils.config import load_config
    from src.utils.io import log
    from src.utils.preflight import preflight
    from src.utils import docs
    s = cfg["sample"]
    log(f"macroforecast: target {cfg['data']['bank']['target_column']}, sample {s['estimation_start']}-"
        f"{s['hist_end']}, backtest from {s['backtest_start']} -> {out_dir}")
    args = SimpleNamespace(approach=approach, force=force, force_step=[], no_cache=not cache,
                           skip_check=not check)
    steps = ["run_pipeline"] + (["run_oos"] if oos else [])
    for mod_name in steps:
        mod = _script(mod_name)
        c = load_config(cfg_file)
        if not oos:                                    # no out-of-sample test in this run: its dates are not checked
            c.setdefault("oos", {})["enabled"] = False
        preflight(c, log, strict=check)
        mod.run(c, args)
    docs.refresh(load_config(cfg_file), log)
    if deck:
        subprocess.call([sys.executable, os.path.join(PROJECT_ROOT, "tools", "make_deck.py"), "--config", cfg_file])
    res = Results(out_dir, cfg_file)
    with open(os.path.join(out_dir, "macroforecast_result.json"), "w", encoding="utf-8") as f:
        json.dump({"config": cfg_file, "best": res.best, "oos": bool(oos)}, f, indent=1)
    return res


def load(out_dir):
    """Results of an earlier run, without running anything: mf.load('outputs/loan_balance')."""
    out_dir = _abs(out_dir)
    return Results(out_dir, os.path.join(out_dir, "run_config.yaml"))
