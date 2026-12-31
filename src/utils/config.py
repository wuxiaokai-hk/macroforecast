"""Load the YAML configuration, fill defaults, resolve paths and check that the required names are there."""
import copy
import os

import pandas as pd
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULTS = {
    "run_name": "run",
    # how the target is modelled: dlog (log growth: balances, deposits, investment) or diff (change: interest
    # rates, spreads); auto = dlog when every value is positive. label/units are used in titles and tables.
    "target": {"transform": "auto", "label": None, "units": None, "display_scale": None, "display_units": None},
    "output_dir": "outputs",
    "data": {
        "bank": {"sheet": None, "date_column": "date", "frequency": "Q"},
        "events": {"file": None, "sheet": None, "date_column": "date", "series_column": "series",
                   "amount_column": "amount"},
        "macro": {"date_column": "date", "sheet": None},
        "metadata": {"sheet": None, "columns": {"mnemonic": "mnemonic", "description": "description",
                                                "geography": "geography", "theme": "theme",
                                                "transform": "transform", "expected_sign": "expected_sign"}},
        "constructed": [],
    },
    "sample": {"horizon": 12, "report_horizons": [4, 8, 12], "dummy_quarters": [], "backtest_end": None,
               "backtest_step": 1, "reestimate_every": 4, "reestimate_quarter": 1},
    "features": {"max_lag": 4, "adf_p": 0.05, "transforms_level": ["dlog", "yoy", "dlog2", "acc", "gap"],
                 "transforms_rate": ["diff", "diff2", "diff4", "lvl", "rgap"], "real_themes": [],
                 "moving_average": [], "volatility": [], "volatility_sign": -1,
                 "deflator": None, "allowed_geographies": [], "excluded_themes": [], "require_sign_prior": True,
                 "form_rule": "all", "lags": None},
    "approaches": ["screen_first", "en_first"],
    "screen_first": {"screen_p": 0.05, "cluster_corr": 0.75, "primary_geography": None, "rep_tolerance": 0.75,
                     "shortlist_max": 25},
    "en_first": {"l1_ratio": 0.5, "target_n": 10, "unpenalized_controls": True, "sign_constraints": True,
                 "stability": {"enabled": True, "n_subsamples": 100, "fraction": 0.75, "block_length": 8,
                               "threshold": 0.6, "seed": 42},
                 "group_corr": 0.75, "primary_geography": None, "rep_tolerance": 0.75},
    "literature": {"master": None, "source_master": None, "target": None, "names": None, "workbook": None, "table": None, "apply_signs_to_metadata": True, "models": [], "ecm": None,
                   "channels": "table"},
    "models": {"only": [], "tested": {"enabled": True},
               "same_growth": ["disposable_income", "house_prices"],
               "auto_ardl": {"enabled": True, "criterion": "bic", "max_p": 4, "max_q": 4, "levels_counterpart": True,
                             "on": ["core", "screen_first"], "levels": True},
               "horizon_combination": {"enabled": True, "buckets": [[1, 4], [5, 8], [9, 12]], "top_k": 3,
                                       "min_history": 3, "criterion": "growth"},
               "benchmarks": True, "literature": True, "hybrids": True, "hybrid_max_add": 2, "channel_prune_t": 1.0,
               "machine_learning": ["ridge", "random_forest", "gradient_boosting", "neural_net"],
               "machine_learning_settings": {},
               "foundation": {"enabled": "auto", "device": "cpu", "models": [
                   {"name": "Chronos-Bolt (own history)", "id": "amazon/chronos-bolt-small"},
                   {"name": "Chronos-2 (with drivers)", "id": "amazon/chronos-2", "covariates": "core"}]},
               "statistical": ["arimax", "theta", "theta_overlay"],
               "theta_overlay": {"on": ["core", "screen_first"], "constant": False, "drop_wrong_sign": True, "warm": 12},
               "regime": {"models": ["markov", "threshold", "smooth_transition", "tvp", "break_adaptive"],
                          "threshold": "house_prices|dlog|L1", "settings": {}},
               "deep": {"enabled": "auto", "models": ["tide", "nhits", "tft"], "settings": {}}},
    "cache": {"enabled": True, "dir": "cache"},
    "save": {"fitted_models": True, "keep_runs": 20, "formula_quarters": 4, "origin_models": True,
             "fitted_values": True, "panels": True},
    "docs": {"enabled": True, "folder": "docs", "examples": False},
    "factors": {"enabled": True, "targeted": True, "t_threshold": 1.65, "min_members": 3, "n_factors": 1,
                "exclude_outcomes": True, "max_vars": 4, "t_min": 1.0},
    "impact": {"enabled": True, "focus": [], "max_controls": 4, "control_corr": 0.9, "controls_same_theme": False, "excluded_control_themes": "auto",
               "compare_horizon": 8, "tied_alpha": 0.10, "tied_max": 8, "tied_max_ratio": 2.0, "tied_min": 3,
               "control_t": 1.0, "horizons": [1, 4, 8, 12],
               "lookalike_corr": 0.75, "draws": 300, "seed": 42, "attribution": True, "attribution_models": "explanatory+best", "what_if": [], "episodes": []},
    "recommend": {"require_formula": True, "weights": {"accuracy": 0.6, "interpretation": 0.3, "sensitivity": 0.1}, "max_error_ratio": 1.5,
                  "min_coverage": 0.25, "max_drivers": 5, "transparency": {}, "require_stable": True},
    "financial": {"columns": [], "recommend": False, "file": None, "date_column": None, "select": True,
                  "forms": ["chg"], "max_lag": 4, "per_variable": True, "screen_p": 0.05, "cluster_corr": 0.75, "t_min": 1.96,
                  "max_selected": None},
    "oos": {"first_origin": None, "step": 4, "horizon": None, "window": "expanding", "window_length": 40,
            "holdout_quarters": 8, "macro_vintages": {"file": None},
            "window_check": {"enabled": True, "recent_quarters": [60]},
            "min_origin_share": 0.8},
    "final_model": {"min_vars": 1, "max_vars": 3, "t_min": 1.96, "vif_max": 5.0, "one_per_theme": True,
                    "required_themes": [], "n_oos_candidates": 300, "selection_tolerance": 0.05},
}

REQUIRED = [
    ("data", "bank", "file"), ("data", "bank", "target_column"),
    ("data", "macro", "scenarios"), ("data", "macro", "base_scenario"),
    ("data", "metadata", "file"),
    ("sample", "hist_end"), ("sample", "estimation_start"), ("sample", "backtest_start"),
]


SWITCH_NOTES = []


def _fix_switches(cfg, base=None, path=()):
    """Read true/false/yes/no written where a list or a block is expected the way it is meant.

    YAML turns the words true, yes, on (and ON, the Ontario code) into True, and false, no, off into False. A switch
    written in place of a list or block (e.g. statistical: yes, deep: false) would otherwise stop the run with
    "'bool' object is not iterable". True keeps the default list or block (switched on), False switches it off.

    Args:
        cfg: merged configuration (changed in place). base: the defaults at the same level. path: keys so far.

    Returns:
        list of "path: value -> meaning" notes, for the log.
    """
    base = DEFAULTS if base is None else base
    notes = []
    for k, d in base.items():
        if k not in cfg:
            continue
        v, where = cfg[k], ".".join(path + (k,))
        if isinstance(v, bool) and isinstance(d, list):
            cfg[k] = copy.deepcopy(d) if v else []
            notes.append(f"{where}: {v} read as {'the default list ' + str(d) if v else 'switched off ([])'}")
        elif isinstance(v, bool) and isinstance(d, dict):
            cfg[k] = copy.deepcopy(d)
            if "enabled" in d:
                cfg[k]["enabled"] = v if not v else d["enabled"]
            elif "models" in d and not v:
                cfg[k]["models"] = []
            notes.append(f"{where}: {v} read as {'the default settings' if v else 'switched off'}")
        elif isinstance(v, dict) and isinstance(d, dict):
            notes += _fix_switches(v, d, path + (k,))
    return notes


def _merge(base, over):
    """Recursively merge a user config over the defaults (user values win).

    Args:
        base: defaults. over: user values.

    Returns:
        new dict.
    """
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


_CFG_DIR = [None]          # folder of the config being read (set by load_config)


def _outside_project():
    """True for a config kept in your own folder: anywhere but the project folder and its config/ folder."""
    d = _CFG_DIR[0]
    if not d:
        return False
    d = os.path.normcase(os.path.abspath(d))
    return d not in {os.path.normcase(os.path.abspath(PROJECT_ROOT)),
                     os.path.normcase(os.path.abspath(os.path.join(PROJECT_ROOT, "config")))}


def _path(p, output=False):
    """Resolve a relative path.

    A config in the project's config/ folder: paths are relative to the project folder. A config in your own
    folder (anywhere else): relative to that folder. An input file not found there is looked for in the other
    one, then in the current folder.

    Args:
        p: path or None. output: an output / cache folder rather than an input file.

    Returns:
        absolute path or None.
    """
    if p is None:
        return None
    p = os.path.expanduser(str(p))
    if os.path.isabs(p):
        return p
    if output:
        return os.path.join(_CFG_DIR[0] if _outside_project() else PROJECT_ROOT, p)
    order = (_CFG_DIR[0], PROJECT_ROOT) if _outside_project() else (PROJECT_ROOT, _CFG_DIR[0])
    for d in order + (os.getcwd(),):
        if d and os.path.exists(os.path.join(d, p)):
            return os.path.join(d, p)
    return os.path.join(_CFG_DIR[0] if _outside_project() else PROJECT_ROOT, p)


def _norm(name):
    """A column name compared without case, spaces, underscores or a byte-order mark."""
    import re as _re
    return _re.sub(r"[\s_]+", " ", str(name).replace("\ufeff", "")).strip().lower()


def _check_columns(bank):
    """The date, target and bank columns exist in the bank file. A name that differs only in capitals, spaces or
    underscores is corrected (and said); otherwise a plain error with the closest names.

    Args:
        bank: cfg["data"]["bank"] (changed in place when a name is corrected).
    """
    import difflib
    from .io import read_table
    try:
        cols = [str(c) for c in read_table(bank["file"], bank.get("sheet")).columns]
    except Exception:                              # unreadable: the loader says why, with its own message
        return
    if bank.get("panel_column"):
        raise ValueError("data.bank.panel_column: panels (several banks in one file) are not part of this version "
                         "- run each bank as its own target, or use the 'full' branch of the project")
    for key in ("target_column", "date_column"):
        want = bank.get(key)
        if not want or str(want) in cols:
            continue
        same = [c for c in cols if _norm(c) == _norm(want)]
        if len(same) == 1:
            print(f"  note: data.bank.{key} '{want}' taken as the column '{same[0]}' (capitals / spaces differ)")
            bank[key] = same[0]
            continue
        near = difflib.get_close_matches(str(want), cols, n=4, cutoff=0.5)
        from .io import parse_quarters
        if len(cols) > 4 and parse_quarters(pd.Series(cols)).notna().mean() > 0.5:
            raise ValueError(f"{os.path.basename(bank['file'])} has the dates across the top (one column per "
                             "quarter, e.g. " + ", ".join(cols[1:3]) + "): put one row per quarter, with the dates in "
                             "one column and each series in its own column")
        raise ValueError(f"the column '{want}' (data.bank.{key}) is not in {os.path.basename(bank['file'])}"
                         + (f"; did you mean {' or '.join(repr(n) for n in near)}?" if near else
                            f"; its columns are: {', '.join(cols[:12])}{' ...' if len(cols) > 12 else ''}"))


def load_config(path):
    """Read a YAML config, fill defaults, check required keys and normalise values.

    Args:
        path: config file.

    Returns:
        dict (also holds out_dir and config_file).

    Raises:
        KeyError / ValueError on missing keys or invalid settings.
    """
    _CFG_DIR[0] = os.path.dirname(os.path.abspath(path))
    with open(path, encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    d_ = user.get("data") or {}
    if isinstance(d_.get("target"), dict):               # data.target is another name for data.bank
        d_["bank"] = {**(d_.get("bank") or {}), **d_.pop("target")}
    cfg = _merge(DEFAULTS, user)
    SWITCH_NOTES[:] = _fix_switches(cfg)             # reported by the pre-flight check
    if cfg["literature"].get("master") and not cfg["data"]["metadata"].get("file"):
        cfg["data"]["metadata"]["file"] = cfg["literature"]["master"]   # the master holds the metadata too
    missing = []
    for keys in REQUIRED:
        node = cfg
        for k in keys:
            node = node.get(k) if isinstance(node, dict) else None
        if node in (None, "", {}):
            missing.append(".".join(keys))
    if missing:
        raise ValueError(f"Config {path} is missing: {', '.join(missing)}")
    d = cfg["data"]
    d["bank"]["file"] = _path(d["bank"]["file"])
    d["events"]["file"] = _path(d["events"]["file"])
    d["metadata"]["file"] = _path(d["metadata"]["file"])
    lit = cfg["literature"]
    for k in ("master", "workbook", "names"):
        if lit.get(k):
            lit[k] = _path(lit[k])
    if not os.path.exists(d["bank"]["file"]):
        raise FileNotFoundError(f"bank file not found: {d['bank']['file']}")
    _check_columns(d["bank"])                     # before anything else uses the column names
    from .master import apply as apply_master     # one master file for many targets: take this target's rows
    used = apply_master(cfg, os.path.join(_path(cfg["output_dir"], output=True), cfg["run_name"], "inputs", "master"))
    if used:
        lit["target"] = used
    elif not lit.get("source_master"):            # this version always works from a literature master
        raise ValueError("no literature master file: set literature.master in the config to your master file "
                         "(.xlsx with the sheets target_names, macro_names, concepts and models), or choose it in the "
                         "app - see config/literature_master_example.xlsx and tools/literature_master.py")
    elif not os.path.exists(_path(lit["source_master"])):
        print(f"  note: literature.source_master {lit['source_master']} is not there any more; the literature "
              "table and metadata extracted from it are used")
    d["macro"]["scenarios"] = {k: _path(v) for k, v in d["macro"]["scenarios"].items()}
    if d["macro"]["base_scenario"] not in d["macro"]["scenarios"]:
        raise ValueError(f"base_scenario '{d['macro']['base_scenario']}' is not one of the scenarios")
    for label, f in [("bank", d["bank"]["file"]), ("metadata", d["metadata"]["file"])] + \
            [(f"scenario {k}", v) for k, v in d["macro"]["scenarios"].items()]:
        if not os.path.exists(f):
            raise FileNotFoundError(f"{label} file not found: {f}")
    for k in ("hist_end", "estimation_start", "backtest_start"):
        cfg["sample"][k] = str(cfg["sample"][k])
    if cfg["sample"].get("backtest_end"):
        cfg["sample"]["backtest_end"] = str(cfg["sample"]["backtest_end"])
    for k in ("backtest_step", "reestimate_every", "reestimate_quarter"):
        cfg["sample"][k] = int(cfg["sample"][k])
    if not 1 <= cfg["sample"]["reestimate_quarter"] <= 4:
        raise ValueError("sample.reestimate_quarter must be 1, 2, 3 or 4")
    cfg["sample"]["dummy_quarters"] = [str(q) for q in cfg["sample"]["dummy_quarters"]]
    H = int(cfg["sample"]["horizon"])                      # the full horizon is always one of the comparison points
    cfg["sample"]["report_horizons"] = sorted({int(h) for h in cfg["sample"]["report_horizons"] if int(h) <= H} | {H})
    cfg["out_dir"] = os.path.join(_path(cfg["output_dir"], output=True), cfg["run_name"])
    cfg["cache"]["dir"] = _path(cfg["cache"]["dir"], output=True)
    if cfg["literature"].get("workbook"):                  # the workbook replaces literature.models and .table
        cfg["literature"]["workbook"] = _path(cfg["literature"]["workbook"])
        if os.path.exists(cfg["literature"]["workbook"]):
            from ..models.literature import apply_settings, read_workbook
            wb = read_workbook(cfg["literature"]["workbook"], full=True)
            cfg["literature"]["models"] = wb["models"]
            cfg["literature"]["table"] = cfg["literature"]["workbook"]
            apply_settings(cfg, wb["settings"])
    if cfg["literature"].get("table"):
        cfg["literature"]["table"] = _path(cfg["literature"]["table"])
    if not cfg["oos"]["first_origin"]:                    # default: 3 years after the backtest start
        cfg["oos"]["first_origin"] = str(pd.Period(cfg["sample"]["backtest_start"], freq="Q") + 12)
    cfg["oos"]["first_origin"] = str(cfg["oos"]["first_origin"])
    if cfg["oos"]["window"] not in ("expanding", "rolling"):
        raise ValueError("oos.window must be 'expanding' or 'rolling'")
    gone = [a for a in cfg["approaches"] if a not in ("screen_first", "en_first", "focus_first")]
    if gone:                                               # e.g. a config from the full version
        print(f"  note: selection approach(es) {', '.join(gone)} are not part of this version (screen_first and "
              "en_first are): left out")
        cfg["approaches"] = [a for a in cfg["approaches"] if a not in gone] or ["screen_first", "en_first"]
    imp = cfg["impact"]                                    # the explanatory model is one more approach
    if imp.get("enabled", True) and "focus_first" not in cfg["approaches"]:
        cfg["approaches"] = list(cfg["approaches"]) + ["focus_first"]
    if not imp.get("enabled", True):
        cfg["approaches"] = [a for a in cfg["approaches"] if a != "focus_first"]
    cfg["config_file"] = os.path.abspath(path)
    return cfg
