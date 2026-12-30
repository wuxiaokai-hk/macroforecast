"""Run the project the way a user with messy data would: single targets, a system and a panel.

    python tests/messy/run_cases.py                 # every case (fast preset, no out-of-sample test)
    python tests/messy/run_cases.py single_mortgage system --oos

Each case writes its config to tests/messy/configs/, runs the same script the app runs, and checks the result:
the run finished, a recommended model exists, and the messy parts were noticed (renamed series matched, the
user's added series and targets used, zeros detected). A summary table is printed; exit 1 if any case failed.
Logs: tests/messy/logs/<case>.log.
"""
import argparse
import copy
import glob
import os
import subprocess
import sys
import time

import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import make_data  # noqa: E402
from macroforecast.api import _merge  # noqa: E402
from macroforecast.forecaster import PRESETS  # noqa: E402

OUT = os.path.join(HERE, "outputs")
CFG = os.path.join(HERE, "configs")
LOGS = os.path.join(HERE, "logs")

FAST = _merge(PRESETS["fast"], {"approaches": ["screen_first", "en_first"], "docs": {"enabled": False},
                                "trace": {"enabled": False}, "process_story": {"enabled": True}})


def base_config(info, run_name, column, oos=False, **over):
    """The example config pointed at the messy files, with the fast preset (what the app writes)."""
    c = yaml.safe_load(open(os.path.join(ROOT, "config", "example_config.yaml"), encoding="utf-8"))
    c["run_name"], c["output_dir"] = run_name, OUT
    c["data"]["bank"].update({"file": info["bank"], "date_column": "Quarter End", "target_column": column})
    c["data"]["events"]["file"] = None
    c["data"]["macro"]["scenarios"] = info["macro"]
    c["data"]["metadata"]["file"] = info["master"]
    c["literature"] = {"master": info["master"]}
    c["target"].update({"transform": "auto", "label": column, "units": None, "display_scale": None,
                        "display_units": None})
    c = _merge(c, FAST)
    c.setdefault("oos", {})["enabled"] = bool(oos)
    return _merge(c, over)


def write(name, cfg):
    os.makedirs(CFG, exist_ok=True)
    p = os.path.join(CFG, f"{name}.yaml")
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return p


def cases(info, oos):
    """name -> (script, config path, extra args, checks)."""
    C = {}
    C["single_mortgage"] = ("run_pipeline.py", write("single_mortgage", base_config(
        info, "messy_mortgage", "Residential Mortgage Balance", oos)), [],
        {"master_target": "mortgage", "out_has": ["Consumer Confidence Index"]})
    tr = base_config(info, "messy_mortgage_traced", "Residential Mortgage Balance", True,
                     financial={"columns": ["NIM (%)", "Deposit Balance"]})
    tr["trace"] = {"enabled": True}                   # what the app does: the run trace is on
    C["single_traced_with_oos"] = ("run_pipeline.py", write("single_traced_with_oos", tr), [],
                                   {"master_target": "mortgage", "oos_always": True})
    C["single_deposits"] = ("run_pipeline.py", write("single_deposits", base_config(
        info, "messy_deposits", "Deposit Balance", oos)), [], {"master_target": "deposits"})
    C["single_chargeoffs"] = ("run_pipeline.py", write("single_chargeoffs", base_config(
        info, "messy_chargeoffs", "Card Charge-offs", oos,
        financial={"columns": ["NIM (%)", "Branch Count"]})), [],
        {"master_target": "card_chargeoffs", "log_has": ["zero"]})
    C["single_heloc"] = ("run_pipeline.py", write("single_heloc", base_config(
        info, "messy_heloc", "HELOC Balance", oos)), [], {"master_target": "heloc", "log_has": ["zero"]})
    C["single_delinquency_probit"] = ("run_pipeline.py", write("single_delinquency_probit", base_config(
        info, "messy_delinquency_probit", "Card Delinquency Rate (%)", oos)), [],
        {"master_target": "card_delinquency", "log_has": ["probit (inverse normal)"], "rate_bounds": 100})
    C["single_delinquency_logit"] = ("run_pipeline.py", write("single_delinquency_logit", base_config(
        info, "messy_delinquency_logit", "Card Delinquency Rate (%)", oos, target={"transform": "logit"})), [],
        {"log_has": ["logit (inverse logistic)"], "rate_bounds": 100})
    C["single_delinquency_diff"] = ("run_pipeline.py", write("single_delinquency_diff", base_config(
        info, "messy_delinquency_diff", "Card Delinquency Rate (%)", oos, target={"transform": "diff"})), [], {})
    C["single_loss_rate"] = ("run_pipeline.py", write("single_loss_rate", base_config(
        info, "messy_loss_rate", "Card Loss Rate", oos)), [],
        {"master_target": "card_loss_rate", "log_has": ["moved inside"], "rate_bounds": 1})
    base = write("system_base", base_config(info, "messy_system_base", "Residential Mortgage Balance", False))
    sysc = {"run_name": "messy_system", "output_dir": OUT,
            "system": {"data": info["bank"], "date_column": "Quarter End", "base": base, "links": "both",
                       "master": info["master"], "presets": "fast",
                       "hyperparameters": {"approaches": ["screen_first", "en_first"], "docs.enabled": False},
                       "oos": bool(oos), "target_oos": False,
                       "targets": [
                           {"name": "mortgage", "column": "Residential Mortgage Balance", "transform": "dlog"},
                           {"name": "deposits", "column": "Deposit Balance", "transform": "dlog",
                            "uses": [{"target": "mortgage", "sign": 1}]},
                           {"name": "cre", "column": "CRE Loans", "transform": "dlog"},
                           {"name": "chargeoffs", "column": "Card Charge-offs", "transform": "diff",
                            "uses": [{"target": "cre", "sign": 0}]},
                           {"name": "delinquency", "column": "Card Delinquency Rate (%)", "transform": "probit",
                            "uses": [{"target": "mortgage", "sign": 0}]}],
                       "ratios": [{"name": "loans_to_deposits", "numerator": ["mortgage", "cre"],
                                   "denominator": ["deposits"]}],
                       "vecm": {"enabled": True, "relations": [
                           {"name": "loans_to_deposits", "numerator": ["mortgage", "cre"],
                            "denominator": ["deposits"]}]}}}
    C["system"] = ("run_system.py", write("system", sysc), [] if oos else ["--no-oos"],
                   {"system": True})
    pc = base_config(info, "messy_panel", "Residential Mortgage Balance", oos)
    pc["data"]["bank"].update({"file": info["panel"], "panel_column": "Institution"})
    pc["financial"] = {"columns": ["NIM (%)"]}
    C["panel"] = ("run_panel.py", write("panel", pc), [], {"panel": True})
    pr = base_config(info, "messy_panel_rate", "NIM (%)", oos, target={"transform": "probit"})
    pr["data"]["bank"].update({"file": info["panel"], "panel_column": "Institution"})
    pr["literature"]["target"] = "card_delinquency"               # NIM is not in the master: borrow a rate's
    C["panel_rate_probit"] = ("run_panel.py", write("panel_rate_probit", pr), [],
                              {"panel": True, "log_has": ["probit"]})
    return C


def check(name, out_dir, log, want):
    """Problems found in a finished run (empty list = fine)."""
    bad = []
    if "Traceback" in log:
        bad.append("traceback: " + [ln for ln in log.splitlines() if ln and not ln.startswith(" ")][-1][:200])
    for ln in log.splitlines():
        if ln.strip().startswith("SKIPPED - "):
            bad.append(ln.strip()[:200])
    if want.get("master_target") and not glob.glob(os.path.join(out_dir, "inputs", "master",
                                                                f"*{want['master_target']}*")):
        bad.append(f"the master's rows for {want['master_target']} were not used")
    for pat in want.get("log_has", []):
        if not any(p.lower() in log.lower() for p in pat.split("|")):
            bad.append(f"log does not mention {pat}")
    for txt in want.get("out_has", []):
        f = os.path.join(out_dir, "fitted", "coefficients.csv")
        if not (os.path.exists(f) and txt in open(f, encoding="utf-8").read()):
            bad.append(f"{txt} not in any fitted model")
    if want.get("rate_bounds"):                  # every scenario forecast of a rate stays inside its range
        for f in glob.glob(os.path.join(out_dir, "**", "*scenario*forecast*.csv"), recursive=True) + \
                glob.glob(os.path.join(out_dir, "forecasts", "*.csv")):
            d = pd.read_csv(f)
            num = d[[c for c in d.columns if c in ("balance_forecast", "forecast_level", "level", "forecast")]]
            if len(num.columns) and ((num.values < 0) | (num.values > want["rate_bounds"])).any():
                bad.append(f"forecast outside 0-{want['rate_bounds']} in {os.path.basename(f)}")
    if want.get("system"):
        if not os.path.exists(os.path.join(out_dir, "system", "recommendation.csv")) and \
                not glob.glob(os.path.join(out_dir, "system", "*recommend*")):
            bad.append("no system recommendation")
    elif want.get("panel"):
        if not os.path.exists(os.path.join(out_dir, "panel", "1_leaderboard_overall.csv")):
            bad.append("no panel leaderboard")
    elif not glob.glob(os.path.join(out_dir, "**", "*comparison*.csv"), recursive=True):
        bad.append("no model comparison table")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*")
    ap.add_argument("--oos", action="store_true", help="also run the out-of-sample test")
    ap.add_argument("--keep-data", action="store_true", help="do not rebuild the messy data")
    a = ap.parse_args()
    info = make_data.build() if not a.keep_data or not os.path.isdir(os.path.join(HERE, "data")) else \
        make_data.build()                         # always rebuilt: it is quick and deterministic
    os.makedirs(LOGS, exist_ok=True)
    rows = []
    for name, (script, cfg, extra, want) in cases(info, a.oos).items():
        if a.only and name not in a.only:
            continue
        t0 = time.time()
        r = subprocess.run([sys.executable, os.path.join(ROOT, script), "--config", cfg, *extra],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        log = r.stdout + r.stderr
        if (a.oos or want.get("oos_always")) and script == "run_pipeline.py" and r.returncode == 0:   # 2nd step
            r = subprocess.run([sys.executable, os.path.join(ROOT, "run_oos.py"), "--config", cfg],
                               cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
            log += "\n===== run_oos.py =====\n" + r.stdout + r.stderr
        open(os.path.join(LOGS, f"{name}.log"), "w", encoding="utf-8").write(log)
        run_name = yaml.safe_load(open(cfg))["run_name"]
        bad = ([f"exit code {r.returncode}"] if r.returncode else []) + check(name, os.path.join(OUT, run_name), log, want)
        rows.append({"case": name, "ok": not bad, "seconds": round(time.time() - t0), "problems": "; ".join(bad)})
        print(f"{name:20s} {'ok' if not bad else 'FAIL'} ({rows[-1]['seconds']} s) {rows[-1]['problems'][:300]}",
              flush=True)
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    sys.exit(0 if t["ok"].all() else 1)


if __name__ == "__main__":
    main()
