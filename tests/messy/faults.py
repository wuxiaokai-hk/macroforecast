"""Fault-injection sweep: make each protected step fail on purpose (MF_FAIL) and check the run still delivers.

    python tests/messy/faults.py                 # every pipeline step one by one, then the OOS and system groups
    python tests/messy/faults.py --only pipeline

A case passes when the run exits 0, writes the comparison table and the scenario forecasts, has no raw traceback,
and lists the failed step in problems.csv. Cases that remove every model must stop with the plain RUN STOPPED
message instead. Logs: tests/messy/logs/fault_<n>.log.
"""
import argparse
import concurrent.futures as cf
import os
import subprocess
import sys

import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import make_data  # noqa: E402
import run_cases  # noqa: E402

PIPELINE = ["chart: backtest by horizon", "chart: model comparison", "chart: regimes", "chart: scenarios",
            "data-needs check", "financial-variable check", "function reference", "horizon combinations",
            "literature models", "models: AI foundation", "models: auto-ARDL", "models: benchmarks",
            "models: censored (zeros)", "models: deep learning", "models: financial variables",
            "models: fractional response", "models: hybrids", "models: literature", "models: machine learning",
            "models: regime", "models: same growth", "models: selected drivers", "models: statistical",
            "models: tested twins", "run steps table", "saved-run snapshot", "saving the fitted models",
            "summary.md", "model: AR(1) benchmark", "model: Screen first", "model: Elastic Net first",
            "model: Auto-ARDL", "model: Hybrid", "model: Explanatory"]
EVERYTHING_BUT_BENCHMARK = [n for n in PIPELINE if n not in ("models: benchmarks", "model: AR(1) benchmark")]
OOS = ["chart: comparison (macro forecasts)", "chart: drivers by origin", "chart: error by horizon", "chart: holdout",
       "chart: window check", "holdout", "horizon combinations", "horizon combinations (macro forecasts)",
       "loading the fitted models", "out-of-sample test with the macro forecasts of the time",
       "saving the models of each origin", "tested twins and failures by origin", "window check",
       "saved-run snapshot"]
SYSTEM = ["system: BVARX", "system: Fan charts", "system: Ratios", "system: Reconciliation", "system: SUR chain",
          "system: Scenario chart", "system: Scenario paths", "system: Selected structure", "system: VECM"]


def run(n, script, cfg, fail, extra=(), must_stop=False, expect_files=("comparison/1_model_comparison.csv",
                                                                       "comparison/6_scenario_forecasts.csv")):
    c_ = yaml.safe_load(open(cfg, encoding="utf-8"))   # its own output folder (cases run two at a time)
    c_["run_name"] = f"fault_{n}"
    cfg = run_cases.write(f"fault_{n}", c_)
    env = dict(os.environ, MF_FAIL=",".join(fail))
    r = subprocess.run([sys.executable, os.path.join(ROOT, script), "--config", cfg, *extra], cwd=ROOT, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = r.stdout + r.stderr
    open(os.path.join(run_cases.LOGS, f"fault_{n}.log"), "w", encoding="utf-8").write(log)
    bad = []
    if "Traceback (most recent call last)" in log:
        bad.append("raw traceback")
    if must_stop:
        if r.returncode == 0 or "RUN STOPPED" not in log:
            bad.append("expected a plain stop")
        return bad
    if r.returncode:
        bad.append(f"exit {r.returncode}: " + next((ln.strip() for ln in log.splitlines() if "What happened" in ln), ""))
        return bad
    if script != "run_system.py":
        out = os.path.join(run_cases.OUT, c_["run_name"])
        for f in expect_files:
            if not os.path.exists(os.path.join(out, f)):
                bad.append(f"missing {f}")
    hit = [x for x in fail if any(ln.strip().startswith("SKIPPED - " + (x[8:] if x.startswith("system: ") else x))
                                  for ln in log.splitlines())]
    if fail and not hit and not any(x.startswith("model: ") for x in fail):
        bad.append("injected failure never reached (name not used in this run?)")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["pipeline", "oos", "system"], default=None)
    a = ap.parse_args()
    info = make_data.build()
    os.makedirs(run_cases.LOGS, exist_ok=True)
    C = run_cases.cases(info, oos=False)
    cfg = C["single_mortgage"][1]
    cfg_fin = C["single_chargeoffs"][1]                  # zeros + financial variables: those families exist there
    jobs = []
    if a.only in (None, "pipeline"):
        for i, name in enumerate(PIPELINE):
            c = cfg_fin if name in ("models: censored (zeros)", "models: financial variables",
                                    "financial-variable check", "models: fractional response") else cfg
            if name == "chart: regimes":                   # only drawn when regime models run
                c_ = yaml.safe_load(open(cfg, encoding="utf-8"))
                c_["models"]["regime"] = {"models": ["markov", "threshold"]}
                c = run_cases.write("fault_regimes_base", c_)
            jobs.append((f"p{i:02d}", "run_pipeline.py", c, [name], (), False, None))
        jobs.append(("p_all_but_benchmark", "run_pipeline.py", cfg, EVERYTHING_BUT_BENCHMARK, (), False, None))
        jobs.append(("p_every_model", "run_pipeline.py", cfg, ["model: "], (), True, None))
    if a.only in (None, "oos"):
        oc = run_cases.write("fault_oos", run_cases.base_config(info, "fault_oos", "Residential Mortgage Balance", True))
        jobs.append(("o_all", "run_oos.py", oc, OOS, (), False, ("oos/1_oos_summary.csv",)))
    if a.only in (None, "system"):
        jobs.append(("s_all", "run_system.py", C["system"][1], SYSTEM, ("--no-oos",), False, None))
    rows = []
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        fut = {ex.submit(run, n, s, c, f, e, ms, *([ef] if ef else [])): (n, f) for n, s, c, f, e, ms, ef in jobs}
        for f in cf.as_completed(fut):
            n, fail = fut[f]
            bad = f.result()
            rows.append({"case": n, "failing": ", ".join(fail)[:70], "ok": not bad, "problems": "; ".join(bad)})
            print(f"{n:22s} {'ok ' if not bad else 'FAIL'} {', '.join(fail)[:60]:60s} {'; '.join(bad)[:150]}", flush=True)
    t = pd.DataFrame(rows).sort_values("case")
    print(f"\n{int(t['ok'].sum())} of {len(t)} fault cases passed")
    sys.exit(0 if t["ok"].all() else 1)


if __name__ == "__main__":
    main()
