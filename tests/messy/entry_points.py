"""Every way of running the project, and repeatability. python tests/messy/entry_points.py [names...]

  repeat        the same run twice without the cache: identical comparison table and forecasts
  cache         a re-run from the cache gives the same results as without it
  api           macroforecast.run(target, master) and build_config
  forecaster    Forecaster.fit / leaderboard / predict / predict(new scenario) / coefficients / fitted_values /
                model / backtest_models / load
  cli           python -m macroforecast --target ... --master ...
  targets       run_targets.py --list and two targets
  tools         check_config, doctor, process_story, impact, walkthrough, literature_master list / split
  system_api    System(...).fit() and its tables, system_story
Each prints ok or FAIL with what differed; exit 1 if any failed. Logs: tests/messy/logs/entry_<name>.log.
"""
import os
import shutil
import subprocess
import sys
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import make_data  # noqa: E402
import run_cases  # noqa: E402

MASTER = os.path.join(ROOT, "config", "literature_master_example.xlsx")
PY = sys.executable


def sh(args, name, env=None, timeout=1800):
    r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout, env=dict(os.environ, **(env or {})))
    log = r.stdout + r.stderr
    with open(os.path.join(run_cases.LOGS, f"entry_{name}.log"), "a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(map(str, args))}\n{log}")
    if r.returncode or "Traceback (most recent call last)" in log:
        tail = next((ln.strip() for ln in log.splitlines() if "What happened" in ln), log.strip().splitlines()[-1:])
        raise AssertionError(f"{os.path.basename(str(args[1]))} exit {r.returncode}: {tail}")
    return log


def same(a, b, what):
    A, B = pd.read_csv(a), pd.read_csv(b)
    if A.shape != B.shape:
        raise AssertionError(f"{what}: shapes {A.shape} vs {B.shape}")
    num = A.select_dtypes("number").columns
    d = np.nanmax(np.abs(A[num].values - B[num].values)) if len(num) else 0.0
    if not (d < 1e-8 or np.isnan(d)):
        bad = [c for c in num if not np.allclose(A[c], B[c], equal_nan=True)]
        raise AssertionError(f"{what}: differs by {d:.3g} in {bad[:5]}")
    txt = [c for c in A.columns if c not in num]
    if not A[txt].fillna("").astype(str).equals(B[txt].fillna("").astype(str)):
        raise AssertionError(f"{what}: text columns differ")


def cfg_for(info, name, **over):
    return run_cases.write(name, run_cases.base_config(info, name, "Residential Mortgage Balance", False, **over))


def t_repeat(info):
    for n in ("rep_a", "rep_b"):
        sh([PY, "run_pipeline.py", "--config", cfg_for(info, n), "--no-cache"], "repeat")
    for f in ("comparison/1_model_comparison.csv", "comparison/6_scenario_forecasts.csv",
              "comparison/12_backtest_forecasts.csv"):
        same(*[os.path.join(run_cases.OUT, n, f) for n in ("rep_a", "rep_b")], f)


def t_cache(info):
    p = cfg_for(info, "cache_a")
    sh([PY, "run_pipeline.py", "--config", p, "--no-cache"], "cache")
    keep = os.path.join(run_cases.OUT, "cache_a_nocache.csv")
    shutil.copy(os.path.join(run_cases.OUT, "cache_a", "comparison", "1_model_comparison.csv"), keep)
    sh([PY, "run_pipeline.py", "--config", p], "cache")                    # fills the cache
    log = sh([PY, "run_pipeline.py", "--config", p], "cache")              # reads it
    if "cached" not in log.lower():
        raise AssertionError("the third run did not use the cache")
    same(keep, os.path.join(run_cases.OUT, "cache_a", "comparison", "1_model_comparison.csv"), "cached vs not")


def t_api(info):
    import macroforecast as mf
    from macroforecast.forecaster import PRESETS
    cfg, out = mf.build_config(info["bank"], MASTER, master_target="mortgage", target_column="Residential Mortgage Balance",
                               date_column="Quarter End", run_name="api_bc", output_dir=run_cases.OUT)
    assert cfg["literature"]["master"].endswith(".xlsx") and cfg["literature"]["target"] == "mortgage"
    res = mf.run(info["bank"], MASTER, master_target="mortgage", target_column="Residential Mortgage Balance", date_column="Quarter End",
                 macro=info["macro"], options=PRESETS["fast"], run_name="api_run", output_dir=run_cases.OUT, oos=False)
    assert res.best and res.best.get("best_model"), "no best model"
    assert len(res.comparison) > 5 and len(res.forecasts) > 0
    try:                                        # a column name the master does not know: a plain error
        mf.run(info["bank"], MASTER, target_column="Residential Mortgage Balance", date_column="Quarter End",
               macro=info["macro"], options=PRESETS["fast"], run_name="api_unknown", output_dir=run_cases.OUT, oos=False)
        raise AssertionError("ran with a target the master does not know")
    except ValueError as e:
        assert "master_target" in str(e), e
    try:
        mf.run(info["bank"], None, target_column="Residential Mortgage Balance", date_column="Quarter End",
               base_config=None, macro=info["macro"], options={"literature": {"master": None}},
               run_name="api_nomaster", output_dir=run_cases.OUT, oos=False)
        raise AssertionError("ran without a master")
    except ValueError as e:
        assert "master" in str(e)


def t_forecaster(info):
    from macroforecast import Forecaster
    path = os.path.join(run_cases.OUT, "fc_mortgage")
    fc = Forecaster(target="Residential Mortgage Balance", path=path, date_column="Quarter End")
    fc.fit(info["bank"], MASTER, master_target="mortgage", macro=info["macro"], presets="fast", oos=False)
    lb = fc.leaderboard()
    assert len(lb) > 5 and lb["rank"].iloc[0] == 1
    p = fc.predict()
    assert len(p) and np.isfinite(p["level_forecast"]).all() and (p["level_forecast"] > 0).all()
    new = pd.read_csv(info["macro"]["Severe"])
    q = pd.PeriodIndex(new["date"], freq="Q")
    num = new.select_dtypes("number").columns
    new.loc[q > pd.Period("2025Q4", "Q"), num] = new.loc[q > pd.Period("2025Q4", "Q"), num] * 0.98
    nf = os.path.join(run_cases.OUT, "fc_new_scenario.csv")
    new.to_csv(nf, index=False)
    pn = fc.predict(macro=nf)
    assert len(pn) and np.isfinite(pn["level_forecast"]).all()
    assert len(fc.coefficients()) and len(fc.fitted_values())
    m = fc.model()
    assert m is not None
    bm = fc.backtest_models()
    assert len(bm) > 3
    fc2 = Forecaster.load(path)
    assert fc2.best_model == fc.best_model
    assert len(fc2.leaderboard()) == len(lb)


def t_cli(info):
    sh([PY, "-m", "macroforecast", "--target", info["bank"], "--master", MASTER, "--target-column",
        "Deposit Balance", "--date-column", "Quarter End", "--presets", "fast", "--no-oos", "--run-name", "cli_dep",
        "--output-dir", run_cases.OUT, "--set", "sample.horizon=8"] +
       sum([["--macro", f"{k}={v}"] for k, v in info["macro"].items()], []), "cli")
    assert os.path.exists(os.path.join(run_cases.OUT, "cli_dep", "comparison", "1_model_comparison.csv"))


def t_targets(info):
    import yaml
    c = yaml.safe_load(open(os.path.join(ROOT, "config", "multi_target_example.yaml"), encoding="utf-8"))
    c["run_name"], c["output_dir"] = "targets_fuzz", run_cases.OUT
    from macroforecast.forecaster import PRESETS
    from macroforecast.api import _merge
    c = _merge(c, PRESETS["fast"])
    p = run_cases.write("targets_fuzz", c)
    sh([PY, "run_targets.py", "--config", p, "--list"], "targets")
    sh([PY, "run_targets.py", "--config", p, "--targets", "mortgage_balance,deposit_rate"], "targets", timeout=2400)


def t_tools(info):
    p = cfg_for(info, "tools_run")
    sh([PY, "run_pipeline.py", "--config", p], "tools")
    sh([PY, "tools/check_config.py", "--config", p], "tools")
    sh([PY, "tools/doctor.py", "--config", p], "tools")
    sh([PY, "tools/process_story.py", "--config", p], "tools")
    sh([PY, "tools/impact.py", "--config", p, "--shock", "UNEMP_RATE.ON:+2:4"], "tools")
    sh([PY, "tools/walkthrough.py"], "tools")
    sh([PY, "tools/literature_master.py", "list", MASTER], "tools")
    sp = os.path.join(run_cases.OUT, "split_test")
    sh([PY, "tools/literature_master.py", "split", MASTER, sp, "--targets", "mortgage"], "tools")
    assert os.listdir(sp), "split wrote nothing"


def t_system_api(info):
    from macroforecast import System
    cfg = run_cases.cases(info, False)["system"][1]
    s = System(cfg).fit()                                 # the config has system.oos: false
    assert len(s.chain()) >= 4 and len(s.leaderboard())
    sh([PY, "tools/system_story.py", "--config", cfg], "system_api")


TESTS = {"repeat": t_repeat, "cache": t_cache, "api": t_api, "forecaster": t_forecaster, "cli": t_cli,
         "targets": t_targets, "tools": t_tools, "system_api": t_system_api}


def main():
    only = sys.argv[1:]
    info = make_data.build(os.path.join(HERE, "data_entry"))
    os.makedirs(run_cases.LOGS, exist_ok=True)
    bad = 0
    for n, f in TESTS.items():
        if only and n not in only:
            continue
        try:
            f(info)
            print(f"{n:12s} ok", flush=True)
        except Exception as e:                                 # noqa: BLE001
            bad += 1
            print(f"{n:12s} FAIL {type(e).__name__}: {str(e)[:300]}", flush=True)
            with open(os.path.join(run_cases.LOGS, f"entry_{n}.log"), "a", encoding="utf-8") as fh:
                fh.write(traceback.format_exc())
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
