"""How people really work with the project: edit and rerun, stop a run halfway, run twice at once, keep their
files in their own folder (with spaces and accents in the path), open an output in Excel while rerunning.

    python tests/messy/workflow.py                # every check (about 30 minutes)
    python tests/messy/workflow.py cache_data interrupted

Checks:
  cache_data / cache_master / cache_scenario - after an edit, a rerun that uses the cache gives exactly what a
      fresh run (no cache) gives, and differs from the run before the edit: a stale cache never hides an edit
  interrupted      - a run stopped halfway, then rerun, finishes and equals a fresh run
  concurrent       - two runs of the same config at once both finish (or one stops plainly), outputs readable
  own_folder       - config and data in a folder outside the project, relative paths, spaces and accents in the
                     path, run from yet another folder
  readonly_output  - the output folder cannot be written: a plain message
  locked_output    - an output file cannot be overwritten (open in Excel on Windows): the run finishes or stops
                     plainly
"""
import argparse
import copy
import os
import shutil
import signal
import stat
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import make_data  # noqa: E402
import run_cases  # noqa: E402

COL = "Residential Mortgage Balance"
WORK = os.path.join(HERE, "data_workflow")
PY = sys.executable


def run(cfg_path, *extra, cwd=ROOT, timeout=3000):
    r = subprocess.run([PY, os.path.join(ROOT, "run_pipeline.py"), "--config", cfg_path, *extra], cwd=cwd,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def forecasts(out_dir):
    f = os.path.join(out_dir, "comparison", "6_scenario_forecasts.csv")
    d = pd.read_csv(f).sort_values(["model", "scenario", "date"]).reset_index(drop=True)
    return d


def same(a, b, tol=1e-9):
    if list(a["model"]) != list(b["model"]) or len(a) != len(b):
        return False
    return bool(np.allclose(a["balance_forecast"], b["balance_forecast"], rtol=tol, atol=0))


def base(info, name, **kw):
    c = run_cases.base_config(info, name, COL)
    c["literature"]["target"] = "mortgage"
    c["cache"]["dir"] = os.path.join(WORK, "cache_" + name)
    for k, v in kw.items():
        c[k] = v
    return c


def fresh_copy(info, name):
    """A private copy of the messy files for one check (so edits do not touch the others)."""
    d = os.path.join(WORK, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    out = {"master": shutil.copy(info["master"], d), "bank": shutil.copy(info["bank"], d),
           "macro": {k: shutil.copy(v, d) for k, v in info["macro"].items()}}
    return {**info, **out}


def _cache_check(info, name, edit):
    inf = fresh_copy(info, name)
    c = base(inf, name)
    p = run_cases.write(name, c)
    out = os.path.join(run_cases.OUT, name)
    shutil.rmtree(out, ignore_errors=True)
    shutil.rmtree(c["cache"]["dir"], ignore_errors=True)
    rc, log = run(p)
    assert rc == 0, f"first run failed: {log[-500:]}"
    before = forecasts(out)
    edit(inf)                                                   # the user edits a file and reruns
    rc, log = run(p)
    assert rc == 0, f"rerun failed: {log[-500:]}"
    cached = forecasts(out)
    rc, log = run(p, "--no-cache")
    assert rc == 0, f"fresh run failed: {log[-500:]}"
    fresh = forecasts(out)
    assert same(cached, fresh), "the rerun with the cache differs from a fresh run: a stale cached step was used"
    assert not same(before, fresh), "the edit changed nothing in the forecasts (the check itself is too weak)"


def t_cache_data(info):
    def edit(inf):
        d = pd.read_csv(inf["bank"])
        d.loc[d.index[-6:], COL] = d.loc[d.index[-6:], COL] * 1.04  # the last quarters revised up
        d.to_csv(inf["bank"], index=False)
    _cache_check(info, "wf_cache_data", edit)


def t_cache_master(info):
    def edit(inf):
        x = pd.read_excel(inf["master"], sheet_name=None)
        c = x["concepts"]
        m = c["target"] == "mortgage"
        c.loc[m, "include"] = ["no" if i % 2 == 0 else v for i, v in enumerate(c.loc[m, "include"])]  # half off
        with pd.ExcelWriter(inf["master"]) as w:
            for k, d in x.items():
                d.to_excel(w, sheet_name=k, index=False)
    _cache_check(info, "wf_cache_master", edit)


def t_cache_scenario(info):
    def edit(inf):
        f = inf["macro"]["Severe"]
        d = pd.read_csv(f)
        fut = pd.PeriodIndex(d["date"], freq="Q") > pd.Period("2025Q4", "Q")
        num = d.columns[1:]
        d.loc[fut, num] = d.loc[fut, num] * 0.9
        d.to_csv(f, index=False)
    _cache_check(info, "wf_cache_scenario", edit)


def t_interrupted(info):
    inf = fresh_copy(info, "wf_interrupted")
    c = base(inf, "wf_interrupted")
    p = run_cases.write("wf_interrupted", c)
    out = os.path.join(run_cases.OUT, "wf_interrupted")
    shutil.rmtree(out, ignore_errors=True)
    shutil.rmtree(c["cache"]["dir"], ignore_errors=True)
    for wait in (25, 60):                                       # stopped early, then later in the run
        pr = subprocess.Popen([PY, os.path.join(ROOT, "run_pipeline.py"), "--config", p], cwd=ROOT,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(wait)
        if pr.poll() is None:
            pr.send_signal(signal.SIGINT)                       # Ctrl+C
            try:
                pr.wait(20)
            except subprocess.TimeoutExpired:
                pr.kill()
                pr.wait()
    rc, log = run(p)
    assert rc == 0, f"the rerun after stopping failed: {log[-600:]}"
    resumed = forecasts(out)
    rc, log = run(p, "--no-cache")
    assert rc == 0, log[-500:]
    assert same(resumed, forecasts(out)), "the rerun after an interrupted run differs from a fresh run"


def t_concurrent(info):
    inf = fresh_copy(info, "wf_concurrent")
    c = base(inf, "wf_concurrent")
    p = run_cases.write("wf_concurrent", c)
    shutil.rmtree(os.path.join(run_cases.OUT, "wf_concurrent"), ignore_errors=True)
    shutil.rmtree(c["cache"]["dir"], ignore_errors=True)
    procs = [subprocess.Popen([PY, os.path.join(ROOT, "run_pipeline.py"), "--config", p], cwd=ROOT,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
             for _ in range(2)]
    logs = [pr.communicate(timeout=4000)[0] for pr in procs]
    for pr, lg in zip(procs, logs):
        assert "Traceback (most recent call last)" not in lg, "raw traceback: " + lg[-800:]
        assert pr.returncode == 0 or "RUN STOPPED" in lg, lg[-500:]
    assert any(pr.returncode == 0 for pr in procs), "neither run finished"
    forecasts(os.path.join(run_cases.OUT, "wf_concurrent"))   # readable


def t_own_folder(info):
    d = os.path.join(WORK, "Équipe crédit", "My forecasts 2026")
    shutil.rmtree(os.path.join(WORK, "Équipe crédit"), ignore_errors=True)
    os.makedirs(os.path.join(d, "scénarios"))
    shutil.copy(info["bank"], os.path.join(d, "bank data.csv"))
    shutil.copy(info["master"], os.path.join(d, "master (v2).xlsx"))
    scen = {}
    for k, v in info["macro"].items():
        shutil.copy(v, os.path.join(d, "scénarios", f"{k}.csv"))
        scen[k] = os.path.join("scénarios", f"{k}.csv")         # relative to the config's folder
    c = base(info, "own_folder")
    c["data"]["bank"]["file"] = "bank data.csv"
    c["data"]["macro"]["scenarios"] = scen
    c["data"]["metadata"]["file"] = "master (v2).xlsx"
    c["literature"] = {"master": "master (v2).xlsx", "target": "mortgage"}
    c["output_dir"] = "résultats"
    c["cache"]["dir"] = "cache"
    p = os.path.join(d, "my config.yaml")
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(c, f, allow_unicode=True, sort_keys=False)
    elsewhere = os.path.join(WORK, "somewhere else")
    os.makedirs(elsewhere, exist_ok=True)
    rc, log = run(p, cwd=elsewhere)
    assert rc == 0, "run with files in the user's own folder failed: " + log[-700:]
    outs = [os.path.join(dd, "own_folder") for dd in (os.path.join(d, "résultats"), os.path.join(ROOT, "résultats"))]
    found = [o for o in outs if os.path.exists(os.path.join(o, "comparison", "6_scenario_forecasts.csv"))]
    assert found, "no outputs found"
    assert found[0].startswith(d), f"outputs went to {found[0]}, not next to the config"
    shutil.rmtree(os.path.join(ROOT, "résultats"), ignore_errors=True)


def t_readonly_output(info):
    ro = os.path.join(WORK, "readonly")
    shutil.rmtree(ro, ignore_errors=True)
    os.makedirs(ro)
    c = base(info, "ro_run", output_dir=ro)
    p = run_cases.write("wf_readonly", c)
    os.chmod(ro, stat.S_IRUSR | stat.S_IXUSR)
    try:
        rc, log = run(p)
    finally:
        os.chmod(ro, stat.S_IRWXU)
    if os.geteuid() == 0:                                       # root ignores permissions: nothing to test
        return
    assert "Traceback (most recent call last)" not in log, log[-800:]
    assert rc != 0 and ("RUN STOPPED" in log or "cannot write" in log.lower()), log[-500:]


def t_locked_output(info):
    """An output file that cannot be replaced (Excel keeps it open on Windows): simulated with a folder of the
    same name, which no program can overwrite as a file."""
    inf = fresh_copy(info, "wf_locked")
    c = base(inf, "wf_locked")
    p = run_cases.write("wf_locked", c)
    out = os.path.join(run_cases.OUT, "wf_locked")
    rc, log = run(p)
    assert rc == 0, log[-500:]
    target = os.path.join(out, "comparison", "1_model_comparison.csv")
    os.remove(target)
    os.makedirs(target)                                         # now the file 'cannot be written'
    try:
        rc, log = run(p)
    finally:
        shutil.rmtree(target, ignore_errors=True)
    assert "Traceback (most recent call last)" not in log, "raw traceback: " + log[-900:]
    assert rc == 0 or "RUN STOPPED" in log, log[-500:]


TESTS = {"cache_data": t_cache_data, "cache_master": t_cache_master, "cache_scenario": t_cache_scenario,
         "interrupted": t_interrupted, "concurrent": t_concurrent, "own_folder": t_own_folder,
         "readonly_output": t_readonly_output, "locked_output": t_locked_output}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*")
    a = ap.parse_args()
    info = make_data.build(os.path.join(HERE, "data_workflow_base"))
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(run_cases.LOGS, exist_ok=True)
    bad = 0
    for n, f in TESTS.items():
        if a.only and n not in a.only:
            continue
        t0 = time.time()
        try:
            f(info)
            print(f"{n:16s} ok    ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:                                  # noqa: BLE001
            bad += 1
            print(f"{n:16s} FAIL  {type(e).__name__}: {str(e)[:500]}", flush=True)
    print(f"\n{len([n for n in TESTS if not a.only or n in a.only]) - bad} of "
          f"{len([n for n in TESTS if not a.only or n in a.only])} checks passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
