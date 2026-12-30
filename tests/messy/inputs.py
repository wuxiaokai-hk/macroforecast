"""Scenario files and master workbooks the way users edit them: each case is a full run (fast preset).

    python tests/messy/inputs.py                 # every case, 4 at a time (about 15 minutes)
    python tests/messy/inputs.py short_scenario master_text_signs

A case passes when the run finishes, or stops with a plain message - never a raw Python traceback - and cases
marked "finish" must finish. A finished run must have a forecast for every scenario it was given (or say which it
left out), with finite values, and balance forecasts above zero. Logs: tests/messy/logs/input_<case>.log.
"""
import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import make_data  # noqa: E402
import run_cases  # noqa: E402

COL = "Residential Mortgage Balance"
FOLDER = os.path.join(HERE, "data_inputs")


def _macro(info):
    return {k: pd.read_csv(f) for k, f in info["macro"].items()}


def _save(name, frames):
    """Write the scenario frames of one case; returns {scenario: path}."""
    out = {}
    for k, d in frames.items():
        p = os.path.join(FOLDER, f"{name}__{''.join(ch if ch.isalnum() else '_' for ch in k)}.csv")
        d.to_csv(p, index=False)
        out[k] = p
    return out


def _q(d):
    return pd.PeriodIndex(d["date"], freq="Q")


def scenario_cases(info):
    M = _macro(info)
    cols = [c for c in M["Baseline"].columns if c != "date"]
    rng = np.random.default_rng(7)
    C = {}

    def short():                                   # one scenario ends 3 years early
        m = dict(M)
        m["Severe"] = M["Severe"][_q(M["Severe"]) <= pd.Period("2027Q4", "Q")]
        return m
    C["short_scenario"] = (short, "finish")

    def mismatched():                              # a scenario without a third of the columns
        m = dict(M)
        m["Severe"] = M["Severe"].drop(columns=cols[::3])
        return m
    C["mismatched_columns"] = (mismatched, "finish")

    C["one_scenario"] = (lambda: {"Baseline": M["Baseline"]}, "finish")

    def five():
        m = dict(M)
        m["Very severe"] = M["Severe"].copy()
        f = _q(M["Severe"]) > pd.Period("2025Q4", "Q")
        num = m["Very severe"].columns[1:]
        m["Very severe"].loc[f, num] = M["Severe"].loc[f, num] * 0.97
        return m
    C["five_scenarios"] = (five, "finish")

    def nan_future():                              # holes in the forecast quarters of a scenario
        m = dict(M)
        d = M["Severe"].copy()
        f = np.where(_q(d) > pd.Period("2025Q4", "Q"))[0]
        for c in rng.choice(cols, 40, replace=False):
            d.loc[rng.choice(f, 3, replace=False), c] = np.nan
        m["Severe"] = d
        return m
    C["nan_in_forecast_quarters"] = (nan_future, "finish")

    def revised_history():                         # the scenario's history differs a little from the base
        m = dict(M)
        d = M["Upside"].copy()
        h = _q(d) <= pd.Period("2025Q4", "Q")
        d.loc[h, cols] = d.loc[h, cols] * (1 + rng.normal(0, 0.002, size=(h.sum(), len(cols))))
        m["Upside"] = d
        return m
    C["revised_history"] = (revised_history, "finish")

    def future_only():                             # the scenario files hold only the forecast quarters
        m = {"Baseline": M["Baseline"]}
        for k in ("Upside", "Downside", "Severe"):
            m[k] = M[k][_q(M[k]) > pd.Period("2025Q4", "Q")]
        return m
    C["scenarios_future_only"] = (future_only, "finish")

    def monthly():                                 # a monthly baseline: three rows a quarter
        m = dict(M)
        rows = []
        for _, r in M["Baseline"].iterrows():
            p = pd.Period(r["date"], freq="Q")
            for mm in pd.period_range(p.asfreq("M", "s"), periods=3, freq="M"):
                rows.append({**r.to_dict(), "date": mm.end_time.strftime("%Y-%m-%d")})
        m["Baseline"] = pd.DataFrame(rows)
        return m
    C["monthly_baseline"] = (monthly, "either")

    def date_styles():                             # each file writes its dates differently
        m = dict(M)
        for k, fmt in (("Upside", lambda p: p.end_time.strftime("%Y-%m-%d")), ("Downside", lambda p: f"Q{p.quarter} {p.year}"),
                       ("Severe", lambda p: p.end_time.strftime("%b-%y"))):
            d = M[k].copy()
            d["date"] = [fmt(p) for p in _q(M[k])]
            m[k] = d
        return m
    C["different_date_styles"] = (date_styles, "finish")

    def shuffled():
        m = dict(M)
        d = M["Downside"]
        m["Downside"] = d[["date"] + list(rng.permutation(cols))].assign(**{"Our own index": 1.0})
        return m
    C["shuffled_columns_and_extra"] = (shuffled, "finish")

    def renamed_spaces():                          # names with other capitals and spaces than the master
        m = dict(M)
        m["Severe"] = M["Severe"].rename(columns={c: f" {c.upper()} " for c in cols[:60]})
        return m
    C["column_names_spaces_case"] = (renamed_spaces, "finish")

    def unicode_name():
        m = dict(M)
        m["Sévère (adverse) – 2026"] = m.pop("Severe")
        return m
    C["unicode_scenario_name"] = (unicode_name, "finish")

    def all_nan():
        m = dict(M)
        for k in m:
            m[k] = m[k].copy()
            m[k][cols[5]] = np.nan
            m[k][cols[17]] = np.nan
        return m
    C["empty_macro_columns"] = (all_nan, "finish")

    def macro_short_history():                     # macro history starts 6 years after the target
        return {k: d[_q(d) >= pd.Period("2006Q1", "Q")] for k, d in M.items()}
    C["macro_starts_late"] = (macro_short_history, "finish")

    def macro_ends_early():                        # scenarios do not reach the horizon at all
        return {k: d[_q(d) <= pd.Period("2026Q2", "Q")] for k, d in M.items()}
    C["scenarios_end_before_horizon"] = (macro_ends_early, "either")
    return C


def master_cases(info):
    X = pd.read_excel(info["master"], sheet_name=None)
    rng = np.random.default_rng(11)
    C = {}

    def edit(fn):
        def f():
            x = {k: v.copy() for k, v in X.items()}
            fn(x)
            return x
        return f

    def blanks(x):
        for k in ("concepts", "macro_names", "target_names"):
            d = x[k]
            parts = [d.iloc[:3], pd.DataFrame([[np.nan] * d.shape[1]] * 2, columns=d.columns), d.iloc[3:]]
            x[k] = pd.concat(parts, ignore_index=True)
    C["master_blank_rows"] = (edit(blanks), "finish")

    def dups(x):
        d = x["concepts"]
        x["concepts"] = pd.concat([d, d[d["target"] == "mortgage"].head(3)], ignore_index=True)
        m = x["macro_names"]
        x["macro_names"] = pd.concat([m, m.head(5)], ignore_index=True)
    C["master_duplicate_rows"] = (edit(dups), "finish")

    def text_signs(x):
        d = x["concepts"].copy()
        d["expected_sign"] = d["expected_sign"].astype(object).map(
            lambda v: {1: rng.choice(["+", "positive", "Positive ", "+1", "pos"]),
                       -1: rng.choice(["-", "negative", "Negative", "-1", "neg", "\u2212"]),
                       0: rng.choice(["0", "", "ambiguous", "?"])}.get(v, v) if pd.notna(v) else v)
        x["concepts"] = d
    C["master_text_signs"] = (edit(text_signs), "finish")

    def spaces_case(x):
        d = x["concepts"].copy()
        d["target"] = d["target"].map(lambda v: f" {str(v).upper()} " if pd.notna(v) else v)
        d["concept_id"] = d["concept_id"].map(lambda v: f"{v} " if pd.notna(v) else v)
        x["concepts"] = d
        t = x["target_names"].copy()
        t["target"] = t["target"].map(lambda v: f"{str(v).title()} " if pd.notna(v) else v)
        x["target_names"] = t
    C["master_spaces_and_case"] = (edit(spaces_case), "finish")

    def unknown_series(x):
        d = x["concepts"].copy()
        i = d.index[d["target"] == "mortgage"][:3]
        d.loc[i, "series_name"] = ["NO_SUCH_SERIES.ON", "typo_HPI.ON", "Unemploymnt rate"]
        x["concepts"] = d
    C["master_unknown_series"] = (edit(unknown_series), "finish")

    def extra_cols(x):
        for k in ("concepts", "macro_names", "models"):
            x[k] = x[k].assign(**{"My notes": "check with Ana", "Unnamed: 99": np.nan, "reviewed": True})
    C["master_extra_columns"] = (edit(extra_cols), "finish")

    def sheet_case(x):
        for k in ("concepts", "macro_names", "target_names"):
            x[k.upper() if k != "concepts" else "Concepts"] = x.pop(k)
    C["master_sheet_names_case"] = (edit(sheet_case), "either")

    def no_models(x):
        x["models"] = x["models"].iloc[0:0]
    C["master_no_models"] = (edit(no_models), "finish")

    def drop_models_sheet(x):
        x.pop("models")
    C["master_without_models_sheet"] = (edit(drop_models_sheet), "either")

    def text_numbers(x):
        d = x["models"].copy()
        d["lag"] = d["lag"].astype(object).map(lambda v: f" {int(v)} " if pd.notna(v) else v)
        x["models"] = d
        c = x["concepts"].copy()
        c["theory_lags"] = c["theory_lags"].astype(object).map(lambda v: f"{v} quarters" if pd.notna(v) else v)
        x["concepts"] = c
    C["master_numbers_as_text"] = (edit(text_numbers), "finish")

    def macro_names_dup_code(x):
        m = x["macro_names"].copy()
        m.loc[5, "code"] = m.loc[4, "code"]                  # two rows with the same code, different series
        x["macro_names"] = m
    C["master_same_code_twice"] = (edit(macro_names_dup_code), "finish")

    def include_no(x):                                       # the user switched every concept off
        d = x["concepts"].copy()
        d.loc[d["target"] == "mortgage", "include"] = "no"
        x["concepts"] = d
    C["master_all_concepts_off"] = (edit(include_no), "either")

    def your_name_typos(x):                                  # macro_names your_name not in the data
        m = x["macro_names"].copy()
        m.loc[m.index[:40], "your_name"] = m.loc[m.index[:40], "your_name"].astype(str) + " (old)"
        x["macro_names"] = m
    C["master_your_names_stale"] = (edit(your_name_typos), "finish")
    return C


def check_outputs(out_dir, scenarios):
    """'' if the scenario forecasts are complete and sane, else what is wrong."""
    f = os.path.join(out_dir, "comparison", "6_scenario_forecasts.csv")
    if not os.path.exists(f):
        return "no scenario forecasts file"
    d = pd.read_csv(f)
    got = set(d["scenario"].astype(str))
    lost = [s for s in scenarios if s not in got]
    v = d["balance_forecast"] if "balance_forecast" in d else d.iloc[:, -1]
    bad = []
    if lost:
        bad.append(f"scenarios without forecasts: {lost}")
    if not np.isfinite(v.astype(float)).all():
        bad.append(f"{int((~np.isfinite(v.astype(float))).sum())} non-finite forecasts")
    if (v.astype(float) <= 0).any():
        bad.append(f"{int((v.astype(float) <= 0).sum())} balance forecasts <= 0")
    return "; ".join(bad)


def run_case(name, frames_or_master, want, info, kind):
    os.makedirs(FOLDER, exist_ok=True)
    scen = info["macro"]
    master = info["master"]
    if kind == "scenario":
        scen = _save(name, frames_or_master)
    else:
        master = os.path.join(FOLDER, f"{name}.xlsx")
        with pd.ExcelWriter(master) as w:
            for k, d in frames_or_master.items():
                d.to_excel(w, sheet_name=k, index=False)
    cfg = run_cases.base_config({**info, "macro": scen, "master": master}, f"input_{name}", COL)
    cfg["data"]["macro"]["base_scenario"] = "Baseline"
    cfg["literature"]["target"] = "mortgage"
    p = run_cases.write(f"input_{name}", cfg)
    out = os.path.join(run_cases.OUT, f"input_{name}")
    shutil.rmtree(out, ignore_errors=True)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "run_pipeline.py"), "--config", p, "--no-cache"], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = r.stdout + r.stderr
    open(os.path.join(run_cases.LOGS, f"input_{name}.log"), "w", encoding="utf-8").write(log)
    raw = "Traceback (most recent call last)" in log
    plain = "RUN STOPPED" in log or "error(s)," in log
    finished = r.returncode == 0
    why = ""
    if raw:
        why = "raw traceback"
    elif not finished and not plain:
        why = "stopped without a plain message"
    elif not finished and want == "finish":
        why = "did not finish"
    elif finished:
        why = check_outputs(out, list(scen))
        if why and "left out" in log and "scenarios without forecasts" in why:   # said in the log: fine
            why = ""
    msg = next((ln.strip() for ln in log.splitlines() if "What happened" in ln or ln.strip().startswith("ERROR")), "")
    skipped = sorted({ln.split("SKIPPED - ")[1].split(":")[0] for ln in log.splitlines() if "SKIPPED - " in ln})
    return {"case": name, "ok": not why, "finished": finished, "why": why, "message": msg[:200],
            "skipped": ", ".join(skipped)[:200]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    info = make_data.build(os.path.join(HERE, "data_inputs_base"))
    os.makedirs(run_cases.LOGS, exist_ok=True)
    jobs = []
    for kind, cases in (("scenario", scenario_cases(info)), ("master", master_cases(info))):
        for name, (build, want) in cases.items():
            if a.only and name not in a.only:
                continue
            jobs.append((name, build(), want, kind))
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_case, n, b, w, info, k) for n, b, w, k in jobs]
        rows = []
        for f in futs:
            r = f.result()
            rows.append(r)
            print(f"{r['case']:30s} {'ok  ' if r['ok'] else 'FAIL'} {'finished' if r['finished'] else 'stopped '} "
                  f"{r['why'] or r['message'][:120]}" + (f"  [skipped: {r['skipped']}]" if r["skipped"] else ""),
                  flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(run_cases.LOGS, "inputs_summary.csv"), index=False)
    print(f"\n{int(t['ok'].sum())} of {len(t)} cases passed")
    sys.exit(0 if t["ok"].all() else 1)


if __name__ == "__main__":
    main()
