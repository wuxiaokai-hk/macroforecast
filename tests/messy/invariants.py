"""Properties any correct forecast must have, checked on full runs of the messy data (fast preset).

    python tests/messy/invariants.py               # every check (about 30 minutes)
    python tests/messy/invariants.py determinism units_balance

  determinism     - two fresh runs (no cache) give identical forecasts and the same ranking
  units_balance   - the balance in dollars or in thousands: the same growth forecasts, balances x1000
  units_rate      - a rate in percent or in fractions (probit): the same rate forecasts
  column_order    - the macro columns in another order: the same forecasts
  row_order       - the target file's rows reversed: the same forecasts
  date_shift      - every date (and the sample settings) moved 8 quarters later: the same forecasts
  bounds          - rates stay inside 0-100% and balances above zero in every scenario, also an extreme one
                    (scenario deviations from the base x4); no NaN or infinite value in the main output files
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import make_data  # noqa: E402
import run_cases  # noqa: E402

BAL, RATE = "Residential Mortgage Balance", "Card Delinquency Rate (%)"
WORK = os.path.join(HERE, "data_invariants")


def run(name, info, column=BAL, lit="mortgage", **over):
    c = run_cases.base_config(info, name, column)
    c["literature"]["target"] = lit
    c["cache"]["enabled"] = False
    for k, v in over.items():
        cur = c
        ks = k.split(".")
        for kk in ks[:-1]:
            cur = cur.setdefault(kk, {})
        cur[ks[-1]] = v
    p = run_cases.write(name, c)
    out = os.path.join(run_cases.OUT, name)
    shutil.rmtree(out, ignore_errors=True)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "run_pipeline.py"), "--config", p, "--no-cache"], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    open(os.path.join(run_cases.LOGS, f"{name}.log"), "w", encoding="utf-8").write(r.stdout + r.stderr)
    assert r.returncode == 0, f"{name} failed: {(r.stdout + r.stderr)[-600:]}"
    return out


def fc(out):
    d = pd.read_csv(os.path.join(out, "comparison", "6_scenario_forecasts.csv"))
    return d.sort_values(["model", "scenario", "date"]).reset_index(drop=True)


def ranking(out):
    d = pd.read_csv(os.path.join(out, "comparison", "1_model_comparison.csv"))
    return list(d["model"]) if "model" in d else list(d.iloc[:, 0])


def close(a, b, col, rtol=1e-6, what=""):
    assert list(a["model"]) == list(b["model"]) and list(a["scenario"]) == list(b["scenario"]), \
        f"{what}: different models or scenarios ({sorted(set(a['model']) ^ set(b['model']))[:4]})"
    x, y = a[col].astype(float).values, b[col].astype(float).values
    bad = ~np.isclose(x, y, rtol=rtol, atol=1e-10)
    assert not bad.any(), (f"{what}: {int(bad.sum())} of {len(x)} forecasts differ, e.g. {a.loc[bad, 'model'].iloc[0]} "
                           f"{a.loc[bad, 'date'].iloc[0]}: {x[bad][0]:.6g} vs {y[bad][0]:.6g}")


def copy_info(info, name):
    d = os.path.join(WORK, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return {**info, "bank": shutil.copy(info["bank"], d), "master": shutil.copy(info["master"], d),
            "macro": {k: shutil.copy(v, d) for k, v in info["macro"].items()}}, d


def t_determinism(info):
    a, b = run("inv_det_a", info), run("inv_det_b", info)
    assert ranking(a) == ranking(b), "the ranking differs between two identical runs"
    close(fc(a), fc(b), "balance_forecast", rtol=1e-9, what="two identical runs")


def t_units_balance(info):
    base = run("inv_units_base", info)
    inf, d = copy_info(info, "units_balance")
    b = pd.read_csv(inf["bank"])
    b[BAL] = b[BAL] / 1000
    b.to_csv(inf["bank"], index=False)
    k = run("inv_units_thousands", inf)
    A, B = fc(base), fc(k)
    close(A, B, "dlog_forecast", rtol=1e-6, what="balance in thousands (growth)")
    B = B.assign(balance_forecast=B["balance_forecast"] * 1000)
    close(A, B, "balance_forecast", rtol=1e-6, what="balance in thousands (level x1000)")


def t_units_rate(info):
    pct = run("inv_rate_pct", info, RATE, "card_delinquency", **{"target.transform": "probit"})
    inf, d = copy_info(info, "units_rate")
    b = pd.read_csv(inf["bank"])
    b[RATE] = b[RATE] / 100
    b.to_csv(inf["bank"], index=False)
    frac = run("inv_rate_frac", inf, RATE, "card_delinquency", **{"target.transform": "probit"})
    A, B = fc(pct), fc(frac)
    lev = [c for c in A.columns if c.endswith("_forecast") and c != "dlog_forecast" and "level" in c or c == "balance_forecast"]
    col = "balance_forecast" if "balance_forecast" in A else lev[0]
    B = B.assign(**{col: B[col] * 100})
    close(A, B, col, rtol=1e-5, what="rate in fractions vs percent")


def t_column_order(info):
    base = run("inv_order_base", info)
    inf, d = copy_info(info, "column_order")
    rng = np.random.default_rng(3)
    for k, f in inf["macro"].items():
        m = pd.read_csv(f)
        cols = list(m.columns[1:])
        perm = list(rng.permutation(cols)) if k == "Baseline" else None
        m = m[["date"] + (perm or cols)]
        m.to_csv(f, index=False)
    sh = run("inv_order_shuffled", inf)
    close(fc(base), fc(sh), "balance_forecast", rtol=1e-6, what="macro columns in another order")


def t_row_order(info):
    base = run("inv_order_base", info) if not os.path.exists(os.path.join(run_cases.OUT, "inv_order_base", "comparison")) \
        else os.path.join(run_cases.OUT, "inv_order_base")
    inf, d = copy_info(info, "row_order")
    b = pd.read_csv(inf["bank"])
    b.iloc[::-1].to_csv(inf["bank"], index=False)
    rv = run("inv_rows_reversed", inf)
    close(fc(base), fc(rv), "balance_forecast", rtol=1e-9, what="target rows reversed")


def t_date_shift(info):
    import yaml
    base = run("inv_shift_base", info)
    inf, d = copy_info(info, "date_shift")
    b = pd.read_csv(inf["bank"])
    b["Quarter End"] = [(p + 8).end_time.strftime("%Y-%m-%d") for p in pd.PeriodIndex(pd.to_datetime(b["Quarter End"]), freq="Q")]
    b.to_csv(inf["bank"], index=False)
    for k, f in inf["macro"].items():
        m = pd.read_csv(f)
        m["date"] = [str(p + 8) for p in pd.PeriodIndex(m["date"], freq="Q")]
        m.to_csv(f, index=False)
    c = run_cases.base_config(info, "x", BAL)
    sh = {f"sample.{k}": str(pd.Period(str(c["sample"][k]), freq="Q") + 8)
          for k in ("hist_end", "estimation_start", "backtest_start", "backtest_end") if c["sample"].get(k)}
    for k in ("first_origin", "last_origin"):
        if (c.get("oos") or {}).get(k):
            sh[f"oos.{k}"] = str(pd.Period(str(c["oos"][k]), freq="Q") + 8)
    if c["sample"].get("dummy_quarters"):
        sh["sample.dummy_quarters"] = [str(pd.Period(str(x), freq="Q") + 8) for x in c["sample"]["dummy_quarters"]]
    if (c.get("impact") or {}).get("episodes"):
        sh["impact.episodes"] = [{**e, **{k: str(pd.Period(str(e[k]), freq="Q") + 8) for k in ("start", "end") if e.get(k)}}
                                 for e in c["impact"]["episodes"]]
    moved = run("inv_shift_moved", inf, **sh)
    A, B = fc(base), fc(moved)
    B = B.assign(date=[str(pd.Period(x, freq="Q") - 8) for x in B["date"]])
    close(A, B, "balance_forecast", rtol=1e-6, what="every date 8 quarters later")


def t_bounds(info):
    inf, d = copy_info(info, "bounds")
    m = {k: pd.read_csv(f) for k, f in inf["macro"].items()}
    base = m["Baseline"]
    num = base.columns[1:]
    ext = m["Severe"].copy()
    ext[num] = base[num] + 4 * (m["Severe"][num] - base[num])        # four times the severe deviations
    p = os.path.join(d, "macro_extreme.csv")
    ext.to_csv(p, index=False)
    inf["macro"] = {**inf["macro"], "Extreme": p}
    bad = []
    for name, col, lit, over in (("inv_bounds_rate", RATE, "card_delinquency", {"target.transform": "probit"}),
                                 ("inv_bounds_logit", RATE, "card_delinquency", {"target.transform": "logit"}),
                                 ("inv_bounds_balance", BAL, "mortgage", {})):
        out = run(name, inf, col, lit, **over)
        F = fc(out)
        v = F["balance_forecast"].astype(float)
        if col == RATE and ((v < 0) | (v > 100)).any():
            bad.append(f"{name}: {int(((v < 0) | (v > 100)).sum())} rate forecasts outside 0-100%")
        ex = F[F["scenario"] == "Extreme"]
        if col == RATE and ((ex["balance_forecast"] > 50) | (ex["balance_forecast"] < 0.01)).any() and \
                not ex.loc[(ex["balance_forecast"] > 50) | (ex["balance_forecast"] < 0.01), "implausible"].all():
            bad.append(f"{name}: an absurd extreme path is not flagged implausible")
        if col == BAL and (v <= 0).any():
            bad.append(f"{name}: {int((v <= 0).sum())} balance forecasts <= 0")
        if "Extreme" not in set(F["scenario"]):
            bad.append(f"{name}: no forecasts for the extreme scenario")
        for f in glob.glob(os.path.join(out, "comparison", "*.csv")) + glob.glob(os.path.join(out, "recommendation", "*.csv")):
            t = pd.read_csv(f)
            x = t.select_dtypes("number")
            if len(x) and np.isinf(x.values).any():
                bad.append(f"{name}: infinite values in {os.path.basename(f)}")
        for f in ("6_scenario_forecasts.csv",):
            t = pd.read_csv(os.path.join(out, "comparison", f))
            if t.select_dtypes("number").isna().any().any():
                bad.append(f"{name}: empty values in {f}")
    assert not bad, "; ".join(bad)


TESTS = {"determinism": t_determinism, "units_balance": t_units_balance, "units_rate": t_units_rate,
         "column_order": t_column_order, "row_order": t_row_order, "date_shift": t_date_shift, "bounds": t_bounds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*")
    a = ap.parse_args()
    info = make_data.build(os.path.join(HERE, "data_invariants_base"))
    os.makedirs(run_cases.LOGS, exist_ok=True)
    bad = 0
    names = [n for n in TESTS if not a.only or n in a.only]
    for n in names:
        try:
            TESTS[n](info)
            print(f"{n:14s} ok", flush=True)
        except Exception as e:                                  # noqa: BLE001
            bad += 1
            print(f"{n:14s} FAIL  {type(e).__name__}: {str(e)[:500]}", flush=True)
    print(f"\n{len(names) - bad} of {len(names)} properties hold")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
