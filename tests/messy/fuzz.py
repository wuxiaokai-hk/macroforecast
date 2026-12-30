"""Random robustness test: many runs, each with a random mix of messy data, settings and master-file problems.

    python tests/messy/fuzz.py                       # 40 data/settings cases + the master cases
    python tests/messy/fuzz.py --n 10 --seed 100     # other random cases
    python tests/messy/fuzz.py --case 17             # repeat one case (its seed)

Every case must either finish with finite forecasts (positive for a balance, within 0-100% for a probit/logit
rate) or stop with a plain message (RUN STOPPED or the pre-run check's errors) - never a raw traceback. What each
case did is in tests/messy/logs/fuzz_<case>.log and the summary table at the end.
"""
import argparse
import concurrent.futures as cf
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import make_data  # noqa: E402
import run_cases  # noqa: E402

FOLDER = os.path.join(HERE, "data_fuzz")
TARGETS = {  # column: (kind, transforms worth trying)
    "Residential Mortgage Balance": ("balance", ["auto", "dlog"]),
    "Deposit Balance": ("balance", ["auto", "dlog"]),
    "CRE Loans": ("balance", ["auto", "dlog", "diff"]),
    "Card Charge-offs": ("flow", ["auto", "diff"]),
    "HELOC Balance": ("balance", ["auto", "dlog"]),
    "Card Delinquency Rate (%)": ("rate", ["auto", "diff", "probit", "logit"]),
    "Card Loss Rate": ("rate", ["auto", "diff", "probit", "logit"]),
    "NIM (%)": ("rate", ["auto", "diff", "probit"]),
}
DCOL = "Quarter End"


def mutate_bank(b, col, rng, notes):
    """The bank file with a random mix of problems (in place on a copy)."""
    b = b.copy()
    n = len(b)
    if rng.random() < 0.4:
        k = int(rng.integers(1, 6))
        idx = rng.choice(np.arange(8, n - 2), k, replace=False)
        b.loc[idx, col] = np.nan
        notes.append(f"{k} gaps")
    if rng.random() < 0.35:
        k = int(rng.integers(4, 48))
        b.loc[:k - 1, col] = np.nan
        notes.append(f"starts {k} quarters late")
    if rng.random() < 0.25:
        k = int(rng.integers(1, 3))
        b.loc[n - k:, col] = np.nan
        notes.append(f"last {k} quarter(s) missing")
    if rng.random() < 0.2 and TARGETS[col][0] == "balance":
        b[col] = b[col] * 1000
        notes.append("x1000 units")
    if rng.random() < 0.2:
        i = int(rng.integers(20, n - 5))
        b.loc[i, col] = b.loc[i, col] * (3 if TARGETS[col][0] != "rate" else 1.8)
        notes.append("one outlier")
    if rng.random() < 0.15 and TARGETS[col][0] == "balance":
        b.loc[rng.choice(np.arange(10, n - 4), 3, replace=False), col] = 0.0
        notes.append("3 zeros in a balance")
    if rng.random() < 0.2:
        b = pd.concat([b, b.iloc[[int(rng.integers(0, n))]]], ignore_index=True).sample(frac=1, random_state=int(rng.integers(1e6)))
        notes.append("duplicate + shuffled")
    if rng.random() < 0.2:
        q = pd.PeriodIndex(pd.to_datetime(b[DCOL]), freq="Q")
        b[DCOL] = [f"Q{p.quarter} {p.year}" for p in q]
        notes.append("Q1 2020 dates")
    if rng.random() < 0.2:
        b[col] = b[col].map(lambda v: "" if pd.isna(v) else f"{v:,.4f}")
        notes.append("numbers as text")
    return b


def mutate_macro(files, rng, notes, folder):
    """Copies of the scenario files with random late starts, gaps and dropped series (the same in every file)."""
    first = pd.read_csv(next(iter(files.values())))
    cols = [c for c in first.columns if c != "date"]
    late = list(rng.choice(cols, int(rng.integers(0, 40)), replace=False))
    gone = list(rng.choice(cols, int(rng.integers(0, 30)), replace=False))
    gaps = list(rng.choice(cols, int(rng.integers(0, 10)), replace=False))
    if late or gone or gaps:
        notes.append(f"macro: {len(late)} late, {len(gone)} dropped, {len(gaps)} gappy")
    out = {}
    for sc, f in files.items():
        d = pd.read_csv(f)
        q = pd.PeriodIndex(d["date"], freq="Q")
        for c in late:
            d.loc[q < pd.Period("2012Q1", "Q"), c] = np.nan
        for c in gaps:
            d.loc[(q >= pd.Period("2016Q1", "Q")) & (q <= pd.Period("2016Q2", "Q")), c] = np.nan
        d = d.drop(columns=[c for c in gone if c in d.columns])
        p = os.path.join(folder, f"macro_{sc}.csv")
        d.to_csv(p, index=False)
        out[sc] = p
    return out


def mutate_settings(cfg, col, rng, notes):
    kind, forms = TARGETS[col]
    t = str(rng.choice(forms))
    cfg["target"]["transform"] = t
    notes.append(f"transform {t}")
    h = int(rng.choice([4, 6, 8, 12]))
    cfg["sample"]["horizon"] = h
    cfg["sample"]["report_horizons"] = sorted({min(4, h), h})
    cfg["approaches"] = [["screen_first"], ["en_first"], ["screen_first", "en_first"]][int(rng.integers(0, 3))]
    cfg["features"]["max_lag"] = int(rng.integers(1, 5))
    cfg["final_model"]["max_vars"] = int(rng.integers(1, 5))
    if rng.random() < 0.3:
        cfg["features"]["form_rule"] = "by_type"
    if rng.random() < 0.3:
        cfg["final_model"]["t_min"] = float(rng.choice([1.0, 1.645, 2.58]))
    if rng.random() < 0.25:
        cfg["financial"] = {"columns": [c for c in ("NIM (%)", "Branch Count") if c != col]}
        notes.append("financial vars")
    if rng.random() < 0.2:                             # the medium preset's extra families
        cfg["models"]["machine_learning"] = ["ridge", "random_forest"]
        cfg["models"]["statistical"] = ["arimax", "theta"]
        notes.append("ML + statistical")
    notes.append(f"h={h}, {'+'.join(cfg['approaches'])}, lag {cfg['features']['max_lag']}, "
                 f"vars {cfg['final_model']['max_vars']}")
    return cfg


def data_case(i, seed, info):
    rng = np.random.default_rng(seed)
    notes = []
    col = str(rng.choice(list(TARGETS)))
    notes.append(col)
    d = os.path.join(FOLDER, f"case_{i}")
    os.makedirs(d, exist_ok=True)
    bank = mutate_bank(pd.read_csv(info["bank"]), col, rng, notes)
    fmt = rng.choice(["csv", "csv", "xlsx", "semicolon"])
    if fmt == "xlsx":
        bf = os.path.join(d, "bank.xlsx")
        bank.to_excel(bf, index=False)
    elif fmt == "semicolon":
        bf = os.path.join(d, "bank.csv")
        bank.to_csv(bf, index=False, sep=";", decimal=",")
    else:
        bf = os.path.join(d, "bank.csv")
        bank.to_csv(bf, index=False)
    notes.append(fmt)
    macro = mutate_macro(info["macro"], rng, notes, d)
    cfg = run_cases.base_config({**info, "bank": bf, "macro": macro}, f"fuzz_{i}", col, False)
    if col == "NIM (%)":
        cfg["literature"]["target"] = "deposit_rate"
    cfg = mutate_settings(cfg, col, rng, notes)
    return cfg, notes, TARGETS[col][0]


def master_case(i, info):
    """A broken master file (one problem per case). Returns (cfg, notes, expected: 'finish' | 'stop')."""
    import openpyxl  # noqa: F401
    d = os.path.join(FOLDER, f"master_{i}")
    os.makedirs(d, exist_ok=True)
    x = pd.read_excel(info["master"], sheet_name=None)
    kinds = ["no_target_names", "no_macro_names", "blank_your_names", "target_unknown", "duplicate_target_rows",
             "no_concepts", "no_models", "empty_metadata_signs", "extra_spaces_in_names", "not_a_master"]
    k = kinds[i % len(kinds)]
    expect = "finish"
    if k == "no_target_names":
        x.pop("target_names")
    elif k == "no_macro_names":
        x.pop("macro_names")
        expect = "either"                                  # provider names cannot be matched: few or no drivers
    elif k == "blank_your_names":
        x["macro_names"]["your_name"] = np.nan
        expect = "either"
    elif k == "target_unknown":
        expect = "stop"
    elif k == "duplicate_target_rows":
        x["target_names"] = pd.concat([x["target_names"], x["target_names"].head(3)], ignore_index=True)
    elif k == "no_concepts":
        x["concepts"] = x["concepts"].iloc[0:0]
    elif k == "no_models":
        x["models"] = x["models"].iloc[0:0]
    elif k == "empty_metadata_signs":
        if "metadata" in x and "expected_sign" in x["metadata"]:
            x["metadata"]["expected_sign"] = np.nan
        expect = "either"
    elif k == "extra_spaces_in_names":
        x["target_names"]["your_name"] = x["target_names"]["your_name"].map(lambda v: f"  {v} " if isinstance(v, str) else v)
    p = os.path.join(d, "master.xlsx")
    if k == "not_a_master":
        pd.DataFrame({"a": [1, 2]}).to_excel(p, index=False)
        expect = "stop"
    else:
        with pd.ExcelWriter(p, engine="openpyxl") as w:
            for name, df in x.items():
                df.to_excel(w, sheet_name=name, index=False)
    cfg = run_cases.base_config({**info, "master": p}, f"fuzzm_{i}", "Residential Mortgage Balance", False)
    if k == "target_unknown":
        cfg["literature"]["target"] = "no_such_target"
    if k == "no_target_names":
        cfg["literature"]["target"] = "mortgage"
    return cfg, [f"master: {k}"], expect


def check(log, code, out_dir, kind, transform):
    """(outcome, problems): outcome finished | stopped."""
    bad = []
    if "Traceback (most recent call last)" in log:
        bad.append("raw traceback: " + next((ln for ln in reversed(log.splitlines()) if ln and not ln.startswith(" ")), "")[:160])
    if code:
        if "RUN STOPPED" not in log and "error(s)," not in log:
            bad.append(f"exit {code} without a plain message")
        return "stopped", bad
    f = os.path.join(out_dir, "comparison", "6_scenario_forecasts.csv")
    if not os.path.exists(f):
        return "finished", bad + ["no scenario forecasts"]
    S = pd.read_csv(f)
    v = pd.to_numeric(S.get("balance_forecast"), errors="coerce")
    if v is None or v.isna().all():
        bad.append("forecasts empty")
    else:
        rec = os.path.join(out_dir, "recommendation", "recommended.json")
        best = None
        if os.path.exists(rec):
            import json
            best = json.load(open(rec)).get("model")
        vb = v[S["model"] == best] if best is not None and (S["model"] == best).any() else v
        if not np.isfinite(vb.dropna()).all():
            bad.append("non-finite forecasts")
        if transform in ("probit", "logit") and ((vb < 0) | (vb > 100)).any():
            bad.append("rate forecast outside 0-100")
        if transform == "dlog" and (vb <= 0).any():
            bad.append("balance forecast <= 0")
    return "finished", bad


def run_one(i, cfg, notes, expect, kind):
    p = run_cases.write(cfg["run_name"], cfg)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "run_pipeline.py"), "--config", p], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    log = r.stdout + r.stderr
    open(os.path.join(run_cases.LOGS, f"{cfg['run_name']}.log"), "w", encoding="utf-8").write(log)
    used_t = next((ln.split("modelled as")[-1].strip()[:20] for ln in log.splitlines() if "modelled as" in ln), "")
    tr = cfg["target"]["transform"]
    outcome, bad = check(log, r.returncode, os.path.join(run_cases.OUT, cfg["run_name"]), kind, tr)
    if expect == "stop" and outcome != "stopped":
        bad.append("expected a plain stop")
    if expect == "finish" and outcome != "finished":
        bad.append("expected to finish")
    msg = next((ln.strip() for ln in log.splitlines() if "What happened" in ln or ln.strip().startswith("ERROR")), "")
    return {"case": cfg["run_name"], "ok": not bad, "outcome": outcome, "notes": "; ".join(notes)[:150],
            "problems": "; ".join(bad), "stop_reason": msg[:160] if outcome == "stopped" else ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--case", type=int, default=None)
    ap.add_argument("--no-master", action="store_true")
    a = ap.parse_args()
    info = make_data.build(FOLDER + "_base")
    jobs = []
    ids = [a.case] if a.case is not None else range(a.seed, a.seed + a.n)
    for i in ids:
        cfg, notes, kind = data_case(i, 1000 + i, info)
        jobs.append((i, cfg, notes, "either", kind))
    if not a.no_master and a.case is None:
        for i in range(10):
            cfg, notes, expect = master_case(i, info)
            jobs.append((f"m{i}", cfg, notes, expect, "balance"))
    os.makedirs(run_cases.LOGS, exist_ok=True)
    rows = []
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        for f in cf.as_completed([ex.submit(run_one, *j) for j in jobs]):
            r = f.result()
            rows.append(r)
            print(f"{r['case']:10s} {'ok ' if r['ok'] else 'FAIL'} {r['outcome']:8s} {r['notes'][:90]:90s} "
                  f"{r['problems'][:120]} {r['stop_reason'][:110]}", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(run_cases.LOGS, "fuzz_summary.csv"), index=False)
    print(f"\n{int(t['ok'].sum())} of {len(t)} passed; {int((t['outcome'] == 'stopped').sum())} stopped with a "
          "plain message")
    sys.exit(0 if t["ok"].all() else 1)


if __name__ == "__main__":
    main()
