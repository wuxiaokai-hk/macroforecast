"""Random systems: 2-4 targets from the messy bank file, random forms, links, uses, ratios, VECM relations and
identities, with random late starts, gaps and missing last quarters.

    python tests/messy/fuzz_system.py [--n 6] [--seed 1] [--oos-every 3]

Each must finish, recommend a system model, give every target scenario paths that are finite (positive for a
balance, within 0-100% for a probit/logit rate), or stop with a plain message - never a raw traceback.
"""
import argparse
import concurrent.futures as cf
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import make_data  # noqa: E402
import run_cases  # noqa: E402

COLS = {"Residential Mortgage Balance": ("mortgage", "dlog"), "Deposit Balance": ("deposits", "dlog"),
        "CRE Loans": ("commercial_loans", "dlog"), "HELOC Balance": ("heloc", "dlog"),
        "Card Delinquency Rate (%)": ("card_delinquency", "probit"), "Card Charge-offs": ("card_chargeoffs", "diff"),
        "NIM (%)": ("deposit_rate", "diff")}
BAL = ["Residential Mortgage Balance", "Deposit Balance", "CRE Loans", "HELOC Balance"]


def case(i, seed, info, oos):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 5))
    cols = [str(c) for c in rng.choice(list(COLS), k, replace=False)]
    notes = [f"{k} targets"]
    b = pd.read_csv(info["bank"])
    n = len(b)
    for c in cols:
        if rng.random() < 0.3:
            m = int(rng.integers(4, 30))
            b.loc[:m - 1, c] = np.nan
            notes.append(f"{c[:10]} late {m}")
        if rng.random() < 0.25:
            b.loc[n - 1, c] = np.nan
            notes.append(f"{c[:10]} last missing")
        if rng.random() < 0.25:
            b.loc[int(rng.integers(30, n - 5)), c] = np.nan
            notes.append(f"{c[:10]} gap")
    d = os.path.join(HERE, "data_fuzz", f"system_{i}")
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, "bank.csv")
    b.to_csv(f, index=False)
    targets = []
    for j, c in enumerate(cols):
        mt, form = COLS[c]
        t = {"name": f"t{j}_{mt}"[:24], "column": c, "transform": form, "master_target": mt}
        if j and rng.random() < 0.5:
            u = targets[int(rng.integers(0, j))]["name"]
            t["uses"] = [{"target": u, "sign": [-1, 0, 1][int(rng.integers(0, 3))]}]
            notes.append(f"{t['name']} uses {u}")
        targets.append(t)
    links = ["config", "auto", "both"][int(rng.integers(0, 3))]
    notes.append(f"links {links}")
    bal = [t["name"] for t in targets if t["column"] in BAL]
    s = {"data": f, "date_column": "Quarter End", "master": info["master"], "presets": "fast", "links": links,
         "hyperparameters": {"approaches": [["screen_first"], ["en_first"], ["screen_first", "en_first"]][int(rng.integers(0, 3))],
                             "docs.enabled": False, "sample.horizon": [4, 8][int(rng.integers(0, 2))]},
         "oos": bool(oos), "target_oos": False, "targets": targets}
    if len(bal) >= 2 and rng.random() < 0.6:
        s["ratios"] = [{"name": "ratio_a", "numerator": [bal[0]], "denominator": [bal[1]]}]
        notes.append("ratio")
    if len(bal) >= 2 and rng.random() < 0.5:
        s["vecm"] = {"enabled": True, "relations": [{"name": "rel_a", "numerator": [bal[0]], "denominator": [bal[1]]}]}
        notes.append("VECM relation")
    if len(bal) >= 2 and rng.random() < 0.4:
        s["identities"] = [{"name": "total_ab", "sum": bal[:2]}]
        notes.append("identity")
    if oos:
        notes.append("OOS")
    cfg = {"run_name": f"fuzzsys_{i}", "output_dir": run_cases.OUT, "system": s}
    return cfg, notes, {t["name"]: t["transform"] for t in targets}


def run_one(i, cfg, notes, forms):
    p = run_cases.write(cfg["run_name"], cfg)
    args = [sys.executable, os.path.join(ROOT, "run_system.py"), "--config", p] + ([] if cfg["system"]["oos"] else ["--no-oos"])
    r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3000)
    log = r.stdout + r.stderr
    open(os.path.join(run_cases.LOGS, f"{cfg['run_name']}.log"), "w", encoding="utf-8").write(log)
    bad = []
    if "Traceback (most recent call last)" in log:
        bad.append("raw traceback")
    skipped = [ln.strip()[10:90] for ln in log.splitlines() if ln.strip().startswith("SKIPPED - ")]
    if r.returncode:
        if "RUN STOPPED" not in log:
            bad.append(f"exit {r.returncode} without a plain message")
        out = "stopped"
    else:
        out = "finished"
        sd = os.path.join(run_cases.OUT, cfg["run_name"], "system")
        if not os.path.exists(os.path.join(sd, "1b_system_recommendation.csv")):
            bad.append("no system recommendation")
        pp = os.path.join(sd, "4_scenario_paths.csv")
        if not os.path.exists(pp):
            bad.append("no scenario paths")
        else:
            P = pd.read_csv(pp)
            for t, form in forms.items():
                v = P.loc[(P["target"] == t) & (P["method"] == "Chain"), "level"]
                if v.empty:
                    bad.append(f"no Chain paths for {t}")
                elif not np.isfinite(v).all():
                    bad.append(f"{t}: non-finite paths")
                elif form == "dlog" and (v <= 0).any():
                    bad.append(f"{t}: balance path <= 0")
                elif form == "probit" and ((v < 0) | (v > 100)).any():
                    bad.append(f"{t}: rate outside 0-100")
    msg = next((ln.strip() for ln in log.splitlines() if "What happened" in ln), "")
    return {"case": cfg["run_name"], "ok": not bad, "outcome": out, "notes": "; ".join(notes)[:160],
            "problems": "; ".join(bad), "skipped": " | ".join(skipped)[:200], "stop": msg[:150]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--oos-every", type=int, default=3)
    a = ap.parse_args()
    info = make_data.build(os.path.join(HERE, "data_fuzz_sys_base"))
    os.makedirs(run_cases.LOGS, exist_ok=True)
    jobs = [(i, *case(i, 5000 + i, info, oos=(a.oos_every and (i - a.seed) % a.oos_every == a.oos_every - 1)))
            for i in range(a.seed, a.seed + a.n)]
    rows = []
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        for f in cf.as_completed([ex.submit(run_one, *j) for j in jobs]):
            r = f.result()
            rows.append(r)
            print(f"{r['case']:12s} {'ok ' if r['ok'] else 'FAIL'} {r['outcome']:8s} {r['notes'][:110]:110s} "
                  f"{r['problems'][:120]} {r['stop']}\n{'':22s}skipped: {r['skipped'] or '-'}", flush=True)
    t = pd.DataFrame(rows)
    print(f"\n{int(t['ok'].sum())} of {len(t)} systems passed")
    sys.exit(0 if t["ok"].all() else 1)


if __name__ == "__main__":
    main()
