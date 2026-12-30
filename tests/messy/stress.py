"""Stress test: the bank file broken in the ways real files are, one way per case.

    python tests/messy/stress.py              # every variant (fast preset, about a minute each)
    python tests/messy/stress.py text_numbers footnotes

A case passes when the run either finishes, or stops with the plain 'RUN STOPPED' message or the pre-run check's
list of errors - never with a raw Python traceback. Cases marked 'must finish' must also finish (the data is
messy but usable). Logs: tests/messy/logs/stress_<case>.log.
"""
import argparse
import os
import shutil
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

COL = "Residential Mortgage Balance"
DCOL = "Quarter End"


def _fmt_money(v):
    return "" if pd.isna(v) else f"{v:,.0f}"


def variants(bank):
    """name -> (function(DataFrame) -> (DataFrame, extension, extra config), must finish)."""
    b = bank

    def text_numbers(d):                     # numbers saved as text with thousands separators, n/a, a dash
        d = d.copy()
        d[COL] = d[COL].map(_fmt_money).astype(object)
        d.loc[5, COL], d.loc[9, COL] = "n/a", "-"
        d["Deposit Balance"] = d["Deposit Balance"].map(lambda v: "" if pd.isna(v) else f"${v:,.1f}")
        return d, ".csv", {}

    def percent_strings(d):                  # a rate saved as '1.23%'
        d = d.copy()
        d["Card Delinquency Rate (%)"] = d["Card Delinquency Rate (%)"].map(lambda v: "" if pd.isna(v) else f"{v}%")
        return d, ".csv", {"target_column": "Card Delinquency Rate (%)", "target": {"transform": "probit"}}

    def accounting_negatives(d):             # (120) for -120 in a column that can be negative
        d = d.copy()
        g = d["NIM (%)"].diff().fillna(0)
        d["NIM change"] = g.map(lambda v: f"({abs(v):.3f})" if v < 0 else f"{v:.3f}")
        return d, ".csv", {"target_column": "NIM change", "target": {"transform": "diff"}}

    def footnotes(d):                        # notes under the data and a blank row
        d = d.copy()
        extra = pd.DataFrame({DCOL: ["", "Source: internal ledger", "Note: 2003 restated"]})
        return pd.concat([d, extra], ignore_index=True), ".csv", {}

    def quarter_labels(d):                   # 'Q1 2020' style dates
        d = d.copy()
        q = pd.PeriodIndex(pd.to_datetime(d[DCOL]), freq="Q")
        d[DCOL] = [f"Q{p.quarter} {p.year}" for p in q]
        return d, ".csv", {}

    def day_first_dates(d):                  # 31/03/2020
        d = d.copy()
        d[DCOL] = pd.to_datetime(d[DCOL]).dt.strftime("%d/%m/%Y")
        return d, ".csv", {}

    def unsorted_and_duplicated(d):          # rows out of order, one quarter twice
        d = pd.concat([d, d.iloc[[20]]], ignore_index=True).sample(frac=1, random_state=3)
        return d, ".csv", {}

    def monthly_rows(d):                     # monthly data but the config says quarterly
        q = pd.PeriodIndex(pd.to_datetime(d[DCOL]), freq="Q")
        rows = []
        for p, v in zip(q, d[COL]):
            for k, mth in enumerate((p.asfreq("M", "s"), p.asfreq("M", "s") + 1, p.asfreq("M", "e"))):
                rows.append({DCOL: mth.end_time.strftime("%Y-%m-%d"), COL: v * (0.995 + 0.0025 * k)})
        return pd.DataFrame(rows), ".csv", {}

    def semicolon_decimal_comma(d):          # European CSV
        return d, ".csv;", {}

    def windows_encoding(d):                 # saved by Excel on Windows, accented column name
        d = d.rename(columns={COL: "Prêts hypothécaires résidentiels"})
        return d, ".csv-cp1252", {"target_column": "Prêts hypothécaires résidentiels"}

    def excel_file(d):                       # .xlsx with real dates
        d = d.copy()
        d[DCOL] = pd.to_datetime(d[DCOL])
        return d, ".xlsx", {}

    def column_spaces(d):                    # trailing spaces and different capitals in names
        d = d.rename(columns={COL: COL.lower() + "  ", DCOL: " Quarter End "})
        return d, ".csv", {}

    def short_history(d):                    # only 5 years
        return d.tail(20).reset_index(drop=True), ".csv", {}

    def very_short_history(d):               # 8 quarters: too short - must stop politely
        return d.tail(8).reset_index(drop=True), ".csv", {}

    def constant_target(d):                  # no change at all - must stop politely or finish
        d = d.copy()
        d[COL] = 1000.0
        return d, ".csv", {}

    def mostly_missing(d):                   # 70% of the target missing
        d = d.copy()
        rng = np.random.default_rng(4)
        d.loc[rng.random(len(d)) < 0.7, COL] = np.nan
        return d, ".csv", {}

    def negative_in_balance(d):              # a data error: one negative balance
        d = d.copy()
        d.loc[40, COL] = -d.loc[40, COL]
        return d, ".csv", {}

    def wrong_date_column(d):                # the date column holds text - must stop politely
        d = d.copy()
        d[DCOL] = "see sheet 2"
        return d, ".csv", {}

    return {"text_numbers": (text_numbers, True), "percent_strings": (percent_strings, True),
            "accounting_negatives": (accounting_negatives, True), "footnotes": (footnotes, True),
            "quarter_labels": (quarter_labels, True), "day_first_dates": (day_first_dates, True),
            "unsorted_and_duplicated": (unsorted_and_duplicated, True), "monthly_rows": (monthly_rows, True),
            "semicolon_decimal_comma": (semicolon_decimal_comma, True), "windows_encoding": (windows_encoding, True),
            "excel_file": (excel_file, True), "column_spaces": (column_spaces, True),
            "short_history": (short_history, False), "very_short_history": (very_short_history, False),
            "constant_target": (constant_target, False), "mostly_missing": (mostly_missing, False),
            "negative_in_balance": (negative_in_balance, True), "wrong_date_column": (wrong_date_column, False)}


VALUE_CHECK = {"text_numbers": COL, "percent_strings": "Card Delinquency Rate (%)", "footnotes": COL,
               "quarter_labels": COL, "day_first_dates": COL, "unsorted_and_duplicated": COL,
               "semicolon_decimal_comma": COL, "windows_encoding": COL, "excel_file": COL, "column_spaces": COL}


def value_mismatch(cfg_path, bank, col):
    """'' when the target the run reads equals the original column on every quarter, else what differs."""
    sys.path.insert(0, ROOT)
    from src.utils.config import load_config
    from src.utils.io import load_bank
    c = load_config(cfg_path)
    got = load_bank(c)
    q = pd.PeriodIndex(pd.to_datetime(bank[DCOL]), freq="Q")
    want = pd.Series(bank[col].values, index=q).dropna()
    want = want[want.index.isin(got.index)]
    filled = pd.PeriodIndex(got.attrs.get("filled_quarters") or [], freq="Q")   # gaps the run interpolates
    want = want[~want.index.isin(filled)]
    if len(want) < 0.9 * len(got):
        return f"{len(got)} quarters read, {len(want)} expected"
    d = (got.reindex(want.index) - want).abs() / want.abs().clip(lower=1e-9)
    return "" if d.max() < 1e-6 else f"max relative difference {d.max():.3g} at {d.idxmax()}"


def write(d, ext, path):
    if ext == ".xlsx":
        p = path + ".xlsx"
        d.to_excel(p, index=False)
    elif ext == ".csv;":
        p = path + ".csv"
        d.to_csv(p, index=False, sep=";", decimal=",")
    elif ext == ".csv-cp1252":
        p = path + ".csv"
        d.to_csv(p, index=False, encoding="cp1252")
    else:
        p = path + ".csv"
        d.to_csv(p, index=False)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*")
    a = ap.parse_args()
    info = make_data.build()
    bank = pd.read_csv(info["bank"])
    sd = os.path.join(HERE, "data", "stress")
    os.makedirs(sd, exist_ok=True)
    os.makedirs(run_cases.LOGS, exist_ok=True)
    rows = []
    for name, (fn, must_finish) in variants(bank).items():
        if a.only and name not in a.only:
            continue
        d, ext, extra = fn(bank)
        f = write(d, ext, os.path.join(sd, name))
        col = extra.pop("target_column", COL)
        over = {"data": {"bank": {"file": f, "date_column": DCOL if name != "column_spaces" else " Quarter End ",
                                  "sheet": None}}, **extra}
        cfg = run_cases.base_config({**info, "bank": f}, f"stress_{name}", col, False, **over)
        cfg["data"]["bank"]["target_column"] = col if name != "column_spaces" else COL.lower() + "  "
        if name in ("accounting_negatives",):
            cfg["literature"]["target"] = "deposit_rate"
        if name in ("windows_encoding",):                 # a name the master cannot know: say which target
            cfg["literature"]["target"] = "mortgage"
        if name in ("percent_strings",):
            cfg["literature"]["target"] = "card_delinquency"
        p = run_cases.write(f"stress_{name}", cfg)
        r = subprocess.run([sys.executable, os.path.join(ROOT, "run_pipeline.py"), "--config", p], cwd=ROOT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        log = r.stdout + r.stderr
        open(os.path.join(run_cases.LOGS, f"stress_{name}.log"), "w", encoding="utf-8").write(log)
        plain = "RUN STOPPED" in log or "error(s)," in log
        raw = "Traceback (most recent call last)" in log
        finished = r.returncode == 0
        ok = (finished or plain) and not raw and (finished or not must_finish)
        why = ""
        if not ok:
            why = "raw traceback" if raw else "did not finish" if must_finish else "no plain message"
        msg = next((ln.strip() for ln in log.splitlines() if "What happened" in ln or ln.strip().startswith("ERROR")),
                   "")
        if ok and finished and name in VALUE_CHECK:     # the run read the same numbers as the original file
            bad_v = value_mismatch(p, bank, VALUE_CHECK[name])
            if bad_v:
                ok, why = False, f"values read wrongly: {bad_v}"
        rows.append({"case": name, "ok": ok, "finished": finished, "why": why, "message": msg[:160]})
        print(f"{name:26s} {'ok ' if ok else 'FAIL'} {'finished' if finished else 'stopped '} {why} {msg[:140]}",
              flush=True)
    t = pd.DataFrame(rows)
    sys.exit(0 if t["ok"].all() else 1)


if __name__ == "__main__":
    main()
