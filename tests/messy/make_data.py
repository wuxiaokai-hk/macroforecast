"""Build a "messy user" data set: what a real bank analyst brings, not the tidy example files.

    python tests/messy/make_data.py [folder]        (default tests/messy/data)

What is messy, on purpose:

Literature master (copy of config/literature_master_example.xlsx)
  - target_names: some targets matched by your_name ("Residential Mortgage Balance" -> mortgage, "CRE Loans" ->
    commercial_loans), one left blank so it must be guessed from the column ("Deposit Balance" -> deposits), and
    two targets the user ADDED: "Card Charge-offs" (like personal_loans, diff) and "HELOC Balance" (no 'like').
  - macro_names: about 70% of series renamed to the provider's spelling (your_name filled), about 20% kept under
    the master's code, about 10% not in the data at all; two your_name entries point to columns that do not exist.
  - three macro series the user ADDED at the bottom (source empty): oil price, consumer confidence, and a bank
    survey that is not in the data.
  - a concept and a model row the user added for mortgage, naming a series by the user's own name.

Macro scenario files (four scenarios, provider names)
  - some series start in 2010, a few have gaps in the middle, two are empty, two miss the last history quarter,
    plus provider columns the master does not know.

Bank file (dates as quarter-end dates, column "Quarter End")
  - Residential Mortgage Balance in $000 with a 2-quarter gap; Deposit Balance starting 2006; CRE Loans missing
    the last quarter; Card Charge-offs about 40% zeros with leading zeros; HELOC Balance zero until 2008;
    two other financial columns (Branch Count, NIM (%)).

Panel file: three banks, one starting in 2009, one with leading zeros and a gap.
"""
import os
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCEN = {"Baseline": "scenario_baseline.csv", "Upside": "scenario_upside.csv",
        "Downside": "scenario_downside.csv", "Severe": "scenario_severe.csv"}
HIST_END = pd.Period("2025Q4", "Q")

TARGETS = {"mortgage": "Residential Mortgage Balance", "deposits": "", "commercial_loans": "CRE Loans",
           "personal_loans": ""}
ADDED_TARGETS = [
    {"target": "card_chargeoffs", "your_name": "Card Charge-offs", "form": "diff", "units": "$ millions",
     "label": "Card charge-offs", "like": "personal_loans"},
    {"target": "heloc", "your_name": "HELOC Balance", "form": "dlog", "units": "$ millions",
     "label": "HELOC balance", "like": ""},
    {"target": "card_delinquency", "your_name": "Card Delinquency Rate (%)", "form": "probit", "units": "%",
     "label": "Card 90+ day delinquency rate", "like": "personal_loans"},
    {"target": "card_loss_rate", "your_name": "Card Loss Rate", "form": "logit", "units": "fraction",
     "label": "Card net loss rate", "like": "personal_loans"},
]
ADDED_MACRO = [
    {"code": "", "your_name": "WTI Oil Price (US$/bbl)", "description": "WTI crude oil price (US$ per barrel)",
     "geography": "US", "theme": "Energy", "transform": "dlog", "expected_sign": 0,
     "signs_by_target": "commercial_loans:+1; card_chargeoffs:-1"},
    {"code": "", "your_name": "Consumer Confidence Index", "description": "Consumer confidence index, Canada",
     "geography": "Canada", "theme": "Sentiment", "transform": "dlog", "expected_sign": 1,
     "signs_by_target": "card_chargeoffs:-1"},
    {"code": "", "your_name": "BoC Senior Loan Officer Survey", "description": "Lending conditions balance",
     "geography": "Canada", "theme": "Credit", "transform": "diff", "expected_sign": 1, "signs_by_target": ""},
]


def provider_name(desc, code):
    """How a data provider might spell a series: its description, made unique with the region."""
    reg = code.split(".")[-1] if "." in code else ""
    return f"{desc} [{reg}]" if reg else desc


def make_master(src, dst, rng):
    """Copy the example master and fill it in the way a user would. Returns {master code: name in the data}."""
    x = pd.read_excel(src, sheet_name=None)
    tn = x["target_names"].copy()
    tn["your_name"] = tn["your_name"].astype(object)
    for i, r in tn.iterrows():
        if r["target"] in TARGETS:
            tn.at[i, "your_name"] = TARGETS[r["target"]] or np.nan
    add = pd.DataFrame([{**a, "literature": "", "notes": "added by the user", "source": ""} for a in ADDED_TARGETS])
    x["target_names"] = pd.concat([tn, add], ignore_index=True)

    mn = x["macro_names"].copy()
    mn["your_name"] = mn["your_name"].astype(object)
    u = rng.random(len(mn))
    in_data = {}
    for i, r in mn.iterrows():
        if pd.isna(r["description"]):                    # built by a formula (spreads, real rates): not data
            continue
        if u[i] < 0.70:                                  # renamed by the provider: your_name filled
            nm = provider_name(r["description"], r["code"])
            mn.at[i, "your_name"] = nm
            in_data[r["code"]] = nm
        elif u[i] < 0.90:                                # the provider uses the master's code
            in_data[r["code"]] = r["code"]
        # else: not in the data at all (blank your_name)
    typo = mn.index[u >= 0.90][:2]                       # your_name filled, but no such column in the data
    for i in typo:
        mn.at[i, "your_name"] = mn.at[i, "description"] + " (old vintage)"
    add = pd.DataFrame([{**a, "source": ""} for a in ADDED_MACRO])
    x["macro_names"] = pd.concat([mn, add], ignore_index=True)

    c = x["concepts"]
    row = {k: np.nan for k in c.columns}
    row.update({"target": "mortgage", "concept_id": "consumer_confidence", "concept": "Consumer confidence",
                "channel": "Expectations", "expected_sign": 1, "why": "Confident households buy homes",
                "transform": "dlog", "core": "no", "include": "yes", "series_name": "Consumer Confidence Index",
                "notes": "added by the user"})
    x["concepts"] = pd.concat([c, pd.DataFrame([row])], ignore_index=True)
    m = x["models"]
    first = m[m["target"] == "mortgage"]["model"].iloc[0]
    row = {"target": "mortgage", "model": first, "source": "user", "variable": "consumer_confidence",
           "transform": "dlog", "lag": 1, "expected_sign": 1, "core": "no"}
    x["models"] = pd.concat([m, pd.DataFrame([row])], ignore_index=True)
    with pd.ExcelWriter(dst, engine="openpyxl") as w:
        for name, df in x.items():
            df.to_excel(w, sheet_name=name, index=False)
    return in_data


def make_macro(folder, in_data, rng):
    """Scenario files under the provider's names, with ragged starts, gaps and empty series."""
    codes = sorted(in_data)
    late = set(rng.choice(codes, 15, replace=False))
    rest = [c for c in codes if c not in late]
    gaps = set(rng.choice(rest, 5, replace=False))
    rest = [c for c in rest if c not in gaps]
    empty = set(rng.choice(rest, 2, replace=False))
    rest = [c for c in rest if c not in empty]
    lagged = set(rng.choice(rest, 2, replace=False))
    files = {}
    for scen, f in SCEN.items():
        d = pd.read_csv(os.path.join(ROOT, "data", f))
        q = pd.PeriodIndex(d["date"], freq="Q")
        cols = {"date": d["date"]}
        for c in codes:
            if c not in d:
                continue
            v = d[c].astype(float).copy()
            if c in late:
                v[q < pd.Period("2010Q1", "Q")] = np.nan
            if c in gaps:
                v[(q >= pd.Period("2015Q2", "Q")) & (q <= pd.Period("2015Q3", "Q"))] = np.nan
            if c in empty:
                v[:] = np.nan
            if c in lagged:
                v[q == HIST_END] = np.nan
            cols[in_data[c]] = v
        out = pd.DataFrame(cols)
        t = np.arange(len(d))
        noise = np.random.default_rng(7).normal(0, 1, len(d))
        out["WTI Oil Price (US$/bbl)"] = 60 * np.exp(0.004 * t + 0.08 * np.cumsum(noise) / 3)
        out["Consumer Confidence Index"] = 100 + np.cumsum(np.random.default_rng(8).normal(0, 1.2, len(d)))
        shock = {"Downside": -4, "Severe": -9, "Upside": 3}.get(scen, 0)
        out.loc[q > HIST_END, "Consumer Confidence Index"] += shock
        out["Provider Internal Index"] = 1.0                     # columns the master does not know
        out["Notes"] = ""
        p = os.path.join(folder, f"macro_{scen.lower()}.csv")
        out.to_csv(p, index=False)
        files[scen] = p
    return files, {"late": sorted(late), "gaps": sorted(gaps), "empty": sorted(empty), "lagged": sorted(lagged)}


def make_bank(folder, rng):
    """The bank file: provider-style column names, quarter-end dates, gaps, a late start and many zeros."""
    s = pd.read_csv(os.path.join(ROOT, "data", "system_data.csv"))
    q = pd.PeriodIndex(s["date"], freq="Q")
    b = pd.DataFrame({"Quarter End": q.to_timestamp(how="end").strftime("%Y-%m-%d")})
    m = s["mortgage_balance"] * 1000.0                               # in $000
    m[(q >= pd.Period("2003Q2", "Q")) & (q <= pd.Period("2003Q3", "Q"))] = np.nan
    b["Residential Mortgage Balance"] = m.round(0)
    d = s["deposit_balance"].copy()
    d[q < pd.Period("2006Q1", "Q")] = np.nan
    b["Deposit Balance"] = d
    c = s["commercial_balance"].copy()
    c.iloc[-1] = np.nan                                              # last quarter not reported yet
    b["CRE Loans"] = c
    b["Card Charge-offs"] = pd.read_csv(os.path.join(ROOT, "tests", "messy", "chargeoffs.csv"))["chargeoffs"].values
    t = np.arange(len(q))
    he = 800 * np.exp(0.02 * (t - 36) + 0.01 * rng.normal(size=len(q)).cumsum())
    he[q < pd.Period("2009Q1", "Q")] = 0.0
    b["HELOC Balance"] = he.round(1)
    # rates: a delinquency rate in percent driven by unemployment (probit form), and a loss rate as a fraction
    # that is exactly 0 in a third of the quarters (a small portfolio)
    u = pd.read_csv(os.path.join(ROOT, "data", "scenario_baseline.csv"))["UNEMP_RATE.ON"].values[:len(q)]
    from scipy.special import ndtr
    z = -2.25 + 0.16 * (u - np.nanmean(u)) + np.cumsum(0.02 * rng.normal(size=len(q))) * 0.5
    dq = 100 * ndtr(z)
    dq[(q >= pd.Period("2011Q1", "Q")) & (q <= pd.Period("2011Q1", "Q"))] = np.nan          # one missing quarter
    b["Card Delinquency Rate (%)"] = dq.round(3)
    loss = 1 / (1 + np.exp(-(-4.4 + 0.22 * (u - np.nanmean(u)) + 0.35 * rng.normal(size=len(q)))))
    loss[rng.random(len(q)) < 0.33] = 0.0
    b["Card Loss Rate"] = loss.round(5)
    b["Branch Count"] = (120 + np.round(np.sin(t / 9) * 6 - t / 20)).astype(int)
    b["NIM (%)"] = (2.4 + 0.3 * np.sin(t / 7) + 0.05 * rng.normal(size=len(q))).round(3)
    p = os.path.join(folder, "bank_data.csv")
    b.to_csv(p, index=False)
    return p


def make_panel(folder, rng):
    """Three banks in one long file; one starts in 2009, one has leading zeros and a gap."""
    s = pd.read_csv(os.path.join(ROOT, "data", "system_data.csv"))
    q = pd.PeriodIndex(s["date"], freq="Q")
    rows = []
    for bank, scale, wobble in (("North Bank", 1.0, 0.004), ("Lakeshore CU", 0.35, 0.008), ("Prairie Trust", 0.2, 0.01)):
        v = s["mortgage_balance"].values * scale * np.exp(wobble * rng.normal(size=len(q)).cumsum())
        if bank == "Lakeshore CU":
            v[q < pd.Period("2009Q1", "Q")] = np.nan
        if bank == "Prairie Trust":
            v[q < pd.Period("2002Q1", "Q")] = 0.0
            v[(q >= pd.Period("2012Q1", "Q")) & (q <= pd.Period("2012Q2", "Q"))] = np.nan
        nim = 2.2 + 0.4 * np.sin(np.arange(len(q)) / 6 + scale) + 0.05 * rng.normal(size=len(q))
        for p_, v_, n_ in zip(q, v, nim):
            rows.append({"Quarter End": p_.end_time.strftime("%Y-%m-%d"), "Institution": bank,
                         "Residential Mortgage Balance": v_, "NIM (%)": round(n_, 3)})
    p = os.path.join(folder, "panel_data.csv")
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def build(folder=None, seed=11):
    """Write every messy file to folder. Returns a dict of the paths and what was made messy."""
    folder = folder or os.path.join(ROOT, "tests", "messy", "data")
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    os.makedirs(folder)
    rng = np.random.default_rng(seed)
    master = os.path.join(folder, "literature_master.xlsx")
    in_data = make_master(os.path.join(ROOT, "config", "literature_master_example.xlsx"), master, rng)
    macro, messy = make_macro(folder, in_data, rng)
    return {"folder": folder, "master": master, "macro": macro, "bank": make_bank(folder, rng),
            "panel": make_panel(folder, rng), "messy_macro": messy}


if __name__ == "__main__":
    info = build(sys.argv[1] if len(sys.argv) > 1 else None)
    print({k: v for k, v in info.items() if k != "messy_macro"})
