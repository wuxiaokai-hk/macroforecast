"""Target files the way people really save them: about 45 layouts, each read with the run's own reader.

    python tests/messy/layouts.py              # every layout (seconds each: the pre-run check and the reader)
    python tests/messy/layouts.py title_rows utf16_tab

For each layout the file is written, then the pre-run check and the reader the run uses are called. Outcomes:
  read   - every quarter read with the exact value of the original file
  stop   - stopped with a plain message (a pre-run check error or a ValueError the user can act on)
  WRONG  - read, but some values or quarters differ from the original: the worst case, nothing tells the user
  CRASH  - a raw Python error (KeyError, IndexError, ...)
Each layout says what it must give: "read" (the file is fine, just saved differently), "stop" (the file cannot
be read as quarterly data, and reading it silently would mislead), or "either". Exit 1 when any layout does not.
"""
import argparse
import io as _io
import os
import sys
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import make_data  # noqa: E402
import run_cases  # noqa: E402

COL, DCOL = "Residential Mortgage Balance", "Quarter End"
FOLDER = os.path.join(HERE, "data_layouts")


def _q(d):
    return pd.PeriodIndex(pd.to_datetime(d[DCOL]), freq="Q")


def layouts(bank):
    """{name: (builder, expected)}. A builder returns (bytes or DataFrame, extension, config overrides)."""
    b = bank[[DCOL, COL, "Deposit Balance", "CRE Loans"]].copy()
    q = _q(b)
    L = {}

    def csv_text(d, **kw):
        return d.to_csv(index=False, **kw)

    def dates(fmt):
        def f():
            d = b.copy()
            d[DCOL] = [fmt(p) for p in q]
            return d, ".csv", {}
        return f

    # --- date styles -------------------------------------------------------------------------------------
    for name, fmt in {"q_2000Q1": lambda p: f"{p.year}Q{p.quarter}", "q_2000_dash_Q1": lambda p: f"{p.year}-Q{p.quarter}",
                      "q_2000_space_Q1": lambda p: f"{p.year} Q{p.quarter}", "q_Q1_dash_2000": lambda p: f"Q{p.quarter}-{p.year}",
                      "q_Q1_slash_2000": lambda p: f"Q{p.quarter}/{p.year}", "q_1Q2000": lambda p: f"{p.quarter}Q{p.year}",
                      "q_lower_2000q1": lambda p: f"{p.year}q{p.quarter}", "q_1Q00": lambda p: f"{p.quarter}Q{str(p.year)[2:]}",
                      "q_Q1_00": lambda p: f"Q{p.quarter} {str(p.year)[2:]}",
                      "m_Mar_2000": lambda p: p.end_time.strftime("%b-%Y"), "m_Mar_00": lambda p: p.end_time.strftime("%b-%y"),
                      "m_March_2000": lambda p: p.end_time.strftime("%B %Y"), "m_2000_03": lambda p: p.end_time.strftime("%Y-%m"),
                      "us_dates": lambda p: p.end_time.strftime("%m/%d/%Y"),
                      "dates_with_time": lambda p: p.end_time.strftime("%Y-%m-%d 00:00:00"),
                      "quarter_start_dates": lambda p: p.start_time.strftime("%Y-%m-%d"),
                      "mid_quarter_dates": lambda p: (p.start_time + pd.Timedelta(days=45)).strftime("%Y-%m-%d"),
                      "yyyymmdd_numbers": lambda p: int(p.end_time.strftime("%Y%m%d")),
                      "business_day_ends": lambda p: (p.end_time - pd.offsets.BDay(0)).strftime("%Y-%m-%d") if p.end_time.weekday() < 5
                      else (p.end_time.normalize() - pd.offsets.BDay(1)).strftime("%Y-%m-%d"),
                      "excel_serials": lambda p: int((p.end_time.normalize() - pd.Timestamp("1899-12-30")).days)}.items():
        L[name] = (dates(fmt), "read")

    # --- file encodings and separators -------------------------------------------------------------------
    L["bom_crlf"] = (lambda: (csv_text(b, lineterminator="\r\n").encode("utf-8-sig"), ".csv", {}), "read")
    L["utf16_tab"] = (lambda: (csv_text(b, sep="\t").encode("utf-16"), ".txt", {}), "read")      # Excel "Unicode text"
    L["tab_tsv"] = (lambda: (csv_text(b, sep="\t").encode(), ".tsv", {}), "read")
    L["pipe_separated"] = (lambda: (csv_text(b, sep="|").encode(), ".csv", {}), "read")
    L["rows_end_with_separator"] = (lambda: ("\n".join([csv_text(b).splitlines()[0]] + [ln + "," for ln in
                                                         csv_text(b).splitlines()[1:]]).encode(), ".csv", {}), "read")
    L["mac_cr_only"] = (lambda: (csv_text(b).replace("\n", "\r").encode(), ".csv", {}), "either")

    # --- headers, extra rows and columns -----------------------------------------------------------------
    def title_rows():
        t = "Bank of Somewhere - quarterly balances\nSource: Finance, in CAD\n\n" + csv_text(b)
        return t.encode(), ".csv", {}
    L["title_rows"] = (title_rows, "read")

    def excel_title_rows():
        bio = _io.BytesIO()
        with pd.ExcelWriter(bio) as w:
            pd.DataFrame([["Bank of Somewhere - quarterly balances"], ["in CAD"]]).to_excel(w, index=False, header=False)
            b.to_excel(w, index=False, startrow=3)
        return bio.getvalue(), ".xlsx", {}
    L["excel_title_rows"] = (excel_title_rows, "read")

    def excel_second_sheet():
        bio = _io.BytesIO()
        with pd.ExcelWriter(bio) as w:
            pd.DataFrame({"About": ["This workbook holds the balances", "See the Data sheet"]}).to_excel(w, "Cover", index=False)
            b.to_excel(w, sheet_name="Data", index=False)
        return bio.getvalue(), ".xlsx", {}
    L["excel_second_sheet"] = (excel_second_sheet, "either")

    def excel_real_and_text_dates():                # some dates typed as text in Excel
        d = b.copy().astype(object)
        d[DCOL] = [p.end_time.normalize().to_pydatetime() if i % 3 else p.end_time.strftime("%Y-%m-%d")
                   for i, p in enumerate(q)]
        bio = _io.BytesIO()
        d.to_excel(bio, index=False)
        return bio.getvalue(), ".xlsx", {}
    L["excel_mixed_dates"] = (excel_real_and_text_dates, "read")

    L["index_column"] = (lambda: (b.to_csv(index=True).encode(), ".csv", {}), "read")
    L["trailing_empty_columns"] = (lambda: (csv_text(b.assign(**{"": "", " ": ""})).encode(), ".csv", {}), "read")

    def totals_row():
        d = b.copy().astype(object)
        d.loc[len(d)] = ["Total", b[COL].sum(), b["Deposit Balance"].sum(), b["CRE Loans"].sum()]
        return d, ".csv", {}
    L["totals_row"] = (totals_row, "read")

    def blank_date_rows():
        d = b.copy().astype(object)
        d.loc[10, DCOL] = ""
        d.loc[10, COL] = ""
        return d, ".csv", {}
    L["blank_rows_inside"] = (blank_date_rows, "read")

    def future_template_rows():                     # the sheet is laid out to 2030, empty after the last quarter
        d = b.copy()
        last = q[-1]
        more = pd.period_range(last + 1, periods=20, freq="Q")
        f = pd.DataFrame({DCOL: [p.end_time.strftime("%Y-%m-%d") for p in more]})
        return pd.concat([d, f], ignore_index=True), ".csv", {}
    L["future_empty_rows"] = (future_template_rows, "read")

    def duplicate_columns():
        d = b.copy()
        t = csv_text(d).splitlines()
        t[0] = t[0].replace("CRE Loans", COL)       # two columns with the target's name
        return ("\n".join(t) + "\n").encode(), ".csv", {}
    L["duplicate_target_name"] = (duplicate_columns, "either")

    def unicode_names():
        d = b.rename(columns={COL: "住房贷款余额 (Prêts hypothécaires)", DCOL: "Date de fin"})
        return d, ".csv", {"target_column": "住房贷款余额 (Prêts hypothécaires)", "date_column": "Date de fin"}
    L["unicode_names"] = (unicode_names, "read")

    # --- numbers -----------------------------------------------------------------------------------------
    def numbers(fmt):
        def f():
            d = b.copy().astype(object)
            d[COL] = [fmt(v) for v in b[COL]]
            return d, ".csv", {}
        return f
    L["excel_errors"] = (lambda: (b.astype(object).assign(**{COL: [("#N/A" if i == 7 else "#DIV/0!" if i == 20 else
                                                                    "#REF!" if i == 33 else v) for i, v in enumerate(b[COL])]}),
                                  ".csv", {}), "read")
    L["scientific_notation"] = (numbers(lambda v: f"{v:.6E}"), "read")
    L["spaces_around_numbers"] = (numbers(lambda v: f"  {v:,.1f} "), "read")
    L["currency_symbol_code"] = (numbers(lambda v: f"CAD {v:,.1f}"), "either")
    L["swiss_apostrophes"] = (numbers(lambda v: f"{v:,.1f}".replace(",", "'")), "either")
    L["french_spaces"] = (numbers(lambda v: f"{v:,.1f}".replace(",", "\u00a0").replace(".", ",")), "either")
    L["millions_suffix"] = (numbers(lambda v: f"{v / 1e6:.4f}M"), "either")

    # --- orders and shapes -------------------------------------------------------------------------------
    L["descending_order"] = (lambda: (b.iloc[::-1], ".csv", {}), "read")

    def wide_format():                              # one row per series, one column per quarter
        d = b.set_index(DCOL).T.reset_index().rename(columns={"index": "Series"})
        return d, ".csv", {}
    L["wide_format"] = (wide_format, "stop")

    def year_quarter_columns():
        d = b.drop(columns=[DCOL])
        d.insert(0, "Year", q.year)
        d.insert(1, "Quarter", q.quarter)
        return d, ".csv", {"date_column": "Year"}
    L["year_and_quarter_columns"] = (year_quarter_columns, "either")

    def annual():
        d = b[q.quarter == 4].copy()
        d[DCOL] = [str(p.year) for p in q[q.quarter == 4]]
        return d, ".csv", {}
    L["annual_data"] = (annual, "stop")

    def monthly_full():                             # true monthly data: three rows a quarter, values change monthly
        rows = []
        for p, v in zip(q, b[COL]):
            for k, m in enumerate(pd.period_range(p.asfreq("M", "s"), periods=3, freq="M")):
                rows.append({DCOL: m.end_time.strftime("%Y-%m-%d"), COL: v * (1 + 0.001 * (k - 2))})
        return pd.DataFrame(rows), ".csv", {}
    L["monthly_data"] = (monthly_full, "either")

    # --- files that are not what they claim --------------------------------------------------------------
    L["empty_file"] = (lambda: (b"", ".csv", {}), "stop")
    L["header_only"] = (lambda: ((",".join(b.columns) + "\n").encode(), ".csv", {}), "stop")
    L["xlsx_named_csv"] = (lambda: (excel_second_sheet()[0], ".csv", {}), "read")       # a workbook saved as .csv
    L["missing_file"] = (lambda: (None, ".csv", {}), "stop")
    L["target_column_typo"] = (lambda: (b, ".csv", {"target_column": "Residental Mortgage Balance"}), "stop")
    L["date_column_typo"] = (lambda: (b, ".csv", {"date_column": "Quarter Ending"}), "stop")
    return L


def truth(bank):
    return pd.Series(bank[COL].values, index=_q(bank)).dropna()


def run_one(name, builder, expected, bank, info):
    os.makedirs(FOLDER, exist_ok=True)
    data, ext, over = builder()
    path = os.path.join(FOLDER, name + ext)
    if data is None:
        if os.path.exists(path):
            os.remove(path)
    elif isinstance(data, (bytes, bytearray)):
        open(path, "wb").write(data)
    elif ext == ".xlsx":
        data.to_excel(path, index=False)
    else:
        data.to_csv(path, index=False)
    col, dcol = over.pop("target_column", COL), over.pop("date_column", DCOL)
    cfg = run_cases.base_config({**info, "bank": path}, f"layout_{name}", col)
    cfg["data"]["bank"].update({"file": path, "date_column": dcol, "target_column": col, "sheet": None})
    cfg["literature"]["target"] = "mortgage"
    p = run_cases.write(f"layout_{name}", cfg)
    from src.utils.config import load_config
    from src.utils import preflight
    from src.utils.io import load_bank
    outcome, detail = None, ""
    try:
        c = load_config(p)
        rep = preflight.check(c)
        if rep.errors:
            outcome, detail = "stop", str(rep.errors[0][2] if isinstance(rep.errors[0], tuple) else rep.errors[0])
        else:
            got = load_bank(c)
            want = truth(bank)
            filled = pd.PeriodIndex(got.attrs.get("filled_quarters") or [], freq="Q")
            w = want[~want.index.isin(filled)]
            missing = w.index.difference(got.index)
            extra = got.index.difference(want.index.union(filled))
            common = w.index.intersection(got.index)
            rel = ((got.reindex(common) - w.reindex(common)).abs() / w.reindex(common).abs().clip(lower=1e-9))
            # a trailing quarter may be left out (history end), a leading one too (late start): allow 2 quarters
            if len(extra) or len(missing) > 2 or (len(rel) and rel.max() > 1e-6):
                outcome = "WRONG"
                detail = (f"{len(got)} quarters read ({got.index[0]}-{got.index[-1]}), {len(want)} in the file; "
                          f"missing {len(missing)}, extra {len(extra)}"
                          + (f", max relative difference {rel.max():.3g} at {rel.idxmax()}" if len(rel) else ""))
            else:
                outcome = "read"
                detail = f"{len(got)} quarters, {len(filled)} filled" + (f", {len(missing)} edge quarter(s) left out"
                                                                         if len(missing) else "")
    except (ValueError, FileNotFoundError, SystemExit) as e:
        outcome, detail = "stop", f"{type(e).__name__}: {e}"
    except Exception as e:                                  # noqa: BLE001
        outcome, detail = "CRASH", f"{type(e).__name__}: {e} | " + traceback.format_exc(limit=-2).replace("\n", " ")[-300:]
    ok = outcome == expected or (expected == "either" and outcome in ("read", "stop"))
    return {"case": name, "ok": ok, "expected": expected, "outcome": outcome, "detail": str(detail)[:400]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*")
    a = ap.parse_args()
    info = make_data.build(os.path.join(HERE, "data_layouts_base"))
    bank = pd.read_csv(info["bank"])
    rows = []
    for name, (builder, expected) in layouts(bank).items():
        if a.only and name not in a.only:
            continue
        r = run_one(name, builder, expected, bank, info)
        rows.append(r)
        print(f"{name:26s} {'ok  ' if r['ok'] else 'FAIL'} {r['outcome']:6s} (want {expected:6s}) {r['detail'][:170]}",
              flush=True)
    t = pd.DataFrame(rows)
    os.makedirs(run_cases.LOGS, exist_ok=True)
    t.to_csv(os.path.join(run_cases.LOGS, "layouts_summary.csv"), index=False)
    print(f"\n{int(t['ok'].sum())} of {len(t)} layouts as expected")
    sys.exit(0 if t["ok"].all() else 1)


if __name__ == "__main__":
    main()
