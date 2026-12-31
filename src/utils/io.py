"""Read the bank, event, macro and metadata files using the names given in the config."""
import os
import re

import numpy as np
import pandas as pd


def log(msg):
    """Print a progress message immediately.

    Args:
        msg: text.
    """
    print(msg, flush=True)


_MISSING = {"", "na", "n/a", "nan", "null", "none", "-", "--", "—", "–", ".", "..", "x", "#n/a", "#value!",
            "#div/0!", "#ref!", "nd", "n.d.", "s"}
_NUM_RE = re.compile(r"^\(?-?[$€£¥]?\s*-?[\d,.\s]+\s*%?\)?$")


_SUFFIX = {"K": 1e3, "M": 1e6, "MM": 1e6, "MN": 1e6, "MIO": 1e6, "B": 1e9, "BN": 1e9, "BLN": 1e9}
_CURRENCY = (r"(?:CAD|USD|EUR|GBP|CHF|JPY|CNY|RMB|AUD|NZD|HKD|SGD|INR|MXN|BRL|SEK|NOK|DKK|KRW|ZAR|"
             r"C\$|US\$|CA\$|A\$|NZ\$|HK\$|S\$|R\$|[$€£¥₹])")


def to_number(values):
    """Numbers written as text -> floats.

    Reads '1,234.5', '$1,200', 'CAD 1,200', '1'234.5' (Swiss), '1 234,5' (French: space thousands, decimal
    comma), '2.5%', '(120)' and '120-' (negative), '−120' (Unicode minus), '1.2E+05', '150.2M' / '3.1bn' / '12K'
    (millions, billions, thousands), ' 12 ', and 'n/a', '#N/A', '#DIV/0!' (missing).

    '2.5%' becomes 2.5 (the column keeps its percent units). Values that are not numbers become missing.

    Returns:
        (float Series, number of non-empty values that could not be read)
    """
    s = pd.Series(values)
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float), 0
    t = (s.astype(str).str.strip().str.replace("\u2212", "-", regex=False)
         .str.replace("[\u00a0\u202f\u2009]", " ", regex=True).str.replace("\u2019", "'", regex=False))
    miss = t.str.lower().isin(_MISSING) | s.isna() | t.str.match(r"^#[A-Z/0!?]+[!?]?$", case=False)
    up = t.str.upper()
    up = up.str.replace(rf"^{_CURRENCY}\s*", "", regex=True).str.replace(rf"\s*{_CURRENCY}$", "", regex=True)
    neg = (up.str.startswith("(") & up.str.endswith(")")) | up.str.match(r"^[\d.,' ]+-$")
    up = up.str.replace(r"^\((.*)\)$", r"\1", regex=True).str.replace(r"^([\d.,' ]+)-$", r"\1", regex=True)
    up = up.str.replace(rf"^{_CURRENCY}\s*", "", regex=True).str.strip()     # ($1,200)
    m = up.str.extract(r"^(.*?\d)\s*(K|MM|MN|MIO|M|BN|BLN|B)$")
    mult = m[1].map(_SUFFIX).fillna(1.0)
    up = m[0].where(m[0].notna(), up)
    up = up.str.replace("%", "", regex=False).str.strip()
    # French / European: '1 234,5' or '1.234,5' (most values with a comma before the last 1-2 or 3+ digits and
    # no '.' after it): comma is the decimal mark
    # which mark is the decimal: count the values only one reading fits ('1,234' and '1.234' fit both)
    eu = (up.str.match(r"^-?\d{1,3}([ .']\d{3})+,\d+$") | up.str.match(r"^-?\d+,(\d{1,2}|\d{4,})$")
          | up.str.match(r"^-?\d{1,3}( \d{3})+$"))
    us = (up.str.match(r"^-?\d{1,3}(,\d{3})+\.\d+$") | up.str.match(r"^-?\d{1,3}(,\d{3}){2,}$")
          | up.str.match(r"^-?\d+\.(\d{1,2}|\d{4,})$") | up.str.match(r"^-?\d{1,3}(\.\d{3}){2,}\d*\.\d+$"))
    filled = ~miss & up.str.contains(r"\d", regex=True)
    if filled.any() and int(eu[filled].sum()) > int(us[filled].sum()):
        up = up.str.replace(r"[ .']", "", regex=True).str.replace(",", ".", regex=False)
    else:
        up = up.str.replace(r"[,' ]", "", regex=True)
    out = pd.to_numeric(up.where(~miss), errors="coerce") * mult
    out = out.where(~neg, -out)
    bad = int((out.isna() & ~miss).sum())
    return out.astype(float), bad


_POS = {"+", "+1", "1", "1.0", "positive", "pos", "plus", "up", "increase", "higher", "+ve", "yes"}
_NEG = {"-", "-1", "-1.0", "negative", "neg", "minus", "down", "decrease", "lower", "-ve"}


def parse_sign(v):
    """An expected sign as people type it -> 1, -1 or 0; blank -> NaN.

    Reads 1 / -1 / 0, '+' / '-' / '−', 'positive' / 'negative', 'pos' / 'neg', '+1' / '-1' (any case, spaces);
    anything else ('ambiguous', '?', 'mixed') is 0.
    """
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return float(np.sign(v))
    t = str(v).strip().lower().replace("−", "-").replace("–", "-")
    if t in ("", "nan", "none"):
        return np.nan
    if t in _POS:
        return 1.0
    if t in _NEG:
        return -1.0
    try:
        return float(np.sign(float(t)))
    except ValueError:
        return 0.0


def signs(values):
    """parse_sign over a column (a Series of floats: 1, -1, 0 or NaN)."""
    return pd.Series([parse_sign(v) for v in pd.Series(values)], index=pd.Series(values).index, dtype=float)


def _numberish(col):
    """True for a text column that holds numbers written as text (most non-empty values read as numbers)."""
    if pd.api.types.is_numeric_dtype(col) or col.dtype == bool:
        return False
    t = col.dropna().astype(str).str.strip()
    t = t[~t.str.lower().isin(_MISSING)]
    if len(t) == 0:
        return False
    v, _ = to_number(t)
    return v.notna().mean() >= 0.8 and t.str.contains(r"\d").mean() >= 0.8


def read_table(path, sheet=None):
    """Read a CSV or Excel file, the way people save them.

    CSV: UTF-8 (with or without a byte-order mark), UTF-16 (Excel's "Unicode text"), Windows / Latin-1
    encodings; comma, semicolon, tab or '|' separators; title lines above the header are skipped. Excel: title
    rows above the header are skipped; with no sheet named, a cover sheet without a table is passed over. A
    workbook saved with a .csv name is read as a workbook. Both: column names without surrounding spaces; empty
    rows and columns dropped; numbers written as text ('1,234', '2.5%', '(120)', 'CAD 1,200', '1 234,5', 'n/a')
    read as numbers.

    Args:
        path: file. sheet: Excel sheet name or index (None = the first sheet with a table).

    Returns:
        DataFrame.
    """
    ext = os.path.splitext(path)[1].lower()
    with open(path, "rb") as fh:
        magic = fh.read(8)
    if ext in (".xlsx", ".xlsm", ".xls") or magic.startswith(b"PK\x03\x04") or magic.startswith(b"\xd0\xcf\x11\xe0"):
        df = _read_excel(path, sheet, old=magic.startswith(b"\xd0\xcf\x11\xe0") or ext == ".xls")
    else:
        df, err = None, None
        encs = ("utf-16",) if magic[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp1252", "latin-1")
        for enc in encs:
            try:
                with open(path, encoding=enc) as fh:
                    head = fh.read(20000)
            except UnicodeDecodeError as ex:
                err = ex
                continue
            if not head.strip():
                raise ValueError(f"{os.path.basename(path)} is empty")
            sep = _separator(head)
            skip = _header_line(head, sep)
            # European files (';' between columns) write decimals with ',' and thousands with '.'
            kw = {"sep": sep, "decimal": ",", "thousands": "."} if sep == ";" else {"sep": sep}
            # index_col=False: rows with one more field than the header (ending with a separator) must not turn
            # the first column into the row index, which shifts every column by one
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", pd.errors.ParserWarning)
                try:
                    df = pd.read_csv(path, encoding=enc, skiprows=skip, index_col=False, **kw)
                except pd.errors.ParserError:
                    df = pd.read_csv(path, encoding=enc, skiprows=skip, engine="python", on_bad_lines="skip",
                                     index_col=False, **kw)
            break
        if df is None:
            raise err
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    names = list(df.columns)
    mangled = lambda c: re.fullmatch(r"(.+)\.(\d+)", c)              # pandas renames a repeated 'X' to 'X.1'
    dup = sorted({c for c in names if names.count(c) > 1}
                 | {mangled(c).group(1) for c in names if mangled(c) and mangled(c).group(1) in names})
    if dup:
        log(f"  {os.path.basename(path)}: several columns named {dup[:4]}: the first of each is used")
        keep = [names.index(c) == i and not (mangled(c) and mangled(c).group(1) in names) for i, c in enumerate(names)]
        df = df.loc[:, keep]
    df = df.loc[:, [not ((str(c).startswith("Unnamed:") or str(c) in ("", "nan")) and df[c].isna().all())
                    for c in df.columns]]
    if len(df.columns) and all(str(c).startswith("Unnamed:") or str(c).strip() == "" for c in df.columns[1:2]) \
            and str(df.columns[0]).startswith("Unnamed:") and df.iloc[:, 0].astype(str).str.fullmatch(r"\d+").all():
        df = df.iloc[:, 1:]                                 # the row numbers pandas writes (to_csv with index)
    elif len(df.columns) and str(df.columns[0]).startswith("Unnamed:") and \
            pd.Series(df.iloc[:, 0]).dropna().astype(str).str.fullmatch(r"\d+").all() and len(df.columns) > 2:
        df = df.iloc[:, 1:]
    df = df.dropna(how="all").reset_index(drop=True)
    for c in df.columns:
        if _numberish(df[c]):
            df[c] = to_number(df[c])[0]
    return df


def _read_excel(path, sheet, old=False):
    """An Excel sheet with the title rows above its header skipped (see read_table)."""
    try:
        if sheet is not None:
            raw = {sheet: pd.read_excel(path, sheet_name=sheet, header=None)}
        else:
            raw = pd.read_excel(path, sheet_name=None, header=None)
    except ImportError as e:
        if old:
            raise ValueError(f"{os.path.basename(path)} is an old Excel file (.xls): open it in Excel and save it as "
                             ".xlsx or .csv") from e
        raise
    name, grid = None, None
    if sheet is None and {"macro_names", "concepts"} & {str(k).lower() for k in raw}:
        raw = {k: v for k, v in list(raw.items())[:1]}        # a literature master: its own reader picks sheets
    for k, g in raw.items():                                # the first sheet with a table (2+ columns, 3+ rows)
        g = g.dropna(how="all").dropna(axis=1, how="all")
        if g.shape[1] >= 2 and (g.notna().sum(axis=1) >= 2).sum() >= 3:
            name, grid = k, g
            break
    if grid is None:
        name, grid = next(iter(raw.items()))
        grid = grid.dropna(how="all")
    if sheet is None and name != next(iter(raw)):
        log(f"  {os.path.basename(path)}: the table is on sheet '{name}' (the first sheet has none)")
    if not len(grid):
        return pd.DataFrame()
    counts = grid.notna().sum(axis=1)
    width = int(counts.max())
    hdr = next((i for i, c in counts.items() if c >= max(2, 0.8 * width)), counts.index[0])   # title rows: 1-2 cells
    body = grid.loc[hdr:].iloc[1:]
    cols = [str(c) if pd.notna(c) else f"Unnamed: {j}" for j, c in enumerate(grid.loc[hdr])]
    out = pd.DataFrame(body.values, columns=cols).reset_index(drop=True)
    return out.infer_objects()


def _fields(lines, sep):
    """Number of fields in each line, with quoted separators ('"1,234"') not counted."""
    import csv
    try:
        return [len(r) - 1 if r else 0 for r in csv.reader(lines, delimiter=sep)]
    except csv.Error:
        return [ln.count(sep) for ln in lines]


def _separator(text):
    """The column separator of a CSV: the one that splits most of the first lines into the same number of columns
    (title lines above the header have fewer)."""
    lines = [ln for ln in text.splitlines()[:40] if ln.strip()]
    best, score = ",", -1
    for sep in (",", ";", "\t", "|"):
        counts = _fields(lines, sep)
        if not counts:
            continue
        modal = max(set(counts), key=counts.count)
        if modal == 0:
            continue
        same = sum(c == modal for c in counts) / len(counts)
        sc = same * 10 + min(modal, 50) / 50 + (0.5 if sep != "," else 0)   # a real ';' beats commas in numbers
        if same >= 0.6 and sc > score:
            best, score = sep, sc
    return best


def _header_line(text, sep):
    """How many lines to skip before the header: title lines (fewer separators than the table) at the top."""
    lines = text.splitlines()[:40]
    each = _fields(lines, sep)
    counts = [c for c, ln in zip(each, lines) if ln.strip()]
    if not counts:
        return 0
    modal = max(set(counts), key=counts.count)
    for i, (ln, c) in enumerate(zip(lines, each)):        # the header may have fewer fields than the rows (rows
        if ln.strip() and c >= max(1, 0.6 * modal):       # ending with a separator); a title line has one or two
            return i
    return 0


_MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV",
                                        "DEC"], 1)}
_QPATTERNS = [(re.compile(r"^(\d{4})\s*[-/:. ]?\s*[QT]\s*([1-4])$"), "yq"),       # 2020Q1 2020-Q1 2020 T1
              (re.compile(r"^[QT]([1-4])\s*[-/:. ]?\s*(\d{4})$"), "qy"),            # Q1 2020 Q1-2020 T1/2020
              (re.compile(r"^([1-4])\s*[QT]\s*[-/ ]?\s*(\d{4})$"), "qy"),          # 1Q2020 1Q 2020
              (re.compile(r"^(\d{4})\s*[:]\s*0?([1-4])$"), "yq"),                  # 2020:1 2020:01
              (re.compile(r"^(\d{4})\.([1-4])$"), "yq"),                            # 2020.1 (text)
              (re.compile(r"^[QT]([1-4])\s*[-/:' ]?\s*'?(\d{2})$"), "qyy"),        # Q1 20 Q1-20 Q1'20
              (re.compile(r"^([1-4])\s*[QT]\s*[-/ ']?\s*'?(\d{2})$"), "qyy"),     # 1Q20 1Q'20
              (re.compile(r"^'?(\d{2})\s*[-/ ]?\s*[QT]([1-4])$"), "yyq"),          # 20Q1 '20 Q1
              (re.compile(r"^([A-Z]{3})[A-Z]*\.?\s*[-/ ']\s*'?(\d{2})$"), "myy")]  # Mar-20 MAR 20 March'20


def _year2(yy):
    """Two-digit year: 00-68 -> 2000s, 69-99 -> 1900s (the usual rule)."""
    yy = int(yy)
    return 2000 + yy if yy < 69 else 1900 + yy


def _quarter_label(x):
    """'2020Q1'-style label of one quarter written in a common way, or None (then the general date reader)."""
    for rx, kind in _QPATTERNS:
        m = rx.match(x)
        if not m:
            continue
        a, b = m.group(1), m.group(2)
        if kind == "yq":
            return f"{a}Q{b}"
        if kind == "qy":
            return f"{b}Q{a}"
        if kind == "qyy":
            return f"{_year2(b)}Q{a}"
        if kind == "yyq":
            return f"{_year2(a)}Q{b}"
        if kind == "myy" and a in _MONTHS:
            return f"{_year2(b)}Q{(_MONTHS[a] - 1) // 3 + 1}"
    return None


def parse_quarters(values):
    """Dates or quarter labels -> quarterly PeriodIndex, NaT where a value is not a date (a footnote, a blank).

    Reads '2020Q1', '2020 Q1', '2020-Q1', 'Q1 2020', 'Q1-2020', '1Q2020', '2020:1', '2020.1', 'Q1 20', '1Q20', '20Q1',
    'T1 2020' (French), '2020-03-31', '31/03/2020', '31.03.2020', 'Mar 2020', 'Mar-20', '2020-03', 20200331,
    datetimes and Excel date numbers. Two-digit years: 00-68 are 2000s, 69-99 1900s. A date read outside
    1900-2100 is treated as unreadable (rather than misread).
    """
    s = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.PeriodIndex(s, freq="Q")
    if pd.api.types.is_numeric_dtype(s) and s.notna().any() and years_only(s):
        return pd.PeriodIndex([pd.NaT] * len(s), freq="Q")
    if pd.api.types.is_numeric_dtype(s) and s.dropna().between(20000, 80000).all() and s.notna().any():
        return pd.PeriodIndex(pd.to_datetime(s, unit="D", origin="1899-12-30"), freq="Q")   # Excel date numbers
    if pd.api.types.is_numeric_dtype(s) and s.notna().any():
        v = s.dropna().astype(float)
        frac = (v - np.floor(v)) * 10
        if v.between(1900, 2100).all() and (np.abs(frac - frac.round()) < 1e-6).all() and frac.round().between(1, 4).all():
            # 2000.1, 2000.2 ... saved as numbers: year.quarter
            out = [pd.Period(f"{int(np.floor(x))}Q{int(round((x - np.floor(x)) * 10))}", freq="Q") if pd.notna(x)
                   else pd.NaT for x in s]
            return pd.PeriodIndex(out, freq="Q")
    t = s.astype(str).str.strip().str.upper().str.replace("’", "'", regex=False)
    years = t.str.fullmatch(r"(19|20|21)\d{2}(\.0)?").fillna(False).astype(bool)   # a year alone is not a quarter
    t = t.where(~years, "")
    lab = pd.Series([_quarter_label(x) if isinstance(x, str) else None for x in t], index=t.index, dtype=object)
    out = pd.Series(pd.NaT, index=t.index, dtype=object)
    if lab.notna().any():
        out[lab.notna()] = [pd.Period(x, freq="Q") for x in lab[lab.notna()]]
    rest = lab.isna() & ~t.str.lower().isin(_MISSING)
    if rest.any():
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = pd.to_datetime(t[rest], errors="coerce", format="mixed", dayfirst=False)
            slash = t[rest].str.match(r"^\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}$")
            if slash.any():                           # 31/03/2020, 31.03.2020: day first when a first number is > 12
                parts = t[rest][slash].str.split(r"[/.-]", regex=True)
                first, second = parts.str[0].astype(int), parts.str[1].astype(int)
                txt = t[rest][slash].str.replace(r"[.-]", "/", regex=True)
                mf = pd.to_datetime(txt, errors="coerce", dayfirst=False, format="mixed")
                df_ = pd.to_datetime(txt, errors="coerce", dayfirst=True, format="mixed")
                if (first > 12).any():                # 31/03/2020
                    d[slash] = df_
                elif (second > 12).any():             # 03/31/2020
                    d[slash] = mf
                else:                                 # 01/04/2020: the reading that gives distinct quarters
                    nq = lambda x: pd.PeriodIndex(x.dropna(), freq="Q").nunique()
                    d[slash] = df_ if nq(df_) > nq(mf) else mf
            d = d.where((d.dt.year >= 1900) & (d.dt.year <= 2100))    # 'Mar-01' must not become the year 1
        ok = d.notna()
        out[d[ok].index] = list(pd.PeriodIndex(d[ok], freq="Q"))
    return pd.PeriodIndex([x if isinstance(x, pd.Period) else pd.NaT for x in out], freq="Q")


def years_only(values):
    """True when (nearly) every date is a year alone (2000, '2001'): annual data, or the quarter in another column."""
    t = pd.Series(values).dropna().astype(str).str.strip()
    t = t[~t.str.lower().isin(_MISSING)]
    return bool(len(t)) and t.str.fullmatch(r"(19|20|21)\d{2}(\.0)?").mean() >= 0.8


YEARS_MSG = ("the dates are years alone (e.g. {ex}): the project needs one row per quarter. If the quarter is in "
             "another column (Year and Quarter), combine them into one date column such as 2020Q1; annual data "
             "cannot be used")


def to_quarters(values):
    """'2020Q1', '2020 Q1', '2020-03-31', datetime ... -> quarterly PeriodIndex (see parse_quarters).

    Raises:
        ValueError: values that are not dates, with examples (drop_undated() removes footnote rows first).
    """
    if years_only(values):
        raise ValueError(YEARS_MSG.format(ex=pd.Series(values).dropna().astype(str).head(2).tolist()))
    p = parse_quarters(values)
    if p.isna().any():
        bad = pd.Series(values)[np.asarray(p.isna())].astype(str).head(3).tolist()
        raise ValueError(f"{int(p.isna().sum())} date(s) could not be read, e.g. {bad}: write dates as 2020Q1 or "
                         "2020-03-31")
    return p


def drop_undated(df, date_col, label, log=None):
    """Rows whose date cannot be read (footnotes, notes, blank rows at the end) are dropped, and said.

    Raises:
        ValueError: when most dates cannot be read (probably the wrong date column).
    """
    if date_col not in df.columns:
        return df
    if years_only(df[date_col]):
        raise ValueError(f"{label}: " + YEARS_MSG.format(ex=df[date_col].dropna().astype(str).head(2).tolist()))
    p = parse_quarters(df[date_col])
    bad = np.asarray(p.isna())
    if bad.all() or bad.mean() > 0.5:
        ex = df[date_col].astype(str).head(3).tolist()
        raise ValueError(f"{label}: the date column '{date_col}' does not hold dates (e.g. {ex}); write dates as "
                         "2020Q1 or 2020-03-31, or set the right date_column")
    if bad.any():
        ex = df.loc[bad, date_col].astype(str).head(2).tolist()
        (log or globals().get("log", print))(f"  {label}: {int(bad.sum())} row(s) without a readable date left out "
                                             f"(e.g. {ex})")
        df = df.loc[~bad].reset_index(drop=True)
    return df


def _need(df, cols, label):
    """Raise a clear error if columns are missing from an input file.

    Args:
        df: table. cols: required columns. label: file description for the message.
    """
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise KeyError(f"{label}: column(s) {miss} not found. Available: {list(df.columns)[:15]} ...")


def load_bank(cfg):
    """Load the target as a quarterly series (monthly data: last month of each quarter).

    Args:
        cfg: configuration (data.bank, sample.hist_end).

    Returns:
        Series indexed by quarter.
    """
    b = cfg["data"]["bank"]
    df = read_table(b["file"], b["sheet"])
    _need(df, [b["date_column"], b["target_column"]], "bank file")
    df = drop_undated(df, b["date_column"], "bank file")
    s, bad = to_number(df[b["target_column"]])
    if bad:
        ex = df.loc[s.isna() & df[b["target_column"]].notna(), b["target_column"]].astype(str).head(3).tolist()
        log(f"  bank file: {bad} value(s) of '{b['target_column']}' are not numbers and are left out (e.g. {ex})")
    s.index = to_quarters(df[b["date_column"]])
    per_q = s.index.value_counts()
    if b["frequency"].upper() != "M" and (per_q > 1).any():
        if (per_q >= 3).mean() > 0.5:              # three rows a quarter: monthly data under frequency Q
            log("  bank file: about 3 rows per quarter - read as monthly data, the last month of each quarter "
                "(set data.bank.frequency: M to silence this; sum the months yourself for a flow)")
            s = s.groupby(level=0).last()
        else:
            log(f"  bank file: {int((per_q > 1).sum())} quarter(s) appear more than once (e.g. "
                f"{[str(q) for q in per_q[per_q > 1].index[:3]]}): the last row of each is used")
    s = s.groupby(level=0).last() if b["frequency"].upper() == "M" else s[~s.index.duplicated(keep="last")]
    s = s.sort_index().loc[:pd.Period(cfg["sample"]["hist_end"], freq="Q")].dropna()
    from . import zeros
    s, n = zeros.trim_leading(s, cfg)                 # zeros before the series starts are not observations
    s, filled = fill_gaps(s)                          # every quarter present, so changes are one quarter each
    if filled:
        log(f"  target: {len(filled)} missing quarter(s) inside the history filled by interpolation "
            f"({', '.join(str(q) for q in filled[:6])}{' ...' if len(filled) > 6 else ''}): a change across a gap is "
            "spread over its quarters instead of counted as one quarter's change")
    s.attrs["leading_zeros"] = n
    s.attrs["filled_quarters"] = [str(q) for q in filled]
    return s


def fill_gaps(s):
    """Quarters missing inside a quarterly series filled by interpolation: geometric when every value is positive
    (growth spread evenly), else linear.

    Returns:
        (series with every quarter from its first to its last, list of the quarters filled)
    """
    if len(s) < 2:
        return s, []
    full = pd.period_range(s.index[0], s.index[-1], freq="Q")
    if len(full) == len(s):
        return s, []
    filled = list(full.difference(s.index))
    attrs = dict(s.attrs)
    r = s.reindex(full)
    if (s > 0).all():
        r = np.exp(np.log(r).interpolate(limit_area="inside"))
    else:
        r = r.interpolate(limit_area="inside")
    r.attrs.update(attrs)
    r.name = s.name
    return r, filled


def organic_growth(cfg, level):
    """y_t = ln((L_t - A_t) / L_{t-1}) for a dlog target, (L_t - A_t) - L_{t-1} for a diff target;
    A_t = inorganic events in quarter t."""
    from . import target as tg
    y = tg.growth(level)
    e = cfg["data"]["events"]
    if e["file"] and os.path.exists(e["file"]):
        ev = read_table(e["file"], e["sheet"])
        _need(ev, [e["date_column"], e["series_column"], e["amount_column"]], "events file")
        ev = drop_undated(ev, e["date_column"], "events file")
        ev = ev[ev[e["series_column"]].astype(str) == cfg["data"]["bank"]["target_column"]]
        for q, a in zip(to_quarters(ev[e["date_column"]]), ev[e["amount_column"]]):
            if q in level.index and q != level.index[0]:
                y.loc[q] = tg.change(level.loc[q] - float(a), level.shift(1).loc[q])
    return y


def load_macro(cfg):
    """Load every scenario file.

    Args:
        cfg: configuration (data.macro).

    Returns:
        dict scenario name -> DataFrame (quarters x mnemonics).
    """
    m = cfg["data"]["macro"]
    out = {}
    for name, f in m["scenarios"].items():
        df = read_table(f, m["sheet"])
        _need(df, [m["date_column"]], f"macro file '{name}'")
        df = drop_undated(df, m["date_column"], f"macro file '{name}'")
        idx = to_quarters(df[m["date_column"]])
        df = df.drop(columns=m["date_column"]).apply(lambda c: to_number(c)[0])
        df.index = idx
        if df.index.duplicated().any():           # a quarter twice: the last row
            log(f"  macro file '{name}': {int(df.index.duplicated().sum())} repeated quarter(s): the last row is used")
            df = df[~df.index.duplicated(keep="last")]
        out[name] = df.sort_index()
    return align_scenarios(out, cfg)


def _norm_name(c):
    return re.sub(r"[\s_]+", " ", str(c)).strip().lower()


def align_scenarios(macro, cfg):
    """Make every scenario match the base scenario, the way people save scenario files (each step is said):

    - columns named with other capitals or spaces are matched to the base scenario's names;
    - a series the scenario lacks is taken from the base scenario (better than losing every model that uses it);
    - the history (quarters up to sample.hist_end) the scenario lacks - files that hold only the forecast
      quarters - is taken from the base scenario: history is the same in every scenario;
    - holes between values in the forecast quarters are interpolated, and a series that ends before the others
      is held at its last value.

    Args:
        macro: {scenario: DataFrame}. cfg: configuration.

    Returns:
        {scenario: DataFrame}.
    """
    if not macro:
        return macro
    bname = cfg["data"]["macro"].get("base_scenario") or next(iter(macro))
    base = macro.get(bname, next(iter(macro.values())))
    try:
        he = pd.Period(str(cfg["sample"]["hist_end"]), freq="Q")
    except Exception:                                       # noqa: BLE001 - 'auto' or unset: the base's history
        he = None
    bnorm = {_norm_name(c): c for c in base.columns}
    out = {}
    for name, df in macro.items():
        df = df.copy()
        if name != bname:
            ren = {c: bnorm[_norm_name(c)] for c in df.columns if c not in base.columns and _norm_name(c) in bnorm}
            if ren:
                log(f"  scenario '{name}': {len(ren)} column(s) matched to the base scenario's names (capitals / "
                    f"spaces differ, e.g. '{next(iter(ren))}')")
                df = df.rename(columns=ren)
                df = df.loc[:, ~df.columns.duplicated()]
            hist_q = base.index[base.index <= he] if he is not None else base.index[base.index < df.index.min()]
            lack = hist_q.difference(df.index)
            if len(lack):
                log(f"  scenario '{name}': its file has no rows for {len(lack)} history quarter(s) ({lack[0]}-"
                    f"{lack[-1]}): the base scenario's history is used (history is the same in every scenario)")
                df = df.reindex(df.index.union(lack).sort_values())
                have = [c for c in base.columns if c in df.columns]
                df.loc[lack, have] = base.loc[lack, have]
            miss = [c for c in base.columns if c not in df.columns]
            if miss:
                log(f"  scenario '{name}': {len(miss)} series of the base scenario are not in its file (e.g. "
                    f"{miss[:2]}): the base scenario's path is used for them")
                df = pd.concat([df, base[miss].reindex(df.index.union(base.index))], axis=1)
            if he is not None:                              # empty history cells: the base's values
                h = df.index[df.index <= he]
                common = [c for c in base.columns if c in df.columns]
                df.loc[h, common] = df.loc[h, common].fillna(base.reindex(h)[common])
        df = df.sort_index()
        if he is not None and (df.index > he).any():
            fut = df.index > he
            f = df.loc[fut]
            before = int(f.isna().sum().sum())
            if before:
                filled = df.interpolate(limit_area="inside").ffill().loc[fut]
                got = int(before - filled.isna().sum().sum())
                if got:
                    log(f"  scenario '{name}': {got} empty value(s) in the forecast quarters filled (between values: "
                        "interpolated; after a series' last value: held at it)")
                df.loc[fut] = filled
        out[name] = df
    return out


def load_metadata(cfg):
    """Load the variable metadata (description, geography, theme, expected sign) and rename columns.

    Args:
        cfg: configuration (data.metadata).

    Returns:
        DataFrame indexed by mnemonic.
    """
    md = cfg["data"]["metadata"]
    df = read_table(md["file"], md["sheet"])
    cmap = md["columns"]
    _need(df, list(cmap.values()), "metadata file")
    df = df.rename(columns={v: k for k, v in cmap.items()})[list(cmap.keys())]
    df["mnemonic"] = df["mnemonic"].astype(str)
    df["expected_sign"] = signs(df["expected_sign"]).fillna(0).astype(int)
    df["transform"] = df["transform"].astype(str).str.lower().str.strip()
    for c in ("description", "geography", "theme"):
        df[c] = df[c].fillna("").astype(str)
    return df.set_index("mnemonic")


def load_financial(cfg, log=print):
    """The financial variables you chose from the bank file (financial.columns): their quarterly changes, log growth
    (x100) for a series that is always positive, plain change otherwise. Used by src/models/financial.py (an
    analysis of what explains the target; never in the forecasts).

    Returns:
        DataFrame (quarters x 'FIN.<column>'), empty when none are chosen.
    """
    cols = [c for c in ((cfg.get("financial") or {}).get("columns") or []) if c != cfg["data"]["bank"]["target_column"]]
    if not cols:
        return pd.DataFrame()
    b = cfg["data"]["bank"]
    fin = cfg.get("financial") or {}
    src, dcol = (fin["file"], fin.get("date_column") or "date") if fin.get("file") else (b["file"], b["date_column"])
    df = read_table(src, None if fin.get("file") else b["sheet"])     # financial.file: a system's data file
    miss = [c for c in cols if c not in df.columns]
    if miss:
        log(f"  financial variables not in the bank file, left out: {miss}")
    out, measured = {}, {}
    df = drop_undated(df, dcol, "bank file", log)
    q = to_quarters(df[dcol])
    for c in [c for c in cols if c in df.columns]:
        v = pd.Series(to_number(df[c])[0].values, index=q)
        v = v.groupby(level=0).last() if str(b.get("frequency") or "Q").upper() == "M" and not fin.get("file") \
            else v[~v.index.duplicated(keep="last")]
        v = v.sort_index().loc[:pd.Period(cfg["sample"]["hist_end"], freq="Q")]
        pos = v.dropna()
        grow = bool(len(pos) and (pos > 0).all())
        out[f"FIN.{c}"] = (np.log(v).diff() * 100) if grow else v.diff()
        measured[f"FIN.{c}"] = "growth" if grow else "change"
    F = pd.DataFrame(out)
    if len(F.columns):
        log(f"  financial variables (an analysis of what explains the target, not in the forecasts): {list(F.columns)}")
    F.attrs["measured"] = measured                      # 'growth' (log growth x100) or 'change' per column
    return F


def drop_duplicates(macro, meta, log=print):
    """A variable listed twice (two metadata rows, or two columns of a scenario file) would be ambiguous: keep the
    first and say which. Two rows typically come from a literature master whose macro_names gives two of its codes
    the same your_name, or from a metadata file with a repeated row.

    Returns:
        (macro, meta) without duplicates.
    """
    dup = meta.index[meta.index.duplicated()]
    if len(dup):
        log(f"  {len(set(dup))} variable(s) have more than one metadata row; the first row is used: "
            f"{sorted(set(map(str, dup)))[:8]} (check your metadata, or your_name in the master's macro_names)")
        meta = meta[~meta.index.duplicated(keep="first")]
    for k, d in macro.items():
        dc = d.columns[d.columns.duplicated()]
        if len(dc):
            log(f"  scenario {k}: {len(set(dc))} column(s) appear more than once; the first is used: "
                f"{sorted(set(map(str, dc)))[:8]}")
            macro[k] = d.loc[:, ~d.columns.duplicated(keep="first")]
    return macro, meta


def add_constructed(cfg, macro, meta):
    """Build the variables listed under data.constructed in every scenario.

    Args:
        macro: dict scenario -> DataFrame (updated).
    """
    for c in cfg["data"].get("constructed") or []:
        try:
            for name in macro:
                env = {"log": np.log, "exp": np.exp}
                d = macro[name]
                expr = str(c["expression"])
                # only the columns the expression names, without the frame's attrs: pandas copies attrs once per
                # column inside eval, which on a wide frame made every call slow (the system's scenarios call it a lot)
                sub = d[[k for k in d.columns if isinstance(k, str) and k in expr]]
                sub.attrs = {}
                d[c["name"]] = sub.eval(expr, local_dict=env, engine="python")
        except Exception as e:
            log(f"  constructed variable {c.get('name')} skipped: {e}")
            continue
        meta.loc[c["name"]] = {"description": c.get("description", c["name"]), "geography": c.get("geography", ""),
                               "theme": c.get("theme", "Constructed"), "transform": c.get("transform", "diff"),
                               "expected_sign": int(c.get("expected_sign", 0))}
    return macro, meta


class Context:
    """Everything both approaches need: target, macro data, metadata, sample indices."""

    def __init__(self, cfg):
        """Load and align everything a run needs: target, organic growth, scenarios, metadata, literature
        table, dummies and the estimation window.

        Args:
            cfg: configuration from load_config.
        """
        self.cfg = cfg
        level = load_bank(cfg)
        self.level = level
        from . import zeros
        self.zero_info = zeros.info(level, cfg, level.attrs.get("leading_zeros", 0))
        self.financial = load_financial(cfg, log)
        _zl = zeros.describe(self.zero_info, level.index[0] if len(level) else None)
        if _zl:
            log(_zl)
        from . import target as tg
        tcfg = cfg.setdefault("target", {})
        tcfg["form"] = tg.resolve(tcfg.get("transform", "auto"), level)
        if tcfg["form"] in tg.BOUNDED:                  # a rate: its units and how exact 0 and 1 are handled
            sc_ = tg.rate_scale(level)
            eps_ = float(tcfg.get("bound_eps", 1e-4))
            tg.set_form(tcfg["form"], scale=sc_, eps=eps_)
            nb_ = int(((level / sc_ <= eps_) | (level / sc_ >= 1 - eps_)).sum())
            log(f"  target modelled as {tg.NAMES[tcfg['form']]}: z = {tg.state_name()}"
                f" (the data is in {'percent' if sc_ == 100 else 'fractions'})"
                + (f"; {nb_} quarter(s) at 0 or 1 moved inside by {eps_:g} - with many zeros, compare the "
                   "fractional-response and two-part models" if nb_ else ""))
        else:
            tg.set_form(tcfg["form"])
        self.target_form = tg.form()                    # carries a rate's scale and eps (probit/logit)
        self.y = organic_growth(cfg, level)
        # organic level in the space where changes add up: ln(L) for dlog targets, L for diff targets
        self.logL = tg.state(level.iloc[0]) + self.y.fillna(0).cumsum()
        self.macro = load_macro(cfg)
        self.meta = load_metadata(cfg)
        self.macro, self.meta = add_constructed(cfg, self.macro, self.meta)
        self.macro, self.meta = drop_duplicates(self.macro, self.meta, log)
        from ..models import literature as lit          # the literature table: names, signs, include flags
        self.lit_table = lit.load(cfg)
        if self.lit_table is not None:                  # a concept whose series is not in your macro data: not used
            cols = set().union(*[set(d.columns) for d in self.macro.values()])
            gone = self.lit_table["active"] & ~self.lit_table["mnemonic"].isin(cols)
            if gone.any():
                log(f"  {int(gone.sum())} literature concept(s) map to a series not in your macro data and are not used: "
                    f"{list(self.lit_table.loc[gone, 'concept_id'])[:6]}")
                self.lit_table.loc[gone, "active"] = False
        if self.lit_table is not None and (cfg.get("literature") or {}).get("apply_signs_to_metadata", True):
            self.meta = lit.apply_signs(self.meta, self.lit_table, log)
        self.base = self.macro[cfg["data"]["macro"]["base_scenario"]]
        fe_ = cfg.get("features") or {}
        if fe_.get("deflator") and fe_["deflator"] not in self.base.columns:   # not in your data: not used
            log(f"  deflator '{fe_['deflator']}' is not in the macro data: not used (no real, deflated forms)")
            fe_["deflator"] = None
        unknown = [c for c in self.base.columns if c not in self.meta.index]
        if unknown:
            log(f"  {len(unknown)} macro columns have no metadata row and are ignored (e.g. {unknown[:3]})")
        hist_end = pd.Period(cfg["sample"]["hist_end"], freq="Q")
        self.idx = self.y.index                      # history quarters
        self.hist = self.base.reindex(self.idx)
        es = pd.Period(cfg["sample"]["estimation_start"], freq="Q")
        ok = np.flatnonzero(self.y.notna().values)
        first = int(ok[0]) + 1 if len(ok) else 0      # a change and its lag are both available
        want = int(np.searchsorted(self.idx, es)) if len(self.idx) else 0
        self.est0 = max(want, min(first, len(self.idx) - 1))
        if self.est0 != want or es not in self.idx:
            log(f"  estimation start {es} moved to {self.idx[self.est0]}: the first quarter with the target's change "
                "and its lag (the series starts later)")
            cfg["sample"]["estimation_start"] = str(self.idx[self.est0])
        self.end = int(np.where(self.idx == hist_end)[0][0]) if hist_end in self.idx else len(self.idx) - 1
        tg.set_reference(float(self.logL.iloc[self.end]) if len(self.logL) else 0.0)
        if len(self.idx) and hist_end > self.idx[-1]:     # the latest quarter(s) not reported yet for this target
            log(f"  history end {hist_end} moved to {self.idx[-1]}: the target's last reported quarter "
                "(its forecasts start the quarter after)")
            cfg["sample"]["hist_end"] = str(self.idx[-1])
        self.dummies = pd.DataFrame({f"D_{q}": (self.idx == pd.Period(q, freq="Q")).astype(float)
                                     for q in cfg["sample"]["dummy_quarters"]}, index=self.idx)
        from ..features import factors                  # theme factors: one index per theme (FAC.<THEME>)
        self.factor_table, self.factor_loadings = factors.attach(cfg, self, log)
        self.macro, self.meta = drop_duplicates(self.macro, self.meta, log)   # again: rows added since
        self.base = self.macro[cfg["data"]["macro"]["base_scenario"]]
        self.hist = self.hist.loc[:, ~self.hist.columns.duplicated(keep="first")]
        if len(self.factor_table):
            log(f"  theme factors: {len(self.factor_table)} ({', '.join(self.factor_table['mnemonic'])})")
