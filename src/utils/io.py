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


def to_number(values):
    """Numbers written as text -> floats: '1,234.5', '$1,200', '2.5%', '(120)' (negative), ' 12 ', 'n/a' (missing).

    '2.5%' becomes 2.5 (the column keeps its percent units). Values that are not numbers become missing.

    Returns:
        (float Series, number of non-empty values that could not be read)
    """
    s = pd.Series(values)
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float), 0
    t = s.astype(str).str.strip().str.replace("\u00a0", "", regex=False)
    miss = t.str.lower().isin(_MISSING) | s.isna()
    neg = t.str.startswith("(") & t.str.endswith(")")
    u = t.str.replace(r"[()$€£¥%\s]", "", regex=True).str.replace(",", "", regex=False)
    out = pd.to_numeric(u.where(~miss), errors="coerce")
    out = out.where(~neg, -out)
    bad = int((out.isna() & ~miss).sum())
    return out.astype(float), bad


def _numberish(col):
    """True for a text column that holds numbers written as text (most non-empty values read as numbers)."""
    if pd.api.types.is_numeric_dtype(col) or col.dtype == bool:
        return False
    t = col.dropna().astype(str).str.strip()
    t = t[~t.str.lower().isin(_MISSING)]
    if len(t) == 0:
        return False
    ok = t.str.match(_NUM_RE)
    return ok.mean() >= 0.8 and t.str.contains(r"\d").mean() >= 0.8


def read_table(path, sheet=None):
    """Read a CSV or Excel file, the way people save them.

    CSV: UTF-8 (with or without a byte-order mark) or Windows / Latin-1 encodings; comma, semicolon, tab or '|'
    separators. Both: column names without surrounding spaces; empty rows and columns dropped; numbers written as
    text ('1,234', '2.5%', '(120)', 'n/a') read as numbers.

    Args:
        path: file. sheet: Excel sheet name or index (None = first).

    Returns:
        DataFrame.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        df = pd.read_excel(path, sheet_name=sheet if sheet is not None else 0)
    else:
        df, err = None, None
        for enc in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                with open(path, encoding=enc) as fh:
                    head = fh.read(20000)
            except UnicodeDecodeError as ex:
                err = ex
                continue
            sep = _separator(head)
            # European files (';' between columns) write decimals with ',' and thousands with '.'
            kw = {"sep": sep, "decimal": ",", "thousands": "."} if sep == ";" else {"sep": sep}
            try:
                df = pd.read_csv(path, encoding=enc, **kw)
            except pd.errors.ParserError:
                df = pd.read_csv(path, encoding=enc, sep=sep, engine="python", on_bad_lines="skip", **{
                    k: v for k, v in kw.items() if k != "sep"})
            break
        if df is None:
            raise err
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    df = df.loc[:, [not (str(c).startswith("Unnamed:") and df[c].isna().all()) for c in df.columns]]
    df = df.dropna(how="all").reset_index(drop=True)
    for c in df.columns:
        if _numberish(df[c]):
            df[c] = to_number(df[c])[0]
    return df


def _separator(text):
    """The column separator of a CSV: the one that splits the first lines into the same number of columns."""
    lines = [ln for ln in text.splitlines()[:30] if ln.strip()]
    best, score = ",", -1
    for sep in (",", ";", "\t", "|"):
        counts = [ln.count(sep) for ln in lines]
        if not counts or counts[0] == 0:
            continue
        same = sum(c == counts[0] for c in counts) / len(counts)
        sc = same * 10 + min(counts[0], 50) / 50 + (0.5 if sep != "," else 0)   # a real ';' beats commas in numbers
        if same >= 0.8 and sc > score:
            best, score = sep, sc
    return best


def parse_quarters(values):
    """Dates or quarter labels -> quarterly PeriodIndex, NaT where a value is not a date (a footnote, a blank).

    Reads '2020Q1', '2020 Q1', '2020-Q1', 'Q1 2020', 'Q1-2020', '2020-03-31', '31/03/2020', 'Mar 2020', '2020-03',
    datetimes and Excel date numbers.
    """
    s = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.PeriodIndex(s, freq="Q")
    if pd.api.types.is_numeric_dtype(s) and s.dropna().between(20000, 80000).all() and s.notna().any():
        return pd.PeriodIndex(pd.to_datetime(s, unit="D", origin="1899-12-30"), freq="Q")   # Excel date numbers
    t = s.astype(str).str.strip().str.upper()
    q = t.str.extract(r"^(\d{4})\s*[-/ ]?\s*Q([1-4])$")
    q2 = t.str.extract(r"^Q([1-4])\s*[-/ ]?\s*(\d{4})$")
    lab = pd.Series([f"{a}Q{b}" if isinstance(a, str) else (f"{d}Q{c}" if isinstance(c, str) else None)
                     for a, b, c, d in zip(q[0], q[1], q2[0], q2[1])], index=t.index)
    out = pd.Series(pd.NaT, index=t.index, dtype=object)
    if lab.notna().any():
        out[lab.notna()] = [pd.Period(x, freq="Q") for x in lab[lab.notna()]]
    rest = lab.isna() & ~t.str.lower().isin(_MISSING)
    if rest.any():
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = pd.to_datetime(t[rest], errors="coerce", format="mixed", dayfirst=False)
            slash = t[rest].str.match(r"^\d{1,2}/\d{1,2}/\d{4}$")
            if slash.any():                           # 31/03/2020: day first when the first number is > 12
                first = t[rest][slash].str.split("/").str[0].astype(int)
                if (first > 12).any():
                    d[slash] = pd.to_datetime(t[rest][slash], errors="coerce", dayfirst=True)
        ok = d.notna()
        out[d[ok].index] = list(pd.PeriodIndex(d[ok], freq="Q"))
    return pd.PeriodIndex([x if isinstance(x, pd.Period) else pd.NaT for x in out], freq="Q")


def to_quarters(values):
    """'2020Q1', '2020 Q1', '2020-03-31', datetime ... -> quarterly PeriodIndex (see parse_quarters).

    Raises:
        ValueError: values that are not dates, with examples (drop_undated() removes footnote rows first).
    """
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
    df["expected_sign"] = pd.to_numeric(df["expected_sign"], errors="coerce").fillna(0).astype(int)
    df["transform"] = df["transform"].astype(str).str.lower().str.strip()
    for c in ("description", "geography", "theme"):
        df[c] = df[c].fillna("").astype(str)
    return df.set_index("mnemonic")


def load_financial(cfg, log=print):
    """The financial variables you chose from the bank file (financial.columns): their quarterly changes, log growth
    (x100) for a series that is always positive, plain change otherwise. Used by src/models/financial.py.

    Returns:
        DataFrame (quarters x 'FIN.<column>'), empty when none are chosen.
    """
    cols = [c for c in ((cfg.get("financial") or {}).get("columns") or []) if c != cfg["data"]["bank"]["target_column"]]
    if not cols:
        return pd.DataFrame()
    b = cfg["data"]["bank"]
    df = read_table(b["file"], b["sheet"])
    miss = [c for c in cols if c not in df.columns]
    if miss:
        log(f"  financial variables not in the bank file, left out: {miss}")
    out = {}
    df = drop_undated(df, b["date_column"], "bank file", log)
    q = to_quarters(df[b["date_column"]])
    for c in [c for c in cols if c in df.columns]:
        v = pd.Series(to_number(df[c])[0].values, index=q)
        v = v.groupby(level=0).last() if b["frequency"].upper() == "M" else v[~v.index.duplicated(keep="last")]
        v = v.sort_index().loc[:pd.Period(cfg["sample"]["hist_end"], freq="Q")]
        pos = v.dropna()
        out[f"FIN.{c}"] = (np.log(v).diff() * 100) if len(pos) and (pos > 0).all() else v.diff()
    F = pd.DataFrame(out)
    if len(F.columns):
        log(f"  financial variables (their values at each forecast origin, direct forecasts): {list(F.columns)}")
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
