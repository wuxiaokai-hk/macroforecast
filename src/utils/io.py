"""Read the bank, event, macro and metadata files using the names given in the config."""
import os

import numpy as np
import pandas as pd


def log(msg):
    """Print a progress message immediately (also captured by the trace).

    Args:
        msg: text.
    """
    print(msg, flush=True)


def read_table(path, sheet=None):
    """Read a CSV or Excel file.

    Args:
        path: file. sheet: Excel sheet name or index (None = first).

    Returns:
        DataFrame.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, sheet_name=sheet if sheet is not None else 0)
    return pd.read_csv(path)


def to_quarters(values):
    """'2020Q1', '2020 Q1', '2020-03-31', datetime ... -> quarterly PeriodIndex.

    Args:
        values: dates or quarter labels.
    """
    s = pd.Series(values).astype(str).str.strip()
    if s.str.match(r"^\d{4}\s*[Qq]\d$").all():
        return pd.PeriodIndex(s.str.replace(" ", "").str.upper(), freq="Q")
    return pd.PeriodIndex(pd.to_datetime(s), freq="Q")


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
    s = pd.to_numeric(df[b["target_column"]], errors="coerce")
    s.index = to_quarters(df[b["date_column"]])
    s = s.groupby(level=0).last() if b["frequency"].upper() == "M" else s[~s.index.duplicated(keep="last")]
    s = s.sort_index().loc[:pd.Period(cfg["sample"]["hist_end"], freq="Q")].dropna()
    from . import zeros
    s, n = zeros.trim_leading(s, cfg)                 # zeros before the series starts are not observations
    s.attrs["leading_zeros"] = n
    return s


def organic_growth(cfg, level):
    """y_t = ln((L_t - A_t) / L_{t-1}) for a dlog target, (L_t - A_t) - L_{t-1} for a diff target;
    A_t = inorganic events in quarter t."""
    from . import target as tg
    y = tg.growth(level)
    e = cfg["data"]["events"]
    if e["file"] and os.path.exists(e["file"]):
        ev = read_table(e["file"], e["sheet"])
        _need(ev, [e["date_column"], e["series_column"], e["amount_column"]], "events file")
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
        idx = to_quarters(df[m["date_column"]])
        df = df.drop(columns=m["date_column"]).apply(pd.to_numeric, errors="coerce")
        df.index = idx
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
    q = to_quarters(df[b["date_column"]])
    for c in [c for c in cols if c in df.columns]:
        v = pd.Series(pd.to_numeric(df[c], errors="coerce").values, index=q)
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
                macro[name][c["name"]] = macro[name].eval(c["expression"], local_dict=env, engine="python")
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
