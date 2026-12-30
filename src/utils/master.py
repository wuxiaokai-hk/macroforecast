"""One master file for every target's literature workbook and macro metadata (literature_master.xlsx).

The master holds, for many targets, what the project otherwise reads from two files per target:

    sheet        columns                                                           becomes
    models       target + model, source, variable, transform, lag, expected_sign, core     the workbook's 'models'
    concepts     target + concept_id, concept, ..., series_name, notes                    the workbook's 'concepts'
    settings     target + setting, value, meaning                                       the workbook's 'settings'
    references   short, reference, link, used_by (targets, comma separated)             the workbook's 'references'
    how_to_fill  target + line                                                          the workbook's 'how to fill'
    metadata     target + mnemonic, description, geography, theme, transform,           macro_metadata_<target>.csv
                 expected_sign, sign_reason, ...
    targets, sign_matrix, README: summaries, ignored here.

Point the config at it in either way:

    literature:
      master: config/literature_master.xlsx     # workbook AND metadata from the master
      target: mortgage_loans                    # which target's rows (default: run_name)

or give the master as literature.workbook and/or data.metadata.file (each is then taken from the master).
The target's rows are written as ordinary files to outputs/<run>/inputs/master/ (only when they changed), and
the rest of the project reads those, so every model, the pre-flight check and the cache work unchanged.

Your macro names in ONE place: the master's `macro_names` sheet (code, description, ..., your_name) lists every macro
series the master uses, under the master's own code (e.g. HPI.ON). Write the name of the same
series in your macro files in `your_name` (blank = the same as the code). The map is applied to every target's
metadata, to every literature concept (series_name), and to the config's deflator, constructed series and
same-growth drivers, so data from any provider runs without editing anything else. `literature.names:` can point to
a separate file with the columns code and your_name instead (it wins over the sheet). A series your macro file does
not have (under its code or your_name) is simply not used: blank = you do not have it, unless your file uses the
master's codes.

Your financial data in ONE place: the `target_names` sheet lists every target of the master (mortgage_loans, NIM,
...). Write the name of the column in your data in `your_name`; blank = you do not have it, and it is skipped. You
may forecast only a few of them.

The master built by Bank-Financial-Analysis (litbuild.py) works as it is: its derived sheets are Excel formulas stored
with their values (pandas reads the values), target_names has form (dlog / diff) and units, concepts.include is
already 'no' for a series not in your data, and metadata rows it marks 'not used: not in your data' (no your_name) are
left out of the target's metadata here, as are its helper columns (concept_row, sign_input, sign_input_reason,
reason_base). Its macro_names also holds one sign column per target; those columns are not read here (the signs
are already in metadata).

Adding what the master does not have (rows at the bottom, `source` left empty):
    target_names  a new target: target (a new name), your_name, form (dlog for balances, diff for rates), units,
                  label, and like = an existing target whose literature and expected signs it borrows (blank = no
                  literature: every macro series is a candidate with a free sign).
    macro_names   a new macro series: your_name (and code if you like), description, geography, theme, transform,
                  expected_sign (for every target) and signs_by_target ("mortgage_loans:+1; deposits:-1") to
                  override it target by target.
"""
import os
import re

import pandas as pd

from .io import parse_sign, signs

NAMES_SHEET = "macro_names"
TARGET_SHEET = "target_names"

# helper columns of the Bank-Financial-Analysis master's metadata (the pieces of its sign formula): not metadata
HELPER_META = ("concept_row", "sign_input", "sign_input_reason", "reason_base")

WB_SHEETS = {"models": "models", "concepts": "concepts", "settings": "settings", "how_to_fill": "how to fill"}


_CACHE = {}


def _sheets(path):
    """Every sheet of an Excel file (cached by path and modification time: the master is read once per run)."""
    try:
        key = (os.path.abspath(path), os.path.getmtime(path))
    except OSError:
        return {}
    if key not in _CACHE:
        try:
            _CACHE.clear()
            _CACHE[key] = {str(k).strip().lower(): _clean(str(k).strip().lower(), v)
                           for k, v in pd.read_excel(path, sheet_name=None).items()}
        except Exception:
            return {}
    return {k: v.copy() for k, v in _CACHE[key].items()}


def _clean(name, df):
    """A master sheet as people edit it: blank rows dropped, text trimmed, signs typed as '+' / 'negative' read as
    1 / -1, exact repeated rows dropped, and a concept (or code) listed twice for a target: the first row."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all")
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith(("str", "string")):
            df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    for c in [c for c in df.columns if c.lower() == "expected_sign"]:
        df[c] = signs(df[c])
    df = df.drop_duplicates()
    key = {"concepts": ["target", "concept_id"], "macro_names": ["code"], "target_names": ["target"]}.get(name)
    if key and all(k in df.columns for k in key):
        kk = df[key].astype(str).apply(lambda col: col.str.strip().str.lower())
        rep = kk.duplicated(keep="first") & df[key].notna().all(axis=1)
        if rep.any():
            print(f"  master sheet '{name}': {int(rep.sum())} row(s) repeat a {'/'.join(key)} already listed: the "
                  f"first is used (e.g. {df.loc[rep, key[-1]].astype(str).head(3).tolist()})", flush=True)
            df = df[~rep]
    return df.reset_index(drop=True)


VIEW = "view: your name"          # formula columns that show the macro_names map (read only, ignored by the code)


def _norm(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df[[c for c in df.columns if not c.lower().startswith("view:")]]
    if "moodys_name" in df.columns and "series_name" not in df.columns:   # older name of the series column
        df = df.rename(columns={"moodys_name": "series_name"})
    return df


def is_master(path):
    """True when path is an Excel file whose models or metadata sheet has a 'target' column."""
    if not path or not str(path).lower().endswith((".xlsx", ".xlsm", ".xls")) or not os.path.exists(path):
        return False
    s = _sheets(path)
    return any(n in s and "target" in [str(c).strip().lower() for c in s[n].columns] for n in ("models", "metadata"))


def targets(path):
    """The targets in a master file, with what each one has."""
    s = _sheets(path)
    rows = {}
    for n in ("models", "concepts", "metadata"):
        if n in s:
            d = _norm(s[n])
            if "target" in d:
                for t, g in d.groupby(d["target"].astype(str).str.strip()):
                    rows.setdefault(t, {"target": t})[n] = len(g)
    for r in target_rows(path).itertuples():         # targets you added in target_names
        if r.new and _match(list(rows), r.target) is None:
            like = _match(list(rows), r.like) if r.like else None
            base = dict(rows.get(like, {})) if like else {"metadata": 1}
            rows[r.target] = {**base, "target": r.target, "like": like or ""}
    return pd.DataFrame(list(rows.values())).fillna(0)


def name_map(master=None, names_file=None):
    """{master code: your name} from the master's macro_names sheet and/or a names file (the file wins).
    Rows with an empty your_name, or your_name equal to the code, are left out."""
    out = {}
    srcs = []
    if master and is_master(master):
        sh = _sheets(master)
        if NAMES_SHEET in sh:
            srcs.append(sh[NAMES_SHEET])
    if names_file:
        if not os.path.exists(names_file):
            raise ValueError(f"literature.names: {names_file} not found")
        srcs.append(pd.read_csv(names_file) if names_file.lower().endswith(".csv") else pd.read_excel(names_file))
    for d in srcs:
        d = _norm(d)
        cols = {c.lower(): c for c in d.columns}
        c_code, c_name = cols.get("code") or cols.get("mnemonic"), cols.get("your_name")
        if not (c_code and c_name):
            raise ValueError("the names map needs the columns code and your_name")
        for a, b in zip(d[c_code], d[c_name]):
            a, b = str(a).strip(), ("" if pd.isna(b) else str(b).strip())
            if a and a.lower() != "nan" and b and b != a:
                out[a] = b
    return out


def rename_expr(text, names):
    """Replace master codes inside an expression or name (whole tokens only: letters, digits, _ and . around)."""
    if not names or not isinstance(text, str):
        return text
    for a in sorted(names, key=len, reverse=True):
        text = re.sub(r"(?<![A-Za-z0-9_.])" + re.escape(a) + r"(?![A-Za-z0-9_])", names[a], text)
    return text


def _rename_meta(m, names):
    if names and "mnemonic" in m:
        m = m.copy()
        m["mnemonic"] = m["mnemonic"].map(lambda v: names.get(str(v).strip(), v))
    return m


def _rename_concepts(c, names):
    col = "series_name" if "series_name" in c else "moodys_name" if "moodys_name" in c else None
    if names and col:
        c = c.copy()
        c[col] = c[col].map(lambda v: names.get(str(v).strip(), v) if isinstance(v, str) else v)
    return c


def _rename_settings(st, names):
    """Series codes written in the settings sheet's values (e.g. ecm_deflator: CPI.ON)."""
    if names and "value" in st:
        st = st.copy()
        st["value"] = st["value"].map(lambda v: rename_expr(v, names) if isinstance(v, str) else v)
    return st


def _match(names, target):
    """The master's spelling of target (case, spaces, hyphens and underscores ignored)."""
    key = lambda x: str(x).strip().lower().replace(" ", "_").replace("-", "_")
    m = {key(n): n for n in names}
    return m.get(key(target))


FILLER = {"balance", "balances", "bal", "amount", "outstanding", "total", "level", "value", "portfolio", "loan", "loans"}


def guess(names, col):
    """The master target a series most likely is: the same name (case, spaces, hyphens ignored), or the same once
    words like 'balance' or 'loans' and plurals are ignored (mortgage_balance -> mortgage, deposit_balance ->
    deposits; mortgage_rate is not mortgage). None when no single target fits."""
    hit = _match(names, col)
    if hit:
        return hit

    def key(x):
        w = [t for t in re.split(r"[^0-9a-z]+", str(x).lower()) if t and t not in FILLER]
        return "_".join(t[:-1] if t.endswith("s") and len(t) > 3 else t for t in w)
    k = key(col)
    same = [n for n in names if k and key(n) == k]
    return same[0] if len(same) == 1 else None


def _blank(v):
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip().lower() == "nan" else str(v).strip()


def target_rows(path):
    """The target_names sheet: target, your_name, form, units, label, like, new (True for rows you added)."""
    sh = _sheets(path) if path and is_master(path) else {}
    if TARGET_SHEET not in sh:
        return pd.DataFrame(columns=["target", "your_name", "form", "units", "label", "like", "new"])
    d = _norm(sh[TARGET_SHEET])
    out = pd.DataFrame({k: (d[k].map(_blank) if k in d else "") for k in
                        ("target", "your_name", "form", "units", "label", "like", "source")})
    out = out[(out["target"] != "") | (out["your_name"] != "")]
    out["target"] = [t or y for t, y in zip(out["target"], out["your_name"])]
    out["new"] = out["source"] != "master"
    return out.drop(columns="source").reset_index(drop=True)


def new_macro(path):
    """Macro series you added to macro_names (rows whose source is not 'master'): one row per series, with
    mnemonic (code, else your_name), description, geography, theme, transform and the signs."""
    sh = _sheets(path) if path and is_master(path) else {}
    if NAMES_SHEET not in sh:
        return pd.DataFrame()
    d = _norm(sh[NAMES_SHEET])
    if "source" not in d:
        return pd.DataFrame()
    d = d[d["source"].map(_blank) != "master"]
    rows = []
    for _, r in d.iterrows():
        code, yn = _blank(r.get("code")), _blank(r.get("your_name"))
        if not (code or yn):
            continue
        rows.append({"mnemonic": code or yn, "description": _blank(r.get("description")) or (code or yn),
                     "geography": _blank(r.get("geography")), "theme": _blank(r.get("theme")) or "Other",
                     "transform": _blank(r.get("transform")) or "dlog",
                     "expected_sign": parse_sign(r.get("expected_sign")),
                     "signs_by_target": _blank(r.get("signs_by_target"))})
    return pd.DataFrame(rows)


def _sign_for(row, target):
    for part in re.split(r"[;,]", row["signs_by_target"] or ""):
        if ":" in part:
            t, v = part.split(":", 1)
            if _match([t.strip()], target) or t.strip().lower() == "all":
                try:
                    return int(float(v.strip().replace("+", "")))
                except ValueError:
                    pass
    s = row["expected_sign"]
    return 0 if s is None or pd.isna(s) else int(s)


def extract(path, target, folder, names=None):
    """Write one target's workbook and metadata from the master.

    Args:
        path: the master .xlsx. target: target name. folder: where to write.
        names: {master code: your name} (see name_map); default: the master's macro_names sheet.

    Returns:
        dict workbook=<xlsx or None>, metadata=<csv or None>, target=<the master's name for it>.

    Raises:
        ValueError naming the targets the master has when target is not one of them.
    """
    s = _sheets(path)
    tset = set()
    for n in ("models", "concepts", "metadata"):
        if n in s and "target" in _norm(s[n]):
            tset |= set(_norm(s[n])["target"].dropna().astype(str).str.strip())
    _k = lambda x: str(x).strip().lower().replace(" ", "_").replace("-", "_")
    first = {}
    for x in sorted(tset, key=lambda x: (x != x.lower(), x)):    # one spelling per target ('Mortgage ' = 'mortgage')
        first.setdefault(_k(x), x)
    tset = set(first.values())
    tr = target_rows(path)
    added = {r.target: r for r in tr.itertuples() if r.new and _match(tset, r.target) is None}
    if not target:
        raise ValueError(f"{os.path.basename(path)} is a master file: say which target with literature.target "
                         f"(it has: {', '.join(sorted(tset | set(added)))})")
    t = _match(tset, target)
    like = None
    if t is None:                                    # a target you added in target_names
        t = _match(list(added), target)
        if t is None:
            raise ValueError(f"target '{target}' is not in {os.path.basename(path)}; set literature.target to one "
                             f"of: {', '.join(sorted(tset | set(added)))} (in Python: master_target=...; or add it to the "
                             f"target_names sheet)")
        like = _match(tset, added[t].like) if added[t].like else None
        if added[t].like and like is None:
            raise ValueError(f"target_names: '{t}' is like '{added[t].like}', which is not a target of the master")
    os.makedirs(folder, exist_ok=True)
    names = name_map(path) if names is None else names

    src = like or t                                  # whose rows: the target's own, or those of the one it is like
    generic = t in added and like is None

    def rows(name):
        d = _norm(s[name])
        d = d[d["target"].map(_k) == (None if generic else _k(src))].drop(columns="target")
        return d.reset_index(drop=True)

    out = {"workbook": None, "metadata": None, "target": t, "like": like, "generic": generic}
    if "models" in s and "concepts" in s and len(rows("models")):
        wb = {WB_SHEETS[k]: rows(k) for k in WB_SHEETS if k in s and "target" in _norm(s[k])}
        if "concepts" in wb:
            wb["concepts"] = _rename_concepts(wb["concepts"], names)
        if "settings" in wb:
            wb["settings"] = _rename_settings(wb["settings"], names)
        if "how to fill" in wb and "line" in wb["how to fill"]:
            wb["how to fill"] = wb["how to fill"][["line"]].rename(columns={"line": "How to fill this workbook"})
        if "references" in s:
            r = _norm(s["references"])
            if "used_by" in r:
                used = r["used_by"].fillna("").astype(str).str.split(",").map(lambda xs: {x.strip() for x in xs})
                r = r[used.map(lambda u: t in u)].drop(columns="used_by")
            wb["references"] = r.reset_index(drop=True)
        f = os.path.join(folder, f"{t}_literature_workbook.xlsx")
        _write_if_changed(f, wb)
        out["workbook"] = f
    if "metadata" in s and "target" in _norm(s["metadata"]):
        if generic:                                  # no literature: every series of the master, sign free
            m = _norm(s["metadata"]).drop(columns="target").drop_duplicates("mnemonic")
            m = m[[c for c in ("mnemonic", "description", "geography", "theme", "transform") if c in m]]
            m = m.assign(expected_sign=0).reset_index(drop=True)
        else:
            m = rows("metadata")
        if "sign_reason" in m:                       # series the master marks as not in your data (no your_name)
            m = m[~m["sign_reason"].astype(str).str.startswith("not used")]
        m = m.drop(columns=[c for c in HELPER_META if c in m])
        m = m[[c for c in m.columns if c in ("mnemonic", "expected_sign") or m[c].notna().any()]]   # other targets' columns
        nm = new_macro(path)
        if len(nm):                                  # series you added in macro_names
            nm = nm.assign(expected_sign=[_sign_for(r, t) for _, r in nm.iterrows()])
            nm = nm[~nm["mnemonic"].isin(set(m["mnemonic"].astype(str)))]
            m = pd.concat([m, nm.drop(columns="signs_by_target")], ignore_index=True)
        m = _rename_meta(m, names)
        if len(m):
            f = os.path.join(folder, f"macro_metadata_{t}.csv")
            text = m.to_csv(index=False)
            if not (os.path.exists(f) and open(f, encoding="utf-8").read() == text):
                with open(f, "w", encoding="utf-8", newline="") as fh:
                    fh.write(text)
            out["metadata"] = f
    return out


def _write_if_changed(f, sheets):
    """Write the workbook only when its content changed (keeps the file hash, and so the cache, stable)."""
    if os.path.exists(f):
        try:
            old = pd.read_excel(f, sheet_name=None)
            if set(old) == set(sheets) and all(
                    old[k].fillna("").astype(str).values.tolist() == sheets[k].fillna("").astype(str).values.tolist()
                    and list(old[k].columns) == list(sheets[k].columns) for k in sheets):
                return
        except Exception:
            pass
    with pd.ExcelWriter(f) as w:
        for name, d in sheets.items():
            d.to_excel(w, sheet_name=name, index=False)


def resolve(path, kind, target, folder):
    """path if it is an ordinary file; the target's extracted file if path is a master.

    Args:
        kind: "workbook" or "metadata". target: target name. folder: where extracted files go.
    """
    if not is_master(path):
        return path
    f = extract(path, target, folder)[kind]
    if f is None:
        raise ValueError(f"{os.path.basename(path)} has no {kind} rows for target '{target}'")
    return f


def apply(cfg, folder):
    """Resolve literature.master / a master given as literature.workbook or data.metadata.file, in place.

    Args:
        cfg: configuration (paths already absolute). folder: where extracted files go.

    Returns:
        the target name used, or None when no master is involved.
    """
    lit = cfg.setdefault("literature", {})
    md = cfg["data"].setdefault("metadata", {})
    master = lit.get("master")
    if master:
        lit["workbook"] = lit.get("workbook") or master
        md["file"] = md.get("file") or master
    src_master = next((p for p in (master, lit.get("workbook"), md.get("file")) if is_master(p)), None)
    names = name_map(src_master, lit.get("names"))
    if names:
        rename_config(cfg, names)
    if not src_master:
        if names:                                    # plain workbook and metadata: renamed copies
            _rename_plain(cfg, names, folder)
        return None
    target = lit.get("target")
    if not target:                         # not given: the target column's name, else the run name, if the master has it
        src = lit["workbook"] if is_master(lit.get("workbook")) else md["file"]
        tnames = list(targets(src)["target"])
        tc = cfg["data"]["bank"].get("target_column")
        tr = target_rows(src)
        yours = {_blank(y).lower(): t for t, y in zip(tr["target"], tr["your_name"]) if y}
        mapped = ((cfg.get("targets") or {}).get("map") or {}).get(tc) or yours.get(str(tc).strip().lower())
        target = next((x for x in (mapped, tc, cfg.get("run_name")) if x and _match(tnames, x)), None) \
            or next((guess(tnames, x) for x in (tc, cfg.get("run_name")) if x and guess(tnames, x)), None) or mapped or tc
    used = None
    row = next((r for r in target_rows(src_master).itertuples() if _match([r.target], target or "")), None)
    if row is not None:                              # form, units and label from target_names (the config wins)
        tc_ = cfg.setdefault("target", {})
        if row.form and str(tc_.get("transform", "auto")).lower() in ("auto", "none", ""):
            tc_["transform"] = row.form
        if row.units and not tc_.get("units"):
            tc_["units"] = row.units
        if row.label and not tc_.get("label"):
            tc_["label"] = row.label
    if is_master(lit.get("workbook")):
        x = extract(lit["workbook"], target, folder, names)
        lit["workbook"], used = x["workbook"], x["target"]
        if x.get("generic"):                         # a target you added without 'like': every series, free sign
            cfg.setdefault("features", {})["require_sign_prior"] = False
        if lit["workbook"] is None:                  # metadata only: the theory-based models are off
            m = cfg.setdefault("models", {})
            m["literature"], m["hybrids"], m["same_growth"] = False, False, []
            aa = m.setdefault("auto_ardl", {})
            aa["on"] = [k for k in aa.get("on", ["core", "screen_first"]) if k != "core"] or ["screen_first"]
    if lit["workbook"]:                              # same-growth models: keep the concepts this target has
        ids = set(pd.read_excel(lit["workbook"], sheet_name="concepts")["concept_id"].astype(str).str.strip())
        m = cfg.setdefault("models", {})
        m["same_growth"] = [v for v in (m.get("same_growth") or [])
                            if not isinstance(v, str) or v in ids or "." in v]
    if is_master(md.get("file")):
        x = extract(md["file"], target, folder, names)
        if x["metadata"] is None:
            raise ValueError(f"{os.path.basename(md['file'])} has no metadata rows for target '{x['target']}': "
                             f"give its metadata file as data.metadata.file (the literature still comes from the master)")
        md["file"], used = x["metadata"], x["target"]
        md["sheet"] = None
    return used


def rename_config(cfg, names):
    """Master codes named in the config -> your names: deflator, constructed series, same-growth drivers, follow."""
    fe = cfg.get("features") or {}
    if fe.get("deflator"):
        fe["deflator"] = names.get(fe["deflator"], fe["deflator"])
    for c in (cfg["data"].get("constructed") or []):
        if isinstance(c, dict) and c.get("expression"):
            c["expression"] = rename_expr(c["expression"], names)
    m = cfg.get("models") or {}
    if m.get("same_growth"):
        m["same_growth"] = [rename_expr(v, names) if isinstance(v, str) else v for v in m["same_growth"]]


def _rename_plain(cfg, names, folder):
    """A plain literature workbook and metadata file with the names map applied (written to folder)."""
    os.makedirs(folder, exist_ok=True)
    lit, md = cfg["literature"], cfg["data"]["metadata"]
    if lit.get("workbook") and os.path.exists(lit["workbook"]):
        wb = pd.read_excel(lit["workbook"], sheet_name=None)
        if "concepts" in wb:
            wb["concepts"] = _rename_concepts(wb["concepts"], names)
        if "settings" in wb:
            wb["settings"] = _rename_settings(wb["settings"], names)
        f = os.path.join(folder, "literature_workbook_renamed.xlsx")
        _write_if_changed(f, wb)
        lit["workbook"] = f
    if md.get("file") and os.path.exists(md["file"]):
        from .io import read_table
        d = read_table(md["file"], md.get("sheet"))
        col = (md.get("columns") or {}).get("mnemonic", "mnemonic")
        if col in d:
            d[col] = d[col].map(lambda v: names.get(str(v).strip(), v))
            f = os.path.join(folder, "macro_metadata_renamed.csv")
            text = d.to_csv(index=False)
            if not (os.path.exists(f) and open(f, encoding="utf-8").read() == text):
                open(f, "w", encoding="utf-8", newline="").write(text)
            md["file"], md["sheet"] = f, None


def rename_tree(obj, names, skip=("file", "data", "metadata", "literature", "events", "master", "names", "folder", "output_dir")):
    """Master codes -> your names everywhere in a nested config (strings equal to a code, or expressions
    containing one); path-like keys are left alone."""
    if not names:
        return obj
    if isinstance(obj, dict):
        return {k: (v if k in skip else rename_tree(v, names, skip)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rename_tree(v, names, skip) for v in obj]
    if isinstance(obj, str):
        return names.get(obj.strip(), None) or rename_expr(obj, names)
    return obj


def write_names(names, folder):
    """The names map as a CSV (code, your_name), for runs that start from extracted files."""
    os.makedirs(folder, exist_ok=True)
    f = os.path.join(folder, "macro_names.csv")
    pd.DataFrame({"code": list(names), "your_name": list(names.values())}).to_csv(f, index=False)
    return f
