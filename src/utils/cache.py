"""Hash-based caching of pipeline steps.

Each step has a fingerprint made of named components, for example
    en_first = {features: <hash of the feature step>, config.en_first: <hash>, config.final_model: <hash>,
                code: <hash of the step's source files>}
The step's key is the hash of its components. If a result with that key is in the cache it is loaded
instead of recomputed. Downstream steps include upstream keys, so a change anywhere re-runs exactly the
steps that depend on it and nothing else.

Data are hashed by content after loading (not by file name), so renaming a file or a column that the
config maps does not invalidate the cache, while any change to a value does.
"""
import datetime as dt
import ast
import hashlib
import json
import os
import pickle
import time

import numpy as np
import pandas as pd

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _h(b):
    """SHA-256 hex digest of bytes.

    Args:
        b: bytes.

    Returns:
        str.
    """
    return hashlib.sha256(b).hexdigest()


def _norm(o):
    """Make equal settings hash equally: 5 == 5.0, tuples == lists, keys sorted by json.

    Args:
        o: any config-like object.
    """
    if isinstance(o, dict):
        return {str(k): _norm(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_norm(v) for v in o]
    if isinstance(o, bool) or o is None or isinstance(o, str):
        return o
    if isinstance(o, (int, float, np.integer, np.floating)):
        return float(o)
    return str(o)


def hash_obj(obj):
    """Stable hash of config-like objects (dicts, lists, numbers, strings).

    Args:
        obj: dict, list, number or string.
    """
    return _h(json.dumps(_norm(obj), sort_keys=True).encode())


def hash_frame(df):
    """Content hash of data: values and index. For a DataFrame the column labels count too (they are the
    variable mnemonics); a Series' own name does not, so renaming the balance column changes nothing.

    Args:
        df: DataFrame or Series.
    """
    if isinstance(df, pd.Series):
        df = df.rename(None).to_frame()
        cols = b""
    else:
        cols = json.dumps([str(c) for c in df.columns]).encode()
    rows = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    return _h(rows + cols)


def _code_only(src):
    """Python source without docstrings, comments and formatting (so documentation edits do not re-run steps).

    Args:
        src: source text of a module.

    Returns:
        normalised source text (the original text if it cannot be parsed).
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    for n in ast.walk(tree):
        b = getattr(n, "body", None)
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and b \
                and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant) \
                and isinstance(b[0].value.value, str):
            n.body = b[1:] or [ast.Pass()]
    return ast.unparse(tree)


def hash_code(*relpaths):
    """Hash of source files under src/ (so editing the code re-runs the step). Docstrings, comments and
    formatting are ignored: improving the documentation does not invalidate the cache.

    Args:
        relpaths: files or folders under src/.
    """
    m = hashlib.sha256()
    for rel in sorted(relpaths):
        with open(os.path.join(SRC, rel), encoding="utf-8") as f:
            m.update(rel.encode() + _code_only(f.read()).encode())
    return m.hexdigest()


class StepCache:
    """Hash-based cache of pipeline steps: a step is loaded from disk when the hash of its inputs,
    settings and code is unchanged, and recomputed otherwise.
    """
    def __init__(self, cache_dir, enabled=True, force=False, force_steps=()):
        """Create the cache.

        Args:
            cache_dir: folder for the pickles. enabled: False = always compute. force: recompute every step.
            force_steps: step names to recompute.
        """
        self.dir = cache_dir
        self.enabled = enabled
        self.force = force
        self.force_steps = set(force_steps or ())
        self.records = {}
        if self.enabled:
            try:
                os.makedirs(cache_dir, exist_ok=True)
                probe = os.path.join(cache_dir, f".write_test_{os.getpid()}")
                open(probe, "w").close()
                os.remove(probe)
            except OSError as e:                              # a read-only or shared folder: run without it
                print(f"  cache: cannot write to {cache_dir} ({e.strerror or e}): the cache is off for this run "
                      "(set cache.dir to a folder of your own to use it)", flush=True)
                self.enabled = False

    def run(self, step, components, fn, log=print):
        """Return fn()'s result, from cache when the fingerprint is unchanged.

        Args:
            step: step name (also the cache file name). components: dict of everything the step depends on
            (hashed). fn: function computing the result.
        """
        key = hash_obj(components)
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in step)[:80]
        path = os.path.join(self.dir, f"{safe}__{key[:16]}.pkl")
        t0 = time.time()
        forced = self.force or step in self.force_steps or step.split(":")[0] in self.force_steps
        obj, status = None, None
        if self.enabled and not forced and os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    obj = pickle.load(f)
                status = "cached"
            except Exception:                                 # noqa: BLE001 - half-written (a stopped run), or old
                try:
                    os.remove(path)
                except OSError:
                    pass
        if status is None:
            obj = fn()
            if self.enabled:
                tmp = f"{path}.{os.getpid()}.tmp"             # written whole, then moved: never a half-written file
                try:
                    with open(tmp, "wb") as f:
                        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
                    os.replace(tmp, path)
                except Exception as e:                        # noqa: BLE001 - disk full, unpicklable: not saved
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
                    log(f"  cache: step {step} not saved ({type(e).__name__}: {str(e)[:80]})")
            status = "forced" if forced else ("computed" if self.enabled else "computed (cache off)")
        self.records[step] = {"key": key, "status": status, "seconds": round(time.time() - t0, 2),
                              "components": {k: (v if isinstance(v, str) else hash_obj(v)) for k, v in components.items()}}
        log(f"  [{status:>8s}] {step:<28s} key {key[:10]}  ({self.records[step]['seconds']}s)")
        return obj

    def write_manifest(self, out_dir, log=print):
        """Save this run's fingerprints and report which components changed since the previous run.

        Args:
            out_dir: run output folder.
        """
        mpath = os.path.join(out_dir, "run_manifest.json")
        prev = {}
        if os.path.exists(mpath):
            try:
                with open(mpath, encoding="utf-8") as f:
                    prev = json.load(f).get("steps", {})
            except (ValueError, OSError):                    # a damaged manifest: compare with nothing
                prev = {}
        rows = []
        for step, rec in self.records.items():
            old = prev.get(step)
            if old is None:
                changed = "new step"
            elif old["key"] == rec["key"]:
                changed = "unchanged"
            else:
                diff = [k for k, v in rec["components"].items() if old["components"].get(k) != v]
                diff += [k for k in old["components"] if k not in rec["components"]]
                changed = "changed: " + ", ".join(diff)
            rec["vs_previous_run"] = changed
            rows.append({"time": dt.datetime.now().isoformat(timespec="seconds"), "step": step,
                         "status": rec["status"], "key": rec["key"][:16], "seconds": rec["seconds"],
                         "vs_previous_run": changed})
        tmp = f"{mpath}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"time": dt.datetime.now().isoformat(timespec="seconds"), "steps": self.records}, f, indent=2)
        os.replace(tmp, mpath)
        hist = os.path.join(out_dir, "run_history.csv")
        pd.DataFrame(rows).to_csv(hist, mode="a", header=not os.path.exists(hist), index=False)
        log("\nStep log (vs previous run):")
        for r in rows:
            log(f"  {r['step']:<28s} {r['status']:>8s}   {r['vs_previous_run']}")
        return pd.DataFrame(rows)
