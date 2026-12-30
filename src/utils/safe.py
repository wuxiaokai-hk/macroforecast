"""Keep a run going when one step fails, and stop with a plain message when it must stop.

    step(name, fn, log, default=None)  run fn(); on failure log "SKIPPED - name: ..." (with where it happened),
                                       remember it, and return default. The rest of the run goes on.
    problems()                         the steps that failed in this run (name, error, where).
    write_problems(folder, log)        problems.csv in the run's folder and a short list at the end of the log.
    main(fn, script, cfg_path=None)    wrap a script's main(): a failure that stops the run is explained in plain
                                       words with what to do; the full details go to outputs/last_error.txt.

Steps that can fail without spoiling the result (one model, a chart, a report, the story) use step(). Steps
without which there is no result (reading the data) are not guarded: they stop the run through main(), which
explains why.
"""
import datetime as _dt
import difflib
import os
import re
import sys
import traceback

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PROBLEMS = []


def where(ex):
    """'file:line in function' of the deepest frame in this project's code (where the error was raised)."""
    tb = traceback.extract_tb(ex.__traceback__)
    mine = [f for f in tb if os.path.abspath(f.filename).startswith(HERE) and "site-packages" not in f.filename]
    f = (mine or tb or [None])[-1]
    if f is None:
        return ""
    lib = f" (in {os.path.basename(tb[-1].filename)}:{tb[-1].lineno})" if tb and tb[-1] is not f else ""
    return f"{os.path.relpath(f.filename, HERE)}:{f.lineno} in {f.name}{lib}"


def step(name, fn, log=print, default=None):
    """Run fn(); on any failure log it, remember it and return default.

    Args:
        name: what the step is, in words ("chart: scenarios", "model: Tobit: own history").
        fn: the step, a function without arguments. log: logger. default: returned when the step fails.
    """
    try:
        _test_failure(name)
        return fn()
    except KeyboardInterrupt:
        raise
    except Exception as ex:                                   # noqa: BLE001 - the point is to keep going
        w = where(ex)
        _PROBLEMS.append({"step": name, "error": f"{type(ex).__name__}: {str(ex)[:300]}", "where": w})
        log(f"  SKIPPED - {name}: {type(ex).__name__}: {str(ex)[:200]}" + (f" - at {w}" if w else ""))
        return default


def _test_failure(name):
    """For tests: MF_FAIL="chart:,model: AR(1)" makes every step whose name contains one of the parts fail."""
    parts = [x.strip() for x in os.environ.get("MF_FAIL", "").split(",") if x.strip()]
    if any(x in name for x in parts):
        raise RuntimeError(f"test failure (MF_FAIL matched '{name}')")


class section:
    """with section("literature models", log): ...  - a failure inside skips the rest of the block (logged and
    remembered, as step() does) and the code after the block goes on."""

    def __init__(self, name, log=print):
        self.name, self.log = name, log

    def __enter__(self):
        return self

    def check(self):
        """Call first inside the block: lets MF_FAIL make this section fail in tests."""
        _test_failure(self.name)

    def __exit__(self, et, ex, tb):
        if ex is None or isinstance(ex, (KeyboardInterrupt, SystemExit)):
            return False
        w = where(ex)
        _PROBLEMS.append({"step": self.name, "error": f"{et.__name__}: {str(ex)[:300]}", "where": w})
        self.log(f"  SKIPPED - {self.name}: {et.__name__}: {str(ex)[:200]}" + (f" - at {w}" if w else ""))
        return True                                            # the exception is handled


def note(name, error, where_=""):
    """Record a problem that was handled elsewhere (so it is listed at the end)."""
    _PROBLEMS.append({"step": name, "error": str(error)[:300], "where": where_})


def problems():
    """The steps that failed so far in this run."""
    return list(_PROBLEMS)


def reset():
    """Forget earlier problems (a new run in the same process)."""
    _PROBLEMS.clear()


def write_problems(folder, log=print):
    """problems.csv in folder and a short list in the log (nothing when every step ran)."""
    old = os.path.join(folder, "problems.csv")
    if not _PROBLEMS:
        if os.path.exists(old):                       # from an earlier run: this one had no problems
            try:
                os.remove(old)
            except OSError:
                pass
        return None
    import pandas as pd
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, "problems.csv")
    pd.DataFrame(_PROBLEMS).drop_duplicates().to_csv(p, index=False)
    log(f"\nSTEPS SKIPPED ({len(_PROBLEMS)}; the rest of the run is complete - details in {p}):")
    for r in _PROBLEMS[:15]:
        log(f"  - {r['step']}: {r['error'][:150]}")
    if len(_PROBLEMS) > 15:
        log(f"  ... and {len(_PROBLEMS) - 15} more")
    return p


# ---------------------------------------------------------------------------------------------- plain messages
def _columns_hint(msg):
    """'did you mean' for a name in an error message, from the files the run reads (best effort)."""
    return ""


def explain(ex, cfg_path=None):
    """(what happened, what to do) in plain words for an error that stopped a run."""
    t, m = type(ex).__name__, str(ex)
    low = m.lower()
    if isinstance(ex, FileNotFoundError) or "no such file" in low:
        f = getattr(ex, "filename", None) or (re.findall(r"'([^']+)'", m) or [m])[0]
        return (f"A file the run needs was not found: {f}",
                "Check the path in your config (relative paths start from the config's own folder, or from the "
                "project folder for configs in its config/ folder), and that the file was not moved or renamed. "
                "In the app, upload it again.")
    if isinstance(ex, PermissionError) or "permission denied" in low:
        f = getattr(ex, "filename", None) or m
        return (f"A file or folder could not be read or written: {f}",
                "Close the file if it is open in Excel (Excel locks open files). If it is a folder, you may not be "
                "allowed to write there (a shared or read-only drive): set output_dir in the config to a folder of "
                "your own, then run again.")
    if isinstance(ex, UnicodeDecodeError) or "codec can't decode" in low:
        return ("A text file has characters the run cannot read (its encoding is not UTF-8).",
                "Open it in Excel and save it again as 'CSV UTF-8 (Comma delimited)', or save it as .xlsx.")
    if "yaml" in type(ex).__module__:
        mk = getattr(ex, "problem_mark", None)
        at = f" (line {mk.line + 1}, column {mk.column + 1})" if mk is not None else ""
        return (f"The config file has a typing mistake{at}: {getattr(ex, 'problem', None) or m.splitlines()[0]}",
                "Look at the line it names: usually a missing space after ':', a tab instead of spaces, or an "
                "unclosed quote or bracket. Or create the config again in the app.")
    if isinstance(ex, (ImportError, ModuleNotFoundError)):
        mod = getattr(ex, "name", None) or m
        return (f"A Python package is missing or broken: {mod}",
                "Run: pip install -r requirements.txt   then check with: python tools/doctor.py")
    if isinstance(ex, MemoryError):
        return ("The computer ran out of memory.",
                "Use the fast preset, fewer approaches or models, or fewer macro series (allowed_geographies).")
    if t == "EmptyDataError" or "no columns to parse" in low:
        return ("A data file is empty.", "Check the file has a header row and data, then run again.")
    if isinstance(ex, KeyError):
        k = m.strip("'\"")
        return (f"A name the run looks for is not there: '{k}'",
                "Usually a column name that is spelled differently in your file (spaces, capitals) or a setting "
                "missing from the config. Check the column names, or run the pre-run check "
                "(python tools/check_config.py --config <your config>).")
    if isinstance(ex, (ValueError, RuntimeError)) and len(m) > 20:
        return (m.splitlines()[0][:500], "The message says what to change. If it is unclear, send the details "
                                         "file named below to whoever maintains the project.")
    return (f"An unexpected error ({t}: {m[:300]})",
            "Run the pre-run check (python tools/check_config.py --config <your config>) and "
            "python tools/doctor.py. If they find nothing, send the details file named below to whoever "
            "maintains the project.")


def save_error(ex, script, extra=""):
    """The full details of an error to outputs/last_error.txt (kept for the maintainer); the system's temporary
    folder when the project folder cannot be written (a shared or read-only install). Returns the path, or None."""
    import tempfile
    text = (f"{_dt.datetime.now():%Y-%m-%d %H:%M:%S}  {script}  {' '.join(sys.argv[1:])}\n"
            f"python {sys.version.split()[0]} on {sys.platform}\n{extra}\n\n"
            + "".join(traceback.format_exception(type(ex), ex, ex.__traceback__)))
    for d, name in ((os.path.join(HERE, "outputs"), "last_error.txt"),
                    (tempfile.gettempdir(), "macroforecast_last_error.txt")):
        try:
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, name)
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
            return p
        except OSError:
            continue
    return None


def message(ex, script, cfg_path=None):
    """The plain block printed when a run stops (also what the app shows). Never raises."""
    try:
        what, todo = explain(ex, cfg_path)
    except Exception:                                         # noqa: BLE001
        what, todo = f"{type(ex).__name__}: {str(ex)[:300]}", "Send this message to whoever maintains the project."
    try:
        p = save_error(ex, script)
    except Exception:                                         # noqa: BLE001
        p = None
    try:
        w = where(ex)
    except Exception:                                         # noqa: BLE001
        w = ""
    shown = (os.path.relpath(p, HERE) if p and os.path.abspath(p).startswith(HERE) else p) if p else \
        "(could not be saved: no folder can be written)"
    return "\n".join(["", "=" * 78, "RUN STOPPED", f"  What happened: {what}", f"  What to do:    {todo}",
                      f"  Details for the maintainer: {shown}" + (f"  ({w})" if w else ""), "=" * 78])


def main(fn, script):
    """Run a script's main(); a failure that stops the run is explained (exit code 1), never a raw traceback.

    Set MF_DEBUG=1 to see the raw traceback instead.
    """
    if os.environ.get("MF_DEBUG"):
        return fn()
    try:
        return fn()
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("\nRUN STOPPED: interrupted.", flush=True)
        sys.exit(130)
    except Exception as ex:                                   # noqa: BLE001
        print(message(ex, script), flush=True)
        sys.exit(1)
