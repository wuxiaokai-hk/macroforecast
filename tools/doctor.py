"""Health check: is this computer ready to run the project? Plain answers and what to do.

    python tools/doctor.py              # Python, packages, folders, the example config (about 10 seconds)
    python tools/doctor.py --tests      # also the quick tests (about 10 seconds more)
    python tools/doctor.py --config config/my_config.yaml    # also the pre-run check of your config

Exit code 0 when everything needed is fine (warnings allowed), 1 when something must be fixed first.
"""
import argparse
import importlib
import importlib.metadata as md
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

NEEDED = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "statsmodels": "statsmodels",
          "sklearn": "scikit-learn", "joblib": "joblib", "matplotlib": "matplotlib", "openpyxl": "openpyxl",
          "yaml": "PyYAML", "tabulate": "tabulate"}
OPTIONAL = {"streamlit": ("streamlit", "the app (streamlit run app.py)"),
            "pptx": ("python-pptx", "the PowerPoint process story and deck"),
            "pytest": ("pytest", "the tests (python -m pytest tests)"),
            "darts": ("darts", "deep-learning models (optional, large)")}
rows = []


def say(level, what, detail, fix=""):
    rows.append((level, what, detail, fix))
    mark = {"ok": "  ok ", "warn": " WARN", "fix": "  FIX"}[level]
    print(f"{mark}  {what:<26s} {detail}" + (f"\n{'':34s}-> {fix}" if fix else ""), flush=True)


def locked():
    """{package: version} from requirements-lock.txt."""
    out = {}
    p = os.path.join(HERE, "requirements-lock.txt")
    if os.path.exists(p):
        for ln in open(p, encoding="utf-8"):
            ln = ln.strip()
            if ln and not ln.startswith("#") and "==" in ln:
                k, v = ln.split("==", 1)
                out[k.strip().lower()] = v.strip()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tests", action="store_true", help="also run the quick tests")
    ap.add_argument("--config", default=None, help="also run the pre-run check of this config")
    a = ap.parse_args()
    print(f"macroforecast health check ({HERE})\n")

    v = sys.version_info
    if v < (3, 9):
        say("fix", "Python", f"{v.major}.{v.minor} is too old", "install Python 3.12 or 3.13 (python.org)")
    else:                                            # tested: 3.9 to 3.14
        say("ok" if v < (3, 15) else "warn", "Python", f"{v.major}.{v.minor}.{v.micro}",
            "" if v < (3, 15) else "newer than tested (3.14): if something fails, use 3.13")

    lock = locked()
    for mod, pip in NEEDED.items():
        try:
            importlib.import_module(mod)
            ver = md.version(pip)
            want = lock.get(pip.lower())
            if want and ver.split(".")[0] != want.split(".")[0]:
                say("warn", pip, f"{ver} (tested with {want})",
                    "if something fails: pip install -r requirements-lock.txt")
            else:
                say("ok", pip, ver)
        except Exception as ex:                                # noqa: BLE001
            say("fix", pip, f"missing or broken ({type(ex).__name__})", f"pip install -r requirements.txt")
    for mod, (pip, why) in OPTIONAL.items():
        try:
            importlib.import_module(mod)
            say("ok", pip, md.version(pip))
        except Exception:                                      # noqa: BLE001
            say("warn" if mod != "darts" else "ok", pip, f"not installed (needed only for {why})",
                f"pip install {pip}" if mod != "darts" else "")

    for d in ("config", "data", "src", "tools"):
        if not os.path.isdir(os.path.join(HERE, d)):
            say("fix", f"folder {d}/", "missing", "get a complete copy of the project (git clone ...)")
    out = os.path.join(HERE, "outputs")
    try:
        os.makedirs(out, exist_ok=True)
        t = os.path.join(out, ".doctor_write_test")
        open(t, "w").write("ok")
        os.remove(t)
        say("ok", "outputs/ folder", "writable")
    except Exception as ex:                                    # noqa: BLE001
        say("fix", "outputs/ folder", f"cannot write ({type(ex).__name__})",
            "run from a folder you can write to (not a read-only network or OneDrive folder)")

    for label, cfg_path in [("example config", os.path.join(HERE, "config", "example_config.yaml"))] + \
            ([("your config", a.config)] if a.config else []):
        try:
            from src.utils.config import load_config
            from src.utils.preflight import check
            import io
            import contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                rep = check(load_config(cfg_path))
            if rep.errors:
                say("fix" if label == "your config" else "warn", label,
                    f"{len(rep.errors)} problem(s): {rep.errors[0]['message'][:90]}",
                    f"python tools/check_config.py --config {os.path.relpath(cfg_path, HERE)}")
            else:
                say("ok", label, f"{os.path.relpath(cfg_path, HERE)} passes the pre-run check"
                    + (f" ({len(rep.warnings)} warning(s))" if rep.warnings else ""))
        except Exception as ex:                                # noqa: BLE001
            from src.utils import safe
            what, todo = safe.explain(ex)
            say("fix" if label == "your config" else "warn", label, what[:110], todo[:140])

    if a.tests:
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", os.path.join(HERE, "tests"), "-q"], cwd=HERE,
                               capture_output=True, text=True, timeout=900)
            last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
            say("ok" if r.returncode == 0 else "fix", "quick tests", last,
                "" if r.returncode == 0 else "python -m pytest tests -q   (and send the output to the maintainer)")
        except Exception as ex:                                # noqa: BLE001
            say("warn", "quick tests", f"could not run ({type(ex).__name__})", "pip install pytest")

    n_fix = sum(r[0] == "fix" for r in rows)
    n_warn = sum(r[0] == "warn" for r in rows)
    print("\n" + ("Ready to run." if not n_fix else f"{n_fix} thing(s) to fix first (see -> above).")
          + (f" {n_warn} warning(s)." if n_warn else ""))
    sys.exit(1 if n_fix else 0)


if __name__ == "__main__":
    main()
