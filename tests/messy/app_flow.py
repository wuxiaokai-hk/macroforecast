"""The app, clicked through headless (Streamlit's AppTest): new data set -> upload -> read -> save -> check, for one
target and for a system, with the messy data; plus the existing-configuration pages.

    python tests/messy/app_flow.py [single] [system] [existing]

Each flow must show no exception and no error box, write a config that passes the pre-run check, and (single)
record the master in literature.source_master. Exit 1 if any flow failed.
"""
import os
import sys
import traceback

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import make_data  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

T = 300


def problems(at, where):
    ex = [str(e.value)[:300] for e in at.exception]
    er = [str(e.value)[:300] for e in at.error]
    if ex or er:
        raise AssertionError(f"{where}: exceptions {ex} errors {er}")


def files(info):
    rd = lambda p: open(p, "rb").read()
    return (("bank_data.csv", rd(info["bank"]), "text/csv"),
            [(os.path.basename(p), rd(p), "text/csv") for p in info["macro"].values()],
            ("literature_master.xlsx", rd(info["master"]),
             "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"))


def start(kind, name, info):
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=T).run()
    problems(at, "start")
    at.sidebar.radio(key="mode").set_value("New data set").run()
    at.sidebar.radio(key="kind").set_value(kind).run()
    at.sidebar.text_input[0].set_value(name).run()
    b, m, lit = files(info)
    at.file_uploader(key="up_bank").set_value(b).run()
    at.file_uploader(key="up_macro").set_value(m).run()
    at.file_uploader(key="up_lit").set_value(lit).run()
    problems(at, "uploads")
    return at


def button(at, label):
    b = [x for x in at.button if x.label.startswith(label)]
    if not b:
        raise AssertionError(f"no button '{label}' (buttons: {[x.label for x in at.button][:12]})")
    if b[0].disabled:
        captions = [c.value for c in at.caption][:6]
        raise AssertionError(f"button '{label}' is disabled; captions: {captions}")
    b[0].click().run()


def check_config(path):
    from src.utils.config import load_config
    from src.utils.preflight import check
    rep = check(load_config(path))
    if rep.errors:
        raise AssertionError(f"{os.path.basename(path)}: pre-run check errors {[e['message'][:120] for e in rep.errors]}")
    return yaml.safe_load(open(path, encoding="utf-8"))


def flow_single(info):
    at = start("single", "appflow_single", info)
    at.selectbox(key="target_pick").set_value("Residential Mortgage Balance").run()
    problems(at, "target picked")
    fin = [m for m in at.multiselect if m.key and m.key.startswith("fin_cols_")]
    if fin:
        fin[0].set_value(["NIM (%)"]).run()
    button(at, "Read the files and propose settings")
    problems(at, "read files")
    button(at, "Save the configuration and check it")
    problems(at, "save")
    p = os.path.join(ROOT, "config", "appflow_single.yaml")
    c = check_config(p)
    sm = (c.get("literature") or {}).get("source_master")
    if not sm:
        raise AssertionError("the saved config does not record literature.source_master")
    if (c.get("literature") or {}).get("master"):
        raise AssertionError("the saved config still points at a master (the template's?)")
    if "NIM (%)" not in str((c.get("financial") or {}).get("columns")):
        raise AssertionError("the financial variable chosen was not saved")


def flow_system_late_targets(info):
    """Targets that start late (mostly empty columns) must be offered, and saved, like the others."""
    import numpy as np
    import pandas as pd
    d = pd.read_csv(info["bank"])
    d.loc[: int(len(d) * 0.6), "Deposit Balance"] = np.nan
    d.loc[: int(len(d) * 0.55), "NIM (%)"] = np.nan
    late = os.path.join(os.path.dirname(info["bank"]), "bank_late.csv")
    d.to_csv(late, index=False)
    at = start("system", "appflow_late", {**info, "bank": late})
    ms = [m for m in at.multiselect if m.key == "target_picks"]
    if not ms:
        raise AssertionError("no target picker")
    for c in ("Deposit Balance", "NIM (%)", "Residential Mortgage Balance"):
        if c not in ms[0].options:
            raise AssertionError(f"'{c}' is not offered as a target (options: {ms[0].options})")
    ms[0].set_value(["Residential Mortgage Balance", "Deposit Balance", "NIM (%)"]).run()
    problems(at, "late targets picked")
    button(at, "Read the files and propose settings")
    problems(at, "read files")
    button(at, "Save the configuration and check it")
    problems(at, "save")
    s = yaml.safe_load(open(os.path.join(ROOT, "config", "appflow_late_system.yaml"), encoding="utf-8"))["system"]
    if len(s["targets"]) != 3:
        raise AssertionError(f"{len(s['targets'])} targets saved")


def flow_system(info):
    at = start("system", "appflow_system", info)
    at.multiselect(key="target_picks").set_value(["Residential Mortgage Balance", "Deposit Balance",
                                                  "Card Delinquency Rate (%)"]).run()
    problems(at, "targets picked")
    fin = at.multiselect(key="sys_fin_cols")                 # financial variables: the series that are not targets
    if "CRE Loans" not in fin.options or "Deposit Balance" in fin.options:
        raise AssertionError(f"financial-variable choices wrong: {fin.options}")
    fin.set_value(["CRE Loans"]).run()
    problems(at, "financial variables picked")
    button(at, "Read the files and propose settings")
    problems(at, "read files")
    button(at, "Save the configuration and check it")
    problems(at, "save")
    p = os.path.join(ROOT, "config", "appflow_system_system.yaml")
    if not os.path.exists(p):
        raise AssertionError("no system config written")
    s = yaml.safe_load(open(p, encoding="utf-8"))["system"]
    if not (s.get("master") or s.get("source_master")):
        raise AssertionError("the system config records no master")
    if len(s["targets"]) != 3:
        raise AssertionError(f"{len(s['targets'])} targets saved")
    if s.get("financial") != ["CRE Loans"]:
        raise AssertionError(f"financial variables not saved: {s.get('financial')}")
    check_config(os.path.join(ROOT, "config", "appflow_system.yaml"))


def flow_existing(info):
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=T).run()
    at.sidebar.radio(key="mode").set_value("Existing configuration").run()
    problems(at, "existing")
    for want in ("mini_config.yaml", "system_example.yaml", "example_config.yaml"):
        sel = at.sidebar.selectbox(key="existing_cfg")       # looked up again after every re-run
        o = next((x for x in sel.options if want in str(x)), None)
        if o is None:
            raise AssertionError(f"{want} not offered")
        sel.set_value(o).run()
        problems(at, f"existing {want}")
        for t in at.tabs:                                    # every tab of the page renders
            _ = t.label


FLOWS = {"single": flow_single, "system": flow_system, "late_targets": flow_system_late_targets,
         "existing": flow_existing}


def main():
    only = sys.argv[1:]
    info = make_data.build(os.path.join(HERE, "data_app"))
    bad = 0
    for n, f in FLOWS.items():
        if only and n not in only:
            continue
        try:
            f(info)
            print(f"app {n:10s} ok", flush=True)
        except Exception as e:                                # noqa: BLE001
            bad += 1
            print(f"app {n:10s} FAIL {type(e).__name__}: {str(e)[:400]}", flush=True)
            traceback.print_exc(limit=3)
    for f in ("appflow_single.yaml", "appflow_single_literature.xlsx", "appflow_system.yaml",
              "appflow_system_system.yaml", "appflow_system_literature.xlsx", "appflow_late.yaml",
              "appflow_late_system.yaml", "appflow_late_literature.xlsx"):
        p = os.path.join(ROOT, "config", f)
        if os.path.exists(p):
            os.remove(p)
    for f in os.listdir(os.path.join(ROOT, "config")):
        if f.startswith(("appflow_system__", "appflow_late__")):
            os.remove(os.path.join(ROOT, "config", f))
    import shutil
    for d in ("appflow_single", "appflow_system", "appflow_late"):    # the data folders the app wrote
        shutil.rmtree(os.path.join(ROOT, "data", d), ignore_errors=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
