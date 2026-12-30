"""Command line for macroforecast (the same as Forecaster(...).fit(...)).

    macroforecast --target data/bank_data.csv --master config/literature_master_example.xlsx
    macroforecast ... --set sample.horizon=8 --set en_first.target_n=8 --no-oos
    macroforecast ... --options my_options.yaml
    python -m macroforecast ...            (same thing, without installing the command)
"""
import argparse
import sys

from .api import run


def main(argv=None):
    a = argparse.ArgumentParser(prog="macroforecast", description="Run the loan balance forecasting project")
    a.add_argument("--target", required=True, help="balance file (csv/xlsx) with a date column and the balance")
    a.add_argument("--master", required=True, help="literature master file (.xlsx): macro names and each target's "
                                                     "literature")
    a.add_argument("--master-target", default=None,
                   help="which of the master's targets this is (e.g. mortgage), when the column name is not one of them")
    a.add_argument("--target-column", default=None)
    a.add_argument("--target-form", choices=["auto", "dlog", "diff", "probit", "logit"], default="auto",
                   help="dlog = log growth (balances, volumes); diff = quarterly change (interest rates, spreads); "
                        "probit / logit = a rate between 0 and 1 or 0-100%% (default, delinquency, charge-off rates)")
    a.add_argument("--label", default=None, help="name used in titles, e.g. 'Ontario deposit balance'")
    a.add_argument("--units", default=None, help="units of the target, e.g. '$ millions' or '%%'")
    a.add_argument("--presets", choices=["fast", "medium", "best", "full"], default="full",
                   help="which model families compete (full = the example config as it is)")
    a.add_argument("--date-column", default=None)
    a.add_argument("--macro", action="append", default=[], metavar="NAME=FILE",
                   help="a scenario file, repeatable: --macro Baseline=base.csv --macro 'Severe'=s4.csv")
    a.add_argument("--base-scenario", default=None)
    a.add_argument("--events", default=None, help="inorganic events file")
    a.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="any config setting, repeatable: --set sample.horizon=8")
    a.add_argument("--options", default=None, help="YAML file of settings (applied before --set)")
    a.add_argument("--base-config", default=None, help="start from this YAML config instead of the example")
    a.add_argument("--run-name", default=None)
    a.add_argument("--output-dir", default=None)
    a.add_argument("--approach", choices=["screen_first", "en_first"], default=None)
    a.add_argument("--no-oos", action="store_true", help="skip the out-of-sample test")
    a.add_argument("--deck", action="store_true", help="also build the PowerPoint deck (needs Quarto)")
    a.add_argument("--force", action="store_true", help="recompute every step")
    a.add_argument("--no-cache", action="store_true")
    a.add_argument("--skip-check", action="store_true", help="do not stop on pre-flight errors")
    x = a.parse_args(argv)

    macro = None
    if x.macro:
        macro = {}
        for item in x.macro:
            name, _, path = item.partition("=")
            if not path:
                name, path = "Baseline", name
            macro[name.strip()] = path.strip()
    from .forecaster import PRESETS
    import copy
    options = copy.deepcopy(PRESETS[x.presets])
    options.setdefault("target", {})["transform"] = x.target_form
    if x.label:
        options["target"]["label"] = x.label
    if x.units:
        options["target"]["units"] = x.units
    if x.units or x.target_form != "dlog" and x.target_form != "auto":
        options["target"].update(display_scale=None, display_units=None)   # not the example's "$ billions"
    if x.options:
        from .api import parse_options, _merge
        options = _merge(options, parse_options(x.options))
    if x.set:
        from .api import parse_options, _merge
        options = _merge(options, parse_options(x.set))
    res = run(x.target, x.master, master_target=x.master_target, target_column=x.target_column, date_column=x.date_column,
              macro=macro, base_scenario=x.base_scenario, events=x.events, options=options or None,
              base_config=x.base_config, run_name=x.run_name, output_dir=x.output_dir, oos=not x.no_oos,
              deck=x.deck, approach=x.approach, force=x.force, cache=not x.no_cache,
              check=not x.skip_check)
    print(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
