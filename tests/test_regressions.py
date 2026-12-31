"""Quick checks (a few seconds) for bugs found with messy, real-looking data. Run: python -m pytest tests -q

The end-to-end runs on the messy data are in test_messy.py (slow: add --messy).
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


# ------------------------------------------------------------------ driver lists written as text
def test_split_drivers_keeps_commas_inside_series_names():
    from src.features.transforms import split_drivers
    s = "CREDIT.CA|ryoy|L0, Average hourly wages, Canada [CA]|dlog2|L0, Real GDP, Ontario (C$ 2017, SAAR)|dlog|L12"
    assert split_drivers(s) == ["CREDIT.CA|ryoy|L0", "Average hourly wages, Canada [CA]|dlog2|L0",
                                "Real GDP, Ontario (C$ 2017, SAAR)|dlog|L12"]


@pytest.mark.parametrize("text, want", [("(none)", ["(none)"]), ("", []), (None, []), (float("nan"), []),
                                        (["a|dlog|L1"], ["a|dlog|L1"]), ("a|dlog|L1", ["a|dlog|L1"])])
def test_split_drivers_edge_cases(text, want):
    from src.features.transforms import split_drivers
    assert split_drivers(text) == want


def test_levels_counterpart_skips_names_without_a_transform():
    from src.models.autoardl import levels_counterpart
    mdf = pd.DataFrame({"X": np.arange(1.0, 11.0)})
    items, left = levels_counterpart(["X|dlog|L1", "PC1"], mdf, None)
    assert [i["mnemonic"] for i in items] == ["X"] and left[0][0] == "PC1"


# ------------------------------------------------------------------ system
def test_vecm_relations_naming_unknown_targets_are_left_out():
    from src.system.run import _known_relations
    rels = [{"name": "ldr", "numerator": ["mortgage", "commercial"], "denominator": ["deposits"]},
            {"name": "rate", "target": "mortgage_rate", "against": "RATE.CA"}]
    keep, dropped = _known_relations(rels, {"mortgage", "deposits", "mortgage_rate"})
    assert [r["name"] for r in keep] == ["rate"] and dropped == [("ldr", ["commercial"])]


def test_ratio_units_warning():
    from src.system.run import ratio_units_warnings

    class M:
        def __init__(self, name, lv):
            self.name = name
            self.ctx = type("C", (), {"level": pd.Series(lv)})()
    t = pd.DataFrame({"ratio": "ldr", "scenario": "history", "value": [850.0, 860.0]})
    ms = [M("mortgage", [388e6]), M("deposits", [4.6e5])]
    r = [{"name": "ldr", "numerator": ["mortgage"], "denominator": ["deposits"]}]
    assert ratio_units_warnings(t, ms, r) and not ratio_units_warnings(t.assign(value=[0.85, 0.86]), ms, r)


def test_cross_target_sums_do_not_treat_missing_as_zero():
    """A ratio must be missing where one of its targets is, not computed from the others alone."""
    w = pd.DataFrame({"a": [1.0, 2.0], "b": [1.0, np.nan], "d": [4.0, 4.0]})
    v = (w[["a", "b"]].sum(axis=1, skipna=False) / w[["d"]].sum(axis=1, skipna=False)).dropna()
    assert list(v) == [0.5]


# ------------------------------------------------------------------ pre-run check agrees with the run
@pytest.fixture
def run_check(tmp_path):
    import yaml
    from src.utils.config import load_config
    from src.utils.preflight import check

    def go(values, transform="auto", es="2002Q2", he="2025Q4"):
        q = pd.period_range("2000Q1", "2025Q4", freq="Q")
        pd.DataFrame({"date": q.astype(str), "y": values}).to_csv(tmp_path / "bank.csv", index=False)
        c = yaml.safe_load(open(os.path.join(ROOT, "config", "example_config.yaml"), encoding="utf-8"))
        c["data"]["bank"].update({"file": str(tmp_path / "bank.csv"), "target_column": "y"})
        c["data"]["events"]["file"] = None
        c["target"]["transform"] = transform
        c["sample"].update({"estimation_start": es, "hist_end": he})
        c["output_dir"] = str(tmp_path)
        p = tmp_path / "c.yaml"
        with open(p, "w") as f:
            yaml.safe_dump(c, f)
        return check(load_config(str(p)))
    return go


def test_check_late_start_is_a_warning_not_an_error(run_check):
    v = np.r_[np.full(24, np.nan), 100 * np.exp(np.arange(80) * 0.01)]        # starts 2006Q1
    rep = run_check(v)
    assert not any("estimation_start" in e["message"] for e in rep.errors)
    assert any(w["message"].startswith("estimation_start") for w in rep.warnings)


def test_check_leading_zeros_do_not_block_log_growth(run_check):
    v = np.r_[np.zeros(36), 800 * np.exp(np.arange(68) * 0.02)]               # zero until 2008
    rep = run_check(v, transform="dlog")
    assert not any("zero or negative" in e["message"] for e in rep.errors)


def test_check_target_one_quarter_behind(run_check):
    v = np.r_[100 * np.exp(np.arange(103) * 0.01), np.nan]                    # 2025Q4 not reported yet
    rep = run_check(v)
    assert not any("hist_end" in e["message"] for e in rep.errors)
    assert any("after the target's last quarter" in w["message"] for w in rep.warnings)


# ------------------------------------------------------------------ probit / logit targets
@pytest.fixture
def bounded():
    from src.utils import target as tg
    yield tg
    tg.set_form(tg.Form("dlog"))                   # leave the module as other tests expect


@pytest.mark.parametrize("form", ["probit", "logit"])
def test_bounded_round_trip_and_errors_in_pp(bounded, form):
    tg = bounded
    L = pd.Series([2.0, 2.5, 3.0, 4.0])            # percent
    tg.set_form(tg.spec(form, L))
    assert tg.scale() == 100
    g = tg.growth(L).values[1:]
    assert np.allclose(tg.path(2.0, g), [2.5, 3.0, 4.0])
    e = tg.error(np.array([g.sum()]), np.array([0.0]), s0=tg.state(2.0)) * 100
    assert np.isclose(e[0], 2.0)                   # forecast 4% vs actual 2%: 2 percentage points
    assert (tg.path(2.0, np.full(40, 1.0)) <= 100).all() and (tg.path(2.0, np.full(40, -1.0)) >= 0).all()


def test_bounded_form_survives_switching_and_yaml(bounded):
    import yaml
    tg = bounded
    f = tg.spec("probit", pd.Series([0.01, 0.02]))     # a fraction
    tg.set_form(tg.Form("diff"))
    tg.set_form(f)
    assert tg.form() == "probit" and tg.scale() == 1
    assert yaml.safe_load(yaml.safe_dump({"form": f})) == {"form": "probit"}


@pytest.mark.parametrize("values", [[-0.1, 0.5], [5.0, 120.0]])
def test_bounded_needs_a_rate(bounded, values):
    with pytest.raises(ValueError):
        bounded.resolve("probit", pd.Series(values))


def test_names_normal_and_logistic(bounded):
    L = pd.Series([0.1, 0.2])
    assert bounded.resolve("normal", L) == "probit" and bounded.resolve("logistic", L) == "logit"


def test_fractional_response_handles_zeros_and_stays_in_range(bounded):
    from src.models.censored import FractionalResponse
    rng = np.random.default_rng(1)
    q = pd.period_range("2000Q1", periods=80, freq="Q")
    x = np.cumsum(rng.normal(size=80)) * 0.3
    p = 1 / (1 + np.exp(-(-3 + 0.8 * x + 0.3 * rng.normal(size=80))))
    p[rng.random(80) < 0.3] = 0.0
    bounded.set_form(bounded.Form("diff"))
    P = pd.DataFrame({"X|lvl|L0": x, "__L": p, "__R": p}, index=q)
    m = FractionalResponse("frac", ["X|lvl|L0"], link="logit", scale=1.0).fit(P, q[1], q[59])
    assert m.params["X|lvl|L0"] > 0
    g = m.forecast(P, q[59], 20)
    lv = p[59] + np.cumsum(g)
    assert len(g) == 20 and (lv >= 0).all() and (lv <= 1).all()


def test_check_probit_rate_out_of_range_is_an_error(run_check):
    rep = run_check(np.linspace(50, 150, 104), transform="probit")
    assert any("probit and logit need a rate" in e["message"] for e in rep.errors)


# ------------------------------------------------------------------ robustness: readers, dates, failures
def test_to_number_reads_numbers_written_as_text():
    from src.utils.io import to_number
    v, bad = to_number(pd.Series(["1,234.5", "$1,200", "2.5%", "(120)", " 12 ", "n/a", "-", "abc"]))
    assert v.tolist()[:5] == [1234.5, 1200.0, 2.5, -120.0, 12.0] and np.isnan(v.iloc[5]) and bad == 1


def test_parse_quarters_formats():
    from src.utils.io import parse_quarters
    p = parse_quarters(pd.Series(["2020Q1", "2020 q2", "2020-Q3", "Q4 2020", "2021-06-30", "30/09/2021",
                                  "Dec 2021", "Source: ledger", ""]))
    assert [str(x) for x in p[:7]] == ["2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q2", "2021Q3", "2021Q4"]
    assert p[7:].isna().all()
    assert [str(x) for x in parse_quarters(pd.Series([43921, 44012]))] == ["2020Q1", "2020Q2"]   # Excel numbers


def test_read_table_semicolons_and_encoding(tmp_path):
    from src.utils.io import read_table
    d = pd.DataFrame({"Quarter End": ["2020-03-31", "2020-06-30"], "Prêts ": [1234.5, 2000.25]})
    d.to_csv(tmp_path / "a.csv", sep=";", decimal=",", index=False, encoding="cp1252")
    t = read_table(str(tmp_path / "a.csv"))
    assert list(t.columns) == ["Quarter End", "Prêts"] and t["Prêts"].tolist() == [1234.5, 2000.25]


def test_safe_step_keeps_going_and_records():
    from src.utils import safe
    safe.reset()
    out = safe.step("chart: x", lambda: 1 / 0, lambda *_: None, default="fallback")
    assert out == "fallback" and safe.problems()[0]["step"] == "chart: x"
    with safe.section("models: y", lambda *_: None):
        raise ValueError("boom")
    assert len(safe.problems()) == 2
    safe.reset()


def test_plain_messages():
    from src.utils import safe
    assert "Close the file if it is open in Excel" in safe.explain(PermissionError(13, "denied", "x.xlsx"))[1]
    assert "not found" in safe.explain(FileNotFoundError(2, "No such file", "a.csv"))[0]
    import yaml
    try:
        yaml.safe_load("a: [1, 2\nb: 3")
    except yaml.YAMLError as ex:
        assert "line" in safe.explain(ex)[0]


def test_check_fits_template_dates_to_short_data(run_check):
    v = np.r_[np.full(64, np.nan), 100 * np.exp(np.arange(40) * 0.01)]          # 10 years, from 2016
    rep = run_check(v, es="2002Q2")
    assert not rep.errors or all("backtest" not in e["message"] for e in rep.errors)
    assert any(w["message"].startswith("backtest_start") or w["message"].startswith("estimation_start")
               for w in rep.warnings)


def test_dm_test_with_no_or_few_shared_origins():
    from src.validation.oos import dm_test
    assert np.isnan(dm_test([], [], 4)[0]) and np.isnan(dm_test([np.nan] * 5, [1.0] * 5, 1)[0])
    assert np.isnan(dm_test([1.0] * 10, [1.0] * 10, 1)[0])                # identical errors


# ------------------------------------------------------------------ light version: the master is required
def test_config_without_master_stops_plainly(tmp_path):
    import yaml
    from src.utils.config import load_config
    from src.utils import safe
    c = yaml.safe_load(open(os.path.join(ROOT, "config", "example_config.yaml"), encoding="utf-8"))
    c["literature"] = {"master": None, "workbook": None}
    c["data"]["metadata"]["file"] = os.path.join(ROOT, "data", "macro_metadata.csv")
    c["output_dir"] = str(tmp_path)
    p = tmp_path / "c.yaml"
    with open(p, "w") as f:
        yaml.safe_dump(c, f)
    with pytest.raises(ValueError) as e:
        load_config(str(p))
    assert "no literature master" in str(e.value)
    assert "no literature master" in safe.explain(e.value)[0]


def test_panel_settings_are_explained(tmp_path):
    import yaml
    from src.utils.config import load_config
    c = yaml.safe_load(open(os.path.join(ROOT, "config", "example_config.yaml"), encoding="utf-8"))
    c["data"]["bank"]["panel_column"] = "bank"
    c["output_dir"] = str(tmp_path)
    p = tmp_path / "c.yaml"
    with open(p, "w") as f:
        yaml.safe_dump(c, f)
    with pytest.raises(ValueError, match="full"):
        load_config(str(p))


def test_old_approaches_are_left_out(tmp_path, capsys):
    import yaml
    from src.utils.config import load_config
    c = yaml.safe_load(open(os.path.join(ROOT, "config", "example_config.yaml"), encoding="utf-8"))
    c["approaches"] = ["screen_first", "bayes_first", "stable_first"]
    c["output_dir"] = str(tmp_path)
    p = tmp_path / "c.yaml"
    with open(p, "w") as f:
        yaml.safe_dump(c, f)
    cfg = load_config(str(p))
    assert "bayes_first" not in cfg["approaches"] and "screen_first" in cfg["approaches"]


def test_missing_quarters_inside_the_history_are_filled():
    """A gap used to be skipped: the change across it counted as one quarter, and later quarters shifted."""
    from src.utils.io import fill_gaps
    q = pd.period_range("2020Q1", periods=6, freq="Q")
    s = pd.Series([100.0, 110.0, np.nan, np.nan, 133.1, 140.0], index=q).dropna()
    f, filled = fill_gaps(s)
    assert [str(x) for x in filled] == ["2020Q3", "2020Q4"] and len(f) == 6
    g = (133.1 / 110.0) ** (1 / 3)                                                        # the same growth each quarter
    assert np.allclose(f.values[1:5], [110.0, 110.0 * g, 110.0 * g ** 2, 133.1], rtol=1e-9)
    s2 = pd.Series([1.0, -1.0, 3.0], index=q[[0, 1, 3]])
    f2, _ = fill_gaps(s2)
    assert f2.loc[q[2]] == 1.0                                                            # linear: (-1 + 3) / 2


def test_system_link_screen_drops_leading_zeros():
    """A system target whose history starts with zeros (a product launched later) is not rejected for dlog."""
    import pandas as pd
    from src.system import links
    q = pd.period_range("2010Q1", periods=20, freq="Q")
    data = pd.DataFrame({"a": [0.0] * 4 + list(range(100, 116)), "b": range(200, 220)}, index=q, dtype=float)
    out = links._changes(data, [{"name": "a", "column": "a", "transform": "dlog"},
                                {"name": "b", "column": "b", "transform": "dlog"}], None)
    assert out["a"].dropna().index[0] == q[5] and len(out["a"].dropna()) == 15


def test_command_line_help_works():
    """A '%' in a help text made `macroforecast --help` crash."""
    import pytest
    from macroforecast import cli
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0


def test_quarter_labels_in_every_common_style():
    """'Mar-01' was read as the year 1, '4Q99' as 2099, '2000.2' as Q1; bare years as Q1."""
    from src.utils.io import parse_quarters
    cases = {("Mar-00", "Jun-00", "Mar-01"): ["2000Q1", "2000Q2", "2001Q1"], ("Q1 00", "Q4 99"): ["2000Q1", "1999Q4"],
             ("1Q2000", "2Q2000"): ["2000Q1", "2000Q2"], ("1Q00", "4Q99"): ["2000Q1", "1999Q4"],
             ("20000331", "20000630"): ["2000Q1", "2000Q2"], ("2000.1", "2000.4"): ["2000Q1", "2000Q4"],
             ("2020 T2", "T3 2020"): ["2020Q2", "2020Q3"], ("2020:1", "2020:04"): ["2020Q1", "2020Q4"],
             ("31.03.2020", "30.06.2020", "01.10.2020"): ["2020Q1", "2020Q2", "2020Q4"],
             ("03/31/2020", "04/01/2020"): ["2020Q1", "2020Q2"], ("31/03/2020", "01/04/2020"): ["2020Q1", "2020Q2"],
             ("01/01/2020", "01/04/2020", "01/07/2020"): ["2020Q1", "2020Q2", "2020Q3"],
             ("March'20", "Dec 19"): ["2020Q1", "2019Q4"], ("20Q1", "'99 Q4"): ["2020Q1", "1999Q4"],
             ("2020-03-31", "2020-06-30 00:00:00"): ["2020Q1", "2020Q2"], ("Mar 2020", "2020-06"): ["2020Q1", "2020Q2"]}
    for k, want in cases.items():
        assert list(parse_quarters(list(k)).astype(str)) == want, k
    assert parse_quarters(["2000", "2001"]).isna().all()
    assert list(parse_quarters(pd.Series([2000.1, 2000.2])).astype(str)) == ["2000Q1", "2000Q2"]


def test_numbers_written_in_every_common_style():
    from src.utils.io import to_number
    cases = [(["1,234.5", "$1,200", "(120)"], [1234.5, 1200, -120]), (["CAD 1,200.5", "1,000 EUR"], [1200.5, 1000]),
             (["1'234.5", "12'000"], [1234.5, 12000]), (["1 234,5", "12\u00a0000,25"], [1234.5, 12000.25]),
             (["1.234,5", "12.000,25"], [1234.5, 12000.25]), (["150.2M", "3.1bn", "12K"], [150.2e6, 3.1e9, 12e3]),
             (["\u2212120", "120-", "1.2E+05"], [-120, -120, 120000]), (["1,234", "5,678"], [1234, 5678]),
             (["0,5", "1,25"], [0.5, 1.25]), (["($1,200)", "C$5"], [-1200, 5])]
    for vals, want in cases:
        got, _ = to_number(vals)
        assert np.allclose(got, want), (vals, list(got))
    assert to_number(["#N/A", "#DIV/0!", "Mar-00"])[0].isna().all()


def test_scenarios_aligned_with_the_base():
    """Future-only scenario files, other capitals, missing series and holes: all made complete, never NaN."""
    from src.utils import io
    q = pd.period_range("2024Q1", periods=8, freq="Q")
    base = pd.DataFrame({"A": np.arange(8.0), "B": np.arange(8.0) * 2}, index=q)
    sev = pd.DataFrame({" a ": [9.0, np.nan, 11.0, np.nan]}, index=q[4:])
    cfg = {"data": {"macro": {"base_scenario": "Baseline"}}, "sample": {"hist_end": "2024Q4"}}
    s = io.align_scenarios({"Baseline": base, "Severe": sev}, cfg)["Severe"]
    assert list(s.index) == list(q) and s.notna().all().all()
    assert s.loc[q[:4], "A"].tolist() == [0, 1, 2, 3] and s.loc[q[4:], "A"].tolist() == [9, 10, 11, 11]
    assert s["B"].tolist() == list(np.arange(8.0) * 2)


def test_signs_typed_as_text():
    from src.utils.io import signs
    got = signs(["+", "positive", " Pos ", "-", "negative", "\u2212", "-1", "0", "?", "", 2, -0.5]).tolist()
    assert got[:9] == [1, 1, 1, -1, -1, -1, -1, 0, 0] and np.isnan(got[9]) and got[10:] == [1, -1]


def test_damaged_or_unwritable_cache_never_stops_a_run(tmp_path):
    import glob
    from src.utils.cache import StepCache
    c = StepCache(str(tmp_path / "c"))
    c.run("s", {"a": 1}, lambda: 1, log=lambda *a: None)
    open(glob.glob(str(tmp_path / "c" / "*.pkl"))[0], "wb").write(b"\x80\x05broken")
    assert StepCache(str(tmp_path / "c")).run("s", {"a": 1}, lambda: 2, log=lambda *a: None) == 2
    bad = tmp_path / "file_not_folder"
    bad.write_text("x")
    c3 = StepCache(str(bad / "cache"))                      # cannot be created: the cache turns itself off
    assert c3.enabled is False and c3.run("s", {"a": 1}, lambda: 3, log=lambda *a: None) == 3


def test_relative_paths_from_the_configs_own_folder(tmp_path):
    import shutil
    import yaml
    from src.utils.config import load_config
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    c = yaml.safe_load(open(os.path.join(root, "config", "mini_config.yaml"), encoding="utf-8"))
    own = tmp_path / "my folder é"
    (own / "data").mkdir(parents=True)
    shutil.copy(os.path.join(root, c["data"]["bank"]["file"]), own / "data" / "bank_data.csv")
    c["data"]["bank"]["file"] = "data/bank_data.csv"         # also exists in the project: yours must win
    p = own / "cfg.yaml"
    p.write_text(yaml.safe_dump(c), encoding="utf-8")
    cfg = load_config(str(p))
    assert cfg["data"]["bank"]["file"] == str(own / "data" / "bank_data.csv")
    assert cfg["out_dir"].startswith(str(own))


def test_sample_dates_for_a_target_that_starts_late(tmp_path):
    """46 quarters stopped with 'too short for a backtest' although 6+ years can be estimated and 2+ tested."""
    from macroforecast.api import infer_dates
    q = pd.period_range("2014Q3", "2025Q4", freq="Q")
    pd.DataFrame({"date": q.astype(str), "y": np.linspace(100, 200, len(q))}).to_csv(tmp_path / "t.csv", index=False)
    mq = pd.period_range("2000Q1", "2030Q4", freq="Q")
    pd.DataFrame({"date": mq.astype(str), "x": 1.0}).to_csv(tmp_path / "m.csv", index=False)
    cfg = {"data": {"bank": {"file": str(tmp_path / "t.csv"), "target_column": "y", "date_column": "date"},
                    "macro": {"scenarios": {"B": str(tmp_path / "m.csv")}, "base_scenario": "B"}}}
    d = infer_dates(cfg)
    est, bt, end = (pd.Period(d[k], freq="Q") for k in ("estimation_start", "backtest_start", "hist_end"))
    assert (bt - est).n >= 24 and (end - bt).n + 1 >= 8
    short = pd.period_range("2019Q1", "2025Q4", freq="Q")
    pd.DataFrame({"date": short.astype(str), "y": 1.0 + np.arange(len(short))}).to_csv(tmp_path / "t.csv", index=False)
    with pytest.raises(ValueError, match="at least 32"):
        infer_dates(cfg)


def test_rows_ending_with_a_separator_keep_their_header(tmp_path):
    """Exports whose data rows end with ',' made the header look like a title line: the first row became the header."""
    from src.utils.io import read_table
    p = tmp_path / "bank.csv"
    p.write_text("date,loan_balance,deposit_balance\n" + "".join(f"2020Q{q},{100 + q},{50 + q},\n" for q in range(1, 5)))
    d = read_table(str(p))
    assert list(d.columns[:3]) == ["date", "loan_balance", "deposit_balance"] and len(d) == 4
    assert list(d["date"]) == ["2020Q1", "2020Q2", "2020Q3", "2020Q4"] and list(d["loan_balance"]) == [101, 102, 103, 104]


def test_financial_variables_from_their_own_file(tmp_path):
    """A system passes each target its financial variables in a separate file (the target's run sees only itself)."""
    from src.utils.io import load_financial
    q = pd.period_range("2015Q1", periods=12, freq="Q")
    pd.DataFrame({"date": q.astype(str), "card": np.linspace(100, 130, 12), "nim": np.linspace(2, 3, 12)}).to_csv(
        tmp_path / "fin.csv", index=False)
    cfg = {"financial": {"columns": ["card", "nim", "y"], "file": str(tmp_path / "fin.csv"), "date_column": "date"},
           "data": {"bank": {"file": "unused.csv", "target_column": "y", "date_column": "x", "sheet": None,
                             "frequency": "Q"}},
           "sample": {"hist_end": "2017Q4"}}
    F = load_financial(cfg, log=lambda *a: None)
    assert list(F.columns) == ["FIN.card", "FIN.nim"] and len(F) == 12
    assert abs(F["FIN.nim"].dropna().iloc[0] - 100 * np.log((2 + 1 / 11) / 2)) < 1e-9   # always positive: log growth x100


def test_financial_variables_are_selected_not_all_used():
    """Selected like the macro drivers: noise is left out; a series that leads the target is kept, at its lag; and
    every one that is significant together is kept (no cap)."""
    from src.models.financial import DirectFinancial
    rng = np.random.default_rng(0)
    n = 90
    lead, lag2 = rng.normal(0, 1, n), rng.normal(0, 1, n)
    y = np.r_[0.0, 0.8 * lead[:-1]] + np.r_[0.0, 0.0, 0.0, 0.6 * lag2[:-3]] + rng.normal(0, 0.3, n)
    q = pd.period_range("2000Q1", periods=n, freq="Q")
    fin = pd.DataFrame({"FIN.lead": lead, "FIN.lag2": lag2, **{f"FIN.noise{i}": rng.normal(0, 1, n) for i in range(4)}},
                       index=q)

    def panel(m):
        P = pd.DataFrame({"y": y}, index=q)
        for c in m.fin:
            form = {"chg": fin[c], "yoy": fin[c].rolling(4).sum()}
            for f in m.forms:
                for l in range(m.max_lag + 1):
                    P[f"{c}|{f}|L{l}"] = form[f].shift(l)
        return P
    m = DirectFinancial("t", [], list(fin.columns), 2, forms=("chg", "yoy"))
    m.fit(panel(m), q[5], q[-1])
    assert sorted(m.selected[1]) == ["FIN.lag2|chg|L2", "FIN.lead|chg|L0"], m.selected[1]
    assert m.funnel[1]["candidates"] == 6 * 2 * 5 and m.funnel[1]["significant"] == 2
    allm = DirectFinancial("t", [], list(fin.columns), 2, select=False)
    allm.fit(panel(allm), q[5], q[-1])
    assert len(allm.eq[1][0]) == 2 + 6                              # const, own change, all six as they are
