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
    assert any("before the target starts" in w["message"] for w in rep.warnings)


def test_check_leading_zeros_do_not_block_log_growth(run_check):
    v = np.r_[np.zeros(36), 800 * np.exp(np.arange(68) * 0.02)]               # zero until 2008
    rep = run_check(v, transform="dlog")
    assert not any("zero or negative" in e["message"] for e in rep.errors)


def test_check_target_one_quarter_behind(run_check):
    v = np.r_[100 * np.exp(np.arange(103) * 0.01), np.nan]                    # 2025Q4 not reported yet
    rep = run_check(v)
    assert not any("hist_end" in e["message"] for e in rep.errors)
    assert any("after the target's last quarter" in w["message"] for w in rep.warnings)
