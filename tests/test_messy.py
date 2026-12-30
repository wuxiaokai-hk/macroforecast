"""End-to-end runs on messy, real-looking data (tests/messy/). Slow: python -m pytest tests --messy

Each case is one run of the script the app uses (single targets, a system, a panel); see tests/messy/run_cases.py.
"""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = ["single_traced_with_oos", "single_mortgage", "single_deposits", "single_chargeoffs", "single_heloc", "single_delinquency_probit",
         "single_delinquency_logit", "single_delinquency_diff", "single_loss_rate", "system", "panel",
         "panel_rate_probit"]


@pytest.mark.parametrize("case", CASES)
def test_messy_case(case, request):
    if not request.config.getoption("--messy"):
        pytest.skip("slow: add --messy")
    args = [sys.executable, os.path.join(HERE, "messy", "run_cases.py"), case]
    if request.config.getoption("--messy-oos"):
        args.append("--oos")
    r = subprocess.run(args, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]


STRESS = ["text_numbers", "percent_strings", "accounting_negatives", "footnotes", "quarter_labels", "day_first_dates",
          "unsorted_and_duplicated", "monthly_rows", "semicolon_decimal_comma", "windows_encoding", "excel_file",
          "column_spaces", "short_history", "very_short_history", "constant_target", "mostly_missing",
          "negative_in_balance", "wrong_date_column"]


@pytest.mark.parametrize("case", STRESS)
def test_stress_case(case, request):
    """A broken input file: the run finishes, or stops with a plain message - never a raw traceback."""
    if not request.config.getoption("--messy"):
        pytest.skip("slow: add --messy")
    r = subprocess.run([sys.executable, os.path.join(HERE, "messy", "stress.py"), case], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
