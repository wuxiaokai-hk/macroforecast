"""End-to-end runs on messy, real-looking data (tests/messy/). Slow: python -m pytest tests --messy

Each case is one run of the script the app uses (single targets, a system, a panel); see tests/messy/run_cases.py.
"""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = ["single_mortgage", "single_deposits", "single_chargeoffs", "single_heloc", "single_delinquency_probit",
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
