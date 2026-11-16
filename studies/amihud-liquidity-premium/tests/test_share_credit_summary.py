"""到账确认敏感性不能改变到账之前的账户路径。"""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def summary():
    path = Path(__file__).resolve().parents[1] / "summarize_share_credits.py"
    spec = importlib.util.spec_from_file_location("share_credit_summary_tests", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_precredit_comparison_ignores_only_credit_and_later_dates(summary):
    primary = pd.DataFrame(dict(trade_date=["2017-11-07", "2017-11-08"], total_value=[100., 110.]))
    other = primary.copy(); other.loc[1, "total_value"] = 111.
    assert summary.compare_prefix(primary, other, "trade_date", "2017-11-08") == 1
    other.loc[0, "total_value"] = 101.
    with pytest.raises(ValueError, match="before credit"):
        summary.compare_prefix(primary, other, "trade_date", "2017-11-08")


def test_precredit_comparison_keeps_nonwealth_tables_and_empty_headers(summary):
    primary = pd.DataFrame(dict(ex_date=["2017-06-01"], amount=[10.]))
    assert summary.compare_prefix(primary, primary.copy(), "ex_date", "2017-11-08") == 1
    other = primary.copy(); other.loc[0, "amount"] = 11.
    with pytest.raises(ValueError, match="before credit"):
        summary.compare_prefix(primary, other, "ex_date", "2017-11-08")
    assert summary.compare_prefix(primary.iloc[:0], primary.iloc[:0], "ex_date", "2017-11-08") == 0
