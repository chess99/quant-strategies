import ast
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "joinquant_etf_hold.py"


def load():
    old = sys.modules.get("jqdata")
    sys.modules["jqdata"] = types.ModuleType("jqdata")
    try:
        spec = importlib.util.spec_from_file_location("jq_dividend_hold", SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if old is None:
            sys.modules.pop("jqdata", None)
        else:
            sys.modules["jqdata"] = old
    return module


@pytest.mark.parametrize("cash,price", [(0, 1), (100, 1), (1000000, 1.234), (1000000, 5.678)])
def test_whole_lots_fit_cash_including_minimum_fee_and_slippage(cash, price):
    m = load()
    shares = m.affordable_shares(cash, price)
    assert shares >= 0 and shares % 100 == 0
    if shares:
        gross = shares * price * 1.0005
        assert gross + max(5, gross * .0003) <= cash


def test_passive_hold_stops_rebalancing_after_initial_fill(monkeypatch):
    m = load()
    m.g = SimpleNamespace(finished=True)
    monkeypatch.setattr(m, "get_current_data", lambda: pytest.fail("已持有不再调仓"), raising=False)
    m.execute(SimpleNamespace())


def test_platform_contract_and_etf_has_no_stock_stamp_tax():
    text = SOURCE.read_text()
    tree = ast.parse(text)
    assert 'ETF = "512890.XSHG"' in text
    assert 'set_option("avoid_future_data", True)' in text
    assert 'set_option("use_real_price", True)' in text
    assert 'close_tax=0' in text
    assert 'current_data[ETF]' in text
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id in {"sum", "all", "any"} for n in ast.walk(tree))
