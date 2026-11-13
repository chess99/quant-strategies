import ast
import datetime as dt
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


FAMILY = Path(__file__).resolve().parents[1]
SOURCE = FAMILY / "baseline.py"
OBSERVATION = dt.date(2024, 5, 2)


def load():
    previous = sys.modules.get("jqdata")
    sys.modules["jqdata"] = types.ModuleType("jqdata")
    try:
        spec = importlib.util.spec_from_file_location("bank_credit_dividend_baseline", SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop("jqdata", None)
        else:
            sys.modules["jqdata"] = previous
    return module


def bank_row(**changes):
    row = dict(code="600000.XSHG", npl=1.0, coverage=300.0, cet1=10.0,
               annual_roe=10.0, profit_growth=0.05, dividend_yield=0.05,
               report_date=dt.date(2023, 12, 31), pub_date=dt.date(2024, 4, 20))
    row.update(changes)
    return row


def quote(**changes):
    values = dict(paused=False, is_st=False, name="银行", last_price=10.0,
                  high_limit=11.0, low_limit=9.0)
    values.update(changes)
    return SimpleNamespace(**values)


def test_standalone_point_in_time_and_older_runtime_compatibility():
    source = SOURCE.read_text()
    tree = ast.parse(source)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    options = {(n.args[0].value, n.args[1].value) for n in calls
               if isinstance(n.func, ast.Name) and n.func.id == "set_option"
               and len(n.args) >= 2 and isinstance(n.args[0], ast.Constant)
               and isinstance(n.args[1], ast.Constant)}
    assert ("avoid_future_data", True) in options
    assert ("use_real_price", True) in options
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module == "__future__" and
                        any(n.name == "annotations" for n in node.names))
            assert not (node.module or "").startswith(("quant_research", "alpha_forge"))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"sum", "all", "any"}
            if node.func.id in {"get_fundamentals", "get_all_securities", "get_industry",
                                "get_industry_stocks"}:
                assert "date" in {kw.arg for kw in node.keywords}
            if node.func.id == "get_history_fundamentals":
                assert "watch_date" in {kw.arg for kw in node.keywords}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr != "to_numpy"


def test_credit_score_uses_same_annual_row_and_optional_loan_ratio():
    m = load()
    assert m.score_row(bank_row(), OBSERVATION) == pytest.approx(0.1)
    assert m.score_row(bank_row(loan_ratio=3.5), OBSERVATION) == pytest.approx(0.125)
    assert m.score_row(bank_row(loan_ratio=None), OBSERVATION) == pytest.approx(0.1)
    assert m.score_row(bank_row(loan_ratio=float("nan")), OBSERVATION) == pytest.approx(0.1)
    assert m.score_row(bank_row(loan_ratio=0.5), OBSERVATION) == 0.0


def test_filter_thresholds_are_inclusive_except_positive_roe():
    m = load()
    boundary = bank_row(npl=3.0, coverage=120.0, cet1=8.0, profit_growth=-0.3)
    assert m.score_row(boundary, OBSERVATION) == pytest.approx(0.03)
    assert m.score_row(bank_row(annual_roe=0.0), OBSERVATION) is None


@pytest.mark.parametrize("field,value", [
    ("npl", 3.01), ("npl", -0.1), ("coverage", 119.99),
    ("cet1", 7.99), ("annual_roe", -1.0), ("profit_growth", -0.3001),
    ("dividend_yield", -0.01), ("loan_ratio", -0.1),
    ("npl", None), ("coverage", float("nan")), ("cet1", float("inf")),
    ("annual_roe", float("nan")), ("profit_growth", None),
    ("dividend_yield", float("inf")),
])
def test_ineligible_or_missing_financials_are_not_silently_zero_filled(field, value):
    assert load().score_row(bank_row(**{field: value}), OBSERVATION) is None


def test_publication_boundary_and_stale_report_are_enforced():
    m = load()
    assert m.score_row(bank_row(pub_date=OBSERVATION), OBSERVATION) is not None
    assert m.score_row(bank_row(pub_date=OBSERVATION + dt.timedelta(days=1)), OBSERVATION) is None
    assert m.score_row(bank_row(report_date=OBSERVATION + dt.timedelta(days=1)), OBSERVATION) is None
    edge = OBSERVATION - dt.timedelta(days=m.MAX_REPORT_AGE)
    assert m.score_row(bank_row(report_date=edge), OBSERVATION) is not None
    assert m.score_row(bank_row(report_date=edge - dt.timedelta(days=1)), OBSERVATION) is None
    assert m.score_row(bank_row(pub_date=None), OBSERVATION) is None


def test_ranking_buffer_keeps_rank_twelve_but_drops_rank_thirteen():
    m = load()
    rows = [dict(code="B%02d" % i, score=20 - i) for i in range(1, 17)]
    selected = m.select_codes(rows, {"B12", "B13"}, count=8)
    assert set(selected) == {"B01", "B02", "B03", "B04", "B05", "B06", "B07", "B12"}
    assert len(selected) == len(set(selected)) == 8
    assert m.select_codes([], {"B12"}) == []


def test_tied_ranking_is_deterministic_and_sparse_weights_leave_cash():
    m = load()
    rows = [dict(code=code, score=1.0) for code in ["C", "A", "B"]]
    assert m.select_codes(rows, set()) == ["A", "B", "C"]
    assert m.select_codes(list(reversed(rows)), set()) == ["A", "B", "C"]
    assert m.target_weights([]) == {}
    assert m.target_weights(["A", "B", "C"]) == {"A": 0.2, "B": 0.2, "C": 0.2}
    weights = m.target_weights(["B%02d" % i for i in range(8)])
    assert sum(weights.values()) == pytest.approx(0.98)
    assert set(weights.values()) == {0.1225}


@pytest.mark.parametrize("changes,side,expected", [
    ({}, "buy", True), ({}, "sell", True),
    ({"paused": True}, "buy", False), ({"paused": True}, "sell", False),
    ({"is_st": True}, "buy", False), ({"is_st": True}, "sell", True),
    ({"last_price": 11.0}, "buy", False), ({"last_price": 11.0}, "sell", True),
    ({"last_price": 9.0}, "sell", False), ({"last_price": 9.0}, "buy", True),
    ({"last_price": 0.0}, "buy", False),
    ({"last_price": float("nan")}, "sell", False),
])
def test_buy_and_sell_permissions_are_separate(changes, side, expected):
    assert bool(load().tradable(quote(**changes), side)) is expected


def execution_context(cash=0.0):
    return SimpleNamespace(
        current_dt=dt.datetime(2024, 5, 6, 9, 30),
        portfolio=SimpleNamespace(total_value=100000.0, available_cash=cash, positions={}),
    )


class LazyQuotes(dict):
    def __missing__(self, code):
        value = quote()
        self[code] = value
        return value


def test_failed_sale_does_not_fund_new_purchase(monkeypatch):
    m = load()
    context = execution_context()
    context.portfolio.positions["OLD"] = SimpleNamespace(
        total_amount=10000, closeable_amount=10000, price=10.0, value=100000.0)
    m.g = SimpleNamespace(targets={"NEW": 0.2}, retry_left=5, execution_date=None)
    snapshots = LazyQuotes()
    calls = []
    monkeypatch.setattr(m, "get_current_data", lambda: snapshots, raising=False)
    monkeypatch.setattr(m, "order", lambda code, amount: calls.append((code, amount)), raising=False)
    m.execute_targets(context)
    assert ("OLD", -10000) in calls
    assert not any(amount > 0 for _, amount in calls)
    assert "OLD" in snapshots
    assert m.g.retry_left == 4


def test_buys_use_whole_lots_and_actual_available_cash(monkeypatch):
    m = load()
    context = execution_context(cash=10050.0)
    m.g = SimpleNamespace(targets={"NEW": 0.2}, retry_left=5, execution_date=None)
    snapshots = LazyQuotes()
    calls = []
    monkeypatch.setattr(m, "get_current_data", lambda: snapshots, raising=False)
    monkeypatch.setattr(m, "order", lambda code, amount: calls.append((code, amount)), raising=False)
    m.execute_targets(context)
    purchases = [(code, amount) for code, amount in calls if amount > 0]
    assert len(purchases) == 1
    assert purchases[0][0] == "NEW"
    assert purchases[0][1] % 100 == 0
    assert 0 < purchases[0][1] * 10.0 <= 10050.0
    assert "NEW" in snapshots


def test_sales_precede_purchases_and_only_settled_shares_can_be_sold(monkeypatch):
    m = load()
    context = execution_context()
    old = SimpleNamespace(total_amount=10000, closeable_amount=1000,
                          price=10.0, value=100000.0)
    context.portfolio.positions["OLD"] = old
    m.g = SimpleNamespace(targets={"NEW": 0.2}, retry_left=5, execution_date=None)
    calls = []

    def fill_order(code, amount):
        calls.append((code, amount))
        if code == "OLD":
            assert -1000 <= amount < 0
            old.total_amount += amount
            old.closeable_amount += amount
            context.portfolio.available_cash -= amount * 10.0
        else:
            context.portfolio.available_cash -= amount * 10.0 + 5.0
        return SimpleNamespace(filled=abs(amount))

    monkeypatch.setattr(m, "get_current_data", lambda: LazyQuotes(), raising=False)
    monkeypatch.setattr(m, "order", fill_order, raising=False)
    m.execute_targets(context)
    assert calls[0] == ("OLD", -1000)
    assert any(amount > 0 for _, amount in calls)
    assert context.portfolio.available_cash >= 0


def test_retry_budget_prevents_further_orders(monkeypatch):
    m = load()
    m.g = SimpleNamespace(targets={"NEW": 0.2}, retry_left=0, execution_date=None)
    calls = []
    monkeypatch.setattr(m, "order", lambda *args: calls.append(args), raising=False)
    monkeypatch.setattr(m, "get_current_data", lambda: LazyQuotes(), raising=False)
    m.execute_targets(execution_context(cash=100000.0))
    assert calls == []
