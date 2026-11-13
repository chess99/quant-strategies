"""数据接口边界与交易失败场景，不依赖聚宽或网络。"""
import datetime as dt
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest


def load():
    original = sys.modules.get("jqdata")
    sys.modules["jqdata"] = types.ModuleType("jqdata")
    try:
        path = Path(__file__).resolve().parents[1] / "baseline.py"
        spec = importlib.util.spec_from_file_location("bank_data_execution", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if original is None:
            sys.modules.pop("jqdata", None)
        else:
            sys.modules["jqdata"] = original
    return module


def test_future_announcements_quarters_and_stale_reports_do_not_enter_annual_pool():
    m = load()
    raw = pd.DataFrame([
        ["A", "2022-12-31", "2023-04-20", 10],
        ["A", "2023-12-31", "2024-04-30", 20],
        ["B", "2022-12-31", "2023-04-20", 30],
        ["B", "2023-12-31", "2024-05-10", 40],
        ["C", "2023-09-30", "2023-10-31", 50],
        ["D", "2021-12-31", "2022-04-30", 60],
    ], columns=["code", "statDate", "pubDate", "roe"])
    visible = m.latest_visible(raw, dt.date(2024, 5, 2)).set_index("code")
    assert visible.roe.to_dict() == {"A": 20, "B": 30}
    with pytest.raises(ValueError, match="pubDate"):
        m.latest_visible(raw.drop(columns="pubDate"), dt.date(2024, 5, 2))


def test_history_query_uses_annual_mode_and_explicit_watch_date(monkeypatch):
    m = load()
    observation = dt.date(2024, 5, 2)
    captured = {}

    def history(codes, **kwargs):
        captured.update(kwargs)
        return pd.DataFrame([dict(code="A", statDate="2023-12-31", pubDate="2024-04-30")])

    monkeypatch.setattr(m, "get_history_fundamentals", history, raising=False)
    table = SimpleNamespace(pubDate="publication")
    result = m.annual_data(["A"], table, ["credit"], observation)
    assert len(result) == 1
    assert captured == dict(fields=["publication", "credit"], watch_date=observation,
                            count=1, interval="1y", stat_by_year=True)


def test_empty_history_fails_explicitly_without_statdate_bypass(monkeypatch):
    m = load()
    table = SimpleNamespace(pubDate="pub")
    monkeypatch.setattr(m, "get_history_fundamentals", lambda *a, **k:
        pd.DataFrame(columns=["code", "statDate", "pubDate"]), raising=False)
    with pytest.raises(ValueError, match="空表"):
        m.annual_data(["A"], table, [], dt.date(2025, 6, 2))


def test_credit_backup_respects_publication_and_prefers_newer_report(monkeypatch):
    m = load()
    m.log = SimpleNamespace(warn=lambda *args: None, info=lambda *args: None)
    m.bank_indicator = SimpleNamespace(Nonperforming_loan_rate="npl",
        non_performing_loan_provision_coverage="coverage", core_level_capital_adequacy_ratio="cet1")
    m.CREDIT_BACKUP = [["A", "2024-12-31", "2025-04-30", 1.0, 300.0, 10.0],
                       ["FUTURE", "2025-12-31", "2026-04-30", 0.1, 999.0, 99.0]]
    old = pd.DataFrame([dict(code="A", statDate=pd.Timestamp("2023-12-31"),
        pubDate=pd.Timestamp("2024-04-30"), Nonperforming_loan_rate=2.0,
        non_performing_loan_provision_coverage=200.0, core_level_capital_adequacy_ratio=9.0)])
    monkeypatch.setattr(m, "annual_data", lambda *a: old)
    early = m.credit_data(["A", "FUTURE"], dt.date(2025, 3, 31))
    assert early.iloc[0].credit_source == "joinquant"
    assert early.iloc[0].Nonperforming_loan_rate == 2.0
    later = m.credit_data(["A", "FUTURE"], dt.date(2025, 6, 2))
    assert later.code.tolist() == ["A"]
    assert later.iloc[0].Nonperforming_loan_rate == 1.0
    assert later.iloc[0].credit_source == "embedded-annual"


def test_incomplete_native_row_cannot_override_complete_same_year_backup(monkeypatch):
    m = load()
    m.log = SimpleNamespace(warn=lambda *args: None, info=lambda *args: None)
    m.bank_indicator = SimpleNamespace(Nonperforming_loan_rate="npl",
        non_performing_loan_provision_coverage="coverage", core_level_capital_adequacy_ratio="cet1")
    m.CREDIT_BACKUP = [["A", "2024-12-31", "2025-04-30", 1.0, 300.0, 10.0]]
    native = pd.DataFrame([dict(code="A", statDate=pd.Timestamp("2024-12-31"),
        pubDate=pd.Timestamp("2025-04-30"), Nonperforming_loan_rate=float("nan"),
        non_performing_loan_provision_coverage=300.0, core_level_capital_adequacy_ratio=10.0)])
    monkeypatch.setattr(m, "annual_data", lambda *a: native)
    result = m.credit_data(["A"], dt.date(2025, 6, 2))
    assert result.iloc[0].credit_source == "embedded-annual"
    assert result.iloc[0].Nonperforming_loan_rate == 1.0
    m.CREDIT_BACKUP = []
    assert m.credit_data(["A"], dt.date(2025, 6, 2)).empty


def test_persistent_signal_failures_cannot_be_reported_as_successful_backtest(monkeypatch):
    m = load()
    m.g = SimpleNamespace(signal_month=None, targets={"OLD": 0.2}, retry_left=0,
                          signal_failures=0)
    m.log = SimpleNamespace(error=lambda *a: None)
    monkeypatch.setattr(m, "set_order_cost", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(m, "OrderCost", lambda **k: k, raising=False)
    monkeypatch.setattr(m, "get_trade_days", lambda **k: [dt.date(2025, 5, 30)], raising=False)

    def broken(_):
        raise ValueError("coverage missing")

    monkeypatch.setattr(m, "candidate_rows", broken)
    context = SimpleNamespace(current_dt=dt.datetime(2025, 6, 3),
                              portfolio=SimpleNamespace(positions={}))
    for _ in range(4):
        m.prepare(context)
    with pytest.raises(RuntimeError, match="连续5"):
        m.prepare(context)
    assert m.g.targets == {"OLD": 0.2}


def test_cash_dividends_are_adjusted_for_same_day_and_later_bonus_shares():
    m = load()
    rows = [
        dict(a_xr_date="2018-07-04", bonus_ratio_rmb=3.0,
             dividend_ratio=None, transfer_ratio=4.0),
        dict(a_xr_date="2018-10-10", bonus_ratio_rmb=None,
             dividend_ratio=2.0, transfer_ratio=None),
        dict(a_xr_date="2018-11-10", bonus_ratio_rmb=1.0,
             dividend_ratio=None, transfer_ratio=None),
        dict(a_xr_date="2019-07-01", bonus_ratio_rmb=100.0,
             dividend_ratio=100.0, transfer_ratio=None),
        dict(a_xr_date="2017-01-01", bonus_ratio_rmb=200.0,
             dividend_ratio=None, transfer_ratio=None),
    ]
    assert m.adjusted_cash_dividends(rows, dt.date(2019, 2, 21)) == pytest.approx(
        0.3 / 1.4 / 1.2 + 0.1)
    assert m.adjusted_cash_dividends(list(reversed(rows)), dt.date(2019, 2, 21)) == pytest.approx(
        0.3 / 1.4 / 1.2 + 0.1)


def test_separate_cash_and_transfer_events_on_same_date_do_not_depend_on_row_order():
    m = load()
    rows = [dict(a_xr_date="2018-07-04", bonus_ratio_rmb=3.0),
            dict(a_xr_date="2018-07-04", transfer_ratio=4.0)]
    for events in (rows, list(reversed(rows))):
        assert m.adjusted_cash_dividends(events, dt.date(2019, 2, 21)) == pytest.approx(0.3 / 1.4)


def test_first_midmonth_session_builds_once_and_failures_preserve_holdings(monkeypatch):
    m = load()
    m.g = SimpleNamespace(signal_month=None, targets={}, retry_left=0)
    m.log = SimpleNamespace(info=lambda *args: None, error=lambda *args: None)
    monkeypatch.setattr(m, "set_order_cost", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(m, "OrderCost", lambda **k: k, raising=False)
    monkeypatch.setattr(m, "get_trade_days", lambda **k: [dt.date(2024, 5, 14)], raising=False)
    seen = []

    def candidates(observation):
        seen.append(observation)
        return [dict(code="A", score=1.0)]

    monkeypatch.setattr(m, "candidate_rows", candidates)
    context = SimpleNamespace(current_dt=dt.datetime(2024, 5, 15),
                              portfolio=SimpleNamespace(positions={}))
    m.prepare(context)
    assert seen == [dt.date(2024, 5, 14)]
    assert m.g.targets == {"A": 0.2}
    assert m.g.retry_left == 5
    m.prepare(context)
    assert len(seen) == 1
    context.current_dt = dt.datetime(2024, 6, 3)

    def broken(_):
        raise ValueError("provider unavailable")

    monkeypatch.setattr(m, "candidate_rows", broken)
    m.prepare(context)
    assert m.g.targets == {"A": 0.2}
    assert m.g.signal_month == (2024, 5)
    assert m.g.retry_left == 0


def test_unsellable_stock_does_not_spend_cash_reserve_or_retry_twice_today(monkeypatch):
    m = load()
    m.g = SimpleNamespace(targets={"A": 0.2, "B": 0.2, "C": 0.2},
                          retry_left=5, execution_date=None)
    portfolio = SimpleNamespace(total_value=100000.0, available_cash=50000.0,
        positions={"OLD": SimpleNamespace(total_amount=5000, closeable_amount=5000)})
    context = SimpleNamespace(current_dt=dt.datetime(2024, 5, 15, 9, 30), portfolio=portfolio)
    snapshots = dict((code, SimpleNamespace(paused=code == "OLD", last_price=10.0,
        high_limit=11.0, low_limit=9.0, is_st=False, name="银行"))
        for code in ["OLD", "A", "B", "C"])
    monkeypatch.setattr(m, "get_current_data", lambda: snapshots, raising=False)
    orders = []

    def buy(code, amount):
        assert amount > 0 and amount % 100 == 0
        orders.append((code, amount))
        portfolio.available_cash -= amount * 10.005 * 1.0003
        return SimpleNamespace()

    monkeypatch.setattr(m, "order", buy, raising=False)
    m.execute_targets(context)
    assert len(orders) == 3
    assert portfolio.available_cash >= 2000.0
    assert m.g.retry_left == 4
    m.execute_targets(context)
    assert len(orders) == 3
    assert m.g.retry_left == 4
