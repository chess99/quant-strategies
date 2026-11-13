import ast
import importlib.util
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "baseline.py"
CORE = ("510300.XSHG", "511010.XSHG", "518880.XSHG")


class LazyData(dict):
    def __missing__(self, code):
        value = NS(last_price=10., high_limit=11., low_limit=9., paused=False, is_st=False)
        self[code] = value
        return value


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setitem(sys.modules, "jqdata", ModuleType("jqdata"))
    spec = importlib.util.spec_from_file_location("allocation_under_test", SOURCE)
    strategy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(strategy)
    state = NS(strategy=strategy, data=LazyData(), orders=[], open_orders={},
               fail_sells=False, partial_sells=False, fail_buys=False, schedules=[], logs=[])
    portfolio = NS(total_value=1_000_000., available_cash=1_000_000., positions={})
    state.context = NS(current_dt=datetime(2026, 11, 16, 10, 30),
                       previous_date=datetime(2026, 11, 13).date(), portfolio=portfolio)
    strategy.g = NS()
    strategy.log = NS(**{name: lambda message, *args: state.logs.append(str(message))
                         for name in ("info", "warning", "error")}, set_level=lambda *args: None)
    state.options = []
    strategy.set_option = lambda *args: state.options.append(args)
    strategy.set_benchmark = lambda *args: None
    strategy.set_slippage = lambda *args, **kwargs: None
    strategy.PriceRelatedSlippage = lambda value: value
    strategy.OrderCost = lambda **kwargs: kwargs
    strategy.set_order_cost = lambda *args, **kwargs: None
    strategy.unschedule_all = lambda: state.schedules.clear()
    strategy.run_daily = lambda callback, time, **kwargs: state.schedules.append((callback, time))
    strategy.get_current_data = lambda: state.data
    strategy.get_open_orders = lambda: state.open_orders
    strategy.LimitOrderStyle = lambda price: NS(limit_price=price)

    def place(code, amount, style):
        state.orders.append((code, amount, style.limit_price))
        if (amount < 0 and state.fail_sells) or (amount > 0 and state.fail_buys):
            return None
        filled = abs(amount)
        if amount < 0 and state.partial_sells:
            filled = (filled // 200) * 100
        signed = filled if amount > 0 else -filled
        price = state.data[code].last_price
        fee = max(5., filled * price * .0003) if filled else 0.
        position = portfolio.positions.setdefault(code, NS(total_amount=0, closeable_amount=0, value=0.))
        position.total_amount += signed
        position.closeable_amount = max(0, position.closeable_amount + signed)
        position.value = position.total_amount * price
        portfolio.available_cash -= signed * price + fee
        portfolio.total_value -= fee
        return NS(filled=filled, amount=abs(amount))

    strategy.order = place
    strategy.initialize(state.context)
    state.hold = lambda code, amount, closeable=None: portfolio.positions.__setitem__(
        code, NS(total_amount=amount, closeable_amount=amount if closeable is None else closeable,
                 value=amount * state.data[code].last_price))
    return state


def advance(engine, minute=35, day=16):
    engine.context.current_dt = datetime(2026, 11, day, 10, minute)
    engine.context.previous_date = (engine.context.current_dt - timedelta(days=1)).date()


def test_platform_contract_and_idempotent_hot_reload(engine):
    tree = ast.parse(SOURCE.read_text())
    forbidden = [node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id in {"sum", "all", "any"}]
    assert not forbidden
    assert "from __future__ import annotations" not in SOURCE.read_text()
    assert ("use_real_price", True) in engine.options
    assert ("avoid_future_data", True) in engine.options
    assert [time for _, time in engine.schedules] == ["10:30", "10:35", "10:45"]
    engine.strategy.after_code_changed(engine.context)
    assert len(engine.schedules) == 3


def test_empty_account_builds_on_non_monday_using_lazy_data_and_cash_reserve(engine):
    advance(engine, minute=30, day=17)
    engine.strategy.rebalance(engine.context)
    assert {code for code, amount, _ in engine.orders if amount > 0} == set(CORE)
    assert all(amount % 100 == 0 for _, amount, _ in engine.orders)
    assert engine.context.portfolio.available_cash >= .005 * engine.context.portfolio.total_value
    assert all(price <= 11. for _, _, price in engine.orders)


def test_old_holding_is_liquidated_before_buying_and_odd_lot_can_be_cleared(engine):
    engine.hold("600000.XSHG", 100_003)
    engine.context.portfolio.available_cash = 0.
    engine.strategy.rebalance(engine.context)
    assert engine.orders[0][:2] == ("600000.XSHG", -100_003)
    assert engine.context.portfolio.positions["600000.XSHG"].total_amount == 0
    assert any(amount > 0 for _, amount, _ in engine.orders[1:])
    assert engine.context.portfolio.available_cash >= 0


@pytest.mark.parametrize("mode", ["rejected", "partial", "uncloseable", "lower_limit"])
def test_failed_or_incomplete_sale_prevents_buys(engine, mode):
    engine.hold("600000.XSHG", 100_000, closeable=0 if mode == "uncloseable" else 100_000)
    engine.context.portfolio.available_cash = 0.
    engine.fail_sells = mode == "rejected"
    engine.partial_sells = mode == "partial"
    if mode == "lower_limit":
        engine.data["600000.XSHG"].last_price = 9.
    engine.strategy.rebalance(engine.context)
    assert not any(amount > 0 for _, amount, _ in engine.orders)
    assert engine.strategy.g.pending


def test_open_orders_block_duplicate_submission(engine):
    engine.open_orders = {1: NS()}
    engine.strategy.rebalance(engine.context)
    assert engine.orders == []
    engine.open_orders = {}
    advance(engine)
    engine.strategy.retry_rebalance(engine.context)
    assert engine.orders


def test_open_order_query_failure_stops_trading_without_same_slot_retry(engine):
    queries = []

    def unavailable():
        queries.append(True)
        raise RuntimeError("order service unavailable")

    engine.strategy.get_open_orders = unavailable
    engine.strategy.rebalance(engine.context)
    engine.strategy.rebalance(engine.context)
    assert len(queries) == 1
    assert engine.orders == []
    assert engine.strategy.g.pending
    assert any("order service unavailable" in message for message in engine.logs)


def test_missing_quotes_do_not_liquidate_old_holdings(engine):
    engine.hold("600000.XSHG", 100_000)
    engine.context.portfolio.available_cash = 0
    engine.strategy.get_current_data = lambda: None
    engine.strategy.rebalance(engine.context)
    assert engine.orders == []
    assert engine.context.portfolio.positions["600000.XSHG"].total_amount == 100_000
    assert engine.strategy.g.pending


def test_directional_limits_allow_selling_at_upper_limit(engine):
    engine.hold("600000.XSHG", 100_000)
    engine.context.portfolio.available_cash = 0
    engine.data["600000.XSHG"].last_price = 11.
    engine.data[CORE[0]].last_price = 11.
    engine.strategy.rebalance(engine.context)
    assert engine.orders[0][1] < 0
    assert not any(code == CORE[0] and amount > 0 for code, amount, _ in engine.orders)
    assert engine.strategy.g.pending


@pytest.mark.parametrize("field,value", [("last_price", float("nan")), ("last_price", float("inf")),
                                         ("last_price", 0.), ("paused", True), ("is_st", True)])
def test_invalid_or_untradeable_core_asset_is_not_bought(engine, field, value):
    setattr(engine.data[CORE[0]], field, value)
    engine.strategy.rebalance(engine.context)
    assert not any(code == CORE[0] and amount > 0 for code, amount, _ in engine.orders)
    assert engine.strategy.g.pending
    assert engine.logs


def test_retry_is_bounded_nonrecursive_and_next_day_can_continue(engine):
    engine.fail_buys = True
    engine.strategy.rebalance(engine.context)
    count = len(engine.orders)
    engine.strategy.rebalance(engine.context)
    engine.strategy.retry_rebalance(engine.context)
    assert len(engine.orders) == count
    advance(engine)
    engine.strategy.retry_rebalance(engine.context)
    advance(engine, minute=45)
    engine.strategy.retry_rebalance(engine.context)
    assert engine.strategy.g.attempts == 3
    count = len(engine.orders)
    advance(engine, minute=50)
    engine.strategy.retry_rebalance(engine.context)
    assert len(engine.orders) == count
    engine.fail_buys = False
    advance(engine, minute=30, day=17)
    engine.strategy.rebalance(engine.context)
    assert len(engine.orders) > count


def test_weekly_band_avoids_small_drift_and_trades_only_material_changes(engine):
    for code, amount in zip(CORE, [39800, 39800, 19900]):
        engine.hold(code, amount)
    engine.context.portfolio.available_cash = 5000.
    engine.strategy.g.first_rebalance = False
    engine.strategy.rebalance(engine.context)
    assert not engine.orders
    engine.hold(CORE[0], 30000)
    engine.hold(CORE[1], 49600)
    advance(engine, minute=30, day=23)
    engine.strategy.rebalance(engine.context)
    assert engine.orders[0][0] == CORE[1]
    assert engine.orders[0][1] < 0
    assert any(code == CORE[0] and amount > 0 for code, amount, _ in engine.orders)


def test_hot_reload_preserves_unfinished_plan_and_seen_callback(engine):
    engine.fail_buys = True
    engine.strategy.rebalance(engine.context)
    targets = dict(engine.strategy.g.targets)
    count = len(engine.orders)
    engine.strategy.after_code_changed(engine.context)
    engine.strategy.rebalance(engine.context)
    assert engine.strategy.g.targets == targets
    assert len(engine.orders) == count


def test_hot_reload_from_another_strategy_discards_foreign_targets(engine):
    engine.strategy.g = NS(targets={"600000.XSHG": .125}, pending=True,
                           first_rebalance=False, attempts=99)
    engine.strategy.after_code_changed(engine.context)
    assert engine.strategy.g.targets == {}
    assert engine.strategy.g.first_rebalance
    assert engine.strategy.g.attempts == 0
    engine.strategy.rebalance(engine.context)
    assert {code for code, quantity, _ in engine.orders if quantity > 0} == set(CORE)


def test_first_trading_day_after_closed_monday_is_a_weekly_check(engine):
    engine.strategy.g.first_rebalance = False
    for code, amount in zip(CORE, [30000, 49600, 19900]):
        engine.hold(code, amount)
    engine.context.portfolio.available_cash = 5000.
    advance(engine, minute=30, day=17)
    engine.context.previous_date = datetime(2026, 11, 13).date()
    engine.strategy.rebalance(engine.context)
    assert engine.orders


def test_minimum_commission_and_affordability_never_spend_reserved_cash(engine):
    engine.context.portfolio.total_value = 30_000.
    engine.context.portfolio.available_cash = 30_000.
    engine.data[CORE[1]].last_price = 130.
    engine.data[CORE[1]].high_limit = 140.
    engine.data[CORE[1]].low_limit = 120.
    engine.strategy.rebalance(engine.context)
    assert engine.context.portfolio.available_cash >= .005 * engine.context.portfolio.total_value
    assert not any(code == CORE[1] for code, _, _ in engine.orders)


def test_subminimum_affordable_tail_finishes_instead_of_retrying_forever(engine):
    engine.strategy.g.first_rebalance = False
    engine.strategy.g.pending = True
    engine.strategy.g.targets = {CORE[0]: 400}
    engine.data[CORE[0]].last_price = 5.
    engine.data[CORE[0]].high_limit = 6.
    engine.data[CORE[0]].low_limit = 4.
    engine.context.portfolio.available_cash = 6000.
    engine.strategy.rebalance(engine.context)
    assert engine.orders == []
    assert not engine.strategy.g.pending


def test_scaled_small_orders_execute_one_legal_leg_when_budget_allows(engine):
    engine.strategy.g.first_rebalance = False
    engine.strategy.g.pending = True
    engine.strategy.g.targets = {CORE[0]: 400, CORE[1]: 400}
    for code in CORE[:2]:
        engine.data[code].last_price = 5.
        engine.data[code].high_limit = 6.
        engine.data[code].low_limit = 4.
    engine.context.portfolio.available_cash = 7500.
    engine.strategy.rebalance(engine.context)
    assert len(engine.orders) == 1
    assert engine.orders[0][1] == 400
    assert not engine.strategy.g.pending


def test_non_liquidation_odd_lot_sale_tail_does_not_block_future_weeks(engine):
    engine.hold(CORE[0], 40_005)
    engine.strategy.g.first_rebalance = False
    engine.strategy.g.pending = True
    engine.strategy.g.targets = {CORE[0]: 40_000}
    engine.strategy.rebalance(engine.context)
    assert not engine.orders
    assert not engine.strategy.g.pending
