import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest


def load_module():
    path = Path(__file__).parents[1] / "account.py"
    spec = importlib.util.spec_from_file_location("bank_account", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def module():
    return load_module()


def make_book(module, actions, tax_mode="fifo"):
    from quant_research.backtest import BacktestConfig, CostModel
    dates = pd.bdate_range("2020-01-01", "2022-02-01")
    bars = pd.DataFrame({"trade_date": dates, "symbol": "SH600000", "open": 10.,
                         "close": 10., "volume": 1e8})
    state = bars[["trade_date", "symbol"]].assign(
        paused=False, is_st=False, buy_blocked=False, sell_blocked=False,
        status_quality="B", st_quality="B", limit_quality="B", high_limit=11., low_limit=9.)
    return module.BankAccount(bars, state, calendar=dates, payment_lag=2, tax_mode=tax_mode,
        corporate_actions=pd.DataFrame(actions),
        config=BacktestConfig(initial_cash=100000, slippage_rate=0),
        costs=CostModel(buy_commission=0, sell_commission=0, minimum_commission=0,
                        stock_stamp_tax_schedule=()))


def test_dividend_receivable_fifo_and_sale_after_record(module):
    book = make_book(module, [dict(symbol="SH600000", action_date="2020-01-10",
                                 action_type="cash_dividend", cash_per_share=1.)])
    book.order_target("2020-01-02", "SH600000", 1000)
    rec = book.mark_close("2020-01-10")
    assert rec["dividend_receivable"] == 1000
    assert rec["dividend_tax_liability"] == 200
    assert rec["total_value"] == pytest.approx(100800)
    book.order_target("2020-01-13", "SH600000", 0)
    assert book.dividend_tax_paid == pytest.approx(200)
    assert book.mark_close("2020-01-13")["dividend_receivable"] == 1000
    assert book.mark_close("2020-01-14")["dividend_receivable"] == 0
    assert book.cash == pytest.approx(100800)


def test_fifo_old_lot_exempt_new_lot_taxed_and_split_preserves_basis(module):
    book = make_book(module, [
        dict(symbol="SH600000", action_date="2021-01-08", action_type="cash_dividend",
             cash_per_share=1.),
        dict(symbol="SH600000", action_date="2021-01-08", action_type="bonus",
             share_multiplier=2.)])
    book.order_target("2020-01-02", "SH600000", 1000)
    book.order_target("2021-01-04", "SH600000", 2000)
    book.mark_close("2021-01-08")
    assert book.positions["SH600000"].shares == 4000
    assert book.tax_liability(pd.Timestamp("2021-01-08")) == pytest.approx(200)
    book.order_target("2021-01-11", "SH600000", 2000)
    assert book.dividend_tax_paid == 0
    book.order_target("2021-01-12", "SH600000", 0)
    assert book.dividend_tax_paid == pytest.approx(200)


def test_no_dividend_to_ex_day_buyer_and_calendar_tax_boundaries(module):
    assert module.dividend_tax_rate(pd.Timestamp("2020-01-02"), pd.Timestamp("2020-02-02")) == .2
    assert module.dividend_tax_rate(pd.Timestamp("2020-01-02"), pd.Timestamp("2020-02-03")) == .1
    assert module.dividend_tax_rate(pd.Timestamp("2020-01-02"), pd.Timestamp("2021-01-04")) == 0
    book = make_book(module, [dict(symbol="SH600000", action_date="2020-01-10",
                                 action_type="cash_dividend", cash_per_share=1.)])
    book.order_target("2020-01-10", "SH600000", 1000)
    assert book.mark_close("2020-01-10")["dividend_receivable"] == 0


def test_capacity_uses_supplied_lagged_volume(module):
    book = make_book(module, [])
    key = (pd.Timestamp("2020-01-02"), "SH600000")
    book._bars_lookup[key]["volume"] = 1000
    book.order_target("2020-01-02", "SH600000", 1000)
    assert book.positions["SH600000"].shares == 100


def test_missing_capacity_never_bypasses_participation_limit(module):
    book = make_book(module, [])
    key = (pd.Timestamp("2020-01-02"), "SH600000")
    book._bars_lookup[key]["volume"] = float("nan")
    book.order_target("2020-01-02", "SH600000", 1000)
    assert not book.positions


def test_stock_dividend_tax_basis_is_not_extra_cash(module):
    book = make_book(module, [
        dict(symbol="SH600000",action_date="2020-01-10",action_type="cash_dividend",
             cash_per_share=.05,taxable_stock_dividend_per_old_share=.2),
        dict(symbol="SH600000",action_date="2020-01-10",action_type="bonus",share_multiplier=1.2)])
    book.order_target("2020-01-02","SH600000",1000)
    row = book.mark_close("2020-01-10")
    assert row["dividend_receivable"] == 50
    assert row["dividend_tax_liability"] == pytest.approx(50)
