"""共同账户内的真实现金/整数份归属；全部为合成事件。"""

import importlib.util
import io
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def book_module():
    path = Path(__file__).resolve().parents[1] / "satellite_book.py"
    spec = importlib.util.spec_from_file_location("satellite_book_tests", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_shared_fill_allocates_one_real_fee_and_keeps_cash_and_integer_shares(book_module):
    book = book_module.CapitalBook({"satellite": .2, "core": .8}, stock_symbols={"SZ000001"})
    book.observe(dict(sequence=1, kind="initial", trade_date=pd.NaT,
        state=dict(cash=10000., positions={}, receivables=[], previous_close_nav=10000.)))
    book.expect_order("SH510300", {"satellite": 100, "core": 300})
    record = dict(symbol="SH510300", side="buy", filled_shares=300, requested_shares=400,
        price=10., gross_value=3000., total_fee=5.)
    state = dict(cash=6995., positions={"SH510300": dict(shares=300, last_price=10.)}, receivables=[])
    book.observe(dict(sequence=2, kind="order", trade_date=pd.Timestamp("2024-01-02"), record=record,
        cash_flows=[dict(event="buy", symbol="SH510300", amount=-3005.)], state=state))
    assert book.owned("satellite", "SH510300") == 75
    assert book.owned("core", "SH510300") == 225
    assert sum(book.cash.values()) == pytest.approx(6995.)
    assert sum(row["fee_cny"] for row in book.order_rows) == pytest.approx(5.)
    book.assert_state(state)


def test_only_month_first_actual_cash_can_move_and_target_can_remain_unfunded(book_module):
    book = book_module.CapitalBook({"satellite": .2, "core": .8}, stock_symbols={"SZ000001"})
    book.observe(dict(sequence=1, kind="initial", trade_date=pd.NaT,
        state=dict(cash=10000., positions={}, receivables=[], previous_close_nav=10000.)))
    native = type("View", (), dict(quote=lambda self, symbol: {}, positions=lambda self: {}))()
    with pytest.raises(ValueError, match="month-start"):
        book.rebalance(pd.Timestamp("2024-01-03"), 3000., native, month_start=False)
    book.rebalance(pd.Timestamp("2024-01-02"), 12000., native, month_start=True)
    assert book.cash == pytest.approx(dict(satellite=10000., core=0.))
    assert book.transfer_rows[-1]["amount"] == 8000.
    assert book.transfer_rows[-1]["unfunded_gap"] == pytest.approx(2000.)


def test_ownership_claim_dividend_uses_entitlement_not_current_holdings(book_module):
    book = book_module.CapitalBook({"satellite": .2, "core": .8}, stock_symbols={"SZ000001"})
    book.observe(dict(sequence=1, kind="initial", trade_date=pd.NaT,
        state=dict(cash=10000., positions={}, receivables=[], previous_close_nav=10000.)))
    book.holdings["SH510300"] = dict(satellite=100, core=300)
    claim = dict(symbol="SH510300", ex_date=pd.Timestamp("2024-01-03"), pay_date=pd.Timestamp("2024-01-05"),
        source_ref="official", claim_kind="cash_dividend", entitled_shares=400, gross_amount=400., tax_amount=0.,
        amount=400., paid_date=pd.NaT)
    state = dict(cash=10000., positions={"SH510300": dict(shares=400, last_price=9.)}, receivables=[claim])
    book.observe(dict(sequence=2, kind="corporate_action", trade_date=pd.Timestamp("2024-01-03"),
        record=dict(symbol="SH510300", shares_before=400, shares_after=400, entitled_shares=400,
            ex_date=claim["ex_date"], record_date=pd.NaT), state=state))
    book.holdings.clear()  # cash attribution must retain original qualification.
    paid = dict(claim, paid_date=claim["pay_date"])
    book.observe(dict(sequence=3, kind="payment", trade_date=claim["pay_date"], record=paid,
        cash_flows=[dict(event="dividend_payment", symbol="SH510300", amount=400.)],
        state=dict(cash=10400., positions={}, receivables=[paid])))
    assert book.cash["satellite"] == pytest.approx(2100.)
    assert book.cash["core"] == pytest.approx(8300.)
    assert book.outstanding("satellite") == book.outstanding("core") == 0.


def test_funding_fee_cannot_reverse_the_frozen_transfer_direction(book_module):
    book = book_module.CapitalBook({"satellite": .2, "core": .8})
    book.observe(dict(sequence=1, kind="initial", trade_date=pd.NaT,
        state=dict(cash=10000., positions={}, receivables=[], previous_close_nav=10000.)))
    book.cash["satellite"] = 1995.  # settled costs after the earlier 2004 planning mark.
    native = type("View", (), dict(quote=lambda self, symbol: {}, positions=lambda self: {}))()
    book.rebalance(pd.Timestamp("2024-01-02"), 2000., native, month_start=True, frozen_gap=-4.,
        planning_satellite_nav=2004., planning_sequence=1, funding_plan_id="fixed")
    assert book.transfer_rows[-1]["donor"] == "satellite"
    assert book.cash["satellite"] == 1991.
    assert book.transfer_rows[-1]["amount"] == 4.


def test_shared_internal_cross_requires_real_owned_cash_and_never_creates_master_flow(book_module):
    book = book_module.CapitalBook({"satellite": .2, "core": .8})
    book.observe(dict(sequence=1, kind="initial", trade_date=pd.NaT,
        state=dict(cash=10000., positions={}, receivables=[], previous_close_nav=10000.)))
    book.holdings["SH510300"] = dict(core=300)
    quantity = book.internal_cross(pd.Timestamp("2024-01-02"), "SH510300", "core", "satellite", 300, 10.)
    assert quantity == 200
    assert sum(book.cash.values()) == 10000.
    assert book.cash["satellite"] == 0.
    assert book.owned("core", "SH510300") == 100 and book.owned("satellite", "SH510300") == 200
    assert sum(row["amount"] for row in book.cash_rows if row["event"].startswith("internal-cross")) == 0.


def test_empty_sleeve_tables_keep_their_csv_contract(book_module):
    book = book_module.CapitalBook({"satellite": 0., "core": 1.})
    for name, frame in book.frames().items():
        restored = pd.read_csv(io.StringIO(frame.to_csv(index=False)))
        assert restored.empty and len(restored.columns) > 0, name
