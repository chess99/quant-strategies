"""显式混合证券配置；默认None保留原账户输出。"""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def account():
    path = Path(__file__).resolve().parents[1] / "account.py"
    spec = importlib.util.spec_from_file_location("mixed_account_tests", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def fixture():
    days = pd.bdate_range("2024-01-02", periods=26)
    bars = pd.DataFrame([dict(trade_date=day, symbol=symbol, open=10., close=10., volume=100000.,
        buy_blocked=False, sell_blocked=False) for day in days for symbol in ("SZ000001", "SH510300")])
    plans = [dict(execution_date=days[20], observation_date=days[19], weights={"SZ000001": .4, "SH510300": .4}),
             dict(execution_date=days[21], observation_date=days[20], weights={})]
    return days, bars, plans


def parameters():
    return dict(initial_cash=10000., asset_type="stock", slippage=.003, max_adv=.01,
                commission=.0003, min_commission=0.)


def overrides():
    return {"SH510300": dict(asset_type="etf", slippage=.001, cash_dividend_tax=0., stock_bonus_tax=0.)}


def test_mixed_fees_slippage_and_types_are_per_security(account):
    days, bars, plans = fixture()
    result = account.run_account(bars, days, plans, instrument_overrides=overrides(), **parameters())
    fills = result["trades"].set_index(["symbol", "side"])
    stock_buy, stock_sell = fills.loc[("SZ000001", "buy")], fills.loc[("SZ000001", "sell")]
    etf_buy, etf_sell = fills.loc[("SH510300", "buy")], fills.loc[("SH510300", "sell")]
    assert stock_buy.price == pytest.approx(10.03) and stock_sell.price == pytest.approx(9.97)
    assert etf_buy.price == pytest.approx(10.01) and etf_sell.price == pytest.approx(9.99)
    assert stock_buy.transfer_fee == pytest.approx(stock_buy.gross_value * .00001)
    assert stock_sell.stamp_tax == pytest.approx(stock_sell.gross_value * .0005)
    assert etf_buy.transfer_fee == etf_sell.transfer_fee == etf_sell.stamp_tax == 0.
    assert set(result["instrument_rules"].asset_type) == {"stock", "etf"}


def test_none_and_readonly_observer_cannot_change_default_outputs_or_see_future(account):
    days, bars, plans = fixture()
    expected = account.run_account(bars, days, plans, **parameters())
    events = []
    def observe(event):
        events.append(event.copy())
        if "state" in event:
            event["state"]["cash"] = -999.  # callback gets a detached copy.
    actual = account.run_account(bars, days, plans, instrument_overrides=None, event_observer=observe, **parameters())
    assert actual.keys() == expected.keys()
    for key in expected:
        if isinstance(expected[key], pd.DataFrame):
            pd.testing.assert_frame_equal(expected[key], actual[key], check_exact=True)
        else:
            assert expected[key] == actual[key]
    assert events
    assert any(row["kind"] == "before_policy" for row in events)
    assert any(row["kind"] == "session_close" for row in events)
    for row in events:
        if row["kind"] != "session_close":
            assert "current_close" not in str(row.get("state", {}))


def test_mixed_cash_and_bonus_tax_do_not_leak_to_etf(account):
    days, bars, plans = fixture(); plans = plans[:1]
    actions = pd.DataFrame([
        dict(symbol="SZ000001", ex_date=days[21], record_date=days[20], pay_date=days[23],
            cash_per_share=1., share_multiplier=1.2, stock_bonus_rate=.1, capital_conversion_rate=.1,
            share_available_date=days[24], bonus_tax_par_value_per_share=1., bonus_tax_basis_source_ref="stock-par",
            source_ref="stock-action"),
        dict(symbol="SH510300", ex_date=days[21], pay_date=days[23], cash_per_share=.5,
            share_multiplier=1.003, unit_rounding_policy="ceil", unit_rounding_source_ref="etf-action", source_ref="etf-action")])
    result = account.run_account(bars, days, plans, actions=actions, instrument_overrides=overrides(), **parameters())
    cash = result["receivables"].query("claim_kind == 'cash_dividend'").set_index("symbol")
    assert cash.loc["SZ000001", "tax_amount"] == pytest.approx(80.)
    assert cash.loc["SH510300", "tax_amount"] == 0.
    bonus = result["receivables"].query("claim_kind == 'stock_bonus_tax'")
    assert bonus.symbol.tolist() == ["SZ000001"] and bonus.tax_amount.iloc[0] == pytest.approx(8.)
    acts = result["actions"].set_index("symbol")
    assert acts.loc["SZ000001", "shares_after"] == 480
    assert acts.loc["SH510300", "unit_shares_credited"] == 402
    locked = result["holdings"].query("symbol == 'SZ000001' and trade_date == @days[21]")
    assert locked.available_shares.iloc[0] == 400


@pytest.mark.parametrize("patch", [{"SH510300": {"bogus": 0}}, {"SH510300": {"slippage": -1}},
    {"SH510300": {"asset_type": "unknown"}}, {"SH999999": {"asset_type": "etf"}}])
def test_unknown_or_invalid_instrument_override_rejected(account, patch):
    days, bars, plans = fixture()
    with pytest.raises(ValueError, match="instrument"):
        account.run_account(bars, days, plans, instrument_overrides=patch, **parameters())


def test_readonly_canonical_fee_quote_does_not_fill_or_spend_capacity(account):
    days, bars, _ = fixture(); quotes = []
    def policy(day, view):
        if day != days[20]:
            return
        for _ in range(3):
            quotes.append(view.transaction_fees("SH510300", "sell", 1000.))
        assert view.cash() == 10000.
        assert not view.positions()
        outcome = view.order_target("SH510300", 400, observation_date=days[19])
        assert outcome["filled_shares"] == 400
    out = account.run_account(bars, days, [], policy_step=policy, policy_symbols=["SZ000001", "SH510300"],
        instrument_overrides=overrides(), **parameters())
    assert all(value == dict(commission=.3, stamp_tax=0., transfer_fee=0., total_fee=.3) for value in quotes)
    assert len(out["trades"]) == 1
