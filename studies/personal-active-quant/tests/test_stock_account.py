"""股票费用和保守分红税；只用合成输入验证账本，不计算研究收益。"""

import importlib.util
from pathlib import Path
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest


SOURCE = Path(__file__).resolve().parents[1] / "account.py"
SYMBOL = "SH600000"


def runner():
    spec = importlib.util.spec_from_file_location("personal_stock_account", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_account


def inputs(first_trade="2024-01-30", periods=25):
    dates = pd.bdate_range(end=pd.Timestamp(first_trade), periods=21).append(
        pd.bdate_range(start=pd.Timestamp(first_trade) + pd.offsets.BDay(), periods=periods - 21))
    bars = pd.DataFrame({"symbol": SYMBOL, "trade_date": dates, "open": 10.,
                         "close": 10., "volume": 100_000., "buy_blocked": False,
                         "sell_blocked": False})
    return dates, bars


def schedule(dates, offset=20, weights=None):
    return {"execution_date": dates[offset], "observation_date": dates[offset - 1],
            "weights": {SYMBOL: .5} if weights is None else weights}


def run(bars, dates, plans, actions=None, **kwargs):
    options = dict(initial_cash=10_000., commission=.0003, min_commission=5.,
                   slippage=0., asset_type="stock")
    options.update(kwargs)
    return runner()(bars, dates, plans, actions, **options)


def action(dates, multiplier=1.):
    return pd.DataFrame([{"symbol": SYMBOL, "ex_date": dates[21], "pay_date": dates[23],
                          "record_date": dates[20],
                          "cash_per_share": 1., "share_multiplier": multiplier,
                          "stock_bonus_rate": 0., "capital_conversion_rate": float(max(Decimal(0), Decimal(str(multiplier)) - 1)),
                          "share_available_date": dates[21] if multiplier > 1 else pd.NaT,
                          "source_ref": "official/synthetic-dividend"}])


@pytest.mark.parametrize("sell_date,stamp_rate", [
    ("2018-01-31", .001), ("2023-08-25", .001), ("2023-08-28", .0005),
])
def test_stock_historical_stamp_tax_is_sell_only(sell_date, stamp_rate):
    buy_date = pd.Timestamp(sell_date) - pd.offsets.BDay()
    dates, bars = inputs(buy_date)
    out = run(bars, dates, [schedule(dates), schedule(dates, 21, {})])
    buy, sell = out["trades"].iloc[0], out["trades"].iloc[1]
    assert buy.stamp_tax == 0.
    assert sell.trade_date == pd.Timestamp(sell_date)
    assert sell.stamp_tax == pytest.approx(sell.gross_value * stamp_rate)
    for trade in (buy, sell):
        assert trade.commission == 5.
        assert trade.total_fee == pytest.approx(
            trade.commission + trade.stamp_tax + trade.transfer_fee)
    ledger = out["cash"].set_index("event")
    assert ledger.loc["buy", "amount"] == pytest.approx(-buy.gross_value - buy.total_fee)
    assert ledger.loc["sell", "amount"] == pytest.approx(sell.gross_value - sell.total_fee)
    assert ledger.amount.sum() == pytest.approx(out["equity"].iloc[-1].cash)


@pytest.mark.parametrize("first_trade,buy_rate,sell_rate", [
    ("2022-04-27", .00002, .00002), ("2022-04-28", .00002, .00001),
    ("2022-04-29", .00001, .00001),
])
def test_stock_transfer_fee_changes_on_effective_date_on_both_sides(
        first_trade, buy_rate, sell_rate):
    dates, bars = inputs(first_trade)
    out = run(bars, dates, [schedule(dates), schedule(dates, 21, {})])
    buy, sell = out["trades"].iloc[0], out["trades"].iloc[1]
    assert buy.transfer_fee == pytest.approx(buy.gross_value * buy_rate)
    assert sell.transfer_fee == pytest.approx(sell.gross_value * sell_rate)


def test_buy_budget_includes_transfer_fee_and_commission_without_overdraft():
    dates, bars = inputs("2022-04-28")
    # 200 股原价 2000 元，加 50 元佣金已可负担；过户费使它超出现金预算。
    out = run(bars, dates, [schedule(dates, weights={SYMBOL: .995})],
              initial_cash=2050., commission=0., min_commission=50., retry_days=0)
    trade = out["trades"].iloc[0]
    assert trade.filled_shares == 100
    assert trade.total_fee == pytest.approx(50.02)
    assert out["equity"].cash.ge(0).all()
    assert out["cash"].cash_after.ge(0).all()
    assert out["holdings"].iloc[0].average_cost == pytest.approx(10.5002)
    assert out["holdings"].iloc[0].available_shares == 0
    assert out["holdings"].iloc[1].available_shares == 100


def test_stock_ex_date_reserves_tax_and_payment_survives_full_sale():
    dates, bars = inputs()
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 9.
    out = run(bars, dates, [schedule(dates), schedule(dates, 21, {})], action(dates),
              commission=0., min_commission=0.)
    claim = out["receivables"].iloc[0]
    assert claim.entitled_shares == 500
    assert claim.gross_amount == 500.
    assert claim.tax_amount == 100.
    assert claim.amount == 400.
    assert claim.paid_date == dates[23]
    equity = out["equity"].set_index("trade_date")
    assert equity.loc[dates[21], "receivables"] == 400.
    buy, sell = out["trades"].iloc[0], out["trades"].iloc[1]
    assert equity.loc[dates[21], "total_value"] == pytest.approx(
        10_000. - buy.total_fee - sell.total_fee - 100.)
    assert out["holdings"].query("trade_date >= @dates[21]").empty
    payment = out["cash"].query("trade_date == @dates[23]")
    assert payment.event.tolist() == ["dividend_payment", "dividend_tax"]
    assert payment.amount.tolist() == [500., -100.]
    assert equity.loc[dates[23], "cash"] == pytest.approx(equity.loc[dates[21], "total_value"])
    assert equity.loc[dates[23], "receivables"] == 0.
    assert out["cash"].amount.sum() == pytest.approx(equity.iloc[-1].cash)


def test_stock_buyer_on_ex_date_has_no_gross_or_tax_entitlement():
    dates, bars = inputs()
    out = run(bars, dates, [schedule(dates, 21)], action(dates))
    assert out["receivables"].empty
    assert not out["cash"].event.isin(["dividend_payment", "dividend_tax"]).any()


def test_stock_cash_and_split_use_pre_split_entitlement_and_net_receivable():
    dates, bars = inputs()
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 4.5
    out = run(bars, dates, [schedule(dates)], action(dates, multiplier=2.),
              commission=0., min_commission=0.)
    claim = out["receivables"].iloc[0]
    assert claim.entitled_shares == 500
    assert claim.gross_amount == 500.
    assert claim.tax_amount == 100.
    assert claim.amount == 400.
    assert out["actions"].iloc[0].shares_after == 1000
    assert out["actions"].iloc[0].receivable_created == 400.
    ex = out["equity"].set_index("trade_date").loc[dates[21]]
    assert ex.total_value == pytest.approx(9899.95)


def test_stock_explicit_dividend_tax_is_available_without_fifo_claim():
    dates, bars = inputs()
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 9.
    out = run(bars, dates, [schedule(dates)], action(dates), cash_dividend_tax=.1)
    claim = out["receivables"].iloc[0]
    assert claim.tax_amount == 50.
    assert claim.amount == 450.
    assert "FIFO" not in out["metrics"]["accounting"]
    assert "conservative" in out["metrics"]["accounting"]


def test_etf_default_and_explicit_mode_are_identical_and_tax_exempt():
    dates, bars = inputs("2022-04-28")
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 9.
    kwargs = dict(initial_cash=10_000., commission=.0003, min_commission=5., slippage=.001)
    plans = [schedule(dates), schedule(dates, 21, {})]
    default = runner()(bars, dates, plans, action(dates), **kwargs)
    explicit = runner()(bars, dates, plans, action(dates), asset_type="etf", cash_dividend_tax=0., **kwargs)
    for key in default:
        if isinstance(default[key], pd.DataFrame):
            pd.testing.assert_frame_equal(default[key], explicit[key])
        else:
            assert default[key] == explicit[key]
    assert default["trades"].stamp_tax.eq(0).all()
    assert default["trades"].transfer_fee.eq(0).all()
    assert default["trades"].total_fee.equals(default["trades"].commission)
    assert default["receivables"].iloc[0].amount == 500.
    assert default["receivables"].iloc[0].tax_amount == 0.
    assert not default["cash"].event.eq("dividend_tax").any()


def test_empty_order_and_claim_frames_keep_full_fee_and_tax_contract():
    dates, bars = inputs()
    out = run(bars, dates, [])
    for key in ("trades", "orders"):
        assert {"commission", "stamp_tax", "transfer_fee", "total_fee"} <= set(out[key])
    assert {"gross_amount", "tax_amount", "amount", "paid_date"} <= set(out["receivables"])


def test_blocked_order_has_zero_fees_and_no_cash_change():
    dates, bars = inputs()
    bars["buy_blocked"] = True
    out = run(bars, dates, [schedule(dates)])
    assert out["trades"].empty
    assert out["orders"][["commission", "stamp_tax", "transfer_fee", "total_fee"]].eq(0).all().all()
    assert out["cash"].event.tolist() == ["initial_cash"]


def test_stock_bonus_is_in_nav_on_ex_date_but_stays_locked_until_listing():
    dates, bars = inputs(periods=27)
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 4.5
    events = action(dates, multiplier=2.)
    events["share_available_date"] = dates[23]
    out = run(bars, dates, [schedule(dates)], events, commission=0., min_commission=0.)
    holdings = out["holdings"].set_index("trade_date")
    assert holdings.loc[dates[21], "shares"] == 1000
    assert holdings.loc[dates[21], "market_value"] == 4500.
    assert holdings.loc[dates[21:23], "available_shares"].tolist() == [500, 500]
    assert holdings.loc[dates[23], "available_shares"] == 1000
    assert out["equity"].set_index("trade_date").loc[dates[21], "total_value"] == pytest.approx(9899.95)
    assert out["receivables"].iloc[0].gross_amount == 500.


def test_stock_can_sell_old_shares_first_and_new_shares_only_on_listing_date():
    dates, bars = inputs(periods=27)
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 4.5
    events = action(dates, multiplier=2.)
    events["share_available_date"] = dates[23]
    out = run(bars, dates, [schedule(dates), schedule(dates, 21, {})], events,
              commission=0., min_commission=0., retry_days=3)
    sells = out["trades"].query("side == 'sell'")
    assert sells.trade_date.tolist() == [dates[21], dates[23]]
    assert sells.filled_shares.tolist() == [500, 500]
    locked_day = out["holdings"].set_index("trade_date").loc[dates[22]]
    assert locked_day.shares == 500
    assert locked_day.available_shares == 0
    assert out["plans"].iloc[-1].status == "completed"
    assert out["holdings"].query("trade_date >= @dates[23]").empty


def test_material_stock_bonus_requires_documented_share_available_date():
    dates, bars = inputs()
    events = action(dates, multiplier=2.).drop(columns="share_available_date")
    with pytest.raises(ValueError, match="share_available_date"):
        run(bars, dates, [schedule(dates)], events)


def test_unheld_stock_action_missing_share_date_does_not_block_other_holdings():
    dates, bars = inputs()
    events = action(dates, multiplier=2.).drop(columns="share_available_date")
    events["symbol"] = "SZ000001"
    out = run(bars, dates, [schedule(dates)], events)
    assert out["holdings"].iloc[-1].shares == 500
    assert out["receivables"].empty


@pytest.mark.parametrize("pay_date", [pd.NaT, "2020-01-01"])
def test_stock_unknown_or_early_cash_pay_date_gates_only_material_entitlement(pay_date):
    dates, bars = inputs()
    events = action(dates)
    events["pay_date"] = pay_date
    # 未持有证券不会产生权益，不能阻断本账户。
    unrelated = events.copy()
    unrelated["symbol"] = "SZ000001"
    out = run(bars, dates, [schedule(dates)], unrelated)
    assert out["receivables"].empty and out["holdings"].iloc[-1].shares == 500
    # 除息日新买也没有旧股权益；真正旧持仓则必须有合法支付日期。
    assert run(bars, dates, [schedule(dates, 21)], events)["receivables"].empty
    with pytest.raises(ValueError, match="pay_date"):
        run(bars, dates, [schedule(dates)], events)
    # ETF默认输入契约保持全局验证，不改变H2行为。
    with pytest.raises(ValueError, match="pay_date"):
        run(bars, dates, [schedule(dates)], unrelated, asset_type="etf")


def bonus_action(dates, **changes):
    events = action(dates, multiplier=1.5)
    events["stock_bonus_rate"] = .2
    events["capital_conversion_rate"] = .3
    events["share_available_date"] = dates[24]
    events["bonus_tax_par_value_per_share"] = 1.
    events["bonus_tax_basis_source_ref"] = "official/synthetic/articles-par-value-1-CNY"
    for name, value in changes.items():
        events[name] = value
    return events


def test_stock_bonus_tax_reserves_sourced_face_value_only_not_capital_conversion():
    dates, bars = inputs(periods=27)
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 6.
    out = run(bars, dates, [schedule(dates)], bonus_action(dates), commission=0., min_commission=0.)
    claims = out["receivables"].set_index("claim_kind")
    cash, bonus = claims.loc["cash_dividend"], claims.loc["stock_bonus_tax"]
    assert cash.gross_amount == 500. and cash.tax_amount == 100. and cash.amount == 400.
    assert bonus.entitled_shares == 500 and bonus.bonus_shares == 100
    assert bonus.taxable_amount == 100. and bonus.tax_amount == 20. and bonus.amount == -20.
    assert bonus.bonus_tax_par_value_per_share == 1.
    assert bonus.bonus_tax_basis_source_ref == "official/synthetic/articles-par-value-1-CNY"
    assert bonus.pay_date == bonus.paid_date == dates[24]
    equity = out["equity"].set_index("trade_date")
    assert equity.loc[dates[21], "receivables"] == 380.
    assert equity.loc[dates[21], "total_value"] == pytest.approx(9879.95)
    assert equity.loc[dates[23], "receivables"] == -20.
    assert equity.loc[dates[24], "receivables"] == 0.
    taxes = out["cash"].query("event == 'stock_bonus_tax'")
    assert taxes.trade_date.tolist() == [dates[24]] and taxes.amount.tolist() == [-20.]
    assert out["actions"].iloc[0].bonus_tax_amount == 20.
    assert out["actions"].iloc[0].shares_after == 750
    assert out["cash"].amount.sum() == pytest.approx(equity.iloc[-1].cash)
    assert equity.total_value.iloc[-1] == pytest.approx(equity.loc[dates[21], "total_value"])


def test_pure_bonus_has_tax_liability_without_fabricated_cash_distribution():
    dates, bars = inputs(periods=27)
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 10. / 1.5
    events = bonus_action(dates, cash_per_share=0., pay_date=pd.NaT)
    out = run(bars, dates, [schedule(dates)], events)
    claim = out["receivables"].iloc[0]
    assert len(out["receivables"]) == 1 and claim.claim_kind == "stock_bonus_tax"
    assert claim.gross_amount == 0. and claim.amount == -20.
    assert not out["cash"].event.eq("dividend_payment").any()
    assert out["cash"].query("event == 'stock_bonus_tax'").amount.tolist() == [-20.]


@pytest.mark.parametrize("changes,reason", [
    ({"stock_bonus_rate": np.nan}, "components"),
    ({"capital_conversion_rate": np.nan}, "components"),
    ({"stock_bonus_rate": .3}, "components"),
    ({"bonus_tax_par_value_per_share": np.nan}, "par_value"),
    ({"bonus_tax_par_value_per_share": 0.}, "par_value"),
    ({"bonus_tax_basis_source_ref": ""}, "basis_source"),
])
def test_unknown_bonus_components_or_tax_basis_block_only_material_rights(changes, reason):
    dates, bars = inputs(periods=27)
    events = bonus_action(dates, **changes)
    with pytest.raises(ValueError, match=reason):
        run(bars, dates, [schedule(dates)], events)
    unrelated = events.assign(symbol="SZ000001")
    assert run(bars, dates, [schedule(dates)], unrelated)["receivables"].empty
    assert run(bars, dates, [schedule(dates, 21)], events)["receivables"].empty


def test_bonus_tax_date_is_explicit_and_cannot_precede_ex_date():
    dates, bars = inputs(periods=27)
    events = bonus_action(dates, bonus_tax_pay_date=dates[22])
    out = run(bars, dates, [schedule(dates)], events)
    assert out["cash"].query("event == 'stock_bonus_tax'").trade_date.tolist() == [dates[22]]
    events["bonus_tax_pay_date"] = dates[20]
    with pytest.raises(ValueError, match="bonus_tax_pay_date"):
        run(bars, dates, [schedule(dates)], events)


def test_bonus_tax_does_not_create_cash_overdraft_or_force_unrequested_sale():
    dates, bars = inputs(periods=27)
    events = bonus_action(dates, cash_per_share=0., pay_date=pd.NaT,
                          bonus_tax_par_value_per_share=1000.)
    with pytest.raises(ValueError, match="insufficient cash.*bonus tax"):
        run(bars, dates, [schedule(dates)], events)


def test_manual_review_action_blocks_material_rights_without_poisoning_other_symbols():
    dates, bars = inputs()
    events = action(dates).assign(action_requires_manual_review=True,
                                  action_audit_status="local-tushare-conflict")
    with pytest.raises(ValueError, match="manual review"):
        run(bars, dates, [schedule(dates)], events)
    assert run(bars, dates, [schedule(dates)], events.assign(symbol="SZ000001"))["receivables"].empty
    assert run(bars, dates, [schedule(dates, 21)], events)["receivables"].empty


def test_stock_record_close_rights_survive_sale_before_ex_date_and_exclude_later_buyers():
    dates, bars = inputs(periods=27)
    events = action(dates)
    events["ex_date"] = dates[22]
    sold = run(bars, dates, [schedule(dates), schedule(dates, 21, {})], events)
    assert sold["receivables"].iloc[0].entitled_shares == 500
    assert sold["receivables"].iloc[0].amount == 400.
    bought_after_record = run(bars, dates, [schedule(dates, 21)], events)
    assert bought_after_record["receivables"].empty
    assert bought_after_record["holdings"].iloc[-1].shares == 500


def test_bonus_registered_rights_are_delivered_even_after_old_shares_were_fully_sold():
    dates, bars = inputs(periods=28)
    events = bonus_action(dates, ex_date=dates[22])
    out = run(bars, dates, [schedule(dates), schedule(dates, 21, {})], events)
    holding = out["holdings"].set_index("trade_date")
    assert holding.loc[dates[22], "shares"] == 250
    assert holding.loc[dates[22], "available_shares"] == 0
    assert holding.loc[dates[24], "available_shares"] == 250
    claims = out["receivables"].set_index("claim_kind")
    assert claims.loc["cash_dividend", "entitled_shares"] == 500
    assert claims.loc["stock_bonus_tax", "bonus_shares"] == 100
    assert claims.loc["stock_bonus_tax", "tax_amount"] == 20.


def test_prior_session_record_date_needs_no_earlier_account_history():
    dates, bars = inputs()
    out = run(bars, dates[20:], [schedule(dates)], action(dates))
    assert out["receivables"].iloc[0].entitled_shares == 500
    assert out["holdings"].iloc[0].shares == 500


def test_record_before_cash_only_account_start_does_not_give_new_buyer_old_rights():
    dates, bars = inputs()
    events = action(dates)
    events["record_date"] = dates[19]
    out = run(bars, dates[20:], [schedule(dates)], events)
    assert out["receivables"].empty


def test_unknown_record_date_blocks_possible_entitlement_but_not_unheld_symbols():
    dates, bars = inputs()
    events = action(dates).drop(columns="record_date")
    with pytest.raises(ValueError, match="record_date"):
        run(bars, dates, [schedule(dates)], events)
    assert run(bars, dates, [schedule(dates)], events.assign(symbol="SZ000001"))["receivables"].empty
    assert run(bars, dates, [schedule(dates, 21)], events)["receivables"].empty


@pytest.mark.parametrize("changes,reason", [
    ({"pay_date": pd.NaT}, "cash-pay-date-missing-or-invalid"),
    ({"stock_bonus_rate": np.nan}, "share-components-missing-or-conflicting"),
    ({"bonus_tax_par_value_per_share": np.nan}, "bonus-tax-par-value-missing"),
    ({"action_requires_manual_review": True}, "corporate-action-manual-review"),
    ({"record_date": pd.NaT}, "record-date-missing-or-invalid"),
])
def test_material_entitlement_failure_keeps_exact_public_source_and_event_dates(changes, reason):
    dates, bars = inputs(periods=27)
    events = bonus_action(dates, **changes)
    with pytest.raises(ValueError) as failure:
        run(bars, dates, [schedule(dates)], events)
    audit = failure.value.audit
    assert type(failure.value).__name__ == "EntitlementInputError"
    assert audit == dict(symbol=SYMBOL, ex_date=dates[21].date().isoformat(),
                        record_date=None if pd.isna(events.iloc[0].record_date)
                        else dates[20].date().isoformat(),
                        source_ref="official/synthetic-dividend", reason_code=reason)
    assert SYMBOL in str(failure.value) and dates[21].date().isoformat() in str(failure.value)


@pytest.mark.parametrize("symbol", ["SH688001", "SH689009"])
def test_star_cannot_buy_one_hundred_but_two_hundred_is_valid(symbol):
    dates, bars = inputs()
    bars["symbol"] = symbol
    small = run(bars, dates, [schedule(dates, weights={symbol: .101})], retry_days=0)
    assert small["trades"].empty
    enough = run(bars, dates, [schedule(dates, weights={symbol: .201})], retry_days=0)
    assert enough["trades"].filled_shares.tolist() == [200]


def test_star_cash_or_lag_capacity_reduction_to_one_hundred_does_not_fill():
    dates, bars = inputs()
    symbol = "SH688001"
    bars["symbol"] = symbol
    cash_bound = run(bars, dates, [schedule(dates, weights={symbol: .995})],
                     initial_cash=2050., commission=0., min_commission=50., retry_days=0)
    assert cash_bound["trades"].empty
    bars["volume"] = 20_000.
    capacity_bound = run(bars, dates, [schedule(dates, weights={symbol: .5})], retry_days=0)
    assert capacity_bound["trades"].empty


def test_star_partial_sale_of_one_hundred_is_not_filled():
    dates, bars = inputs()
    symbol = "SH688001"
    bars["symbol"] = symbol
    out = run(bars, dates, [schedule(dates, weights={symbol: .301}),
                            schedule(dates, 21, {symbol: .201})], retry_days=0)
    assert out["trades"].side.tolist() == ["buy"]
    assert out["holdings"].iloc[-1].shares == 300


def test_star_sale_capacity_below_two_hundred_cannot_make_partial_fill():
    dates, bars = inputs(periods=36)
    symbol = "SH688001"
    bars["symbol"] = symbol
    bars.loc[bars.trade_date > dates[20], "volume"] = 20_000.
    out = run(bars, dates, [schedule(dates, weights={symbol: .501}), schedule(dates, 32, {})], retry_days=0)
    assert out["trades"].side.tolist() == ["buy"]
    assert out["holdings"].iloc[-1].shares == 500


@pytest.mark.parametrize("multiplier,remainder", [(1.125, 150), (1.5, 300)])
def test_star_locked_rights_do_not_make_available_one_hundred_a_full_exit(multiplier, remainder):
    dates, bars = inputs(periods=29)
    symbol = "SH688001"
    bars["symbol"] = symbol
    bars.loc[bars.trade_date >= dates[22], ["open", "close"]] = 10. / multiplier
    events = action(dates, multiplier=multiplier).assign(symbol=symbol, ex_date=dates[22],
        cash_per_share=0., pay_date=pd.NaT, share_available_date=dates[25])
    plans = [schedule(dates, weights={symbol: .401}),
             schedule(dates, 21, {symbol: .101}), schedule(dates, 22, {})]
    out = run(bars, dates, plans, events, retry_days=5)
    sells = out["trades"].query("side == 'sell'")
    assert sells.trade_date.tolist() == [dates[21], dates[25]]
    assert sells.filled_shares.tolist() == [300, remainder]
    before_release = out["holdings"].query("trade_date == @dates[22]").iloc[0]
    assert before_release.shares == remainder and before_release.available_shares == 100
    final = sells.iloc[-1]
    assert final.position_shares_before == final.available_shares_before == remainder


def test_stock_fill_metadata_reports_position_and_available_before_order_only_for_stock():
    dates, bars = inputs()
    out = run(bars, dates, [schedule(dates), schedule(dates, 21, {})])
    assert out["trades"].position_shares_before.tolist() == [0, 500]
    assert out["trades"].available_shares_before.tolist() == [0, 500]
    etf = run(bars, dates, [schedule(dates)], asset_type="etf")
    assert "position_shares_before" not in etf["trades"]


def test_etf_model_keeps_one_hundred_fill_even_with_star_like_symbol():
    dates, bars = inputs()
    symbol = "SH688001"
    bars["symbol"] = symbol
    out = run(bars, dates, [schedule(dates, weights={symbol: .101})], asset_type="etf", retry_days=0)
    assert out["trades"].filled_shares.tolist() == [100]


NEW_SYMBOL = "SZ000001"


def exchange_inputs(periods=29):
    dates, old = inputs(periods=periods)
    old.loc[old.trade_date >= dates[21], ["open", "close"]] = np.nan
    new = old.assign(symbol=NEW_SYMBOL, open=8., close=8.)
    return dates, pd.concat([old, new], ignore_index=True)


def exchange_event(dates, **changes):
    row = dict(symbol=SYMBOL, new_symbol=NEW_SYMBOL, kind="share-exchange",
        resolution_status="documented-share-exchange", conversion_id="synthetic-exchange",
        source_publication_date=dates[19], record_date=dates[20], exchange_date=dates[21],
        share_available_date=dates[23], ratio="1.25", source_ref="official/synthetic-exchange",
        fractional_policy="floor-whole-shares-conservative")
    row.update(changes)
    return pd.DataFrame([row])


def test_share_exchange_is_non_cash_receipt_and_locks_new_shares_until_documented_day():
    dates, bars = exchange_inputs()
    out = run(bars, dates, [schedule(dates)], lifecycle_events=exchange_event(dates))
    receipt = out["lifecycle"].iloc[0]
    assert receipt.status == "executed" and receipt.old_shares_before == 500
    assert receipt.old_shares_after == 0 and receipt.new_shares_issued == 625
    assert receipt.new_shares_before == 0 and receipt.new_shares_after == 625
    assert receipt.executed_date == dates[21] and receipt.share_available_date == dates[23]
    held = out["holdings"].query("symbol == @NEW_SYMBOL").set_index("trade_date")
    assert held.loc[dates[21:23], "available_shares"].tolist() == [0, 0]
    assert held.loc[dates[23], "close"] == 8.
    assert held.loc[dates[23], "available_shares"] == 625
    assert out["holdings"].query("symbol == @SYMBOL and trade_date >= @dates[21]").empty
    assert out["trades"].symbol.tolist() == [SYMBOL]
    assert out["cash"].event.tolist() == ["initial_cash", "buy"]


def test_quote_pruning_keeps_chained_successors_without_positive_targets(monkeypatch):
    dates, bars = exchange_inputs()
    newer, unused = "SZ000002", "SZ000003"
    bars = pd.concat([bars, bars[bars.symbol.eq(NEW_SYMBOL)].assign(symbol=newer, open=4., close=4.),
                      bars[bars.symbol.eq(NEW_SYMBOL)].assign(symbol=unused)], ignore_index=True)
    first = exchange_event(dates, conversion_id="first", share_available_date=dates[21])
    second = exchange_event(dates, conversion_id="second", symbol=NEW_SYMBOL, new_symbol=newer,
        exchange_date=dates[23], record_date=dates[22], share_available_date=dates[25], ratio="2")
    exchanges = pd.concat([second, first], ignore_index=True)
    plans = [schedule(dates, weights={SYMBOL: .5, NEW_SYMBOL: 0., unused: 0.}), schedule(dates, 24, {})]
    seen = []
    tuples = pd.DataFrame.itertuples
    def observe_quotes(frame, *args, **kwargs):
        if {"symbol", "trade_date", "open", "close", "volume"}.issubset(frame):
            seen.append(set(frame.symbol))
        return tuples(frame, *args, **kwargs)
    monkeypatch.setattr(pd.DataFrame, "itertuples", observe_quotes)
    full = run(bars, dates, plans, lifecycle_events=exchanges, retry_days=3)
    minimal = run(bars[bars.symbol.ne(unused)], dates, plans, lifecycle_events=exchanges, retry_days=3)
    assert seen == [{SYMBOL, NEW_SYMBOL, newer}] * 2
    for name in full:
        if isinstance(full[name], pd.DataFrame):
            pd.testing.assert_frame_equal(full[name], minimal[name], check_exact=True)
        else:
            assert full[name] == minimal[name]
    assert full["lifecycle"].new_symbol.tolist() == [NEW_SYMBOL, newer]
    assert full["lifecycle"].new_shares_issued.tolist() == [625, 1250]
    held = full["holdings"].query("symbol == @newer").set_index("trade_date")
    assert held.loc[dates[23], "available_shares"] == held.loc[dates[24], "available_shares"] == 0
    sales = full["trades"].query("side == 'sell'")
    assert sales.symbol.eq(newer).all() and sales.trade_date.min() == dates[25]


def test_quote_pruning_does_not_hide_invalid_unheld_exchange():
    dates, bars = exchange_inputs()
    invalid = exchange_event(dates, symbol="SZ000002", new_symbol="SZ000003", ratio="-1")
    with pytest.raises(ValueError, match="invalid documented share-exchange"):
        run(bars, dates, [schedule(dates)], lifecycle_events=invalid)


def test_share_exchange_merges_existing_new_position_without_relocking_it():
    dates, bars = exchange_inputs()
    plans = [schedule(dates, weights={SYMBOL: .401, NEW_SYMBOL: .241}), schedule(dates, 22, {})]
    out = run(bars, dates, plans, lifecycle_events=exchange_event(dates, share_available_date=dates[24]), retry_days=3)
    receipt = out["lifecycle"].iloc[0]
    assert receipt.new_shares_before == 300 and receipt.new_shares_after == 800
    ex = out["holdings"].query("symbol == @NEW_SYMBOL and trade_date == @dates[21]").iloc[0]
    assert ex.shares == 800 and ex.available_shares == 300
    sells = out["trades"].query("side == 'sell'")
    assert sells.trade_date.tolist() == [dates[22], dates[24]]
    assert sells.filled_shares.tolist() == [300, 500]


def test_new_existing_bonus_and_exchange_shares_keep_distinct_release_dates():
    dates, bars = exchange_inputs()
    bonus = action(dates, multiplier=2.).assign(symbol=NEW_SYMBOL, cash_per_share=0., pay_date=pd.NaT,
                                               share_available_date=dates[24])
    out = run(bars, dates, [schedule(dates, weights={SYMBOL: .401, NEW_SYMBOL: .241})], bonus,
              lifecycle_events=exchange_event(dates))
    held = out["holdings"].query("symbol == @NEW_SYMBOL").set_index("trade_date")
    assert held.loc[dates[21], "shares"] == 1100
    assert held.loc[dates[21], "available_shares"] == 300
    assert held.loc[dates[23], "available_shares"] == 800
    assert held.loc[dates[24], "available_shares"] == 1100


def test_zero_old_position_does_not_need_new_quote_or_resolve_lifecycle():
    dates, bars = exchange_inputs()
    bars = bars[bars.symbol.ne(NEW_SYMBOL)]
    out = run(bars, dates, [], lifecycle_events=exchange_event(dates))
    assert out["lifecycle"].empty and out["holdings"].empty
    assert out["cash"].event.tolist() == ["initial_cash"]


def test_material_exchange_requires_new_raw_open_and_unlocked_old_entitlement():
    dates, bars = exchange_inputs()
    missing = bars.copy()
    missing.loc[missing.symbol.eq(NEW_SYMBOL) & missing.trade_date.eq(dates[21]), "open"] = np.nan
    with pytest.raises(ValueError, match="new.*open") as failure:
        run(missing, dates, [schedule(dates)], lifecycle_events=exchange_event(dates))
    assert failure.value.audit["symbol"] == SYMBOL
    assert failure.value.audit["reason_code"] == "new-open-missing-or-invalid"
    bonus = action(dates, multiplier=2.).assign(cash_per_share=0., pay_date=pd.NaT,
                                               share_available_date=dates[25])
    with pytest.raises(ValueError, match="unreleased"):
        run(bars, dates, [schedule(dates)], bonus,
            lifecycle_events=exchange_event(dates, exchange_date=dates[22], record_date=dates[21]))


PRELISTING_POLICY = "carry-old-last-value-through-final-ratio"


def test_documented_prelisting_exchange_carries_only_known_old_value_then_uses_real_listing_quotes():
    dates, bars = exchange_inputs()
    bars.loc[bars.symbol.eq(NEW_SYMBOL) & bars.trade_date.lt(dates[23]), ["open", "close"]] = np.nan
    event = exchange_event(dates, ratio="1.251", pre_listing_valuation_policy=PRELISTING_POLICY)
    out = run(bars, dates, [schedule(dates), schedule(dates, 22, {})], lifecycle_events=event, retry_days=2)
    receipt = out["lifecycle"].iloc[0]
    reference = float(Decimal("10") / Decimal("1.251"))
    assert receipt.valuation_price_source == "known-old-last-over-final-ratio"
    assert receipt.pre_listing_valuation_policy == PRELISTING_POLICY
    assert receipt.new_shares_issued == 625 and receipt.uncredited_fractional_shares == .5
    assert receipt.fractional_valuation_price == pytest.approx(reference)
    assert receipt.uncredited_fractional_value_cny == pytest.approx(.5 * reference)
    held = out["holdings"].query("symbol == @NEW_SYMBOL").set_index("trade_date")
    assert held.loc[dates[21:23], "close"].tolist() == pytest.approx([reference, reference])
    assert held.loc[dates[21:23], "stale_quote"].all()
    assert held.loc[dates[21:23], "available_shares"].tolist() == [0, 0]
    sells = out["trades"].query("side == 'sell'")
    assert sells.iloc[0].trade_date == dates[23] and sells.trade_date.ge(dates[23]).all()
    assert sells.price.eq(8.).all() and sells.filled_shares.sum() == 625
    alternative = bars.copy()
    alternative.loc[alternative.symbol.eq(NEW_SYMBOL) & alternative.trade_date.ge(dates[23]), ["open", "close"]] = 80.
    other = run(alternative, dates, [schedule(dates)], lifecycle_events=event)
    pd.testing.assert_frame_equal(out["equity"].iloc[:23], other["equity"].iloc[:23])


@pytest.mark.parametrize("mode", ["no-policy", "available-today", "existing-new", "invalid-open"])
def test_prelisting_exchange_fallback_is_not_a_general_missing_quote_override(mode):
    dates, bars = exchange_inputs()
    bars.loc[bars.symbol.eq(NEW_SYMBOL) & bars.trade_date.eq(dates[21]), "open"] = np.nan
    options = dict(pre_listing_valuation_policy=PRELISTING_POLICY)
    plans = [schedule(dates)]
    if mode == "no-policy":
        options.clear()
    elif mode == "available-today":
        options["share_available_date"] = dates[21]
    elif mode == "existing-new":
        plans = [schedule(dates, weights={SYMBOL: .401, NEW_SYMBOL: .241})]
    else:
        bars.loc[bars.symbol.eq(NEW_SYMBOL) & bars.trade_date.eq(dates[21]), "open"] = 0.
    with pytest.raises(ValueError, match="new.*open"):
        run(bars, dates, plans, lifecycle_events=exchange_event(dates, **options))


def test_raw_open_exchange_stays_identical_when_prelisting_permission_is_unused():
    dates, bars = exchange_inputs()
    base = run(bars, dates, [schedule(dates)], lifecycle_events=exchange_event(dates))
    allowed = run(bars, dates, [schedule(dates)], lifecycle_events=exchange_event(dates,
        pre_listing_valuation_policy=PRELISTING_POLICY))
    for key in base:
        if isinstance(base[key], pd.DataFrame):
            left, right = base[key], allowed[key]
            if key == "lifecycle":
                assert left.iloc[0].valuation_price_source == right.iloc[0].valuation_price_source == "raw-open"
                left, right = left.drop(columns="pre_listing_valuation_policy"), right.drop(columns="pre_listing_valuation_policy")
            pd.testing.assert_frame_equal(left, right)
        else:
            assert base[key] == allowed[key]


def test_unsupported_prelisting_policy_is_rejected_even_with_a_valid_quote():
    dates, bars = exchange_inputs()
    with pytest.raises(ValueError, match="pre-listing"):
        run(bars, dates, [schedule(dates)], lifecycle_events=exchange_event(dates,
            pre_listing_valuation_policy="future-listing-price"))


def test_fraction_policy_uses_decimal_floor_without_epsilon_or_cash_compensation():
    dates, bars = exchange_inputs()
    out = run(bars, dates, [schedule(dates, weights={SYMBOL: .201})],
              lifecycle_events=exchange_event(dates, ratio="0.99999999995"))
    receipt = out["lifecycle"].iloc[0]
    assert receipt.new_shares_issued == 199
    assert receipt.ratio == "0.99999999995"
    assert receipt.uncredited_fractional_shares == pytest.approx(.99999999)
    assert receipt.uncredited_fractional_value_cny < receipt.fractional_value_upper_bound_cny == 8.
    assert out["cash"].event.tolist() == ["initial_cash", "buy"]


def test_exchange_less_than_one_new_share_is_executed_without_fabricating_a_share():
    dates, bars = exchange_inputs()
    out = run(bars, dates, [schedule(dates, weights={SYMBOL: .201})],
              lifecycle_events=exchange_event(dates, ratio="0.001"))
    receipt = out["lifecycle"].iloc[0]
    assert receipt.new_shares_issued == 0 and receipt.uncredited_fractional_shares == .2
    assert out["holdings"].query("trade_date >= @dates[21]").empty


def test_exchange_preserves_old_cash_claim_and_original_payment_date():
    dates, bars = exchange_inputs()
    cash = action(dates).assign(pay_date=dates[25])
    out = run(bars, dates, [schedule(dates)], cash,
              lifecycle_events=exchange_event(dates, exchange_date=dates[22], record_date=dates[21]))
    claim = out["receivables"].iloc[0]
    assert claim.symbol == SYMBOL and claim.gross_amount == 500. and claim.paid_date == dates[25]
    payment = out["cash"].query("trade_date == @dates[25]")
    assert payment.event.tolist() == ["dividend_payment", "dividend_tax"]
    assert payment.amount.tolist() == [500., -100.]


def test_exchange_maps_only_pending_cycle_target_and_records_normal_new_share_fills():
    dates, bars = exchange_inputs()
    bars.loc[bars.symbol.eq(SYMBOL), "volume"] = 40_000.
    out = run(bars, dates, [schedule(dates)], lifecycle_events=exchange_event(dates), retry_days=2)
    assert out["trades"].symbol.tolist() == [SYMBOL, NEW_SYMBOL]
    assert out["trades"].side.tolist() == ["buy", "buy"]
    assert out["trades"].filled_shares.tolist() == [200, 300]
    receipt = out["lifecycle"].iloc[0]
    assert receipt.new_shares_bought_after_conversion == 300 and receipt.new_shares_sold_after_conversion == 0
    assert receipt.new_shares_end_of_day == 550


def test_etf_default_omits_lifecycle_key_and_empty_extension_is_identical():
    dates, bars = inputs()
    baseline = run(bars, dates, [schedule(dates)], asset_type="etf")
    empty = run(bars, dates, [schedule(dates)], asset_type="etf", lifecycle_events=pd.DataFrame())
    assert "lifecycle" not in baseline and set(baseline) == set(empty)
    for key in baseline:
        if isinstance(baseline[key], pd.DataFrame):
            pd.testing.assert_frame_equal(baseline[key], empty[key])
        else:
            assert baseline[key] == empty[key]


def test_same_day_exchanges_into_one_new_symbol_have_stable_receipt_chain():
    dates, bars = exchange_inputs()
    other = "SH600001"
    bars = pd.concat([bars, bars[bars.symbol.eq(SYMBOL)].assign(symbol=other)], ignore_index=True)
    first = exchange_event(dates, conversion_id="a")
    second = exchange_event(dates, symbol=other, conversion_id="b", ratio="0.5")
    out = run(bars, dates, [schedule(dates, weights={SYMBOL: .201, other: .201})],
              lifecycle_events=pd.concat([second, first], ignore_index=True))
    receipts = out["lifecycle"]
    assert receipts.conversion_id.tolist() == ["a", "b"]
    assert receipts.new_shares_before.tolist() == [0, 250]
    assert receipts.new_shares_after.tolist() == [250, 350]
    assert receipts.new_shares_end_of_day.tolist() == [350, 350]


def test_same_day_available_exchange_shares_can_be_sold_by_original_scheduled_plan():
    dates, bars = exchange_inputs()
    bars.loc[bars.symbol.eq(NEW_SYMBOL), "volume"] = 200_000.
    out = run(bars, dates, [schedule(dates), schedule(dates, 21, {})],
              lifecycle_events=exchange_event(dates, share_available_date=dates[21]))
    receipt = out["lifecycle"].iloc[0]
    assert receipt.new_shares_after == 625 and receipt.new_shares_sold_after_conversion == 625
    assert receipt.new_shares_end_of_day == 0
    assert out["trades"].query("side == 'sell'").symbol.tolist() == [NEW_SYMBOL]


def test_unfrozen_pending_cycle_weight_is_carried_to_new_symbol_until_normal_rebalance():
    dates, bars = exchange_inputs()
    other = "SH600001"
    quotes = bars[bars.symbol.eq(NEW_SYMBOL)].assign(symbol=other, open=10., close=10.)
    quotes.loc[quotes.trade_date.eq(dates[21]), "open"] = np.nan
    bars = pd.concat([bars, quotes], ignore_index=True)
    out = run(bars, dates, [schedule(dates), schedule(dates, 21, {SYMBOL: .501, other: .101})],
              lifecycle_events=exchange_event(dates, exchange_date=dates[22], record_date=dates[21]), retry_days=2)
    assert out["trades"].symbol.tolist() == [SYMBOL, other]
    assert out["trades"].iloc[-1].trade_date == dates[22]
    assert out["plans"].iloc[-1].status == "completed"


def test_ex_date_buyer_without_old_entitlement_is_not_locked_or_given_bonus():
    dates, bars = inputs()
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 4.5
    events = action(dates, multiplier=2.).drop(columns="share_available_date")
    out = run(bars, dates, [schedule(dates, 21)], events)
    trade = out["trades"].iloc[0]
    assert trade.filled_shares == 1000
    assert out["receivables"].empty
    holdings = out["holdings"].set_index("trade_date")
    assert holdings.loc[dates[21], "shares"] == 1000
    assert holdings.loc[dates[21], "available_shares"] == 0
    assert holdings.loc[dates[22], "available_shares"] == 1000


def test_pending_unfilled_target_converts_without_unknown_bonus_entitlement():
    dates, bars = inputs()
    bars.loc[bars.trade_date == dates[20], "buy_blocked"] = True
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 4.5
    events = action(dates, multiplier=2.).drop(columns="share_available_date")
    out = run(bars, dates, [schedule(dates)], events)
    assert out["trades"].filled_shares.tolist() == [1000]
    assert out["receivables"].empty
    assert out["holdings"].iloc[-1].shares == 1000


def test_overlapping_unreleased_stock_bonus_is_rejected_without_guessing():
    dates, bars = inputs(periods=27)
    events = action(dates, multiplier=2.)
    events["share_available_date"] = dates[25]
    second = events.iloc[0].to_dict()
    second.update(ex_date=dates[22], pay_date=dates[25], share_available_date=dates[26],
                  cash_per_share=0., share_multiplier=1.1)
    with pytest.raises(ValueError, match="overlapping"):
        run(bars, dates, [schedule(dates)], pd.concat([events, pd.DataFrame([second])]))


@pytest.mark.parametrize("multiplier,reason", [(.5, "consolidation")])
def test_unknown_stock_consolidation_or_fractional_settlement_blocks_only_entitlement(
        multiplier, reason):
    dates, bars = inputs()
    events = action(dates, multiplier=multiplier)
    with pytest.raises(ValueError, match=reason):
        run(bars, dates, [schedule(dates)], events)
    # 无旧股权益时，当前流通股仍可正常买入；不向新买家补造公司行动权益。
    out = run(bars, dates, [schedule(dates, 21)], events)
    assert not out["trades"].empty
    assert out["receivables"].empty


def component_action(dates, bonus="0", capital="0.143", **changes):
    multiple = Decimal(1) + Decimal(bonus) + Decimal(capital)
    events = action(dates, multiplier=float(multiple)).assign(cash_per_share=0., pay_date=pd.NaT,
        stock_bonus_rate=bonus, capital_conversion_rate=capital, share_available_date=dates[23],
        bonus_tax_par_value_per_share=1., bonus_tax_basis_source_ref="official/sourced-par-value")
    for field, value in changes.items():
        events[field] = value
    return events


def test_capital_fraction_is_floored_and_source_multiplier_still_sets_quote_units():
    dates, bars = inputs()
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 10. / 1.143
    event = component_action(dates)
    out = run(bars, dates, [schedule(dates)], event)
    record = out["actions"].iloc[0]
    assert Decimal(record.capital_shares_exact_decimal) == Decimal("71.5")
    assert record.capital_shares_credited == 71 and record.bonus_shares_credited == 0
    assert Decimal(record.capital_uncredited_fraction_decimal) == Decimal(".5")
    assert record.shares_after == 571 and record.bonus_tax_amount == 0.
    assert out["receivables"].empty
    held = out["holdings"].set_index("trade_date")
    assert held.loc[dates[21], "available_shares"] == 500
    assert held.loc[dates[23], "available_shares"] == 571
    liquidated = run(bars, dates, [schedule(dates), schedule(dates, 21, {})], event)
    order = liquidated["orders"].query("trade_date == @dates[21]").iloc[0]
    assert order.lag_median_volume == pytest.approx(114_300.)


def test_bonus_and_capital_are_floored_separately_and_bonus_tax_uses_ceil():
    dates, bars = inputs()
    price = 10. / 1.002
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = price
    out = run(bars, dates, [schedule(dates)], component_action(dates, ".001", ".001"))
    record = out["actions"].iloc[0]
    assert Decimal(record.bonus_shares_exact_decimal) == Decimal(".5")
    assert Decimal(record.capital_shares_exact_decimal) == Decimal(".5")
    assert record.bonus_shares_credited == record.capital_shares_credited == 0
    assert record.shares_after == 500  # 合并后虽为整股，也不虚构个人获配的第501股。
    claim = out["receivables"].iloc[0]
    assert claim.bonus_shares == .5 and claim.bonus_taxable_shares == 1
    assert claim.taxable_amount == 1. and claim.tax_amount == .2
    assert record.bonus_tax_rounding_surcharge_cny == pytest.approx(.1)
    assert record.fractional_pressure_value_cny == pytest.approx(price + .1)
    assert record.fractional_pressure_upper_bound_cny == pytest.approx(2 * price + .2)
    assert record.share_fractional_policy == "component-floor-bonus-tax-ceil-conservative"


def test_component_credit_uses_registration_not_later_purchases():
    dates, bars = inputs(periods=27)
    bars.loc[bars.trade_date >= dates[22], ["open", "close"]] = 10. / 1.143
    event = component_action(dates, ex_date=dates[22])
    out = run(bars, dates, [schedule(dates), schedule(dates, 21, {SYMBOL: .601})], event)
    record = out["actions"].iloc[0]
    assert record.entitled_shares == 500 and record.shares_before == 600
    assert record.capital_shares_credited == 71 and record.shares_after == 671
    buyer = run(bars, dates, [schedule(dates, 22)], event)
    assert buyer["actions"].iloc[0].capital_shares_credited == 0
    assert buyer["receivables"].empty


def test_fraction_valuation_without_ex_quote_uses_only_known_ex_reference():
    dates, bars = inputs()
    bars.loc[bars.trade_date.eq(dates[21]), ["open", "close"]] = np.nan
    out = run(bars, dates, [schedule(dates)], component_action(dates))
    record = out["actions"].iloc[0]
    assert record.fractional_valuation_price_source == "known-ex-reference"
    assert record.fractional_valuation_price == pytest.approx(10. / 1.143)
    assert record.uncredited_fractional_value_cny == pytest.approx(.5 * 10. / 1.143)


def test_fraction_floor_does_not_relax_tax_basis_or_share_listing_gates():
    dates, bars = inputs()
    with pytest.raises(ValueError, match="par_value"):
        run(bars, dates, [schedule(dates)], component_action(dates, ".001", "0", bonus_tax_par_value_per_share=np.nan))
    with pytest.raises(ValueError, match="share_available_date"):
        run(bars, dates, [schedule(dates)], component_action(dates, "0", ".001", share_available_date=pd.NaT))


def test_integer_components_have_zero_new_pressure_and_keep_full_credit():
    dates, bars = inputs(periods=27)
    out = run(bars, dates, [schedule(dates)], component_action(dates, ".2", ".3"))
    event = out["actions"].iloc[0]
    assert event.bonus_shares_credited == 100 and event.capital_shares_credited == 150
    assert event.shares_after == 750 and event.bonus_tax_amount == 20.
    assert event.fractional_pressure_value_cny == event.fractional_pressure_upper_bound_cny == 0.


def test_component_decimal_floor_and_bonus_tax_ceil_do_not_use_epsilon():
    dates, bars = inputs()
    capital = run(bars, dates, [schedule(dates)], component_action(dates, "0", ".09999999999"))
    assert capital["actions"].iloc[0].capital_shares_credited == 49
    bonus = run(bars, dates, [schedule(dates)], component_action(dates, ".200000000002", "0"))
    receipt = bonus["receivables"].iloc[0]
    assert receipt.bonus_shares_credited == 100 and receipt.bonus_taxable_shares == 101
    assert receipt.tax_amount == pytest.approx(20.2)


def test_missing_ex_quote_after_old_full_sale_uses_registered_reference_only():
    dates, bars = inputs(periods=29)
    bars.loc[bars.trade_date.isin(dates[21:23]), ["open", "close"]] = 11.
    bars.loc[bars.trade_date.eq(dates[23]), ["open", "close"]] = np.nan
    event = component_action(dates, ex_date=dates[23], share_available_date=dates[25])
    out = run(bars, dates, [schedule(dates), schedule(dates, 22, {})], event)
    record = out["actions"].iloc[0]
    assert record.shares_before == 0 and record.entitled_shares == 500
    assert record.capital_shares_credited == 71
    assert record.fractional_valuation_price_source == "known-ex-reference"
    assert record.fractional_valuation_price == pytest.approx(10. / 1.143)


def test_etf_fractional_split_keeps_its_existing_gate_instead_of_stock_component_floor():
    dates, bars = inputs()
    with pytest.raises(ValueError, match="fractional split"):
        run(bars, dates, [schedule(dates)], component_action(dates), asset_type="etf")


def test_stock_missing_ex_quote_values_all_bonus_shares_at_adjusted_known_price():
    dates, bars = inputs()
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 4.5
    bars = bars[bars.trade_date != dates[21]]
    events = action(dates, multiplier=2.)
    events["share_available_date"] = dates[23]
    out = run(bars, dates, [schedule(dates)], events)
    ex = out["holdings"].set_index("trade_date").loc[dates[21]]
    assert ex.shares == 1000
    assert ex.available_shares == 500
    assert ex.close == 4.5
    assert ex.market_value == 4500.
    assert ex.stale_quote


def test_etf_split_keeps_existing_immediate_availability_without_share_date():
    dates, bars = inputs()
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 4.5
    events = action(dates, multiplier=2.).drop(columns="share_available_date")
    out = run(bars, dates, [schedule(dates), schedule(dates, 21, {})], events,
              asset_type="etf", commission=0., min_commission=0.)
    assert out["trades"].query("side == 'sell'").filled_shares.tolist() == [1000]
    assert out["equity"].total_value.eq(10_000.).all()


@pytest.mark.parametrize("kwargs", [
    {"asset_type": "future"}, {"cash_dividend_tax": -.1},
    {"cash_dividend_tax": 1.1}, {"cash_dividend_tax": np.nan},
])
def test_invalid_asset_or_tax_configuration_is_rejected(kwargs):
    dates, bars = inputs()
    with pytest.raises(ValueError, match="invalid account parameters"):
        run(bars, dates, [], **kwargs)
