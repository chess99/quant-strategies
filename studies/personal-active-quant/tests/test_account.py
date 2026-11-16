import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SOURCE = Path(__file__).resolve().parents[1] / "account.py"


def runner():
    spec = importlib.util.spec_from_file_location("personal_etf_account", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_account


def inputs(periods=25, symbols=("SH510300",)):
    dates = pd.bdate_range("2024-01-02", periods=periods)
    bars = pd.DataFrame([
        {"symbol": symbol, "trade_date": date, "open": 10., "close": 10.,
         "volume": 100_000., "buy_blocked": False, "sell_blocked": False}
        for symbol in symbols for date in dates
    ])
    return dates, bars


def schedule(dates, offset=20, weights=None):
    return {"execution_date": dates[offset], "observation_date": dates[offset - 1],
            "weights": {"SH510300": .9} if weights is None else weights}


def run(bars, dates, plans, actions=None, **kwargs):
    return runner()(bars, dates, plans, actions, initial_cash=10_000.,
                    commission=0., min_commission=0., slippage=0., **kwargs)


def test_raw_price_integer_lots_costs_and_complete_cash_ledger():
    dates, bars = inputs()
    out = runner()(bars, dates[:21], [schedule(dates)], None, initial_cash=10_000.,
                   commission=.0003, min_commission=5., slippage=.001)
    trade = out["trades"].iloc[0]
    assert trade.filled_shares == 500  # 0.5% of lagged 100,000 shares.
    assert trade.price == pytest.approx(10.01)
    assert trade.commission == 5.
    assert out["equity"].iloc[-1].total_value == pytest.approx(9990.)
    assert out["cash"].amount.sum() == pytest.approx(out["equity"].iloc[-1].cash)
    assert out["trades"].filled_shares.mod(100).eq(0).all()


def test_ex_date_creates_receivable_and_seller_still_gets_payment():
    dates, bars = inputs()
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 9.
    actions = pd.DataFrame([{"symbol": "SH510300", "ex_date": dates[21],
                             "pay_date": dates[23], "cash_per_share": 1.,
                             "share_multiplier": 1., "source_ref": "official/dividend"}])
    plans = [schedule(dates), schedule(dates, 21, {})]
    out = run(bars, dates, plans, actions)
    ex = out["equity"].set_index("trade_date").loc[dates[21]]
    assert ex.receivables == 500.
    assert ex.total_value == pytest.approx(10_000.)
    assert out["equity"].set_index("trade_date").loc[dates[23], "cash"] == 10_000.
    assert out["receivables"].iloc[0].entitled_shares == 500
    assert out["receivables"].iloc[0].paid_date == dates[23]


def test_buyer_on_ex_date_does_not_receive_dividend():
    dates, bars = inputs()
    actions = pd.DataFrame([{"symbol": "SH510300", "ex_date": dates[20],
                             "pay_date": dates[22], "cash_per_share": 1.,
                             "share_multiplier": 1., "source_ref": "official/dividend"}])
    out = run(bars, dates, [schedule(dates)], actions)
    assert out["receivables"].empty
    assert not out["cash"].event.eq("dividend_payment").any()


def test_sparse_calendar_applies_prior_actions_once_in_original_ex_date_order():
    dates, bars = inputs()
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 9.
    bars.loc[bars.trade_date >= dates[22], ["open", "close"]] = 7.
    actions = pd.DataFrame([
        dict(symbol="SH510300", ex_date=dates[0] - pd.Timedelta(days=1),
             pay_date=dates[0], cash_per_share=.1, share_multiplier=1., source_ref="pre-account"),
        dict(symbol="SH510300", ex_date=dates[22], pay_date=dates[23],
             cash_per_share=2., share_multiplier=1., source_ref="second"),
        dict(symbol="SH510300", ex_date=dates[21], pay_date=dates[23],
             cash_per_share=1., share_multiplier=1., source_ref="first"),
    ])
    out = run(bars, dates.delete([21, 22]), [schedule(dates)], actions)
    assert out["actions"].source_ref.tolist() == ["first", "second"]
    assert out["actions"].trade_date.eq(dates[23]).all()
    assert out["receivables"].entitled_shares.tolist() == [500, 500]
    assert out["cash"].query("event == 'dividend_payment'").amount.sum() == 1500.
    assert out["equity"].iloc[-1].total_value == pytest.approx(10_000.)


def test_quote_storage_excludes_never_positive_targets_and_keeps_all_economic_tables(monkeypatch):
    dates, bars = inputs(symbols=("SH510300", "SH518880", "SH511010"))
    plans = [schedule(dates, weights={"SH510300": .5, "SH511010": 0.}),
             schedule(dates, 22, {"SH518880": .9})]
    actions = pd.DataFrame([dict(symbol="SH511010", ex_date=dates[21], pay_date=dates[23],
        cash_per_share=1., share_multiplier=2., source_ref="official/unheld")])
    original_bars = bars.copy(deep=True)
    quotes_seen = []
    original_tuples = pd.DataFrame.itertuples
    def observe_quotes(frame, *args, **kwargs):
        if {"symbol", "trade_date", "open", "close", "volume"}.issubset(frame):
            quotes_seen.append(set(frame.symbol))
        return original_tuples(frame, *args, **kwargs)
    monkeypatch.setattr(pd.DataFrame, "itertuples", observe_quotes)
    full = run(bars, dates, plans, actions)
    minimal = run(bars[bars.symbol.ne("SH511010")], dates, plans, actions)
    assert quotes_seen == [{"SH510300", "SH518880"}] * 2
    for name in full:
        if isinstance(full[name], pd.DataFrame):
            pd.testing.assert_frame_equal(full[name], minimal[name], check_exact=True)
        else:
            assert full[name] == minimal[name]
    pd.testing.assert_frame_equal(bars, original_bars)
    assert full["actions"].source_ref.tolist() == ["official/unheld"]
    assert full["actions"].shares_before.eq(0).all() and full["actions"].shares_after.eq(0).all()
    assert full["receivables"].empty
    assert full["trades"].query("symbol == 'SH518880'").iloc[0].trade_date == dates[22]


@pytest.mark.parametrize("weights", [{}, {"SH518880": 0.}])
def test_all_cash_targets_need_no_quote_storage_but_keep_zero_rights_actions(monkeypatch, weights):
    dates, bars = inputs(symbols=("SH510300", "SH518880"))
    tuples = pd.DataFrame.itertuples
    def reject_stored_quotes(frame, *args, **kwargs):
        if {"symbol", "trade_date", "open", "close", "volume"}.issubset(frame):
            assert frame.empty
        return tuples(frame, *args, **kwargs)
    monkeypatch.setattr(pd.DataFrame, "itertuples", reject_stored_quotes)
    actions = pd.DataFrame([dict(symbol="SH518880", ex_date=dates[21], pay_date=dates[22],
        cash_per_share=.1, share_multiplier=2., source_ref="official/unheld")])
    result = run(bars, dates, [schedule(dates, weights=weights)], actions)
    assert len(result["actions"]) == 1
    assert result["actions"].iloc[0].shares_before == result["actions"].iloc[0].shares_after == 0
    assert result["actions"].iloc[0].receivable_created == 0
    assert result["trades"].empty and result["holdings"].empty and result["receivables"].empty
    assert result["equity"].total_value.eq(10_000.).all()


def test_raw_duplicate_keys_of_untargeted_security_are_still_rejected():
    dates, bars = inputs(symbols=("SH510300", "SH518880"))
    duplicate = bars[bars.symbol.eq("SH518880")].iloc[[0]]
    with pytest.raises(ValueError, match="duplicate raw bars"):
        run(pd.concat([bars, duplicate], ignore_index=True), dates, [schedule(dates)])


def test_invalid_action_of_untargeted_security_is_still_rejected():
    dates, bars = inputs(symbols=("SH510300", "SH518880"))
    actions = pd.DataFrame([dict(symbol="SH518880", ex_date=dates[21], pay_date=dates[22],
        cash_per_share=-.1, share_multiplier=1., source_ref="official/unheld")])
    with pytest.raises(ValueError, match="invalid or undocumented corporate action"):
        run(bars, dates, [schedule(dates)], actions)


def test_documented_split_preserves_wealth_and_converts_lag_volume_units():
    dates, bars = inputs()
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 5.
    bars.loc[bars.trade_date >= dates[21], "volume"] = 200_000.
    actions = pd.DataFrame([{"symbol": "SH510300", "ex_date": dates[21],
                             "pay_date": pd.NaT, "cash_per_share": 0.,
                             "share_multiplier": 2., "source_ref": "official/split"}])
    out = run(bars, dates, [schedule(dates), schedule(dates, 21, {})], actions)
    sale = out["trades"].query("side == 'sell'").iloc[0]
    assert sale.filled_shares == 1000
    assert sale.lag_median_volume == 200_000
    assert out["equity"].total_value.eq(10_000.).all()


def test_current_or_future_volume_cannot_change_open_fill():
    dates, bars = inputs()
    other = bars.copy()
    other.loc[other.trade_date >= dates[20], "volume"] = 1_000_000_000.
    first = run(bars, dates, [schedule(dates)])["trades"].iloc[0]
    changed = run(other, dates, [schedule(dates)])["trades"].iloc[0]
    assert first.filled_shares == changed.filled_shares == 500


@pytest.mark.parametrize("case", ["missing_volume", "insufficient_history", "missing_state"])
def test_unknown_liquidity_or_state_does_not_open_position(case):
    dates, bars = inputs()
    if case == "missing_volume":
        bars.loc[bars.trade_date == dates[10], "volume"] = np.nan
    elif case == "insufficient_history":
        bars = bars[bars.trade_date >= dates[1]]
    else:
        bars = bars.drop(columns=["buy_blocked", "sell_blocked"])
    out = run(bars, dates[:21], [schedule(dates)])
    assert out["trades"].empty
    assert not out["orders"].empty


def test_failed_sale_is_not_spent_and_next_day_retry_uses_real_cash():
    dates, bars = inputs(symbols=("SH510300", "SH518880"))
    bars.loc[(bars.symbol == "SH510300") & (bars.trade_date == dates[21]),
             "sell_blocked"] = True
    plans = [schedule(dates), schedule(dates, 21, {"SH518880": .9})]
    out = run(bars, dates, plans)
    same_day = out["trades"].query("trade_date == @dates[21]")
    assert same_day.empty
    next_day = out["trades"].query("trade_date == @dates[22]")
    assert next_day.side.tolist() == ["sell", "buy"]
    assert out["equity"].cash.ge(0).all()


def test_missing_open_rejects_sale_and_missing_close_carries_last_quote():
    dates, bars = inputs()
    bars.loc[bars.trade_date == dates[21], ["open", "close"]] = np.nan
    out = run(bars, dates, [schedule(dates), schedule(dates, 21, {})])
    assert not out["trades"].trade_date.eq(dates[21]).any()
    assert out["equity"].set_index("trade_date").loc[dates[21], "total_value"] == 10_000.
    assert out["orders"].reason.str.contains("missing_price").any()


def test_retry_expires_after_two_later_sessions_and_does_not_continue():
    dates, bars = inputs(periods=27)
    bars.loc[bars.trade_date.between(dates[20], dates[22]), "buy_blocked"] = True
    out = run(bars, dates, [schedule(dates)], retry_days=2)
    assert out["trades"].empty
    assert out["orders"].trade_date.unique().tolist() == list(dates[20:23])
    assert out["plans"].iloc[0].status == "expired"


def test_dividend_payment_on_nontrading_day_arrives_next_session():
    dates, bars = inputs()
    actions = pd.DataFrame([{"symbol": "SH510300", "ex_date": dates[21],
                             "pay_date": dates[21] + pd.Timedelta(days=1),
                             "cash_per_share": .5, "share_multiplier": 1.,
                             "source_ref": "official/payment"}])
    out = run(bars, dates, [schedule(dates)], actions)
    pay = out["cash"].query("event == 'dividend_payment'").iloc[0]
    expected = next(day for day in dates if day >= actions.iloc[0].pay_date)
    assert pay.trade_date == expected


@pytest.mark.parametrize("bad", ["future_observation", "leverage", "duplicate_event", "missing_source"])
def test_input_contract_rejects_unverifiable_or_noncausal_inputs(bad):
    dates, bars = inputs()
    plan = schedule(dates)
    actions = None
    if bad == "future_observation":
        plan["observation_date"] = plan["execution_date"]
    elif bad == "leverage":
        plan["weights"] = {"SH510300": 1.0}
    else:
        action = {"symbol": "SH510300", "ex_date": dates[21], "pay_date": dates[22],
                  "cash_per_share": .1, "share_multiplier": 1., "source_ref": "official"}
        actions = pd.DataFrame([action, action] if bad == "duplicate_event" else [action])
        if bad == "missing_source":
            actions["source_ref"] = ""
    with pytest.raises(ValueError):
        run(bars, dates, [plan], actions)


def test_price_jump_alone_never_creates_split_or_extra_shares():
    dates, bars = inputs()
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 5.
    out = run(bars, dates, [schedule(dates)])
    assert out["holdings"].iloc[-1].shares == 900  # retry on day 21 completes target.
    assert out["actions"].empty
    assert out["equity"].iloc[-1].total_value == 7500.


def test_cash_and_split_same_day_use_pre_split_entitlement():
    dates, bars = inputs()
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 4.5
    actions = pd.DataFrame([{"symbol": "SH510300", "ex_date": dates[21],
                             "pay_date": dates[23], "cash_per_share": 1.,
                             "share_multiplier": 2., "source_ref": "official/both"}])
    out = run(bars, dates, [schedule(dates), schedule(dates, 21, {})], actions)
    assert out["receivables"].iloc[0].amount == 500.
    assert out["actions"].iloc[0].shares_after == 1000
    assert out["equity"].total_value.eq(10_000.).all()


def test_split_applies_even_without_ex_date_bar_and_pending_targets_convert():
    dates, bars = inputs()
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 5.
    bars = bars[bars.trade_date != dates[21]]
    actions = pd.DataFrame([{"symbol": "SH510300", "ex_date": dates[21],
                             "pay_date": pd.NaT, "cash_per_share": 0.,
                             "share_multiplier": 2., "source_ref": "official/split"}])
    out = run(bars, dates, [schedule(dates)], actions)
    ex_holding = out["holdings"].query("trade_date == @dates[21]").iloc[0]
    assert ex_holding.shares == 1000
    assert ex_holding.close == 5.
    assert ex_holding.stale_quote
    assert out["holdings"].iloc[-1].shares == 1800
    assert out["trades"].trade_date.eq(dates[22]).any()
    assert out["equity"].total_value.eq(10_000.).all()


def test_empty_frames_keep_auditable_column_contract():
    dates, bars = inputs()
    out = run(bars, dates, [])
    assert {"side", "filled_shares", "price", "commission"} <= set(out["trades"])
    assert {"trade_date", "symbol", "reason"} <= set(out["orders"])
    assert {"ex_date", "pay_date", "amount", "paid_date"} <= set(out["receivables"])
    assert {"share_multiplier", "cash_per_share", "source_ref"} <= set(out["actions"])


def test_minimum_commission_affordability_and_t_plus_one_shares():
    dates, bars = inputs()
    out = runner()(bars, dates, [schedule(dates, weights={"SH510300": .995})], None,
                   initial_cash=2011., commission=0., min_commission=50., slippage=0.)
    assert out["trades"].iloc[0].filled_shares == 100
    assert out["equity"].cash.ge(0).all()
    first = out["holdings"].query("trade_date == @dates[20]").iloc[0]
    following = out["holdings"].query("trade_date == @dates[21]").iloc[0]
    assert first.available_shares == 0
    assert following.available_shares == 100


def test_metrics_use_frozen_250_session_annualization_and_two_sided_gross_turnover():
    dates, bars = inputs()
    out = runner()(bars, dates[:21], [schedule(dates)], None, initial_cash=10_000.,
                   commission=.0003, min_commission=5., slippage=.001)
    expected_cagr = (9990. / 10_000.) ** (250. / 21.) - 1.
    assert out["metrics"]["annualized_return"] == pytest.approx(expected_cagr)
    gross = out["trades"].gross_value.sum()
    expected_turnover = gross / out["equity"].total_value.mean() * 250. / 21.
    assert out["metrics"]["annualized_turnover"] == pytest.approx(expected_turnover)


def test_dynamic_policy_uses_live_native_positions_cash_and_only_preopen_quotes():
    dates, bars = inputs(symbols=("SH510300", "SH518880"))
    bars["is_st"], bars["high_limit"], bars["low_limit"] = False, 11., 9.
    bars.loc[bars.trade_date.eq(dates[21]), ["open", "close"]] = 11.
    seen = []
    def policy(date, view):
        if date == dates[20]:
            quote = view.quote("SH510300")
            assert {"close", "volume"}.isdisjoint(quote)
            assert quote["lag_median_volume"] == 100_000.
            assert quote["high_limit"] == 11. and quote["is_st"] is False
            assert view.positions() == {} and view.cash() == 10_000.
            view.order_target("SH510300", 500, observation_date=dates[19])
            assert view.positions()["SH510300"]["shares"] == 500
            assert view.positions()["SH510300"]["available"] == 0
            assert view.cash() == 5000.
            copied = view.positions()
            copied["SH510300"]["shares"] = 900_000
            assert view.positions()["SH510300"]["shares"] == 500
        elif date == dates[21]:
            seen.append((view.previous_close_nav, view.open_value()))
            view.order_target("SH510300", 0, observation_date=dates[20])
            assert view.cash() == 10_500. and view.positions() == {}
    out = run(bars, dates, [], policy_step=policy, policy_symbols=["SH510300"])
    assert seen == [(10_000., 10_500.)]
    assert out["trades"].side.tolist() == ["buy", "sell"]
    assert out["trades"].observation_date.tolist() == list(dates[19:21])
    assert out["plans"].empty


@pytest.mark.parametrize("bad", ["no_scope", "scope_without_policy", "not_callable", "mixed_schedule", "string_scope"])
def test_dynamic_policy_configuration_is_explicit_and_cannot_mix_static_targets(bad):
    dates, bars = inputs()
    kwargs = dict(policy_step=lambda date, view: None, policy_symbols=["SH510300"])
    plans = []
    if bad == "no_scope":
        kwargs.pop("policy_symbols")
    elif bad == "scope_without_policy":
        kwargs.pop("policy_step")
    elif bad == "not_callable":
        kwargs["policy_step"] = True
    elif bad == "mixed_schedule":
        plans = [schedule(dates)]
    else:
        kwargs["policy_symbols"] = "SH510300"
    with pytest.raises(ValueError, match="policy"):
        run(bars, dates, plans, **kwargs)


@pytest.mark.parametrize("target", [-1, 1.5, np.nan, True, "500"])
def test_dynamic_order_rejects_invalid_share_targets(target):
    dates, bars = inputs()
    def policy(date, view):
        if date == dates[20]:
            view.order_target("SH510300", target, observation_date=dates[19])
    with pytest.raises(ValueError, match="target"):
        run(bars, dates, [], policy_step=policy, policy_symbols=["SH510300"])


@pytest.mark.parametrize("bad", ["current_observation", "missing_observation", "outside_scope"])
def test_dynamic_orders_require_past_observation_and_declared_symbol(bad):
    dates, bars = inputs(symbols=("SH510300", "SH518880"))
    def policy(date, view):
        if date == dates[20]:
            view.order_target("SH518880" if bad == "outside_scope" else "SH510300", 500,
                              observation_date=(pd.NaT if bad == "missing_observation"
                                                else date if bad == "current_observation" else dates[19]))
    with pytest.raises(ValueError, match="policy"):
        run(bars, dates, [], policy_step=policy, policy_symbols=["SH510300"])


def test_dynamic_multiple_orders_share_lagged_capacity_and_default_static_is_unchanged():
    dates, bars = inputs()
    bars.loc[bars.trade_date.ge(dates[20]), "volume"] = 10_000_000.
    def policy(date, view):
        if date == dates[20]:
            for target in (400, 900):
                view.order_target("SH510300", target, observation_date=dates[19])
    out = run(bars, dates, [], policy_step=policy, policy_symbols=["SH510300"], max_adv=.005)
    assert out["trades"].filled_shares.tolist() == [400, 100]
    ordinary = run(bars, dates, [schedule(dates)])
    explicit = run(bars, dates, [schedule(dates)], policy_step=None, policy_symbols=None)
    for name in ordinary:
        if isinstance(ordinary[name], pd.DataFrame):
            pd.testing.assert_frame_equal(ordinary[name], explicit[name], check_exact=True)
        else:
            assert ordinary[name] == explicit[name]


def test_dynamic_policy_keeps_native_registration_payment_share_lock_and_t_plus_one():
    dates, bars = inputs(symbols=("SH600000",))
    bars.loc[bars.trade_date.ge(dates[21]), ["open", "close"]] = 4.5
    actions = pd.DataFrame([dict(symbol="SH600000", record_date=dates[20], ex_date=dates[21],
        pay_date=dates[23], cash_per_share=1., share_multiplier=2., stock_bonus_rate=0.,
        capital_conversion_rate=1., share_available_date=dates[24], source_ref="synthetic/official")])
    seen = {}
    def policy(date, view):
        if date == dates[20]:
            view.order_target("SH600000", 500, observation_date=dates[19])
            view.order_target("SH600000", 0, observation_date=dates[19])
        elif date >= dates[21]:
            seen[date] = (view.cash(), view.positions()["SH600000"].copy())
            view.order_target("SH600000", 0, observation_date=dates[dates.get_loc(date) - 1])
    out = run(bars, dates, [], actions, asset_type="stock", policy_step=policy,
              policy_symbols=["SH600000"])
    assert out["orders"].iloc[1].filled_shares == 0  # Same-day purchase remains T+1.
    assert seen[dates[21]][1]["shares"] == 1000 and seen[dates[21]][1]["available"] == 500
    assert seen[dates[23]][1]["shares"] == 500 and seen[dates[23]][1]["available"] == 0
    assert seen[dates[24]][1]["available"] == 500
    assert out["receivables"].iloc[0].entitled_shares == 500
    assert out["receivables"].iloc[0].paid_date == dates[23]
    assert out["receivables"].iloc[0].amount == 400.
    assert out["trades"].side.tolist() == ["buy", "sell", "sell"]
    assert out["cash"].amount.sum() == pytest.approx(out["equity"].iloc[-1].cash)


def test_dynamic_quote_storage_materializes_only_the_requested_session(monkeypatch):
    dates, bars = inputs(symbols=("SH510300", "SH518880"))
    seen = []
    original_tuples = pd.DataFrame.itertuples
    def observe(frame, *args, **kwargs):
        if {"symbol", "trade_date", "open", "close", "volume"}.issubset(frame):
            seen.append(frame.trade_date.nunique())
            assert frame.trade_date.nunique() <= 1
        return original_tuples(frame, *args, **kwargs)
    monkeypatch.setattr(pd.DataFrame, "itertuples", observe)
    def policy(date, view):
        if date == dates[20]:
            view.order_target("SH510300", 500, observation_date=dates[19])
    out = run(bars, dates, [], policy_step=policy, policy_symbols=["SH510300", "SH518880"])
    assert seen and max(seen) == 1
    assert len(out["trades"]) == 1


def test_dynamic_declared_scope_includes_documented_share_exchange_successors():
    dates, bars = inputs(symbols=("SH600000", "SH600001"))
    bars.loc[bars.symbol.eq("SH600001"), ["open", "close"]] = 5.
    bars.loc[bars.symbol.eq("SH600001"), "volume"] = 200_000.
    lifecycle = pd.DataFrame([dict(symbol="SH600000", new_symbol="SH600001", kind="share-exchange",
        resolution_status="documented-share-exchange", exchange_date=dates[21],
        source_publication_date=dates[19], record_date=dates[20], share_available_date=dates[23],
        ratio="2", source_ref="synthetic/official-share-exchange")])
    seen = []
    def policy(date, view):
        if date == dates[20]:
            view.order_target("SH600000", 500, observation_date=dates[19])
        elif date >= dates[21] and view.positions():
            seen.append(view.positions()["SH600001"].copy())
            view.order_target("SH600001", 0, observation_date=dates[dates.get_loc(date) - 1])
    result = run(bars, dates, [], policy_step=policy, policy_symbols=["SH600000"],
                 lifecycle_events=lifecycle, asset_type="stock")
    assert seen[0]["shares"] == 1000 and seen[0]["available"] == 0
    assert seen[-1]["available"] == 1000
    assert result["trades"].symbol.tolist() == ["SH600000", "SH600001"]
    assert result["trades"].iloc[-1].trade_date == dates[23]
    assert result["lifecycle"].iloc[0].new_shares_issued == 1000
