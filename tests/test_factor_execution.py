"""动态原生账户上的合成执行验收；不复制账本，不运行真实策略成绩。"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant_research.factors import execution
from quant_research.factors.execution import ScorePortfolioPolicy
from quant_research.factors.portfolio import PortfolioTarget


ROOT = Path(__file__).resolve().parents[1]
A, B = "SH600001", "SH600002"
DATES = pd.bdate_range("2020-01-02", periods=100)


def account():
    spec = importlib.util.spec_from_file_location("factor_execution_native_test",
        ROOT / "studies/personal-active-quant/account.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def inputs(observations=(20,)):
    scores = pd.DataFrame([dict(symbol=symbol, forecast_date=DATES[index], score=2-number,
        feature_eligible=True, prediction_status="ok") for index in observations for number, symbol in enumerate((A, B))])
    context = scores[["symbol", "forecast_date"]].assign(industry="one", buy_allowed=True, is_st=False)
    returns = pd.DataFrame(0., index=DATES, columns=[A, B])
    bars = pd.DataFrame([dict(symbol=symbol, trade_date=day, open=10., close=10., volume=1000.,
        paused=False, buy_blocked=False, sell_blocked=False, is_st=False,
        high_limit=100., low_limit=1., state_known=True, no_price_limit=False)
        for day in DATES for symbol in (A, B)])
    return scores, context, returns, bars


def fixed_targets(monkeypatch, plans):
    def build(scores, context, positions, returns, calendar, *, observation_date,
              use_buffer=True, use_risk_overlay=True):
        weights = dict(plans[observation_date])
        for symbol, position in positions.items():
            if position["shares"]:
                weights.setdefault(symbol, 0.)
        selection = scores.loc[scores.forecast_date.eq(observation_date), ["symbol", "score"]].copy()
        selection["selected"] = selection.symbol.map(lambda symbol: weights.get(symbol, 0.) > 0)
        return PortfolioTarget(observation_date, calendar[calendar.get_loc(observation_date)+1],
            weights, selection, dict(status="ok", allocation_multiplier=.99), 1-sum(weights.values()), {})
    monkeypatch.setattr(execution, "build_target", build)


def run(policy, bars, *, cash=12000., max_adv=1., slippage=0.):
    return account().run_account(bars, DATES, [], initial_cash=cash, asset_type="stock",
        policy_step=policy, policy_symbols=policy.policy_symbols, max_adv=max_adv, slippage=slippage)


@pytest.mark.parametrize("delay", [0, 1, 2])
def test_next_session_delay_and_three_attempt_expiry(monkeypatch, delay):
    scores, context, returns, bars = inputs()
    fixed_targets(monkeypatch, {DATES[20]: {A: .99}})
    bars.loc[bars.symbol.eq(A), "buy_blocked"] = True
    policy = ScorePortfolioPolicy(scores, context, returns, DATES, slippage=0., delay_sessions=delay)
    result = run(policy, bars)
    expected = list(DATES[21+delay:24+delay])
    assert result["orders"].trade_date.tolist() == expected
    assert result["orders"].filled_shares.eq(0).all()
    assert policy.logs["plans"][0]["status"] == "expired"
    assert result["cash"].event.tolist() == ["initial_cash"]


def test_partial_targets_reprice_only_pending_completed_targets_do_not_drift(monkeypatch):
    scores, context, returns, bars = inputs()
    fixed_targets(monkeypatch, {DATES[20]: {A: .99}})
    bars.loc[bars.symbol.eq(A) & bars.trade_date.eq(DATES[22]), ["open", "close"]] = 11.
    policy = ScorePortfolioPolicy(scores, context, returns, DATES, slippage=0.)
    result = run(policy, bars, max_adv=.6)
    orders = result["orders"]
    assert orders.trade_date.tolist() == list(DATES[21:23])
    assert orders.requested_shares.tolist() == [1100, 400]
    assert orders.filled_shares.tolist() == [600, 400]
    assert policy.logs["plans"][0]["status"] == "completed"
    assert [row["target_shares"] for row in policy.logs["targets"]] == [1100, 1000]
    assert result["holdings"].iloc[-1].shares == 1000


def test_blocked_sell_does_not_make_cash_and_forbids_all_new_buys(monkeypatch):
    scores, context, returns, bars = inputs((20, 40))
    fixed_targets(monkeypatch, {DATES[20]: {A: .99}, DATES[40]: {B: .99}})
    bars.loc[bars.symbol.eq(A) & bars.trade_date.ge(DATES[41]), "sell_blocked"] = True
    policy = ScorePortfolioPolicy(scores, context, returns, DATES, slippage=0.)
    result = run(policy, bars)
    orders = result["orders"].loc[result["orders"].trade_date.ge(DATES[41])]
    assert orders.symbol.eq(A).all() and orders.side.eq("sell").all()
    assert orders.filled_shares.eq(0).all()
    assert not result["cash"].event.eq("sell").any()
    assert not result["holdings"].symbol.eq(B).any()


def test_native_cash_shortfall_is_not_misreported_as_a_completed_target(monkeypatch):
    scores, context, returns, bars = inputs()
    bars["volume"] = 10000.
    fixed_targets(monkeypatch, {DATES[20]: {A: .99}})
    policy = ScorePortfolioPolicy(scores, context, returns, DATES, slippage=0.)
    # 极端合成费率仅触发现金不足分支；不属于研究成本情景或参数筛选。
    result = account().run_account(bars, DATES, [], initial_cash=12000., asset_type="stock",
        policy_step=policy, policy_symbols=policy.policy_symbols, max_adv=1., slippage=0.,
        commission=.1)
    assert result["orders"].filled_shares.tolist() == [1000, 0, 0]
    assert result["holdings"].iloc[-1].shares == 1000
    assert policy.logs["plans"][0]["status"] == "expired"
    assert result["cash"].event.tolist() == ["initial_cash", "buy"]
    assert result["cash"].iloc[-1].cash_after >= 0


def test_unknown_native_state_rejects_without_looking_at_it_to_change_the_signal(monkeypatch):
    scores, context, returns, bars = inputs()
    bars["volume"] = 10000.
    fixed_targets(monkeypatch, {DATES[20]: {A: .99}})
    bars["buy_blocked"] = bars.buy_blocked.astype(object)
    bars.loc[bars.symbol.eq(A) & bars.trade_date.eq(DATES[21]), "buy_blocked"] = None
    policy = ScorePortfolioPolicy(scores, context, returns, DATES, slippage=0.)
    result = run(policy, bars)
    assert result["orders"].requested_shares.tolist() == [1100, 1100]
    assert result["orders"].filled_shares.tolist() == [0, 1100]
    assert result["orders"].reason.tolist() == ["missing_state", "filled"]
    assert policy.logs["plans"][0]["status"] == "completed"


def test_new_plan_replaces_old_pending_and_uses_that_accounts_actual_prior_close_nav(monkeypatch):
    scores, context, returns, bars = inputs((20, 21))
    bars["volume"] = 10000.
    fixed_targets(monkeypatch, {DATES[20]: {A: .99}, DATES[21]: {B: .99}})
    bars.loc[bars.symbol.eq(A), "buy_blocked"] = True
    policy = ScorePortfolioPolicy(scores, context, returns, DATES, slippage=0.)
    result = run(policy, bars)
    orders = result["orders"]
    assert orders.loc[orders.symbol.eq(A), "trade_date"].tolist() == [DATES[21]]
    assert orders.loc[orders.symbol.eq(B), "trade_date"].tolist() == [DATES[22]]
    assert [row["status"] for row in policy.logs["plans"]] == ["replaced", "completed"]
    assert policy.logs["plans"][1]["reference_nav"] == 12000.


def test_zero_target_requires_odd_balance_gone_and_positive_minlot_is_left_to_native(monkeypatch):
    scores, context, returns, bars = inputs()
    star = "SH688001"
    scores["symbol"] = scores.symbol.replace({A: star})
    context["symbol"] = context.symbol.replace({A: star})
    bars["symbol"] = bars.symbol.replace({A: star})
    returns = returns.rename(columns={A: star})
    fixed_targets(monkeypatch, {DATES[20]: {star: .15}})  # 12000*.15/10=180 ->100股。
    policy = ScorePortfolioPolicy(scores, context, returns, DATES, slippage=0.)
    result = run(policy, bars)
    assert result["orders"].requested_shares.tolist() == [100]*3
    assert result["orders"].reason.eq("below_star_minimum_quantity").all()
    assert result["trades"].empty and policy.logs["plans"][0]["status"] == "expired"


def test_missing_open_with_actual_positive_position_stays_pending_and_blocks_buys(monkeypatch):
    scores, context, returns, _ = inputs()
    fixed_targets(monkeypatch, {DATES[20]: {A: .2, B: .2}})
    calls = []
    view = SimpleNamespace(previous_close_nav=10000., positions=lambda: {A: dict(shares=100)},
        quote=lambda symbol: {"open": np.nan if symbol == A else 10.},
        order_target=lambda *args, **kwargs: calls.append(args),
        cash=lambda: pytest.fail("policy must not make or read a cash balance"),
        open_value=lambda: pytest.fail("budget must use prior-close NAV"))
    policy = ScorePortfolioPolicy(scores, context, returns, DATES, slippage=0.)
    policy(DATES[21], view)
    assert not calls
    assert any(row["reason"] == "missing_open" for row in policy.logs["events"])
    assert policy.logs["plans"][0]["status"] == "active"


def test_zero_odd_exit_and_sell_before_buy_use_actual_position_feedback(monkeypatch):
    scores, context, returns, _ = inputs()
    fixed_targets(monkeypatch, {DATES[20]: {A: 0., B: .2}})
    holdings = {A: dict(shares=50)}
    calls = []

    def order(symbol, target, **kwargs):
        calls.append((symbol, target))
        if symbol == A:
            holdings.pop(A)
        else:
            holdings[B] = dict(shares=target)

    view = SimpleNamespace(previous_close_nav=10000., positions=lambda: {key: dict(value) for key, value in holdings.items()},
        quote=lambda symbol: {"open": 10.}, order_target=order)
    policy = ScorePortfolioPolicy(scores, context, returns, DATES, slippage=0.)
    policy(DATES[21], view)
    assert calls == [(A, 0), (B, 200)]
    assert policy.logs["plans"][0]["status"] == "completed"
    policy(DATES[21], view)
    assert len(calls) == 2


def test_slippage_is_in_frozen_budget_quantity_and_no_current_close_or_volume_is_read(monkeypatch):
    scores, context, returns, _ = inputs()
    fixed_targets(monkeypatch, {DATES[20]: {A: .2}})
    calls, holdings = [], {}

    class Quote(dict):
        def get(self, key, default=None):
            assert key == "open"
            return super().get(key, default)

    def order(symbol, target, **kwargs):
        calls.append(target)
        holdings[symbol] = dict(shares=target)

    view = SimpleNamespace(previous_close_nav=10000., positions=lambda: holdings.copy(),
        quote=lambda symbol: Quote(open=10., close=99999., volume=0.), order_target=order)
    policy = ScorePortfolioPolicy(scores, context, returns, DATES, slippage=.01)
    policy(DATES[21], view)
    assert calls == [100]
    assert policy.logs["plans"][0]["reference_nav"] == 10000.


def test_buy_priority_uses_score_then_symbol_and_existing_targets_are_not_renormalized(monkeypatch):
    scores, context, returns, _ = inputs()
    scores["score"] = 1.
    scores = scores.iloc[::-1].copy()
    fixed_targets(monkeypatch, {DATES[20]: {B: .2, A: .2}})
    holdings, calls = {}, []

    def order(symbol, target, **kwargs):
        calls.append(symbol)
        holdings[symbol] = dict(shares=target)

    view = SimpleNamespace(previous_close_nav=10000., positions=lambda: holdings.copy(),
        quote=lambda symbol: {"open": 10.}, order_target=order)
    policy = ScorePortfolioPolicy(scores, context, returns, DATES, slippage=0.)
    policy(DATES[21], view)
    assert calls == [A, B]
    assert [row["budget"] for row in policy.logs["targets"]] == [2000., 2000.]


def test_invalid_delay_and_future_label_input_are_rejected():
    scores, context, returns, _ = inputs()
    with pytest.raises(ValueError, match="delay"):
        ScorePortfolioPolicy(scores, context, returns, DATES, slippage=0., delay_sessions=3)
    with pytest.raises(ValueError, match="label"):
        ScorePortfolioPolicy(scores.assign(gross_return=0.), context, returns, DATES, slippage=0.)


def test_registered_ablation_flags_are_forwarded_without_changing_the_default_mapper(monkeypatch):
    scores, context, returns, _ = inputs()
    original, calls = execution.build_target, []

    def track(*args, **kwargs):
        calls.append((kwargs["use_buffer"], kwargs["use_risk_overlay"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(execution, "build_target", track)
    view = SimpleNamespace(previous_close_nav=10000., positions=lambda: {},
        quote=lambda symbol: {"open": 10.}, order_target=lambda *args, **kwargs: None)
    policy = ScorePortfolioPolicy(scores, context, returns, DATES, slippage=0.,
        use_buffer=False, use_risk_overlay=False)
    policy(DATES[21], view)
    assert calls == [(False, False)]
    assert not policy.logs["plans"][0]["use_buffer"] and not policy.logs["plans"][0]["use_risk_overlay"]


def test_registered_target_callback_uses_native_view_and_same_execution_path(monkeypatch):
    scores, context, returns, _ = inputs()
    calls, holdings, orders = [], {}, []
    monkeypatch.setattr(execution, "build_target", lambda *args, **kwargs: pytest.fail("default stock mapper called"))

    def order(symbol, target, **kwargs):
        orders.append((symbol, target))
        holdings[symbol] = dict(shares=target)

    view = SimpleNamespace(previous_close_nav=10000., positions=lambda: holdings.copy(),
        quote=lambda symbol: {"open": 10.}, order_target=order)

    def target_builder(observed, native_view):
        calls.append((observed, native_view is view))
        return PortfolioTarget(observed, DATES[21], {A: .693, B: .297},
            pd.DataFrame(), dict(status="ok"), .01, {})

    policy = ScorePortfolioPolicy(scores, None, None, DATES, slippage=0., target_builder=target_builder)
    policy(DATES[21], view)
    assert calls == [(DATES[20], True)]
    assert orders == [(A, 600), (B, 200)]
    assert policy.logs["plans"][0]["target_kind"] == "registered-view-callback"
    assert policy.logs["plans"][0]["status"] == "completed"


def test_none_callback_is_a_real_noop_without_weights_or_liquidation():
    scores, _, _, _ = inputs()
    holdings = {A: dict(shares=123)}
    view = SimpleNamespace(previous_close_nav=10000., positions=lambda: holdings.copy(),
        quote=lambda symbol: pytest.fail("no-op must not reprice"),
        order_target=lambda *args, **kwargs: pytest.fail("no-op must not trade"))
    policy = ScorePortfolioPolicy(scores, None, None, DATES, slippage=0.,
        target_builder=lambda observed, native_view: None)
    policy(DATES[21], view)
    assert not policy.logs["plans"] and not policy.logs["targets"]
    assert [event["event"] for event in policy.logs["events"]] == ["no_rebalance"]
    assert holdings == {A: dict(shares=123)}


def test_none_callback_keeps_pending_on_its_original_retry_deadline():
    scores, _, _, bars = inputs((20, 21))
    bars.loc[bars.symbol.eq(A), "buy_blocked"] = True

    def builder(observed, native_view):
        if observed == DATES[21]:
            return None
        return PortfolioTarget(observed, DATES[21], {A: .99}, pd.DataFrame(), dict(status="ok"), .01, {})

    policy = ScorePortfolioPolicy(scores, None, None, DATES, slippage=0., target_builder=builder)
    result = run(policy, bars)
    assert result["orders"].trade_date.tolist() == list(DATES[21:24])
    assert len(policy.logs["plans"]) == 1
    assert policy.logs["plans"][0]["expiry_date"] == DATES[23]
    assert policy.logs["plans"][0]["status"] == "expired"
    assert [event["trade_date"] for event in policy.logs["events"] if event["event"] == "no_rebalance"] == [DATES[22]]


@pytest.mark.parametrize("damage", ["observation", "scope", "negative", "cash"])
def test_target_callback_cannot_escape_the_registered_observation_scope_or_weights(damage):
    scores, context, returns, _ = inputs()
    view = SimpleNamespace(previous_close_nav=10000., positions=lambda: {},
        quote=lambda symbol: {"open": 10.}, order_target=lambda *args, **kwargs: pytest.fail("invalid order"))

    def builder(observed, native_view):
        weights = {"UNDECLARED": .2} if damage == "scope" else {A: -.2} if damage == "negative" else {A: .2}
        return PortfolioTarget(DATES[21] if damage == "observation" else observed, DATES[21], weights,
            pd.DataFrame(), dict(status="ok"), .01 if damage == "cash" else 1-sum(weights.values()), {})

    policy = ScorePortfolioPolicy(scores, context, returns, DATES, slippage=0., target_builder=builder)
    with pytest.raises(ValueError):
        policy(DATES[21], view)


def test_real_mapping_and_native_view_work_together_on_synthetic_inputs():
    scores, context, returns, bars = inputs((80,))
    bars["volume"] = 100000.
    policy = ScorePortfolioPolicy(scores, context, returns, DATES, slippage=0.)
    result = run(policy, bars, cash=1_000_000.)
    assert result["orders"].trade_date.min() == DATES[81]
    assert result["orders"].symbol.tolist() == [A, B]
    assert result["orders"].requested_shares.tolist() == [1900, 1900]
    assert policy.logs["plans"][0]["status"] == "completed"
