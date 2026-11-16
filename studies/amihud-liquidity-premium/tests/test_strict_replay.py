"""冻结策略与成熟账户的合成对照；不构成真实市场收益证据。"""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from quant_research.data.security_master import normalize_symbol


STUDY = Path(__file__).resolve().parents[1]


def load(filename):
    name = "amihud_strict_test_" + filename.removesuffix(".py")
    spec = importlib.util.spec_from_file_location(name, STUDY / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class SyntheticMarket:
    def __init__(self, sessions=64, volume=10_000_000.):
        self.policies = load("research.py")
        self.calendar = pd.bdate_range("2024-01-02", periods=sessions)
        self.day_index = {day: index for index, day in enumerate(self.calendar)}
        self.base = self.policies.synthetic_frame()
        self.symbols = [normalize_symbol(code) for code in self.base.code]
        self.symbol_index = {symbol: index for index, symbol in enumerate(self.symbols)}
        self.cross_calls = []
        self.cross_sizes, self.rank_cache = [], {}
        self.removed_code = None
        self.removed_from = None
        shape = (sessions, len(self.symbols))
        self.arrays = {name: np.full(shape, value) for name, value in
            dict(open=10., close=10., volume=volume, high_limit=100., low_limit=1.,
                 previous_reference_close=10., paused=False, is_st=False, state_known=True).items()}
        models = self.policies.load_models()
        codes = set()
        for model in (models["baseline"], models["low_touch"]):
            codes.update(model.rank_amihud(self.base)[0][:30])
        self.broker_symbols = {normalize_symbol(code) for code in codes}
        self.benchmark = pd.Series(100., index=self.calendar)

    def cross(self, day):
        day = pd.Timestamp(day)
        self.cross_calls.append(day)
        frame = self.base.copy()
        frame["trade_date"] = day
        prior = self.calendar[self.day_index[day] - 1]
        frame["cap_observation_date"] = prior
        # 更近的执行日H1字段不同，原截面的cap_lag不允许被适配器替换。
        frame["circulating_market_cap_lag"] = frame.cap_lag.iloc[::-1].to_numpy()
        self.cross_sizes.append(len(frame))
        return frame

    def status(self, codes, day):
        frame = self.base.set_index("code").loc[codes].copy()
        if self.removed_code is not None and pd.Timestamp(day) >= self.removed_from:
            frame.loc[self.removed_code, "tradable"] = False
        return frame[["close", "amount_med20", "tradable", "eligible", "industry"]]

    def point(self, day, symbol):
        return self.day_index[pd.Timestamp(day)], self.symbol_index[symbol]

    def corporate_actions(self, tax, terminal):
        return pd.DataFrame(columns=["action_date", "symbol", "action_type", "cash_per_share", "share_multiplier"])

    def bars(self):
        rows = []
        for symbol in sorted(self.broker_symbols):
            j = self.symbol_index[symbol]
            for i, day in enumerate(self.calendar):
                row = {field: values[i, j] for field, values in self.arrays.items()}
                row.update(symbol=symbol, trade_date=day)
                row["buy_blocked"] = bool(row["is_st"] or row["paused"] or row["open"] >= row["high_limit"])
                row["sell_blocked"] = bool(row["paused"] or row["open"] <= row["low_limit"])
                rows.append(row)
        return pd.DataFrame(rows)


@pytest.fixture
def strict():
    return load("strict_replay.py")


def run(strict, market, **kwargs):
    options = dict(variant="baseline", phase=0)
    options.update(kwargs)
    return strict.run_strict_replay(market, market.bars(), market.calendar[21:], **options)


def reference_replay(market, variant="baseline", phase=0):
    legacy = load("local_backtest.py")
    return legacy.simulate(market, legacy.Scenario("synthetic", variant=variant, phase=phase),
                           market.calendar[21], market.calendar[-1], retain=True)


def assert_same_implementation_result(result, reference):
    columns = ["trade_date", "symbol", "side", "requested_shares", "filled_shares", "price", "gross_value", "commission"]
    pd.testing.assert_frame_equal(result["trades"][columns].reset_index(drop=True),
                                  reference["trades"][columns].reset_index(drop=True), check_dtype=False)
    pd.testing.assert_frame_equal(result["signals"][["trade_date", "names"]],
                                  reference["signals"][["trade_date", "names"]], check_dtype=False)
    np.testing.assert_allclose(result["equity"].total_value, reference["equity"].total_value, rtol=0, atol=1e-8)


@pytest.mark.parametrize("variant,phase", [(variant, phase) for variant in ("baseline", "low_touch")
                                         for phase in (0, 5, 10, 15, 20, 25)])
def test_original_daily_functions_match_reference_when_account_assumptions_agree(strict, variant, phase):
    market = SyntheticMarket(sessions=64)
    reference = reference_replay(market, variant, phase)
    result = run(strict, market, variant=variant, phase=phase)
    assert_same_implementation_result(result, reference)
    assert result["validation"]["all_passed"]
    assert result["executed_quote_audit"].empty
    assert result["replay_contract"]["daily_fill_max_adv"] == .01
    assert result["replay_contract"]["intraday_executions_per_session"] == 1


def test_daily_status_exit_refill_and_blocked_sale_continue_original_pending_plan(strict):
    market = SyntheticMarket(sessions=28)
    ranking = market.policies.load_models()["baseline"].rank_amihud(market.base)[0]
    removed, replacement = ranking[0], ranking[10]
    market.removed_code, market.removed_from = removed, market.calendar[22]
    j = market.symbol_index[normalize_symbol(removed)]
    market.arrays["low_limit"][23, j] = 10.
    result = run(strict, market)
    assert_same_implementation_result(result, reference_replay(market))
    trace = result["policy_trace"].set_index("trade_date")
    assert replacement not in trace.loc[market.calendar[22], "names"]
    assert replacement in trace.loc[market.calendar[23], "names"]
    assert trace.loc[market.calendar[23], "pending"]
    nav = result["equity"].set_index("trade_date").loc[market.calendar[22], "total_value"]
    assert trace.loc[market.calendar[23], "plan_nav"] == nav
    blocked_day = result["trades"].query("trade_date == @market.calendar[23]")
    assert not blocked_day.side.eq("buy").any()
    assert not blocked_day.symbol.eq(normalize_symbol(removed)).any()
    later = result["trades"].query("trade_date == @market.calendar[24]")
    assert later.side.tolist() == ["sell", "buy"]
    assert later.symbol.tolist() == [normalize_symbol(removed), normalize_symbol(replacement)]
    assert len(result["signals"]) == 1


def test_partial_fills_reprice_after_more_than_two_sessions_while_completed_names_do_not_drift(strict):
    market = SyntheticMarket(sessions=28, volume=100_000.)
    names = market.policies.load_models()["baseline"].build_plan(market.base, 1_000_000.)["names"]
    first = normalize_symbol(names[0])
    market.arrays["volume"][:, market.symbol_index[first]] = 10_000_000.
    market.arrays["open"][22:, :] = 12.
    market.arrays["close"][22:, :] = 12.
    result = run(strict, market)
    assert_same_implementation_result(result, reference_replay(market))
    trace = result["policy_trace"].set_index("trade_date")
    first_targets = trace.loc[market.calendar[21], "target_shares"]
    second_targets = trace.loc[market.calendar[22], "target_shares"]
    assert names[0] in trace.loc[market.calendar[21], "completed"]
    assert first_targets[names[0]] == second_targets[names[0]] == 9800
    assert first_targets[names[1]] == 9800 and second_targets[names[1]] == 8100
    assert result["trades"].trade_date.eq(market.calendar[25]).any()
    assert result["trades"].query("symbol == @first and side == 'sell'").empty
    assert trace.loc[market.calendar[25], "pending"]


def test_completed_name_keeps_automatically_credited_locked_shares(strict):
    market = SyntheticMarket(sessions=26, volume=100_000.)
    names = market.policies.load_models()["baseline"].build_plan(market.base, 1_000_000.)["names"]
    first = normalize_symbol(names[0]); j = market.symbol_index[first]
    market.arrays["volume"][:, j] = 10_000_000.
    market.arrays["open"][22:, j] = 5.
    market.arrays["close"][22:, j] = 5.
    actions = pd.DataFrame([dict(symbol=first, record_date=market.calendar[21], ex_date=market.calendar[22],
        pay_date=pd.NaT, cash_per_share=0., share_multiplier=2., stock_bonus_rate=0., capital_conversion_rate=1.,
        share_available_date=market.calendar[24], source_ref="synthetic/official-capitalization")])
    result = run(strict, market, actions=actions)
    trace = result["policy_trace"].set_index("trade_date")
    assert trace.loc[market.calendar[22], "target_shares"][names[0]] == 19600
    held = result["holdings"].query("symbol == @first").set_index("trade_date")
    assert held.loc[market.calendar[22], "available_shares"] == 9800
    assert held.loc[market.calendar[24], "available_shares"] == 19600
    assert result["trades"].query("symbol == @first and side == 'sell'").empty
    assert result["validation"]["all_passed"]


def test_phase_full_signal_cross_and_t_minus_two_cap_are_preserved(strict):
    market = SyntheticMarket(sessions=29)
    policy = strict.FrozenAmihudPolicy(market, phase=5)
    account = strict.ACCOUNT.run_account(market.bars(), market.calendar[21:], [],
        initial_cash=1_000_000., asset_type="stock", max_adv=.01, slippage=.0015,
        cash_dividend_tax=0., policy_step=policy, policy_symbols=market.symbols)
    assert account["trades"].trade_date.min() == market.calendar[26]
    assert market.cross_calls == [market.calendar[25]]
    assert market.cross_sizes == [2000] and len(market.symbols) == 2000
    first = next(iter(policy.model.g.features))
    feature = policy.model.g.features[first]
    assert feature["cap_observation_date"] == market.calendar[24]
    original = market.base.set_index("code").loc[first]
    assert feature["cap_lag"] == original.cap_lag
    assert feature["circulating_market_cap_lag"] != feature["cap_lag"]
    assert policy.model.prepare.__code__.co_filename.endswith("baseline.py")
    assert policy.model.execute.__code__.co_filename.endswith("baseline.py")


def test_current_daily_volume_does_not_increase_first_open_capacity(strict):
    market = SyntheticMarket(sessions=22, volume=100_000.)
    market.arrays["volume"][21, :] = 1_000_000_000.
    result = run(strict, market)
    assert result["trades"].filled_shares.eq(1000).all()
    assert result["trades"].lag_median_volume.eq(100_000.).all()


def test_realized_quote_audit_blocks_zero_volume_without_silently_changing_open_budget(strict):
    market = SyntheticMarket(sessions=22)
    market.arrays["volume"][21, :] = 0.
    with pytest.raises(strict.StrictReplayInputError) as error:
        run(strict, market)
    assert error.value.audit["reason"] == "executed-quote-invalid"
    assert error.value.audit["invalid_fills"] == 10
    assert "equity" not in error.value.audit


def test_original_input_failure_stops_without_publishing_an_error_wealth_curve(strict):
    market = SyntheticMarket(sessions=22)
    market.base = market.base.drop(columns="cap_lag")
    with pytest.raises(strict.StrictReplayInputError) as error:
        run(strict, market)
    assert error.value.audit["reason"] == "original-policy-input-failure"
    assert "equity" not in error.value.audit


@pytest.mark.parametrize("variant,phase", [("industry_cap", 0), ("baseline", 1), ("baseline", True)])
def test_adapter_only_accepts_registered_frozen_variant_and_phase(strict, variant, phase):
    with pytest.raises(ValueError):
        strict.FrozenAmihudPolicy(SyntheticMarket(sessions=22), variant=variant, phase=phase)


def test_frozen_primary_cases_keep_both_versions_and_all_six_phases(strict):
    cases = strict.frozen_cases()
    assert len(cases) == 12 and len({case["name"] for case in cases}) == 12
    assert {case["variant"] for case in cases} == {"baseline", "low_touch"}
    assert {case["phase"] for case in cases} == {0, 5, 10, 15, 20, 25}


@pytest.mark.parametrize("delay", [1, 2])
def test_plan_delay_defers_orders_but_keeps_original_plan_nav_and_observation(strict, delay):
    market = SyntheticMarket(sessions=27)
    policy = strict.FrozenAmihudPolicy(market, execution_delay_sessions=delay)
    account = strict.ACCOUNT.run_account(market.bars(), market.calendar[21:], [],
        initial_cash=1_000_000., asset_type="stock", max_adv=.01, slippage=.0015,
        policy_step=policy, policy_symbols=market.symbols)
    assert account["trades"].trade_date.min() == market.calendar[21 + delay]
    assert policy.signals[0]["observation_date"] == market.calendar[20]
    assert policy.trace[0]["plan_nav"] == 1_000_000.
    assert policy.trace[delay]["plan_nav"] == 1_000_000.
    assert len(policy.signals) == 1


def test_replacement_plan_resets_delay_and_daily_prepare_still_runs(strict):
    market = SyntheticMarket(sessions=27)
    names = market.policies.load_models()["baseline"].build_plan(market.base, 1_000_000.)["names"]
    market.removed_code, market.removed_from = names[0], market.calendar[21]
    policy = strict.FrozenAmihudPolicy(market, execution_delay_sessions=2)
    account = strict.ACCOUNT.run_account(market.bars(), market.calendar[21:], [],
        initial_cash=1_000_000., asset_type="stock", max_adv=.01, slippage=.0015,
        policy_step=policy, policy_symbols=market.symbols)
    # 初始计划21日生成，22日按21日状态替代；重置后24日才首次执行。
    assert account["trades"].trade_date.min() == market.calendar[24]
    assert names[0] not in policy.trace[1]["names"]
    assert policy.trace[1]["first_execution_index"] == 24


@pytest.mark.parametrize("delay", [True, -1, 3, 1.5])
def test_delay_requires_registered_integer(strict, delay):
    with pytest.raises(ValueError):
        strict.FrozenAmihudPolicy(SyntheticMarket(sessions=22), execution_delay_sessions=delay)
