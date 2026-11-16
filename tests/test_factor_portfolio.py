"""持仓映射只用事前输入；不读取真实收益、标签或账户回测。"""

import copy

import numpy as np
import pandas as pd
import pytest

from quant_research.factors.portfolio import build_target, estimate_risk, fixed_weight_target, select_names


DATES = pd.bdate_range("2020-01-02", periods=100)
OBSERVED = DATES[80]


def inputs(count=90):
    symbols = ["S" + str(number).zfill(3) for number in range(count)]
    scores = pd.DataFrame(dict(symbol=symbols, forecast_date=OBSERVED,
        score=np.arange(count, 0, -1, dtype=float), feature_eligible=True, prediction_status="ok"))
    context = pd.DataFrame(dict(symbol=symbols, forecast_date=OBSERVED,
        industry=["industry" + str(number % 10) for number in range(count)],
        buy_allowed=True, is_st=False))
    rng = np.random.default_rng(812)
    returns = pd.DataFrame(rng.normal(0, .01, (len(DATES), count)), index=DATES, columns=symbols)
    return scores, context, returns


def build(*, count=90, positions=None, change=None):
    scores, context, returns = inputs(count)
    if change:
        change(scores, context, returns)
    return build_target(scores, context, positions or {}, returns, DATES, observation_date=OBSERVED)


def test_fifty_seats_two_percent_base_one_percent_cash_and_next_session_execution():
    target = build()
    selected = target.selection.loc[target.selection.selected]
    assert len(selected) == 50
    assert target.execution_date == DATES[81]
    assert set(selected.symbol) == {"S" + str(number).zfill(3) for number in range(50)}
    assert all(weight == pytest.approx(.0198) for weight in target.weights.values())
    assert sum(target.weights.values()) == pytest.approx(.99)
    assert target.target_cash_weight == pytest.approx(.01)


def test_buffer_uses_actual_positive_positions_in_top75_not_a_previous_target():
    positions = {"S074": dict(shares=100, available=0), "S075": dict(shares=100), "S090": dict(shares=100)}
    before = copy.deepcopy(positions)
    target = build(positions=positions)
    selected = target.selection.set_index("symbol")
    assert selected.loc["S074", "selected"] and selected.loc["S074", "selection_reason"] == "buffer"
    assert not selected.loc["S075", "selected"] and target.weights["S075"] == 0.
    assert target.weights["S090"] == 0.
    assert positions == before
    with pytest.raises(ValueError, match="shares"):
        build(positions={"S074": .02})


def test_rank_order_is_frozen_before_st_qualification_gates_and_missing_information_never_recovers():
    def change(scores, context, returns):
        context.loc[0:24, "is_st"] = True
        context.loc[25, "buy_allowed"] = False
        context.loc[26, "industry"] = None
        scores.loc[27, "score"] = np.nan
        scores.loc[28, "feature_eligible"] = False
    target = build(positions={"S075": dict(shares=100)}, change=change)
    rows = target.selection.set_index("symbol")
    assert rows.loc["S075", "rank"] == 75  # 缺score的S027不在原始有分数的序列。
    assert rows.loc["S075", "selected"]
    assert all(not rows.loc["S"+str(number).zfill(3), "selected"] for number in range(29))
    assert not any(target.weights.get("S"+str(number).zfill(3), 0) > 0 for number in range(29))


def test_industry_cap_is_twelve_names_and_insufficient_candidates_are_not_renormalized():
    def change(scores, context, returns):
        context["industry"] = "one-industry"
    target = build(change=change)
    assert target.selection.selected.sum() == 12
    assert sum(target.weights.values()) == pytest.approx(12*.02*.99)
    assert target.target_cash_weight == pytest.approx(1-12*.02*.99)


def test_retained_sector_overflow_is_resolved_by_score_then_symbol_before_fill():
    def change(scores, context, returns):
        context.loc[:19, "industry"] = "overweight"
        scores.loc[:19, "score"] = 100.
    positions = {"S"+str(number).zfill(3): dict(shares=100) for number in range(20)}
    target = build(positions=positions, change=change)
    retained = target.selection.loc[target.selection.selection_reason.eq("buffer"), "symbol"].tolist()
    assert retained == ["S"+str(number).zfill(3) for number in range(12)]
    assert sum(target.weights.get("S"+str(number).zfill(3), 0) > 0 for number in range(20)) == 12


def test_unknown_or_text_qualification_and_missing_industry_cannot_retain_actual_positions():
    def change(scores, context, returns):
        context["buy_allowed"] = context.buy_allowed.astype(object)
        context.loc[0, "buy_allowed"] = None
        context.loc[1, "buy_allowed"] = "true"
        context.loc[2, "industry"] = "UNKNOWN"
        scores.loc[3, "prediction_status"] = "incomplete_features"
    positions = {"S"+str(number).zfill(3): dict(shares=100) for number in range(4)}
    target = build(positions=positions, change=change)
    assert all(target.weights[symbol] == 0 for symbol in positions)
    assert not target.selection.loc[target.selection.symbol.isin(positions), "selected"].any()


def test_score_symbol_ties_are_deterministic_independent_of_input_or_position_dictionary_order():
    scores, context, returns = inputs()
    scores["score"] = 1.
    positions = {symbol: dict(shares=100) for symbol in scores.symbol.iloc[25:80]}
    first = build_target(scores, context, positions, returns, DATES, observation_date=OBSERVED)
    second = build_target(scores.sample(frac=1, random_state=13), context.sample(frac=1, random_state=14),
        dict(reversed(list(positions.items()))), returns, DATES, observation_date=OBSERVED)
    assert first.weights == second.weights
    pd.testing.assert_frame_equal(first.selection, second.selection)


def test_risk_covariance_uses_sample_ddof1_twenty_percent_diagonal_and_250_days():
    _, _, returns = inputs(2)
    result = estimate_risk(returns, DATES, ["S000", "S001"], observation_date=OBSERVED)
    window = returns.loc[DATES[18:81], ["S000", "S001"]]
    cov = np.cov(window.to_numpy(), rowvar=False, ddof=1)
    shrunk = .8*cov+.2*np.diag(np.diag(cov))
    expected = np.sqrt(250*np.array([.02, .02]) @ shrunk @ np.array([.02, .02]))
    assert result["estimated_volatility"] == pytest.approx(expected)
    assert result["common_valid_days"] == 63
    assert result["window_start"] == DATES[18]


@pytest.mark.parametrize("names", [["S000", "S001"], ["S001", "S000"]])
def test_explicit_seventy_thirty_base_covariance_is_weighted_by_symbol_not_mapping_order(names):
    _, _, returns = inputs(2)
    weights = {"S000": .7, "S001": .3}
    risk = estimate_risk(returns, DATES, names, observation_date=OBSERVED, base_weights=weights)
    sample = returns.loc[DATES[18:81], names]
    covariance = np.cov(sample.to_numpy(), rowvar=False, ddof=1)
    covariance = .8*covariance+.2*np.diag(np.diag(covariance))
    vector = np.array([weights[symbol] for symbol in names])
    expected = np.sqrt(250*vector @ covariance @ vector)
    assert risk["estimated_volatility"] == pytest.approx(expected)
    assert risk["base_weights"] == weights
    assert risk["selected_base_gross"] == 1.


def test_default_stock_risk_is_numerically_unchanged_with_explicit_two_percent_mapping():
    _, _, returns = inputs(5)
    names = list(returns)
    default = estimate_risk(returns, DATES, names, observation_date=OBSERVED)
    explicit = estimate_risk(returns, DATES, names, observation_date=OBSERVED,
        base_weights={symbol: .02 for symbol in names})
    for key in ("estimated_volatility", "allocation_multiplier", "selected_base_gross", "common_valid_days"):
        assert default[key] == explicit[key]
    assert default["base_weights"] == explicit["base_weights"]


@pytest.mark.parametrize("weights", [
    {"S000": .7}, {"S000": .7, "S001": .3, "S002": 0.},
    {"S000": -.1, "S001": .3}, {"S000": np.inf, "S001": .3},
    {"S000": np.nan, "S001": .3}, {"S000": .8, "S001": .3},
])
def test_explicit_risk_base_requires_exact_symbols_finite_nonnegative_and_no_leverage(weights):
    _, _, returns = inputs(2)
    with pytest.raises(ValueError):
        estimate_risk(returns, DATES, ["S000", "S001"], observation_date=OBSERVED, base_weights=weights)


def test_fixed_weight_reference_reuses_risk_and_does_not_apply_stock_seat_weights():
    _, _, returns = inputs(2)
    returns *= 3
    base = {"S000": .7, "S001": .3}
    target = fixed_weight_target(base, {"OLD": dict(shares=100)}, returns, DATES, observation_date=OBSERVED)
    allocation = target.risk["allocation_multiplier"]
    assert 0 < allocation < .99
    assert allocation*target.risk["estimated_volatility"] == pytest.approx(.12)
    assert target.weights == {"S000": .7*allocation, "S001": .3*allocation, "OLD": 0.}
    assert target.target_cash_weight == pytest.approx(1-allocation)
    assert target.execution_date == DATES[81]


def test_fixed_weight_reference_missing_return_column_targets_cash_and_old_holding_zero():
    _, _, returns = inputs(2)
    target = fixed_weight_target({"S000": .7, "S001": .3}, {"OLD": dict(shares=100)},
        returns.drop(columns="S001"), DATES, observation_date=OBSERVED)
    assert target.risk["status"] == "insufficient-history"
    assert target.risk["missing_symbols"] == ["S001"]
    assert target.weights == {"S000": 0., "S001": 0., "OLD": 0.}
    assert target.target_cash_weight == 1. and target.audit["cash_is_target_only"]


def test_high_volatility_scales_below_99pct_without_leverage_or_second_cash_deduction():
    def change(scores, context, returns):
        returns.loc[:, :] *= 100
    target = build(count=5, change=change)
    allocation = target.risk["allocation_multiplier"]
    assert 0 < allocation < .99
    assert allocation*target.risk["estimated_volatility"] == pytest.approx(.12)
    assert sum(target.weights.values()) == pytest.approx(5*.02*allocation)


def test_sixty_joint_finite_days_required_without_pairwise_covariance_or_fill():
    def enough(scores, context, returns):
        returns.loc[DATES[18:21], "S000"] = np.nan
    target = build(count=5, change=enough)
    assert target.risk["common_valid_days"] == 60 and sum(target.weights.values()) > 0

    def insufficient(scores, context, returns):
        returns.loc[DATES[18:20], "S000"] = np.nan
        returns.loc[DATES[20:22], "S001"] = np.nan
    target = build(count=5, positions={"OLD": dict(shares=100, available=0)}, change=insufficient)
    assert target.risk["status"] == "insufficient-history"
    assert target.risk["common_valid_days"] == 59
    assert all(weight == 0 for weight in target.weights.values())
    assert target.target_cash_weight == 1. and target.weights["OLD"] == 0.
    assert target.audit["cash_is_target_only"]


def test_true_zero_volatility_is_distinct_from_missing_history():
    def change(scores, context, returns):
        returns.loc[:, :] = 0.
    target = build(count=5, change=change)
    assert target.risk["status"] == "constant-vol"
    assert target.risk["allocation_multiplier"] == .99
    assert sum(target.weights.values()) == pytest.approx(5*.02*.99)


def test_default_flags_preserve_targets_and_no_buffer_removes_actual_position_priority():
    scores, context, returns = inputs()
    positions = {"S074": dict(shares=100)}
    default = build_target(scores, context, positions, returns, DATES, observation_date=OBSERVED)
    explicit = build_target(scores, context, positions, returns, DATES, observation_date=OBSERVED,
        use_buffer=True, use_risk_overlay=True)
    assert default.weights == explicit.weights and default.risk == explicit.risk
    assert default.audit == explicit.audit
    pd.testing.assert_frame_equal(default.selection, explicit.selection)
    no_buffer = build_target(scores, context, positions, returns, DATES, observation_date=OBSERVED,
        use_buffer=False)
    assert default.weights["S074"] > 0 and no_buffer.weights["S074"] == 0
    assert no_buffer.weights["S049"] > 0
    assert not no_buffer.selection.selection_reason.eq("buffer").any()


def test_no_risk_ablation_preserves_cohort_and_reports_insufficiency_without_forcing_cash():
    scores, context, returns = inputs()
    returns.loc[:, :] = np.nan
    default = build_target(scores, context, {}, returns, DATES, observation_date=OBSERVED)
    no_risk = build_target(scores, context, {}, returns, DATES, observation_date=OBSERVED,
        use_risk_overlay=False)
    pd.testing.assert_frame_equal(default.selection, no_risk.selection)
    assert default.risk["status"] == no_risk.risk["status"] == "insufficient-history"
    assert default.risk["allocation_multiplier"] == 0 and no_risk.risk["allocation_multiplier"] == .99
    assert sum(no_risk.weights.values()) == pytest.approx(.99)
    assert not no_risk.audit["use_risk_overlay"]


def test_future_rows_scores_context_and_returns_do_not_change_observation_target():
    scores, context, returns = inputs()
    before = build_target(scores, context, {}, returns, DATES, observation_date=OBSERVED)
    future_scores = scores.assign(forecast_date=DATES[90], score=999999.)
    future_context = context.assign(forecast_date=DATES[90], buy_allowed=False, industry="future")
    scores = pd.concat([scores, future_scores], ignore_index=True)
    context = pd.concat([context, future_context], ignore_index=True)
    returns.loc[returns.index > OBSERVED, :] = 1e9
    after = build_target(scores, context, {}, returns, DATES, observation_date=OBSERVED)
    assert before.weights == after.weights and before.risk == after.risk
    pd.testing.assert_frame_equal(before.selection, after.selection)


def test_missing_risk_columns_keep_target_cash_and_unscored_holdings_get_explicit_zero():
    scores, context, returns = inputs()
    target = build_target(scores, context, {"UNSCORED": dict(shares=100)}, returns.drop(columns="S000"),
        DATES, observation_date=OBSERVED)
    assert target.risk["status"] == "insufficient-history"
    assert target.risk["missing_symbols"] == ["S000"]
    assert target.weights["UNSCORED"] == 0 and sum(target.weights.values()) == 0.


def test_pure_mapping_rejects_label_join_duplicates_and_invented_execution_day():
    scores, context, returns = inputs()
    with pytest.raises(ValueError, match="label"):
        select_names(scores.assign(gross_return=0.), context, {}, observation_date=OBSERVED)
    with pytest.raises(ValueError, match="duplicate"):
        select_names(pd.concat([scores, scores.iloc[[0]]]), context, {}, observation_date=OBSERVED)
    with pytest.raises(ValueError, match="next"):
        build_target(scores.assign(forecast_date=DATES[-1]), context.assign(forecast_date=DATES[-1]),
            {}, returns, DATES, observation_date=DATES[-1])
    with pytest.raises(ValueError, match="duplicate"):
        estimate_risk(pd.concat([returns, returns.iloc[[-1]]]), DATES, ["S000"], observation_date=OBSERVED)
