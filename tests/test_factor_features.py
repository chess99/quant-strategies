"""因子信息时点与交易日窗口；不以实现镜像冒充投资有效性。"""

import numpy as np
import pandas as pd
import pytest

from quant_research.factors.features import compute_symbol_factors
from quant_research.factors.catalog import load_catalog


def data():
    dates = pd.bdate_range("2020-01-02", periods=280)
    bars = pd.DataFrame({
        "symbol": "SH600000", "trade_date": dates,
        "total_return_close": np.arange(280, dtype=float) + 100.,
        "amount": np.arange(280, dtype=float) + 1000.,
        "turnover": .01,
        "available_at": dates.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=16),
    })
    return dates, bars


def factor(name, operator, **parameters):
    return {"id": name, "version": "1", "status": "candidate",
            "implementation": {"operator": operator}, "parameters": parameters}


def financial_metadata(frame, fields):
    frame = frame.copy()
    for field in fields:
        frame[field + "__status"] = "ok"
        frame[field + "__available_at"] = frame.available_at
    return frame


def test_future_prices_and_fields_do_not_change_past_features():
    dates, bars = data()
    definitions = [factor("amount", "rolling_mean", field="amount", window=20),
                   factor("vol", "volatility", field="total_return_close", window=63),
                   factor("momentum", "cumulative_return", field="total_return_close",
                          window=252, skip=20)]
    before = compute_symbol_factors(bars, dates, definitions, observations=dates[255:260])
    changed = bars.copy()
    changed.loc[changed.trade_date.gt(dates[259]), ["amount", "total_return_close"]] *= 1000
    changed["future_return"] = np.random.default_rng(7).normal(size=len(changed))
    after = compute_symbol_factors(changed, dates, definitions, observations=dates[255:260])
    pd.testing.assert_frame_equal(before.values, after.values)
    pd.testing.assert_frame_equal(before.available_at, after.available_at)
    pd.testing.assert_frame_equal(before.status, after.status)


def test_calendar_missing_bar_is_not_silently_shortened_rolling_window():
    dates, bars = data()
    bars = bars.loc[~bars.trade_date.eq(dates[25])]
    out = compute_symbol_factors(bars, dates,
        [factor("amount", "rolling_mean", field="amount", window=20)],
        observations=[dates[30], dates[50]])
    assert out.status.loc[dates[30], "amount"] == "missing_input"
    assert pd.isna(out.values.loc[dates[30], "amount"])
    assert out.status.loc[dates[50], "amount"] == "ok"


def test_skip_momentum_does_not_include_recent_twenty_sessions():
    dates, bars = data()
    out = compute_symbol_factors(bars, dates,
        [factor("mom", "cumulative_return", field="total_return_close", window=252, skip=20)],
        observations=[dates[252]])
    assert out.values.loc[dates[252], "mom"] == pytest.approx((100 + 232) / 100 - 1)
    assert out.available_at.loc[dates[252], "mom"] == bars.available_at.iloc[232]
    changed = bars.copy()
    changed.loc[changed.trade_date.gt(dates[232]), "total_return_close"] = 1e8
    again = compute_symbol_factors(changed, dates,
        [factor("mom", "cumulative_return", field="total_return_close", window=252, skip=20)],
        observations=[dates[252]])
    pd.testing.assert_frame_equal(out.values, again.values)


def test_late_quote_version_blocks_a_window_even_if_its_numbers_exist():
    dates, bars = data()
    bars.loc[25, "available_at"] = pd.Timestamp(dates[40], tz="Asia/Shanghai")
    out = compute_symbol_factors(bars, dates,
        [factor("amount", "rolling_mean", field="amount", window=20)],
        observations=[dates[30], dates[41], dates[50]])
    assert out.status.loc[dates[30], "amount"] == "not_available"
    assert pd.isna(out.values.loc[dates[30], "amount"])
    assert out.status.loc[dates[41], "amount"] == "ok"
    assert out.status.loc[dates[50], "amount"] == "ok"


def test_financial_snapshot_needs_observation_match_and_visible_components():
    dates, bars = data()
    financial = pd.DataFrame({
        "symbol": "SH600000", "observation_date": dates[20:23],
        "parent_profit_ttm": [10., 11., 12.], "total_market_cap": [100., 100., 0.],
        "available_at": [pd.Timestamp(dates[20], tz="Asia/Shanghai") + pd.Timedelta(hours=16),
                         pd.Timestamp(dates[22], tz="Asia/Shanghai") + pd.Timedelta(hours=12),
                         pd.Timestamp(dates[22], tz="Asia/Shanghai") + pd.Timedelta(hours=16)],
    })
    spec = factor("ep", "ratio", numerator="parent_profit_ttm", denominator="total_market_cap")
    financial = financial_metadata(financial, ["parent_profit_ttm", "total_market_cap"])
    out = compute_symbol_factors(bars, dates, [spec], observations=dates[20:24], financial=financial)
    assert out.values.loc[dates[20], "ep"] == .1
    assert out.status.loc[dates[21], "ep"] == "not_available"
    assert out.status.loc[dates[22], "ep"] == "missing_input"
    assert out.status.loc[dates[23], "ep"] == "missing_input"
    assert pd.isna(out.values.loc[dates[23], "ep"])  # 不拿别日快照填入当前截面。


def test_raw_return_operators_and_nonpositive_input_rules():
    dates, bars = data()
    bars["turnover"] = 0.
    out = compute_symbol_factors(bars, dates, [
        factor("amount", "rolling_mean", field="amount", window=20),
        factor("cv", "rolling_cv", field="turnover", window=20),
        factor("amihud", "amihud", window=20, return_field="total_return_close", amount_field="amount"),
        factor("vol", "volatility", field="total_return_close", window=20),
    ], observations=[dates[30]])
    assert out.values.loc[dates[30], "amount"] == pytest.approx(bars.amount.iloc[11:31].mean())
    assert out.status.loc[dates[30], "cv"] == "missing_input"
    returns = bars.total_return_close.pct_change(fill_method=None)
    assert out.values.loc[dates[30], "amihud"] == pytest.approx(
        (returns.abs() / bars.amount).iloc[11:31].mean())
    assert out.values.loc[dates[30], "vol"] == pytest.approx(
        returns.iloc[11:31].std(ddof=1) * np.sqrt(250))


def test_reject_duplicate_inputs_or_multiple_symbols_and_unknown_operator():
    dates, bars = data()
    spec = factor("amount", "rolling_mean", field="amount", window=20)
    with pytest.raises(ValueError, match="duplicate"):
        compute_symbol_factors(pd.concat([bars, bars.iloc[[0]]]), dates, [spec])
    changed = bars.copy()
    changed.loc[0, "symbol"] = "SH600001"
    with pytest.raises(ValueError, match="one symbol"):
        compute_symbol_factors(changed, dates, [spec])
    with pytest.raises(ValueError, match="operator"):
        compute_symbol_factors(bars, dates, [factor("bad", "future_return")])


def test_earliest_history_and_missing_availability_remain_explicit():
    dates, bars = data()
    bars.loc[28, "available_at"] = pd.NaT
    out = compute_symbol_factors(bars, dates,
        [factor("amount", "rolling_mean", field="amount", window=20)],
        observations=[dates[5], dates[30]])
    assert out.status.loc[dates[5], "amount"] == "insufficient_history"
    assert out.status.loc[dates[30], "amount"] == "not_available"


def test_registered_initial_batch_connects_to_computation_without_reading_labels():
    dates, bars = data()
    financial = pd.DataFrame({
        "symbol": ["SH600000"], "observation_date": [dates[270]],
        "parent_profit_ttm": [10.], "net_income_ttm": [12.],
        "revenue_ttm": [100.], "operating_profit_ttm": [15.],
        "gross_profit_ttm": [30.], "total_market_cap": [200.],
        "available_at": [pd.Timestamp(dates[270], tz="Asia/Shanghai") + pd.Timedelta(hours=16)],
    })
    definitions = load_catalog().for_batch("initial-daily-income")
    financial = financial_metadata(financial, ["parent_profit_ttm", "net_income_ttm", "revenue_ttm",
        "operating_profit_ttm", "gross_profit_ttm", "total_market_cap"])
    out = compute_symbol_factors(bars, dates, definitions, observations=[dates[270]],
                                 financial=financial)
    assert len(definitions) == 16
    assert list(out.values) == [item.id for item in definitions]
    assert out.status.iloc[0].eq("ok").all()
    assert out.values.loc[dates[270], "earnings_yield_ttm"] == .05
    assert out.values.loc[dates[270], "net_margin_ttm"] == .12
    long = out.to_long_frame()
    assert len(long) == 16 and long.symbol.eq("SH600000").all()
    assert long.decision_at.eq(pd.Timestamp(dates[270], tz="Asia/Shanghai")
                               + pd.Timedelta(days=1)).all()


def test_predictive_outcome_column_cannot_be_selected_as_feature_input():
    dates, bars = data()
    bars["future_return"] = 1.
    with pytest.raises(ValueError, match="input contract"):
        compute_symbol_factors(bars, dates,
            [factor("leak", "rolling_mean", field="future_return", window=20)])


def test_daily_quote_timestamps_cannot_pretend_close_information_was_known_at_midnight():
    dates, bars = data()
    bars.loc[25, "available_at"] = pd.Timestamp(dates[25], tz="Asia/Shanghai")
    with pytest.raises(ValueError, match="close"):
        compute_symbol_factors(bars, dates,
            [factor("amount", "rolling_mean", field="amount", window=20)])


def test_integer_yyyymmdd_availability_cannot_be_interpreted_as_1970_nanoseconds():
    dates, bars = data()
    bars["available_at"] = [20200102] * len(bars)
    with pytest.raises(ValueError, match="timestamp"):
        compute_symbol_factors(bars, dates,
            [factor("amount", "rolling_mean", field="amount", window=20)])


def test_financial_field_availability_does_not_make_late_cap_block_profit_margin():
    dates, bars = data()
    observed = dates[25]
    known = pd.Timestamp(observed, tz="Asia/Shanghai") + pd.Timedelta(hours=16)
    late = known + pd.Timedelta(days=2)
    financial = pd.DataFrame({
        "symbol": ["SH600000"], "observation_date": [observed],
        "parent_profit_ttm": [10.], "revenue_ttm": [100.],
        "operating_profit_ttm": [20.], "total_market_cap": [np.nan],
        "available_at": [late],
    })
    for field in ["parent_profit_ttm", "revenue_ttm", "operating_profit_ttm", "total_market_cap"]:
        financial[field + "__status"] = "not_available" if field == "total_market_cap" else "ok"
        financial[field + "__available_at"] = late if field == "total_market_cap" else known
    out = compute_symbol_factors(bars, dates, [
        factor("ep", "ratio", numerator="parent_profit_ttm", denominator="total_market_cap"),
        factor("margin", "ratio", numerator="operating_profit_ttm", denominator="revenue_ttm"),
    ], observations=[observed], financial=financial)
    assert out.status.loc[observed, "ep"] == "not_available"
    assert out.status.loc[observed, "margin"] == "ok"
    assert out.values.loc[observed, "margin"] == .2
    assert out.available_at.loc[observed, "margin"] == known


def test_financial_conflict_status_cannot_be_ignored_when_numeric_value_is_present():
    dates, bars = data()
    known = pd.Timestamp(dates[25], tz="Asia/Shanghai") + pd.Timedelta(hours=16)
    financial = pd.DataFrame({
        "symbol": ["SH600000"], "observation_date": [dates[25]],
        "parent_profit_ttm": [10.], "total_market_cap": [100.], "available_at": [known],
        "parent_profit_ttm__status": ["conflicting_versions"],
        "parent_profit_ttm__available_at": [known],
        "total_market_cap__status": ["ok"], "total_market_cap__available_at": [known],
    })
    out = compute_symbol_factors(bars, dates,
        [factor("ep", "ratio", numerator="parent_profit_ttm", denominator="total_market_cap")],
        observations=[dates[25]], financial=financial)
    assert pd.isna(out.values.iloc[0, 0])
    assert "conflicting_versions" in out.status.iloc[0, 0]


def test_row_level_financial_summary_cannot_substitute_component_timestamps():
    dates, bars = data()
    known = pd.Timestamp(dates[25], tz="Asia/Shanghai") + pd.Timedelta(hours=16)
    financial = pd.DataFrame({
        "symbol": ["SH600000"], "observation_date": [dates[25]],
        "parent_profit_ttm": [10.], "total_market_cap": [100.], "available_at": [known],
    })
    out = compute_symbol_factors(bars, dates,
        [factor("ep", "ratio", numerator="parent_profit_ttm", denominator="total_market_cap")],
        observations=[dates[25]], financial=financial)
    assert pd.isna(out.values.iloc[0, 0])
    assert out.status.iloc[0, 0] == "missing_financial_metadata"


def test_microsecond_input_availability_preserves_calendar_time_and_late_gate():
    dates, bars = data()
    bars["available_at"] = bars.available_at.dt.as_unit("us")
    definition = factor("amount", "rolling_mean", field="amount", window=20)
    observed = dates[30]
    out = compute_symbol_factors(bars, dates, [definition], observations=[observed])
    expected = pd.Timestamp(observed, tz="Asia/Shanghai") + pd.Timedelta(hours=16)
    assert out.available_at.iloc[0, 0] == expected
    bars.loc[30, "available_at"] = expected + pd.Timedelta(days=2)
    late = compute_symbol_factors(bars, dates, [definition], observations=[observed])
    assert late.status.iloc[0, 0] == "not_available"


def test_microsecond_financial_components_do_not_become_1970_available_dates():
    dates, bars = data()
    observed = dates[30]
    expected = pd.Timestamp(observed, tz="Asia/Shanghai") + pd.Timedelta(hours=16)
    financial = pd.DataFrame(dict(symbol=["SH600000"], observation_date=[observed],
        parent_profit_ttm=[10.], total_market_cap=[100.],
        parent_profit_ttm__status=["ok"], total_market_cap__status=["ok"]))
    for name in ("parent_profit_ttm", "total_market_cap"):
        financial[name + "__available_at"] = pd.Series([expected]).dt.as_unit("us")
    result = compute_symbol_factors(bars, dates,
        [factor("ep", "ratio", numerator="parent_profit_ttm", denominator="total_market_cap")],
        observations=[observed], financial=financial)
    assert result.available_at.iloc[0, 0] == expected
