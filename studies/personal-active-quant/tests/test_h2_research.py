import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PATH = Path(__file__).resolve().parents[1] / "h2_research.py"


@pytest.fixture
def model():
    spec = importlib.util.spec_from_file_location("active_h2_research", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_bars(symbol, dates, prices):
    return pd.DataFrame({"symbol": symbol, "trade_date": dates, "open": prices,
                         "close": prices, "volume": 1000000.})


def test_total_return_uses_documented_split_and_dividend_without_trading_qfq(model):
    dates = pd.bdate_range("2020-01-01", periods=3)
    bars = make_bars("A", dates, [100., 49., 51.])
    actions = pd.DataFrame([{"symbol": "A", "ex_date": dates[1],
                             "cash_per_share": 2., "share_multiplier": 2.,
                             "source_ref": "verified-announcement"}])
    index = model.total_return_index(bars, actions)
    assert index.loc[dates[1], "A"] == pytest.approx(index.loc[dates[0], "A"])
    assert index.loc[dates[2], "A"] / index.loc[dates[1], "A"] == pytest.approx(51 / 49)
    assert bars["close"].tolist() == [100., 49., 51.]


def test_split_on_suspended_day_is_applied_when_next_quote_arrives(model):
    dates = pd.bdate_range("2020-01-01", periods=3)
    bars = make_bars("A", dates[[0, 2]], [10., 2.])
    actions = pd.DataFrame([{"symbol": "A", "ex_date": dates[1],
                             "cash_per_share": 0., "share_multiplier": 5.,
                             "source_ref": "split-1-to-5"}])
    index = model.total_return_index(bars, actions)
    assert index.iloc[1, 0] == pytest.approx(index.iloc[0, 0])


def test_unexplained_price_crash_is_preserved_and_missing_source_rejected(model):
    dates = pd.bdate_range("2020-01-01", periods=2)
    bars = make_bars("A", dates, [10., 2.])
    index = model.total_return_index(bars, pd.DataFrame())
    assert index.iloc[-1, 0] / index.iloc[0, 0] == pytest.approx(.2)
    bad = pd.DataFrame([{"symbol": "A", "ex_date": dates[1],
                         "cash_per_share": 0., "share_multiplier": 5., "source_ref": ""}])
    with pytest.raises(ValueError, match="source"):
        model.total_return_index(bars, bad)


def test_signal_and_risk_budget_do_not_read_future(model):
    dates = pd.bdate_range("2020-01-01", periods=100)
    x = np.arange(100)
    close = pd.DataFrame({"A": np.exp(.001 * x + .002 * np.sin(x)),
                          "B": np.exp(.0005 * x + .002 * np.cos(x)),
                          "C": np.exp(-.001 * x)}, index=dates)
    observation = dates[79]
    before = model.target_weights(close, observation, "trend_equal", pool=("A", "B", "C"))
    close.loc[dates[80]:] *= 20
    after = model.target_weights(close, observation, "trend_equal", pool=("A", "B", "C"))
    assert before == after
    assert set(before[0]) == {"A", "B"}
    assert sum(before[0].values()) <= .995 + 1e-12


def test_unlisted_and_insufficient_history_assets_cannot_enter_pool(model):
    dates = pd.bdate_range("2020-01-01", periods=90)
    close = pd.DataFrame({"A": np.linspace(1, 2, 90), "B": np.nan}, index=dates)
    close.loc[dates[-20]:, "B"] = np.linspace(1, 100, 20)
    weights, _ = model.target_weights(close, dates[-1], "equal_pool", pool=("A", "B"))
    assert set(weights) == {"A"}


def test_no_positive_trend_leaves_cash(model):
    dates = pd.bdate_range("2020-01-01", periods=90)
    close = pd.DataFrame({"A": np.linspace(2, 1, 90)}, index=dates)
    weights, diagnostics = model.target_weights(close, dates[-1], "trend_equal", pool=("A",))
    assert weights == {}
    assert diagnostics["selected"] == []


def test_epo_specific_nonpositive_fallback_does_not_swallow_other_errors(model, monkeypatch):
    dates = pd.bdate_range("2020-01-01", periods=90)
    close = pd.DataFrame({"A": np.exp(np.arange(90) * .001)}, index=dates)
    def fail_nonpositive(*args, **kwargs):
        raise ValueError("EPO produced no positive weights")
    monkeypatch.setattr(model.FROZEN_EPO, "epo_weights", fail_nonpositive)
    weights, diagnostics = model.target_weights(close, dates[-1], "trend_epo", pool=("A",))
    assert diagnostics["fallback_used"]
    assert weights
    def fail_data(*args, **kwargs):
        raise ValueError("EPO covariance contains non-positive variance")
    monkeypatch.setattr(model.FROZEN_EPO, "epo_weights", fail_data)
    with pytest.raises(ValueError, match="covariance"):
        model.target_weights(close, dates[-1], "trend_epo", pool=("A",))


def test_execution_plan_uses_previous_session_even_when_delayed(model):
    dates = pd.bdate_range("2020-01-01", periods=120)
    close = pd.DataFrame({"A": np.exp(np.arange(120) * .001)}, index=dates)
    plan = model.build_schedule(close, dates, "trend_equal", pool=("A",),
                                start=dates[80], end=dates[-1], delay_sessions=3)
    assert plan
    for row in plan:
        assert row["observation_date"] < row["scheduled_date"] < row["execution_date"]
        assert dates.get_loc(row["execution_date"]) - dates.get_loc(row["scheduled_date"]) == 3


def test_conservative_open_barrier_uses_documented_split_reference(model):
    dates = pd.bdate_range("2020-01-01", periods=2)
    bars = make_bars("A", dates, [10., 2.])
    actions = pd.DataFrame([{"symbol": "A", "ex_date": dates[1],
                             "cash_per_share": 0., "share_multiplier": 5.,
                             "source_ref": "split"}])
    checked = model.conservative_execution_bars(bars, actions)
    assert not bool(checked.iloc[-1]["sell_blocked"])
    raw_checked = model.conservative_execution_bars(bars, pd.DataFrame())
    assert bool(raw_checked.iloc[-1]["sell_blocked"])


def test_open_barrier_never_uses_same_day_or_future_daily_volume(model):
    dates = pd.bdate_range("2020-01-01", periods=4)
    bars = make_bars("A", dates, [10., 10., 10., 10.])
    altered = bars.copy()
    altered.loc[altered.trade_date >= dates[2], "volume"] = np.nan
    first = model.conservative_execution_bars(bars, pd.DataFrame())
    second = model.conservative_execution_bars(altered, pd.DataFrame())
    pd.testing.assert_frame_equal(first[["buy_blocked", "sell_blocked"]],
                                  second[["buy_blocked", "sell_blocked"]])
