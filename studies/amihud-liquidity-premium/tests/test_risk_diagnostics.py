"""旧价暴露与单时点折价：不生成收益曲线、不把折价当清算现金。"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


spec = importlib.util.spec_from_file_location("amihud_risk_diagnostic_tests", Path(__file__).resolve().parents[1] / "risk_diagnostics.py")
RISK = importlib.util.module_from_spec(spec); spec.loader.exec_module(RISK)


def sample():
    dates = pd.bdate_range("2024-01-02", periods=5)
    equity = pd.DataFrame(dict(trade_date=dates, total_value=[100., 100., 200., 200., 100.],
        cash_ratio=[.5, .5, .5, .5, .5], daily_return=[0., 0., 1., 0., -.5]))
    holdings = pd.DataFrame([
        dict(trade_date=dates[0], symbol="SH600001", market_value=20., stale_quote=True),
        dict(trade_date=dates[1], symbol="SH600001", market_value=20., stale_quote=True),
        dict(trade_date=dates[2], symbol="SH600001", market_value=10., stale_quote=False),
        dict(trade_date=dates[2], symbol="SH600002", market_value=60., stale_quote=True),
        dict(trade_date=dates[3], symbol="SH600002", market_value=60., stale_quote=True),
        dict(trade_date=dates[4], symbol="SH600002", market_value=40., stale_quote=True)])
    return equity, holdings


def test_snapshot_haircuts_use_marked_stale_value_and_keep_fraction_vs_amount_dates_separate():
    equity, holdings = sample(); before_e, before_h = equity.copy(deep=True), holdings.copy(deep=True)
    daily, summary, runs, pressure = RISK.diagnose_case("case", equity, holdings)
    np.testing.assert_allclose(daily.stale_quote_nav_weight, [.2, .2, .3, .3, .4])
    assert summary["maximum_stale_quote_nav_weight"] == .4
    assert summary["maximum_consecutive_any_stale_sessions"] == 5
    assert summary["maximum_consecutive_stale_position_sessions"] == 3
    assert summary["longest_stale_symbol"] == "SH600002"
    fraction = pressure.query("haircut == .5 and criterion == 'maximum_nav_fraction'").iloc[0]
    amount = pressure.query("haircut == .5 and criterion == 'maximum_cny_loss'").iloc[0]
    assert fraction.nav_loss_fraction == .2 and fraction.nav_loss_cny == 20.
    assert fraction.trade_date == equity.trade_date.iloc[4]
    assert amount.nav_loss_cny == 30. and amount.nav_loss_fraction == .15
    assert amount.trade_date == equity.trade_date.iloc[2]
    assert amount.marked_nav_cny == 200. and amount.snapshot_stressed_nav_cny == 170.
    assert not {"daily_return", "stressed_daily_return"}.intersection(pressure)
    pd.testing.assert_frame_equal(equity, before_e); pd.testing.assert_frame_equal(holdings, before_h)


def test_cash_days_and_quoted_days_reset_contiguous_position_staleness():
    equity, holdings = sample(); holdings = holdings[holdings.trade_date.ne(equity.trade_date.iloc[2])]
    daily, summary, _, _ = RISK.diagnose_case("case", equity, holdings)
    assert daily.stale_quote_nav_weight.iloc[2] == 0.
    assert summary["maximum_consecutive_any_stale_sessions"] == 2
    assert summary["maximum_consecutive_stale_position_sessions"] == 2


def test_no_stale_positions_gives_zero_snapshot_loss_without_invented_sale():
    equity, holdings = sample(); holdings["stale_quote"] = False
    _, summary, _, pressure = RISK.diagnose_case("case", equity, holdings)
    assert summary["maximum_stale_quote_nav_weight"] == 0.
    assert summary["maximum_consecutive_stale_position_sessions"] == 0
    assert pressure.nav_loss_cny.eq(0.).all() and pressure.nav_loss_fraction.eq(0.).all()
    assert "cash" not in pressure


@pytest.mark.parametrize("problem", ["unknown-stale-flag", "negative-value", "duplicate-position", "nonpositive-nav"])
def test_unknown_or_conflicting_risk_input_is_not_filled_as_zero(problem):
    equity, holdings = sample()
    if problem == "unknown-stale-flag":
        holdings["stale_quote"] = holdings.stale_quote.astype(object)
        holdings.loc[0, "stale_quote"] = None
    if problem == "negative-value": holdings.loc[0, "market_value"] = -1.
    if problem == "duplicate-position": holdings = pd.concat([holdings, holdings.iloc[:1]])
    if problem == "nonpositive-nav": equity.loc[0, "total_value"] = 0.
    with pytest.raises(ValueError): RISK.diagnose_case("case", equity, holdings)
