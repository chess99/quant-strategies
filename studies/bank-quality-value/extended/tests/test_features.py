import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PATH = Path(__file__).parents[1] / "features.py"


def load():
    spec = importlib.util.spec_from_file_location("bank_extended_features", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bars(prices):
    return pd.DataFrame({"symbol": "A", "trade_date": pd.bdate_range("2020-01-01", periods=len(prices)),
                         "close": prices})


def test_total_return_cash_before_bonus_and_nonparticipating_rights():
    module = load()
    raw = bars([10., 5., 4.5, 4.95])
    actions = pd.DataFrame([
        dict(symbol="A", action_date=raw.trade_date.iloc[1], action_type="cash_dividend", cash_per_share=.2),
        dict(symbol="A", action_date=raw.trade_date.iloc[1], action_type="bonus", share_multiplier=2.),
        dict(symbol="A", action_date=raw.trade_date.iloc[2], action_type="rights_issue",
             rights_ratio=.2, subscription_price=2.)])
    result = module.total_return_panel(raw, actions)
    assert result.total_return_close.tolist() == pytest.approx([1., 1.02, .918, 1.0098])
    assert result.daily_total_return.tolist() == pytest.approx([0., .02, -.1, .1])


def test_suspension_carries_quote_in_new_share_units():
    module = load()
    raw = bars([10., np.nan, 5.5])
    actions = pd.DataFrame([dict(symbol="A", action_date=raw.trade_date.iloc[1],
                                 action_type="split", share_multiplier=2.)])
    result = module.total_return_panel(raw, actions)
    assert result.marked_raw_close.tolist() == [10., 5., 5.5]
    assert result.total_return_close.tolist() == pytest.approx([1., 1., 1.1])


def test_total_return_requires_raw_positive_prices_and_unique_dates():
    module = load()
    with pytest.raises(ValueError, match="positive"):
        module.total_return_panel(bars([10., -1.]), pd.DataFrame())
    raw = bars([10., 11.])
    raw.loc[1, "trade_date"] = raw.trade_date.iloc[0]
    with pytest.raises(ValueError, match="duplicate"):
        module.total_return_panel(raw, pd.DataFrame())


def test_price_features_are_causal_and_momentum_skips_last_month():
    module = load()
    raw = bars(np.linspace(10., 40., 320))
    index = module.total_return_panel(raw, pd.DataFrame())
    features = module.price_features(index)
    prefix = module.price_features(index.iloc[:280])
    pd.testing.assert_frame_equal(features.iloc[:280].reset_index(drop=True), prefix)
    current = features.iloc[-1]
    level = index.total_return_close
    assert current.mom252_21 == pytest.approx(level.iloc[-22]/level.iloc[-253]-1)
    assert current.mom126_21 == pytest.approx(level.iloc[-22]/level.iloc[-127]-1)
    assert current.sma200 == pytest.approx(level.iloc[-200:].mean())
    assert current.vol20 == pytest.approx(index.daily_total_return.iloc[-20:].std(ddof=1)*np.sqrt(252))
    assert features.sma200.iloc[:199].isna().all()


def test_future_company_action_does_not_rewrite_past_signal():
    module = load()
    raw = bars([10., 10.5, 11., 5.5])
    action = pd.DataFrame([dict(symbol="A", action_date=raw.trade_date.iloc[-1],
                                action_type="bonus", share_multiplier=2.)])
    full = module.total_return_panel(raw, action)
    prefix = module.total_return_panel(raw.iloc[:3], action)
    pd.testing.assert_frame_equal(full.iloc[:3].reset_index(drop=True), prefix)


def test_bank_metrics_use_same_report_period_and_visible_revision():
    module = load()
    special = pd.DataFrame({
        "symbol": ["A"]*5,
        "report_date": pd.to_datetime(["2022-06-30", "2023-06-30", "2023-06-30", "2023-12-31", "2024-06-30"]),
        "notice_date": pd.to_datetime(["2022-08-20", "2023-08-20", "2024-09-01", "2024-03-25", "2024-08-20"]),
        "npl_ratio": [1.5, 1.4, 9.9, 1.3, 1.2],
        "provision_coverage": [220., 240., 1., 250., 260.],
        "cet1_ratio": [9., 9.2, 1., 9.5, 9.8],
        "net_interest_margin": [2., 1.9, 9., 1.8, np.nan]})
    row = module.bank_metric_changes(special, "2024-08-30").iloc[0]
    assert row.npl_ratio == 1.2
    assert row.npl_ratio_delta_yoy == pytest.approx(-.2)
    assert row.provision_coverage_delta_yoy == 20
    assert row.cet1_ratio_delta_yoy == pytest.approx(.6)
    assert row.npl_ratio_prior_notice_date == pd.Timestamp("2023-08-20")
    assert row.net_interest_margin_report_date == pd.Timestamp("2023-12-31")
    assert pd.isna(row.net_interest_margin_delta_yoy)
    earlier = module.bank_metric_changes(special, "2024-08-19").iloc[0]
    assert earlier.npl_ratio == 1.3


def test_bank_metrics_stale_or_missing_prior_are_not_zero_filled():
    module = load()
    special = pd.DataFrame({"symbol": ["A"], "report_date": pd.to_datetime(["2020-12-31"]),
        "notice_date": pd.to_datetime(["2021-03-30"]), "npl_ratio": [1.5]})
    row = module.bank_metric_changes(special, "2021-04-01").iloc[0]
    assert pd.isna(row.npl_ratio_delta_yoy)
    assert pd.isna(row.cet1_ratio)
    assert module.bank_metric_changes(special, "2024-04-01").empty


def test_pb_percentile_only_uses_visible_three_year_history():
    module = load()
    valuation = pd.DataFrame({"symbol": ["A"]*5,
        "trade_date": pd.to_datetime(["2019-01-01", "2020-01-02", "2021-01-02", "2022-01-02", "2022-02-01"]),
        "pb": [.1, .5, 1., 1.5, 999.]})
    row = module.valuation_features(valuation, "2022-01-03", min_observations=3).iloc[0]
    assert row.pb == 1.5
    assert row.pb_history_count == 3
    assert row.pb_percentile_3y == pytest.approx(2.5/3)
    assert row.valuation_date == pd.Timestamp("2022-01-02")


def test_pb_residual_marks_relative_cheapness_without_future_fit():
    module = load()
    frame = pd.DataFrame({"symbol": list("ABCDEFGH"), "roe_mean_3y": [10.]*8,
                          "pb": [.5, 1., 1., 1., 1., 1., 1., 2.]})
    result = module.roe_pb_residual(frame)
    assert result.iloc[0] < 0 < result.iloc[-1]
    assert result.sum() == pytest.approx(0., abs=1e-12)
    assert module.roe_pb_residual(frame.iloc[:3]).isna().all()


def test_extra_bank_fields_preserve_percent_units_and_missing():
    module = load()
    result = module.normalize_bank_extra_rows("A", [{"REPORT_DATE":"2023-12-31",
        "NOTICE_DATE":"2024-03-20", "ZCFZL":93.5, "LOAN_PROVISION_RATIO":4.2,
        "NONPERLOAN":1.2}, {"REPORT_DATE":"2024-06-30", "NOTICE_DATE":"2024-08-20"}])
    assert result.equity_to_assets.iloc[0] == 6.5
    assert result.loan_provision_ratio.iloc[0] == 4.2
    assert pd.isna(result.equity_to_assets.iloc[1])
    assert result.npl_ratio.iloc[0] == 1.2
