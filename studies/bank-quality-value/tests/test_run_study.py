import importlib.util
import sys
from pathlib import Path

import pandas as pd


def load():
    path = Path(__file__).parents[1]
    sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location("bank_study", path / "run_study.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_quality_missing_data_fail_and_low_roe_not_rescued_by_cheapness():
    m = load()
    frame = pd.DataFrame({"symbol": ["a", "b", "c", "d"],
        "roe_mean_3y": [10., 9., 12., 7.], "roe_min_3y": [8., 5., 9., 7.],
        "annual_count": [3, 3, 2, 3], "latest_profit_growth": [0., .1, .1, .1],
        "pb": [.8, .2, .3, .2], "dividend_yield": [.04, .1, .1, .1],
        "market_cap": [4., 3., 2., 1.]})
    assert m.score_candidates(frame).query("quality").symbol.tolist() == ["a"]


def test_rank_buffer_keeps_incumbent_without_looking_at_future():
    m = load()
    frame = pd.DataFrame({"symbol": ["a", "b", "c", "d", "e"],
                          "score": [5., 4., 3., 2., 1.]})
    assert m.buffered_selection(frame, {"c", "e"}, count=2) == ["a", "c"]
    assert m.buffered_selection(frame, {"e"}, count=2) == ["a", "b"]


def test_trailing_dividend_adjusts_past_cash_for_later_bonus():
    m = load()
    actions = pd.DataFrame([
        dict(symbol="a", action_date="2020-05-01", action_type="cash_dividend", cash_per_share=1.),
        dict(symbol="a", action_date="2020-08-01", action_type="bonus", share_multiplier=2.),
        dict(symbol="a", action_date="2021-01-01", action_type="cash_dividend", cash_per_share=9.)])
    assert m.trailing_dividends(actions, "a", pd.Timestamp("2020-12-31")) == .5


def test_quarter_schedule_has_initial_next_day_and_uses_trading_calendar():
    m = load()
    dates = pd.bdate_range("2020-03-30", "2020-04-03")
    assert m.rebalance_indices(dates, "quarterly") == {1, 2}


def test_bank_specific_filter_requires_all_three_ratios():
    m = load()
    frame = pd.DataFrame({"symbol":["a","b","c","d"],
        "roe_mean_3y":[10.]*4,"roe_min_3y":[8.]*4,"annual_count":[3]*4,
        "latest_profit_growth":[0.]*4,"pb":[.6]*4,"dividend_yield":[.05]*4,
        "npl_ratio":[1.,2.1,1.,1.],"provision_coverage":[250.,250.,199.,250.],
        "cet1_ratio":[9.,9.,9.,float("nan")]})
    assert m.score_candidates(frame).query("bank_quality").symbol.tolist() == ["a"]
