from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from screen import build_portfolios, date_returns, mark_followers, screen_gates


def test_leader_rounding_and_minimum_industry_size():
    rows = [
        dict(symbol=f"{industry}{i:02}", industry=industry, total_market_cap=i + 1,
             return_20=i / 100, forecast_date=pd.Timestamp("2020-03-02"))
        for industry, size in (("A", 11), ("B", 9)) for i in range(size)
    ]
    leaders, followers = mark_followers(pd.DataFrame(rows))
    assert set(leaders.symbol) == {"A08", "A09", "A10"}
    assert set(followers.symbol) == {f"A{i:02}" for i in range(8)}
    assert np.isclose(followers.set_index("symbol").loc["A01", "signal"], 0.08)


def test_fixed_selection_keeps_missing_primary_labels_without_replacement():
    followers = pd.DataFrame({
        "symbol": list("abcdefghijk"), "return_20": range(11),
        "leader_return": [1.0] * 11, "signal": [1.0] * 11,
    })
    portfolios = build_portfolios(followers)
    assert list(portfolios.groupby("quintile").size()) == [3, 2, 2, 2, 2]
    assert portfolios.loc[portfolios.selected, "symbol"].tolist() == list("adfhj")
    assert np.isclose(portfolios.signal_weight.sum(), 1)
    assert np.isclose(portfolios.control_weight.sum(), 1)
    portfolios["gross_return"] = portfolios["return_20"] / 100
    portfolios.loc[portfolios.symbol.eq("a"), "gross_return"] = np.nan
    periods = date_returns(portfolios)
    assert periods["selected_paired"] == 4
    assert periods["control_paired"] == 10
    assert np.isnan(periods["spread"])
    assert np.isfinite(periods["spread_zero_missing"])


def test_gates_remove_best_calendar_year():
    periods = pd.DataFrame({
        "forecast_date": pd.to_datetime([f"{year}-01-{day:02}" for year in range(2018, 2023)
                                         for day in range(1, 9)]),
        "spread": np.repeat([.05, .001, .001, -.01, -.01], 8),
        "selected_paired": 95, "selected_total": 100,
        "control_paired": 97, "control_total": 100,
    })
    result = screen_gates(periods)
    assert result["positive_calendar_years"] == 3
    assert result["best_calendar_year"] == 2018
    assert not result["passes"]["positive_without_best_year"]
    assert not result["promoted"]
