import importlib.util
from pathlib import Path

import pandas as pd
import pytest


STUDY = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "analyze_trade_examples", STUDY / "analyze_trade_examples.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_excursions_include_entry_close_but_exclude_exit_day_and_future():
    prices = pd.DataFrame({
        "trade_date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]),
        "adj_close": [1000, 11, 9, 500, 1000],
    })
    result = module.close_excursions(prices, "2020-01-02", "2020-01-06", 10)
    assert result["maximum_close_gain"] == pytest.approx(.10)
    assert result["minimum_close_gain"] == pytest.approx(-.10)
    assert result["maximum_close_gain_date"] == "2020-01-02"
    assert result["observed_closes"] == 2


def test_net_win_rate_only_uses_closed_trades():
    closed = pd.DataFrame({"net_return": [.20, -.10, 0.0], "symbol": ["A", "B", "C"]})
    result = module.closed_statistics(closed, open_positions_at_end=17)
    assert result["closed_trades"] == 3
    assert result["winning_trades"] == 1
    assert result["losing_trades"] == 1
    assert result["flat_trades"] == 1
    assert result["win_rate"] == pytest.approx(1 / 3)
    assert result["open_positions_at_end"] == 17


def test_first_five_examples_are_chronological_not_best_returns():
    closed = pd.DataFrame({
        "symbol": ["C", "A", "D", "B", "E", "F"],
        "entry_date": pd.to_datetime(["2020-01-03", "2020-01-02", "2020-01-06", "2020-01-02", "2020-01-07", "2020-01-08"]),
        "exit_date": pd.to_datetime(["2020-02-03"] * 6),
        "net_return": [-.5, -.4, -.3, -.2, -.1, 9.0],
    })
    groups = module.example_groups(closed)
    first = [key[0] for key, labels in groups.items() if "first-five-by-entry" in labels]
    assert first == ["A", "B", "C", "D", "E"]
    assert "first-five-by-entry" not in groups[("F", "2020-01-08", "2020-02-03")]


def test_price_floating_gain_is_distinct_from_net_trade_and_account_return():
    excursions = module.close_excursions(pd.DataFrame({
        "trade_date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
        "adj_close": [10, 14],
    }), "2020-01-02", "2020-01-06", 10)
    impact = module.account_impact(entry_cost=100, net_cash=-10, previous_nav=1000)
    assert excursions["maximum_close_gain"] == pytest.approx(.4)
    assert impact["net_trade_return"] == pytest.approx(-.1)
    assert impact["entry_weight"] == pytest.approx(.1)
    assert impact["pnl_over_entry_account_nav"] == pytest.approx(-.01)


def test_missing_or_nonpositive_prices_are_not_treated_as_losses():
    result = module.close_excursions(pd.DataFrame({
        "trade_date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
        "adj_close": [float("nan"), 0.0],
    }), "2020-01-02", "2020-01-06", 10)
    assert result["maximum_close_gain"] is None
    assert result["observed_closes"] == 0


def test_invalid_closed_return_is_rejected_instead_of_silently_dropping():
    with pytest.raises(ValueError, match="finite"):
        module.closed_statistics(pd.DataFrame({"net_return": [float("nan")]}))
