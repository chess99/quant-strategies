import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("high_recency", Path(__file__).with_name("run.py"))
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)


def test_latest_high_and_calendar_endpoint():
    closes = np.full(252, 2.0)
    closes[[0, 240]] = 4
    volumes = np.ones(252)
    assert screen.formation(closes, volumes) == ("eligible", 0.5, 11)
    closes[-1] = 4
    assert screen.formation(closes, volumes) == ("eligible", 1.0, 0)


def test_missing_nonpositive_or_nonfinite_values_exclude_window():
    closes = np.ones(252)
    volumes = np.ones(252)
    volumes[0] = 0
    assert screen.formation(closes, volumes)[0] == "no_trade_qlib"
    volumes[0] = np.inf
    assert screen.formation(closes, volumes)[0] == "missing_qlib"
    closes[-1] = np.nan
    assert screen.formation(closes, np.ones(252))[0] == "missing_qlib"


def test_contiguous_groups_rounding_ties_and_recent_selection():
    signals = pd.DataFrame({
        "symbol": [f"s{i:02d}" for i in reversed(range(54))],
        "nearness": [1.0] * 54,
        "age": [0] * 51 + [20, 10, 10],
    })
    assigned = screen.assign_groups(signals)
    assert assigned.symbol.tolist() == [f"s{i:02d}" for i in range(11)]
    assert assigned.group.tolist() == [1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert assigned.loc[assigned.selected, "symbol"].tolist() == ["s00", "s03", "s05", "s07", "s09"]
    assert screen.assign_groups(signals.iloc[:20]).empty


def test_calendar_window_includes_observation_and_excludes_day_252():
    calendar = pd.bdate_range("2016-01-01", "2023-02-28")
    date = pd.Timestamp("2022-01-31")
    grid = screen.development_grid(calendar, [date])
    loc = calendar.get_loc(date)
    assert grid.loc[date, "formation_start"] == calendar[loc - 251]
    assert grid.loc[date, "formation_end"] == date
    assert grid.loc[date, "label_start"] == calendar[loc + 1]
    assert grid.loc[date, "label_end"] == calendar[loc + 21]
