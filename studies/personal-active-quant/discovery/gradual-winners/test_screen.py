import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location(
    "gradual_winners_screen", Path(__file__).with_name("run.py")
)
screen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(screen)


def test_formation_needs_every_session_and_counts_zero_with_precision():
    dates = pd.bdate_range("2018-01-02", periods=233)
    daily = np.ones(232)
    daily[:4] = [1.05, 0.99, 1.00000012, 0.99999988]
    quotes = pd.DataFrame({field: np.full(233, 10.0) for field in screen.QLIB_FIELDS}, index=dates)
    quotes["close"] = np.r_[100.0, 100 * np.cumprod(daily)]
    paused = pd.Series(False, index=dates)
    status, formation, score = screen.formation(quotes, paused, dates)
    assert status == "eligible"
    assert formation == pytest.approx(np.prod(daily) - 1)
    assert score == 0

    assert screen.formation(quotes.drop(dates[100]), paused, dates)[0] == "missing_qlib"
    paused.iloc[100] = True
    assert screen.formation(quotes, paused, dates)[0] == "reported_pause"
    paused.iloc[100] = False
    quotes.loc[dates[100], "amount"] = 0
    assert screen.formation(quotes, paused, dates)[0] == "no_trade_qlib"


def test_grid_excludes_observation_with_an_exit_after_the_calendar_year():
    dates = pd.bdate_range("2018-01-02", "2023-03-01")
    positions = [252, 272, dates.get_loc("2022-12-16")]
    grid = screen.development_grid(dates, dates[positions])
    assert list(grid.index) == [dates[252], dates[272]]
    assert grid.iloc[0].formation_start == dates[0]
    assert grid.iloc[0].formation_end == dates[232]
    assert grid.iloc[0].label_start == dates[253]
    assert grid.iloc[0].label_end == dates[273]


def test_groups_ceil_and_ties_resolve_before_any_labels():
    frame = pd.DataFrame({
        "symbol": [f"S{n:03}" for n in range(130, 0, -1)],
        "formation_return": [0.1] * 130,
        "continuity": [0.0] * 130,
    })
    winners = screen.assign_groups(frame)
    assert winners.groupby("group").size().tolist() == [6, 5, 5, 5, 5]
    assert winners.loc[winners.selected, "symbol"].tolist() == [
        "S001", "S002", "S007", "S012", "S017", "S022",
    ]
    frame.loc[frame.symbol != "S001", "formation_return"] = 0
    assert screen.assign_groups(frame).empty


def test_group_equal_weights_and_sensitivity_reuse_same_stock_in_both_arms():
    date = pd.Timestamp("2020-01-02")
    rows = pd.DataFrame([
        (date, group, f"S{group}{n}", n == 0, value)
        for group, values in enumerate(([0.2, -0.1, 0.0], [0.1, -0.2], [0.2, 0.0],
                                         [0.3, 0.2], [0.4, 0.1]), 1)
        for n, value in enumerate(values)
    ], columns=["forecast_date", "group", "symbol", "selected", "gross_return"])
    rows["label_status"] = "ok"
    complete = screen.measure(rows)
    expected = np.mean([0.2 - 0.1 / 3, 0.15, 0.1, 0.05, 0.15])
    assert complete["spread"] == pytest.approx(expected)
    assert complete["fixed_lower"] == pytest.approx(expected)
    assert complete["fixed_upper"] == pytest.approx(expected)

    rows.loc[rows.symbol == "S11", ["gross_return", "label_status"]] = [np.nan, "blocked"]
    missing = screen.measure(rows)
    assert missing["baseline_pairs"] == len(rows) - 1
    assert missing["selected_pairs"] == 5
    assert missing["fixed_lower"] < missing["fixed_upper"]
    assert missing["fixed_lower"] <= missing["spread"] <= missing["fixed_upper"]
    assert missing["fixed_upper"] - missing["fixed_lower"] == pytest.approx(0.2 / 3 / 5)


def test_rules_apply_independently_and_drop_the_best_year():
    frame = pd.DataFrame({"forecast_date": [
        date for year in range(2018, 2021) for date in pd.bdate_range(f"{year}-01-01", periods=12)
    ]})
    frame["spread"] = np.repeat([0.003, 0.004, 0.005], 12)
    frame["selected_pairs"] = frame["baseline_pairs"] = 95
    frame["selected_n"] = frame["baseline_n"] = 100
    frame["fixed_lower"] = frame["fixed_upper"] = frame.spread
    outcome = screen.summarize(frame)
    assert all(outcome["gates"].values())
    assert outcome["best_year"] == 2020
    assert outcome["without_best_year_mean"] == pytest.approx(0.0035)
    frame.loc[0, "selected_pairs"] = 94
    assert not screen.summarize(frame)["gates"]["both_arms_95_pct_paired"]


def test_label_cutoff_cannot_change_already_fixed_group(tmp_path):
    date = pd.Timestamp("2022-11-17")
    start = pd.Timestamp("2022-11-18")
    end = pd.Timestamp("2022-12-16")
    grid = pd.DataFrame({"label_start": [start], "label_end": [end]}, index=[date])
    assignments = pd.DataFrame({
        "symbol": ["SH600001", "SH600002"], "forecast_date": [date, date],
        "group": [1, 1], "selected": [True, False], "status": ["eligible", "eligible"],
    })
    time_zone = "Asia/Shanghai"
    summary = {"partitions": []}
    for symbol, actual_end in zip(assignments.symbol, [end, pd.Timestamp("2023-01-03")]):
        data = pd.DataFrame({
            "symbol": [symbol], "forecast_date": [date], "horizon": [20], "status": ["ok"],
            "label_start": [start.tz_localize(time_zone) + pd.Timedelta(hours=9, minutes=30)],
            "label_end": [actual_end.tz_localize(time_zone) + pd.Timedelta(hours=9, minutes=30)],
            "matured": [True], "reason_codes": [[]], "gross_return": [0.1],
        })
        path = tmp_path / (symbol + ".parquet")
        data.to_parquet(path, index=False)
        summary["partitions"].append({
            "symbol": symbol, "artifacts": {"labels": {
                "path": path.name, "sha256": screen.sha256_file(path),
            }},
        })
    result = screen.attach_labels(tmp_path, summary, grid, assignments)
    assert result.group.tolist() == [1, 1]
    assert result.selected.tolist() == [True, False]
    assert result.label_status.tolist() == ["ok", "missing_accepted_label"]
    assert np.isnan(result.iloc[1].gross_return)
