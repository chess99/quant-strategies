"""同步月差区间与实际暴露分母测试。"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


spec = importlib.util.spec_from_file_location("amihud_control_summary_tests", Path(__file__).resolve().parents[1] / "summarize_controls.py")
SUMMARY = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SUMMARY)


def test_monthly_returns_include_first_day_return_not_just_month_end_pct_change():
    equity = pd.DataFrame(dict(trade_date=pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-01"]),
        daily_return=[.1, .1, -.1]))
    actual = SUMMARY.monthly_returns(equity)
    np.testing.assert_allclose(actual.to_numpy(), [.21, -.1], atol=1e-14)


def test_block_inference_synchronizes_months_and_does_not_treat_seeds_as_time():
    frame = pd.DataFrame(dict(a=np.tile([.01, -.02, .03], 12)))
    frame["b"] = frame.a * 2.
    ci = SUMMARY.synchronous_block_intervals(frame, draws=100, block=12)
    a, b = ci.iloc[0], ci.iloc[1]
    assert a.months == b.months == 36
    np.testing.assert_allclose([b.lower_95, b.upper_95], [a.lower_95 * 2., a.upper_95 * 2.])
    assert ci.equals(SUMMARY.synchronous_block_intervals(frame, draws=100, block=12))


def test_contrasts_preserve_all_paired_seeds_and_mean_is_explicit_diagnostic():
    months = pd.DataFrame({"A": [.01] * 24, **{f"control-{layer}__seed-{seed}": [.001 * seed] * 24
        for layer in "ustfm" for seed in (range(10, 15) if layer == "m" else range(3))}})
    differences = SUMMARY.contrast_months(months)
    assert len(differences) == 24 and len(differences.columns) == 22
    expected = differences[[f"size-amount-matched__seed-{seed}" for seed in range(10, 15)]].mean(axis=1)
    pd.testing.assert_series_equal(differences["size-amount-matched__seed-mean-diagnostic"], expected, check_names=False)
    assert differences["size__seed-mean-diagnostic"].eq(0).all()


def test_only_complete_predeclared_groups_publish_without_cherry_picking_passed_seeds():
    statuses = {case: "passed-private-account" for cases in SUMMARY.registered_groups().values() for case in cases}
    statuses["control-u__seed-2"] = "input-failed"
    statuses["control-m__seed-14"] = "input-failed"
    groups = SUMMARY.publication_groups(statuses)
    assert not groups["U"]["publishable"] and not groups["M"]["publishable"]
    assert groups["U"]["passed_count"] == 2 and groups["M"]["passed_count"] == 4
    assert groups["F"]["publishable"]
    months = pd.DataFrame({"A": [.01] * 24, **{case: [0.] * 24 for case, status in statuses.items()
        if status == "passed-private-account"}})
    partial = SUMMARY.contrast_months(months)
    assert not any(column.startswith(("size__", "size-amount-matched")) for column in partial)
    assert sum(column.startswith("amihud-ranking") for column in partial) == 4
    months["control-m__seed-14"] = 0.
    completed = SUMMARY.contrast_months(months)
    assert sum(column.startswith("size-amount-matched") for column in completed) == 6


def test_block_inference_refuses_missing_or_too_short_financial_history():
    with pytest.raises(ValueError, match="complete"):
        SUMMARY.synchronous_block_intervals(pd.DataFrame(dict(x=[np.nan] * 24)))
    with pytest.raises(ValueError, match="full block"):
        SUMMARY.synchronous_block_intervals(pd.DataFrame(dict(x=[.01] * 11)))


def test_exposure_means_include_cash_days_and_unknown_features_are_explicit():
    daily = pd.DataFrame(dict(case_id=["A"] * 2, trade_date=pd.to_datetime(["2015-01-05", "2015-01-06"]),
        nav_weight=[.5, 0.], cap_lag_known_weight=[.3, 0.], cap_lag_weighted_value=[30., 0.],
        amount_med20_known_weight=[.5, 0.], amount_med20_weighted_value=[5., 0.]))
    row = SUMMARY.exposure_summary(daily).query("period == 'full'").iloc[0]
    assert row.average_invested_nav_weight == .25
    assert row.cap_lag_capital_weighted == 100.
    assert row.cap_lag_unknown_nav_weight == .1
    assert row.amount_med20_capital_weighted == 10.
