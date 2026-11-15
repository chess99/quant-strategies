"""开发子运行的时间界线、完整网格和缺失情景，不依赖研究成绩。"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def module():
    path = Path(__file__).resolve().parents[1] / "studies/factor-research/run_development.py"
    spec = importlib.util.spec_from_file_location("factor_development_test", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_observation_subrun_never_reads_validation_or_outer_forecasts():
    dates = pd.bdate_range("2014-01-02", "2026-10-23")
    contract = dict(timing=dict(observation_anchor="2014-01-02", primary_observation_stride_sessions=20))
    subrun = dict(forecast_start="2018-01-02", forecast_end="2020-12-31",
                  fit_cutoff="2021-01-01T00:00:00+08:00", outer_test_access=False)
    result = module().observation_dates(dates, contract, subrun)
    assert result.min() >= pd.Timestamp("2018-01-02")
    assert result.max() <= pd.Timestamp("2020-12-31")


def test_missing_rank_scenarios_preserve_observed_y_and_do_not_create_return_series():
    x = pd.Series([1., 2., 3., 4., 5., 6.])
    y = pd.Series([.1, np.nan, .0, .2, np.nan, .3])
    original = y.copy()
    result = module().missing_rank_scenarios(x, y)
    assert result["observed_pairs"] == 4 and result["missing_outcomes"] == 2
    assert result["aligned_missing_rank_ic"] > result["reversed_missing_rank_ic"]
    assert y.equals(original)
    assert "returns" not in result


def test_missing_rank_scenario_does_not_recover_a_missing_feature():
    result = module().missing_rank_scenarios(pd.Series([1., np.nan, 3.]), pd.Series([.1, .2, .3]))
    assert result["finite_feature_rows"] == 2
    assert result["missing_outcomes"] == 0


def test_all_missing_feature_timestamps_are_ineligible_without_timezone_crash():
    frame = pd.DataFrame(dict(feature_status=["missing_input"], value=[np.nan],
        available_at=[pd.NaT], decision_at=[pd.Timestamp("2020-01-01", tz="Asia/Shanghai")]))
    assert module().feature_eligibility(frame).tolist() == [False]


def test_input_audit_uses_independent_unit_wealth_with_cash_and_stock_distribution():
    row = dict(symbol="SH600000", label_start=pd.Timestamp("2020-01-02", tz="Asia/Shanghai"),
        label_end=pd.Timestamp("2020-01-31", tz="Asia/Shanghai"), entry_price=10., exit_price=8.,
        ending_shares=1.5, gross_cash_entitlement=.2, gross_return=.22, status="ok")
    actions = [dict(symbol="SH600000", ex_date="2020-01-10", record_date="2020-01-09",
                    cash_per_share=.2, share_multiplier=1.5)]
    result = module().verify_label_sample(pd.DataFrame([row]), actions)
    assert result["verified_rows"] == 1 and result["action_rows"] == 1
    row["gross_return"] = .2
    try:
        module().verify_label_sample(pd.DataFrame([row]), actions)
    except ValueError:
        pass
    else:
        raise AssertionError("independent arithmetic must reject changed wealth")


def test_independent_label_audit_rejects_self_consistent_wrong_endpoint_prices():
    row = dict(symbol="SH600000", label_start=pd.Timestamp("2020-01-02", tz="Asia/Shanghai"),
        label_end=pd.Timestamp("2020-01-31", tz="Asia/Shanghai"), entry_price=100., exit_price=200.,
        ending_shares=1., gross_cash_entitlement=0., gross_return=1., status="ok")
    bars = pd.DataFrame(dict(symbol=["SH600000"] * 2, trade_date=pd.to_datetime(["2020-01-02", "2020-01-31"]),
                             raw_open=[10., 11.]))
    try:
        module().verify_label_sample(pd.DataFrame([row]), [], bars=bars)
    except ValueError:
        pass
    else:
        raise AssertionError("label endpoint must match accepted raw quote")


def test_semantic_gate_rejects_outer_period_even_with_matching_fingerprints():
    subrun = dict(factor_ids=["x"], horizon_sessions=20, fit_cutoff="2021-01-01T00:00:00+08:00")
    panel = pd.DataFrame(dict(factor_id=["x"], symbol=["A"], forecast_date=pd.to_datetime(["2023-01-03"]),
        horizon=[20], status=["ok"], matured=[True], label_end=pd.to_datetime(["2023-02-03"], utc=True)))
    try:
        module().validate_development_panel(panel, subrun, pd.to_datetime(["2018-01-05"]))
    except ValueError:
        pass
    else:
        raise AssertionError("outer date must never enter the development consumer")
