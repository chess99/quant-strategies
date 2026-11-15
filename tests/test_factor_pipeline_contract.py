"""目录、特征、标签及隔离规则之间的真实接口合同。"""

import numpy as np
import pandas as pd

from quant_research.factors.catalog import load_catalog
from quant_research.factors.features import compute_symbol_factors
from quant_research.factors.labels import build_forward_labels
from quant_research.factors.validation import purged_date_split


def test_weekday_label_endpoints_connect_to_feature_decision_and_purged_split():
    dates = pd.bdate_range("2020-01-02", periods=120)
    bars = pd.DataFrame({
        "symbol": "SH600000", "trade_date": dates, "open": 10.,
        "total_return_close": 100., "amount": np.arange(len(dates)) + 1000.,
        "available_at": dates.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=16),
    })
    observations = dates[[25, 50, 75, 80]]
    definition = load_catalog().get("amount_level_20")
    features = compute_symbol_factors(bars, dates, [definition], observations=observations)
    feature_frame = features.to_long_frame().rename(columns={"status": "feature_status"})
    labels = build_forward_labels(bars, dates, observations, ["SH600000"], horizons=[5],
                                  actions=[], as_of="2020-06-01T16:00:00+08:00")
    merged = feature_frame.merge(labels, on=["symbol", "forecast_date", "decision_at"],
                                 validate="one_to_one")
    split = purged_date_split(merged, train_start=dates[0], valid_start=dates[45],
        test_start=dates[70], test_end=dates[85], test_as_of="2020-06-01T16:00:00+08:00")
    assert len(split.train_indices) == 1
    assert len(split.valid_indices) == 1
    assert len(split.test_indices) == len(split.test_score_indices) == 2
    assert not any("label_start_not_after_decision" in item for item in split.audit.reason_codes)


def test_blocked_future_outcome_keeps_test_prediction_in_end_to_end_pipeline():
    dates = pd.bdate_range("2020-01-02", periods=120)
    bars = pd.DataFrame({
        "symbol": "SH600000", "trade_date": dates, "open": 10.,
        "total_return_close": 100., "amount": 1000.,
        "available_at": dates.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=16),
    })
    observations = dates[[25, 50, 75, 80]]
    labels_bars = bars.copy()
    labels_bars.loc[labels_bars.trade_date.eq(dates[86]), "open"] = np.nan
    features = compute_symbol_factors(bars, dates, [load_catalog().get("amount_level_20")],
                                     observations=observations).to_long_frame()
    labels = build_forward_labels(labels_bars, dates, observations, ["SH600000"], horizons=[5],
                                  actions=[], as_of="2020-06-01T16:00:00+08:00")
    merged = features.drop(columns="status").merge(labels,
        on=["symbol", "forecast_date", "decision_at"], validate="one_to_one")
    split = purged_date_split(merged, train_start=dates[0], valid_start=dates[45],
        test_start=dates[70], test_end=dates[85], test_as_of="2020-06-01T16:00:00+08:00")
    assert len(split.test_indices) == 2
    assert len(split.test_score_indices) == 1
    assert "label_status_blocked" in split.audit.iloc[3].reason_codes


def test_nonfinite_feature_is_not_a_fittable_observation_just_because_label_exists():
    dates = pd.bdate_range("2020-01-02", periods=120)
    bars = pd.DataFrame({
        "symbol": "SH600000", "trade_date": dates, "open": 10.,
        "total_return_close": 100., "amount": 1000.,
        "available_at": dates.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=16),
    })
    bars.loc[20, "amount"] = np.nan
    observations = dates[[25, 50, 75, 80]]
    features = compute_symbol_factors(bars, dates, [load_catalog().get("amount_level_20")],
        observations=observations).to_long_frame().rename(columns={"status": "feature_status"})
    assert features.iloc[0].feature_status == "missing_input"
    labels = build_forward_labels(bars, dates, observations, ["SH600000"], horizons=[5],
                                  actions=[], as_of="2020-06-01T16:00:00+08:00")
    merged = features.merge(labels, on=["symbol", "forecast_date", "decision_at"],
                            validate="one_to_one")
    split = purged_date_split(merged, train_start=dates[0], valid_start=dates[45],
        test_start=dates[70], test_end=dates[85], test_as_of="2020-06-01T16:00:00+08:00")
    assert len(split.train_indices) == 0
    assert len(split.valid_indices) == 1
    assert not split.audit.iloc[0].prediction_eligible
    assert any("feature" in reason for reason in split.audit.iloc[0].reason_codes)
