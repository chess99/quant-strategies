import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


STUDY = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("amihud_study", STUDY / "research.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def panel():
    m = load()
    frame = m.synthetic_frame()
    dates = pd.bdate_range("2025-01-02", periods=35)
    frame["observation_date"] = dates[1]
    frame["feature_available_on"] = dates[1] + pd.Timedelta(hours=15)
    frame["cap_observation_date"] = dates[0]
    frame["label_end_date"] = dates[32]
    frame["forward_open_return_30"] = np.linspace(-0.1, 0.1, len(frame))
    return m, frame, dates


def test_imported_assets_are_verified_and_reference_metrics_are_recomputed():
    m = load()
    result = m.reference_experiment()
    assert result["metrics"]["s5"]["cumulative_return"] == pytest.approx(2.3355)
    assert result["metrics"]["s5"]["maximum_drawdown"] == pytest.approx(0.32776993195532156)
    assert result["metrics"]["s5"]["peak_to_recovery_calendar_days"] == 538
    assert result["daily_return_correlation"] == pytest.approx(0.8267116988, abs=1e-9)
    assert "not_own_backtest" in result["evidence_kind"]


def test_matched_control_is_deterministic_distinct_and_ignores_labels():
    m = load()
    frame = m.synthetic_frame()
    model = m.load_models()["baseline"]
    names = model.build_plan(frame, 1e6)["names"]
    match = m.matched_controls(frame, names, "2025-01-03", 2)
    assert len(set(match.values())) == len(names)
    assert not set(match.values()).intersection(names)
    changed = frame.assign(forward_open_return_30=999.0)
    assert m.matched_controls(changed, names, "2025-01-03", 2) == match
    assert m.matched_controls(frame.sample(frac=1, random_state=7), names, "2025-01-03", 2) == match


def test_mature_panel_compares_five_sleeves_without_account_annualization():
    m, frame, dates = panel()
    result = m.panel_experiment(frame, dates, dates[-1], m.load_models())
    assert len(result["observations"]) == 5
    assert {r["variant"] for r in result["observations"]} == set(m.VARIANTS)
    assert all("annualized" not in row for row in result["observations"])
    assert "not_executed_account" in result["evidence_kind"]


@pytest.mark.parametrize(
    "fault",
    ["future_feature", "unlagged_cap", "wrong_horizon", "missing_mature_label", "duplicate"],
)
def test_bad_panel_contract_fails_closed(fault):
    m, frame, dates = panel()
    if fault == "future_feature":
        frame.loc[0, "feature_available_on"] = dates[2]
    if fault == "unlagged_cap":
        frame.loc[0, "cap_observation_date"] = dates[1]
    if fault == "wrong_horizon":
        frame["label_end_date"] = dates[31]
    if fault == "missing_mature_label":
        frame.loc[0, "forward_open_return_30"] = np.nan
    if fault == "duplicate":
        frame = pd.concat([frame, frame.head(1)])
    with pytest.raises(ValueError):
        m.panel_experiment(frame, dates, dates[-1], m.load_models())


def test_unmatured_labels_are_not_evaluated():
    m, frame, dates = panel()
    result = m.panel_experiment(frame, dates, dates[5], m.load_models())
    assert result["observations"] == []
    assert result["unmatured_cross_sections_skipped"] == 1


def test_protocol_never_labels_viewed_history_as_independent_oos():
    protocol = json.loads((STUDY / "protocol.json").read_text())
    assert protocol["known_development_window"]["independent_oos"] is False
    assert protocol["capital_rmb"]["primary"] == [200000, 1000000, 2000000]
