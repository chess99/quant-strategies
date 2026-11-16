"""矩阵归档必须保留全注册组，并从财富表复核指标。"""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest


HERE = Path(__file__).resolve().parents[1]


@pytest.fixture
def summary():
    spec = importlib.util.spec_from_file_location("amihud_matrix_summary_tests", HERE / "summarize_matrix.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_summary_refuses_a_missing_or_failed_registered_case(summary, tmp_path):
    case = dict(id="registered", stage="main-cost-phases", variant="baseline", phase=0,
        slippage_bps=15, initial_cash=1000000, cash_dividend_tax=.2, stock_bonus_tax=.2,
        execution_delay_sessions=0, max_adv=.01)
    with pytest.raises(ValueError, match="incomplete registered stage"):
        summary.require_complete([case], tmp_path, {"main-cost-phases"})
    folder = tmp_path / case["id"]; folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(dict(status="passed-private-account", variant="baseline",
        phase=0, execution_delay_sessions=0, parameters=dict(initial_cash=1000000, slippage=.0015,
            cash_dividend_tax=.2, stock_bonus_tax=.2, max_adv=.01))))
    with pytest.raises(ValueError, match="full ledger"):
        summary.require_complete([case], tmp_path, {"main-cost-phases"})
    (folder / "validation.json").write_text(json.dumps(dict(all_passed=True, scope="full-ledger")))
    assert list(summary.require_complete([case], tmp_path, {"main-cost-phases"})) == ["registered"]
    document = json.loads((folder / "manifest.json").read_text()); document["parameters"]["slippage"] = .003
    (folder / "manifest.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="registered identity"):
        summary.require_complete([case], tmp_path, {"main-cost-phases"})


def test_recomputed_metrics_reject_a_changed_curve_and_uses_initial_wealth(summary):
    equity = pd.DataFrame(dict(trade_date=pd.to_datetime(["2015-01-05", "2015-01-06"]),
        total_value=[105., 110.], daily_return=[.05, 110. / 105. - 1.], cash_ratio=[.2, .3]))
    trades = pd.DataFrame(dict(trade_date=pd.to_datetime(["2015-01-05"]), gross_value=[20.]))
    expected = summary.performance_metrics(equity, trades, trading_days=250)
    observed = summary.verify_metrics(equity, trades, expected)
    assert observed["total_return"] == pytest.approx(.1)
    expected["maximum_drawdown"] = .5
    with pytest.raises(ValueError, match="wealth metric mismatch"):
        summary.verify_metrics(equity, trades, expected)


def test_phase_statistics_keep_all_six_instead_of_selecting_the_best(summary):
    rows = pd.DataFrame([dict(variant="baseline", slippage_bps=15, phase=phase,
        annualized_return=value, maximum_drawdown=.4, sharpe=.8, average_cash_ratio=.2)
        for phase, value in zip([0, 5, 10, 15, 20, 25], [.2, .1, .18, .08, .16, .12])])
    output = summary.phase_distribution(rows)
    assert output.loc[0, "count"] == 6
    assert output.loc[0, "annualized_return_min"] == pytest.approx(.08)
    assert output.loc[0, "annualized_return_max"] == pytest.approx(.2)
    with pytest.raises(ValueError, match="all six"):
        summary.phase_distribution(rows.iloc[:-1])
