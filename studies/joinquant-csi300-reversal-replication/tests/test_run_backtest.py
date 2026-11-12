import importlib.util
import sys
import json
from types import SimpleNamespace
from pathlib import Path

import pandas as pd


MODULE_PATH = Path(__file__).resolve().parents[1] / "run_backtest.py"
SPEC = importlib.util.spec_from_file_location("joinquant_csi300_reversal_study", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_rebalance_dates_preserve_original_six_day_week_counter():
    calendar = pd.date_range("2024-01-01", periods=361, freq="B")

    dates = sorted(MODULE.rebalance_dates(calendar))

    assert dates == [calendar[0], calendar[179], calendar[359]]


def test_reversal_score_uses_only_observation_date_history():
    dates = pd.date_range("2023-01-01", periods=151, freq="B")
    close = pd.DataFrame(
        {
            "AAA": range(1, 152),
            "BBB": list(range(151, 0, -1)),
        },
        index=dates,
    )

    scores = MODULE.reversal_scores(close, ["AAA", "BBB"], dates[-2])

    assert scores.index.tolist() == ["BBB", "AAA"]
    expected_aaa = close.loc[dates[-7], "AAA"] / close.loc[dates[-146], "AAA"] - 1.0
    assert scores["AAA"] == expected_aaa


def test_result_export_updates_same_experiment_without_copied_sources(tmp_path):
    args = SimpleNamespace(output=tmp_path / "result", run_id="original-reversal",
                           initial_cash=10_000_000.0)
    engine = SimpleNamespace(**{name: pd.DataFrame({"value": [1]})
                                for name in ("equity", "orders", "trades", "holdings")})
    metrics = {"total_return": -0.1, "annualized_return": -0.05,
               "maximum_drawdown": 0.2, "sharpe": -0.3}
    period = {"start": "2008-11-03", "end": "2009-10-30"}
    first = MODULE.save_result(args, engine, metrics, pd.DataFrame({"equity": [1]}),
                               [], 1.0, 0, [25, 25], period)
    metrics["total_return"] = -0.12
    second = MODULE.save_result(args, engine, metrics, pd.DataFrame({"equity": [1]}),
                                [], 1.0, 0, [25, 25], period)
    assert first == second == args.output
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["source"]["kind"] == "local-reference"
    assert manifest["local_metrics"] == metrics
    assert not (first / "source.py").exists()
    assert not (first / "engine.py").exists()
    assert str(MODULE.ROOT) not in json.dumps(manifest)


def test_default_result_output_is_not_a_tracked_archive(monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(MODULE_PATH)])
    args = MODULE.parse_args()
    assert args.output is None
