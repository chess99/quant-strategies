"""ETF 参照必须保留拆分权益，并阻止缺口和缓存篡改。"""

import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "benchmarks.py"
SPEC = importlib.util.spec_from_file_location("bank_benchmarks", MODULE_PATH)
benchmarks = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmarks
SPEC.loader.exec_module(benchmarks)


def test_total_return_preserves_split_and_ex_dividend_entitlement():
    bars = pd.DataFrame(
        {
            "close": [10.0, 5.0, 4.9],
            "split_multiplier": [1.0, 2.0, 1.0],
        },
        index=pd.date_range("2020-01-01", periods=3),
    )
    actions = pd.DataFrame(
        [{"ex_date": "2020-01-03", "cash_per_share": 0.1}]
    )
    result = benchmarks.total_return_from_raw(bars, actions)
    assert result.tolist() == pytest.approx([0.0, 0.0, 0.0])


def test_calendar_gap_requires_explicit_suspension():
    calendar = pd.date_range("2020-01-01", periods=3)
    bars = pd.DataFrame(
        {"open": [10.0, 10.0], "close": [10.0, 10.0],
         "high": [10.0, 10.0], "low": [10.0, 10.0], "volume": [100.0, 100.0]},
        index=calendar[[0, 2]],
    )
    with pytest.raises(ValueError, match="未解释"):
        benchmarks.align_quotes_to_calendar(bars, calendar)
    result = benchmarks.align_quotes_to_calendar(
        bars, calendar, permitted_suspensions={calendar[1]}
    )
    assert result.loc[calendar[1], "volume"] == 0
    assert result.loc[calendar[1], "close"] == 10


def test_source_manifest_rejects_changed_input(tmp_path):
    (tmp_path / "raw.json").write_text("original")
    manifest = {
        "source_end": "2026-10-23",
        "sources": [{"file": "raw.json", "sha256": "0" * 64}],
    }
    (tmp_path / "sources.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="SHA-256"):
        benchmarks.validate_source_manifest(tmp_path)


def test_returns_reject_duplicate_dates_and_unexplained_large_drop():
    dates = pd.date_range("2020-01-01", periods=2)
    with pytest.raises(ValueError, match="30%"):
        benchmarks.total_return_from_raw(
            pd.DataFrame({"close": [10.0, 5.0]}, index=dates), pd.DataFrame()
        )
    with pytest.raises(ValueError, match="重复"):
        benchmarks.total_return_from_raw(
            pd.DataFrame({"close": [10.0, 10.0]}, index=[dates[0], dates[0]]),
            pd.DataFrame(),
        )


def test_tencent_loader_ignores_dates_after_frozen_cutoff(tmp_path):
    payload = {
        "data": {"sh512800": {"day": [
            ["2026-10-23", "1", "1", "1", "1", "100"],
            ["2026-10-26", "9", "9", "9", "9", "999"],
        ]}}
    }
    (tmp_path / "tencent-sh512800-2025-raw.json").write_text(json.dumps(payload))
    result = benchmarks._tencent_quotes(tmp_path, "raw")
    assert result.index.tolist() == [pd.Timestamp("2026-10-23")]
    assert result.iloc[0]["volume"] == 10_000


def test_benchmark_continues_entry_after_volume_limited_partial_fill(tmp_path):
    """ETF 首笔受容量限制时，不能把少量成交当成满仓持有参照。"""
    study_path = MODULE_PATH.parent / "run_study.py"
    spec = importlib.util.spec_from_file_location("bank_study_benchmark_test", study_path)
    study = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = study
    spec.loader.exec_module(study)
    dates = pd.bdate_range("2020-01-01", periods=12)
    bars = pd.DataFrame(
        {"symbol": "SH512800", "trade_date": dates,
         "open": 10.0, "close": 10.0, "high": 10.0, "low": 10.0,
         "volume": 2_000_000.0, "adv20": 2_000_000.0},
        index=dates,
    )
    item = benchmarks.BenchmarkInput(
        "SH512800", bars,
        pd.DataFrame(columns=["action_date", "symbol", "action_type"]), {},
    )
    output = tmp_path / "benchmark"
    study.simulate_benchmark(item, dates, output)
    equity = pd.read_parquet(output / "equity.parquet")
    trades = pd.read_parquet(output / "trades.parquet")
    assert len(trades[trades.side.eq("buy")]) >= 5
    assert equity.iloc[-1].positions_value / equity.iloc[-1].total_value > 0.95
