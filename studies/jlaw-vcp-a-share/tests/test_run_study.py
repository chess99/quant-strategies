import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


STUDY = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("jlaw_vcp_study", STUDY / "run_study.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def synthetic_prices():
    dates = pd.bdate_range("2019-01-01", periods=340)
    close = np.linspace(7.0, 14.0, len(dates))
    return pd.DataFrame({
        "symbol": "SH600001", "trade_date": dates,
        "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close, "adj_open": close, "adj_close": close,
        "volume": 5_000_000.0, "money": 60_000_000.0,
        "paused": False, "is_st": False, "state_known": True,
        "high_limit": close * 1.1, "low_limit": close * 0.9,
    })


def contraction_prices():
    prices = synthetic_prices()
    t = len(prices) - 1
    for start, end, amplitude, volume in ((t-30, t-20, 0.12, 6e6),
                                          (t-20, t-10, 0.08, 4e6),
                                          (t-10, t, 0.03, 2e6)):
        prices.loc[start:end-1, "close"] = 13.0
        prices.loc[start:end-1, "adj_close"] = 13.0
        prices.loc[start:end-1, "high"] = 13.0 * (1 + amplitude / 2)
        prices.loc[start:end-1, "low"] = 13.0 / (1 + amplitude / 2)
        prices.loc[start:end-1, "volume"] = volume
    prices.loc[t, ["close", "adj_close"]] = 13.8
    return prices


def test_contraction_is_pre_breakout_and_strictly_decreasing():
    prices = contraction_prices()
    signal = module.symbol_signals(prices)
    assert bool(signal.iloc[-1].vcp)
    assert signal.iloc[-1].range1 > signal.iloc[-1].range2 > signal.iloc[-1].range3
    prices.loc[len(prices)-1, ["high", "low", "volume"]] = [1000, 0.01, 1e10]
    changed = module.symbol_signals(prices)
    assert changed.iloc[-1].range3 == signal.iloc[-1].range3
    prices.loc[len(prices)-10:len(prices)-2, "low"] = 10
    assert not bool(module.symbol_signals(prices).iloc[-1].vcp)


def test_signal_prefix_is_unchanged_by_future_rows():
    prices = synthetic_prices()
    expected = module.symbol_signals(prices.iloc[:300])
    altered = prices.copy()
    altered.loc[300:, ["close", "adj_close", "high", "low", "volume"]] *= 1000
    actual = module.symbol_signals(altered).iloc[:300]
    pd.testing.assert_frame_equal(actual, expected)


def test_uniform_adjustment_scaling_preserves_signals():
    prices = contraction_prices()
    expected = module.symbol_signals(prices)
    prices[["adj_open", "adj_close"]] *= 17
    actual = module.symbol_signals(prices)
    for field in ("breakout", "vcp"):
        pd.testing.assert_series_equal(actual[field], expected[field])


def test_sizing_respects_risk_budget_exposure_cash_and_integer_lots():
    assert module.entry_shares(1e6, 0, 1e6, 10, 1.0) == 9900
    assert module.entry_shares(1e6, 940_000, 1e6, 10, 1.0) <= 900
    assert module.entry_shares(1e6, 950_000, 1e6, 10, 1.0) == 0
    assert module.entry_shares(1e6, 0, 500, 10, 1.0) == 0


def test_trade_engine_t_plus_one_limits_and_costs():
    from quant_research.backtest import BacktestConfig, DailyBacktester
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    bars = pd.DataFrame({"trade_date": dates, "symbol": "SH600001",
                         "open": [10, 10, 10], "close": [10, 10, 10], "volume": 1e6})
    states = pd.DataFrame({"trade_date": dates, "symbol": "SH600001", "paused": False,
                           "is_st": False, "buy_blocked": [False, True, False],
                           "sell_blocked": [False, False, True]})
    book = DailyBacktester(bars, states, config=BacktestConfig(initial_cash=100000,
                           slippage_rate=.001), costs=module.ResearchCosts())
    book.order_target(dates[0], "SH600001", 100, "open")
    assert book.trades.iloc[0].price == pytest.approx(10.01)
    assert book.trades.iloc[0].commission == 5.0
    assert book.trades.iloc[0].tax > 0
    book.order_target(dates[0], "SH600001", 0, "open")
    assert book.orders.iloc[-1].filled_shares == 0
    book.order_target(dates[1], "SH600001", 200, "open")
    assert book.orders.iloc[-1].reason == "up_limit"
    book.order_target(dates[2], "SH600001", 0, "open")
    assert book.orders.iloc[-1].reason == "down_limit"
    assert book.positions["SH600001"].shares == 100


def test_double_cost_doubles_commission_floor_and_slippage_only():
    base, stress = module.costs_for(1.0), module.costs_for(2.0)
    cb, tb = base.fees("stock", "sell", 1000, "2024-01-02")
    cs, ts = stress.fees("stock", "sell", 1000, "2024-01-02")
    assert cs == cb * 2
    assert ts == tb


def test_nullable_input_state_is_conservative():
    frame = pd.DataFrame({"paused": pd.Series([False, pd.NA], dtype="boolean"),
                          "is_st": pd.Series([False, pd.NA], dtype="boolean"),
                          "state_known": pd.Series([True, pd.NA], dtype="boolean")})
    assert module.input_values(frame, "paused").tolist() == [False, True]
    assert module.input_values(frame, "is_st").tolist() == [False, True]
    assert module.input_values(frame, "state_known").tolist() == [True, False]


def test_migrated_codes_are_one_security_and_prefer_effective_old_code():
    p = synthetic_prices().iloc[:3].copy()
    p["symbol"] = "SZ000022"
    q = p.copy()
    q["symbol"] = "SZ001872"
    p["paused"] = [True, True, True]
    master = pd.DataFrame({"symbol": ["SZ000022", "SZ001872"],
        "canonical_symbol": ["SZ001872", "SZ001872"],
        "lifecycle_status": ["code_migrated", "active"],
        "end_date": [p.trade_date.iloc[1], p.trade_date.iloc[2]]})
    result, audit, _ = module.normalize_identities(pd.concat([p, q]), master)
    result = result.sort_values("trade_date")
    assert len(result) == 3
    assert result.symbol.eq("SZ001872").all()
    assert result.paused.tolist() == [True, True, False]
    assert audit[0]["removed_duplicate_rows"] == 3


def test_input_summary_keeps_data_scope_without_exporting_private_source_paths():
    manifest = {"provider": "public-daily-data", "row_count": 300,
                "date_range": {"start": "2015-01-01", "end": "2026-10-23"},
                "quality_grade": "B", "created_at": "local timestamp",
                "source_files": [{"path": "/Users/private-user/cache/source.json"}],
                "data_files": [{"path": "C:\\private-user\\cache\\prices.parquet"}],
                "notes": ["Downloaded to /private/tmp/personal-cache"]}
    result = module.input_summary("daily-bars", manifest)
    assert result["dataset"] == "daily-bars"
    assert result["provider"] == "public-daily-data"
    assert result["row_count"] == 300
    assert result["date_range"] == manifest["date_range"]
    text = json.dumps(result)
    assert "private-user" not in text
    assert "personal-cache" not in text
    assert "source_files" not in result and "data_files" not in result
    assert module.public_metadata({"path": "C:\\Users\\private-user\\cache",
                                   "source_url": "https://example.org/source"}) == {
                                       "source_url": "https://example.org/source"}


def test_same_experiment_can_be_exported_twice_without_source_snapshots(tmp_path, monkeypatch):
    configuration = {"source_video": "https://www.douyin.com/video/123",
                     "execution": {"commission_per_side": .0003},
                     "scenarios": [{"id": "vcp"}], "universe": {"market": "A-share"}}
    (tmp_path / "protocol.json").write_text(json.dumps(configuration))
    output = tmp_path / "result"
    output.mkdir()
    (output / "report.md").write_text("research report")
    market = SimpleNamespace(calendar=pd.to_datetime(["2015-01-05", "2026-10-23"]),
                             identity_audit=[], input_rows=2, source_rows=2, symbols=["SH600001"])
    book = SimpleNamespace(**{name: pd.DataFrame() for name in
        ("equity", "trades", "orders", "holdings", "cash_ledger", "fees_ledger",
         "corporate_actions", "rejections")})
    results = iter([.10, .12])
    store = SimpleNamespace(read_manifest=lambda name: {"provider": "public", "row_count": 2,
        "source_files": [{"path": "/Users/private-user/cache/source"}]})
    market.store = store
    monkeypatch.setattr(module, "STUDY", tmp_path)
    monkeypatch.setattr(module, "ResearchDataStore", lambda: store)
    monkeypatch.setattr(module, "Market", lambda store: market)
    monkeypatch.setattr(module, "coverage_diagnostics", lambda market, raw: None)
    monkeypatch.setattr(module, "event_diagnostics", lambda market, raw: {})
    monkeypatch.setattr(module, "simulate", lambda market, scenario: (book, pd.DataFrame(), pd.DataFrame()))
    monkeypatch.setattr(module, "summarize", lambda *args: {"total_return": next(results)})
    monkeypatch.setattr(module.socket.socket, "connect", module.socket.socket.connect)
    monkeypatch.setattr(sys, "argv", [str(STUDY / "run_study.py"), "--output", str(output)])
    module.main()
    module.main()
    result = json.loads((output / "manifest.json").read_text())
    assert result["metrics"]["vcp"]["total_return"] == .12
    assert json.loads((output / "metrics.json").read_text())["vcp"]["total_return"] == .12
    assert (output / "report.md").read_text() == "research report"
    assert not {"source.py", "engine.py", "support.py", "protocol.json", "input_manifest.json"} & {
        item.name for item in output.iterdir()}
    serialized = json.dumps(result)
    assert "private-user" not in serialized and str(tmp_path) not in serialized
