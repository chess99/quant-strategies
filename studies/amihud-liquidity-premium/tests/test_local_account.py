import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from quant_research.data.store import ResearchDataStore
from quant_research.data.contracts import DatasetManifest, QualityGrade


STUDY = Path(__file__).resolve().parents[1]


def load():
    name = "amihud_local_account_test"
    spec = importlib.util.spec_from_file_location(name, STUDY / "local_backtest.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def save(store, name, frame):
    artifact = store.write_parquet(name, frame)
    store.write_manifest(
        DatasetManifest(
            schema_version=1,
            dataset=name,
            provider="test",
            quality_grade=QualityGrade.B,
            row_count=len(frame),
            columns=list(frame.columns),
            data_files=[artifact],
        )
    )


def test_actual_account_replay_is_local_costed_and_cash_conserving(tmp_path, monkeypatch):
    m = load()
    policies = m.policy_module()
    dates = pd.bdate_range("2025-01-02", periods=5)
    frames = []
    for date in dates:
        f = policies.synthetic_frame()
        f["symbol"] = "SH" + f.code.str[:6]
        f["trade_date"] = date
        f["open"] = 10.0
        f["volume"] = 10_000_000.0
        f["high_limit"] = 11.0
        f["low_limit"] = 9.0
        f["previous_reference_close"] = 10.0
        f["paused"] = False
        f["is_st"] = False
        f["state_known"] = True
        frames.append(f)
    panel = pd.concat(frames, ignore_index=True)
    store = ResearchDataStore(tmp_path)
    save(store, "price_liquidity_panel", panel)
    save(
        store,
        "corporate_actions",
        pd.DataFrame(
            columns=["action_date", "symbol", "action_type", "cash_per_share", "share_multiplier"]
        ),
    )
    master = pd.DataFrame(
        {"symbol": panel.symbol.unique(), "active_at_source_end": True, "delisting_date": pd.NaT}
    )
    save(store, "security_master", master)
    save(store, "benchmark_total_return", pd.DataFrame({"trade_date": dates, "close": 100.0}))
    market = m.Market(store)

    def no_network(*a, **k):
        raise AssertionError("Network attempted")

    import socket

    monkeypatch.setattr(socket.socket, "connect", no_network)
    result = m.simulate(market, m.Scenario("test"), dates[1], dates[-1], retain=True)
    assert result["metrics"]["trade_count"] == 10
    assert result["metrics"]["fees_total"] > 0
    assert result["metrics"]["total_return"] < 0
    assert result["metrics"]["data_error_days"] == 0
    assert result["equity"].cash.min() >= 0
    assert (result["trades"].filled_shares % 100).eq(0).all()
    assert result["trades"].trade_date.min() == dates[1]


def test_transfer_fee_is_outside_minimum_commission():
    m = load()
    cost = m.ResearchCosts(buy_commission=0.0003, sell_commission=0.0003, minimum_commission=5.0)
    commission, tax = cost.fees("stock", "buy", 1000.0, "2024-01-02")
    assert commission == 5.0
    assert tax == pytest.approx(0.01)
    commission, tax = cost.fees("stock", "sell", 1000.0, "2024-01-02")
    assert tax == pytest.approx(0.51)


def test_experiment_matrix_keeps_all_phases_and_control_seeds():
    m = load()
    rows = m.scenario_matrix()
    assert len({s.name for s in rows}) == len(rows)
    assert {s.control_seed for s in rows if s.control_seed is not None} == set(range(20))
    assert {s.phase for s in rows if s.variant == "baseline"} == {0, 5, 10, 15, 20, 25}
