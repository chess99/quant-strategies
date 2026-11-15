"""H1 固定ETF参考：合成输入、替身账户；不运行真实历史收益。"""

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


PATH = Path(__file__).resolve().parents[1] / "h1_references.py"


@pytest.fixture
def references():
    spec = importlib.util.spec_from_file_location("personal_h1_references_test", PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def source():
    dates = pd.to_datetime(["2017-12-29", "2018-01-02", "2018-01-03", "2018-02-01", "2018-02-02", "2026-10-23", "2026-11-02"])
    bars = pd.DataFrame([dict(symbol=symbol, trade_date=day, open=10., close=10., volume=100000.,
        price_kind="raw-executable", volume_unit="fund-shares")
        for symbol in ["SH510300", "SH511010", "SH518880", "SH513100"] for day in dates])
    actions = pd.DataFrame([dict(symbol="SH510300", ex_date=pd.Timestamp("2018-01-03"),
        pay_date=pd.Timestamp("2018-02-01"), cash_per_share=.1, share_multiplier=1., source_ref="https://official.test/div")])
    return dict(calendar=dates, bars=bars, actions=actions, audit={"confirmation_ready": True})


def fake_account(bars, calendar, schedule, actions, **kwargs):
    dates = pd.DatetimeIndex(calendar)
    nav = np.full(len(dates), kwargs["initial_cash"])
    result = {name: pd.DataFrame() for name in ["cash", "holdings", "actions", "receivables", "orders", "plans"]}
    result["equity"] = pd.DataFrame(dict(trade_date=dates, total_value=nav, daily_return=0., cash=nav,
        positions_value=0., receivables=0., cash_ratio=1.))
    result["trades"] = pd.DataFrame(columns=["trade_date", "symbol", "filled_shares", "gross_value"])
    result["metrics"] = {}
    return result


def patch(references, source, monkeypatch):
    calls = []
    monkeypatch.setattr(references.H2, "load_inputs", lambda path: source)
    monkeypatch.setattr(references.H2.MODEL, "conservative_execution_bars", lambda bars, actions: bars)
    monkeypatch.setattr(references.H2.MODEL, "target_weights", lambda *a, **k: pytest.fail("risk scaling or signal used"))
    monkeypatch.setattr(references.H2.MODEL, "total_return_index", lambda *a, **k: pytest.fail("unneeded signal price used"))
    monkeypatch.setattr(references.H2, "post_trade_audit", lambda *a: {"valid": True, "violations": []})
    def account(*args, **kwargs):
        calls.append((args, kwargs))
        return fake_account(*args, **kwargs)
    monkeypatch.setattr(references.H2.ACCOUNT, "run_account", account)
    return calls


def test_monthly_targets_use_fixed_95_percent_and_strict_previous_session(references, source):
    equity = references.monthly_schedule(source["calendar"], {"SH510300": .95})
    assert [str(row["execution_date"].date()) for row in equity] == ["2018-01-02", "2018-02-01", "2026-10-23"]
    assert equity[0]["observation_date"] == pd.Timestamp("2017-12-29")
    assert all(row["observation_date"] < row["execution_date"] for row in equity)
    assert all(row["weights"] == {"SH510300": .95} for row in equity)
    with pytest.raises(ValueError, match="calendar"):
        references.monthly_schedule(source["calendar"][::-1], {"SH510300": .95})


def test_reference_accounts_use_raw_etf_inputs_and_natural_etf_fees(references, source, tmp_path, monkeypatch):
    calls = patch(references, source, monkeypatch)
    result = references.build_reference_accounts("unused", tmp_path / "result")
    assert result["status"] == "completed" and len(calls) == 2
    by_weights = {tuple(args[2][0]["weights"].items()): (args, kwargs) for args, kwargs in calls}
    assert (("SH510300", .95),) in by_weights
    core = by_weights[(("SH510300", .38), ("SH511010", .38), ("SH518880", .19))]
    for args, kwargs in calls:
        assert args[1].min() == pd.Timestamp("2018-01-02") and args[1].max() == pd.Timestamp("2026-10-23")
        assert args[0].trade_date.max() <= pd.Timestamp("2026-10-23")
        assert set(args[0].symbol) <= {"SH510300", "SH511010", "SH518880"}
        assert kwargs == dict(initial_cash=1000000., commission=.0003, min_commission=5., slippage=.001,
            max_adv=.005, retry_days=2, cash_rate=0., asset_type="etf", cash_dividend_tax=0.)
    assert core[0][3].iloc[0].cash_per_share == .1
    assert (tmp_path / "result/raw/core_40_40_20/cash.csv").exists()
    assert not (tmp_path / "result/raw/equity_etf/cash.csv").exists()
    assert (tmp_path / "result/raw/source-bars.csv.gz").exists()
    manifest = json.loads((tmp_path / "result/manifest.json").read_text())
    assert manifest["source"]["kind"] == "local-reference"
    assert manifest["primary_economic_hurdle"] == "matched-control-median-only"


def test_primary_returns_affect_only_joint_diagnostics_not_targets(references, source, tmp_path, monkeypatch):
    calls = patch(references, source, monkeypatch)
    dates = source["calendar"][(source["calendar"] >= "2018-01-02") & (source["calendar"] <= "2026-10-23")]
    first = pd.Series([.1, -.1, .02, -.02, .01], index=dates)
    result = references.build_reference_accounts("unused", tmp_path / "a", primary_returns=first)
    references.build_reference_accounts("unused", tmp_path / "b", primary_returns=-first)
    assert calls[0][0][2] == calls[2][0][2] and calls[1][0][2] == calls[3][0][2]
    assert set(result["joint_diagnostics"]) == {"equity_etf", "core_40_40_20"}
    assert result["joint_diagnostics"]["equity_etf"]["daily_return_correlation"] is None


def test_joint_underwater_count_and_depth_have_explicit_definition(references):
    days = pd.date_range("2024-01-01", periods=4)
    primary = pd.Series([0., -.1, 0., .2], index=days)
    core = pd.Series([0., -.2, 0., .3], index=days)
    result = references.joint_diagnostics(primary, core)
    assert result["both_underwater_sessions"] == 2
    assert result["longest_joint_underwater_sessions"] == 2
    assert result["maximum_primary_drawdown_when_both_underwater"] == pytest.approx(.1)
    assert result["maximum_reference_drawdown_when_both_underwater"] == pytest.approx(.2)
    with pytest.raises(ValueError, match="aligned"):
        references.joint_diagnostics(primary.iloc[:-1], core)


def test_misaligned_primary_is_rejected_before_accounts(references, source, tmp_path, monkeypatch):
    calls = patch(references, source, monkeypatch)
    result = references.build_reference_accounts("unused", tmp_path / "result",
        primary_returns=pd.Series([0.], index=pd.to_datetime(["2018-01-02"])))
    assert result["status"] == "blocked" and not calls
    assert [p.name for p in (tmp_path / "result").iterdir()] == ["failure.json"]


def test_input_and_post_trade_failures_publish_only_locatable_reason(references, source, tmp_path, monkeypatch):
    patch(references, source, monkeypatch)
    monkeypatch.setattr(references.H2, "post_trade_audit", lambda *a: dict(valid=False,
        violations=[dict(symbol="SH510300", trade_date="2018-02-01", filled_shares=200, actual_volume=100)]))
    result = references.build_reference_accounts("unused", tmp_path / "result")
    assert result["status"] == "blocked" and not result["investment_equity_published"]
    assert result["input_failure_audit"]["violations"][0]["symbol"] == "SH510300"
    assert [p.name for p in (tmp_path / "result").iterdir()] == ["failure.json"]


def test_h2_input_admission_failure_cannot_read_or_run_unapproved_account(references, tmp_path, monkeypatch):
    monkeypatch.setattr(references.H2, "load_inputs", lambda *a: (_ for _ in ()).throw(ValueError("H2 confirmation input audit is not ready")))
    monkeypatch.setattr(references.H2.ACCOUNT, "run_account", lambda *a, **k: pytest.fail("account ran"))
    result = references.build_reference_accounts("unused", tmp_path / "result")
    assert result["status"] == "blocked"


def test_reference_export_failure_and_retry_are_transactional(references, source, tmp_path, monkeypatch):
    patch(references, source, monkeypatch)
    target = tmp_path / "result"
    writer = references.write_local_result_manifest
    monkeypatch.setattr(references, "write_local_result_manifest", lambda *a, **k: (_ for _ in ()).throw(ValueError("manifest-contract")))
    assert references.build_reference_accounts("unused", target)["status"] == "blocked"
    assert [p.name for p in target.iterdir()] == ["failure.json"]
    monkeypatch.setattr(references, "write_local_result_manifest", writer)
    assert references.build_reference_accounts("unused", target)["status"] == "completed"
    assert not (target / "failure.json").exists() and (target / "manifest.json").exists()
