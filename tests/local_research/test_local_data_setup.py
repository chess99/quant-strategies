import io
import tarfile

import numpy as np
import pandas as pd
import pytest

from quant_research.data.local_setup import (
    DirectValuationProvider,
    check_archive,
    install_qlib_archive,
    normalize_corporate_actions,
    reconstructed_turnover,
)


def test_bad_archive_digest_and_traversal_are_rejected(tmp_path):
    archive = tmp_path / "archive.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        item = tarfile.TarInfo("qlib_bin/../escaped.txt")
        item.size = 1
        handle.addfile(item, io.BytesIO(b"x"))
    manifest = {"archive_size_bytes": archive.stat().st_size, "archive_sha256": "0" * 64}
    with pytest.raises(ValueError, match="SHA"):
        check_archive(archive, manifest)
    with pytest.raises(ValueError, match="Unsafe"):
        install_qlib_archive(archive, tmp_path / "target", validate_digest=False)
    assert not (tmp_path / "escaped.txt").exists()


def test_archive_must_have_real_calendar_and_cannot_overwrite_existing_data(tmp_path):
    archive = tmp_path / "a.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        payload = b"2026-10-23\n"
        item = tarfile.TarInfo("qlib_bin/calendars/day.txt")
        item.size = len(payload)
        handle.addfile(item, io.BytesIO(payload))
    with pytest.raises(ValueError, match="instruments"):
        install_qlib_archive(archive, tmp_path / "target", validate_digest=False)


def test_turnover_uses_only_same_day_known_float_shares_without_backfill():
    frame = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "volume": [1000.0, 1000.0],
            "circulating_shares": [np.nan, 100000.0],
        }
    )
    result = reconstructed_turnover(frame)
    assert pd.isna(result.iloc[0])
    assert result.iloc[1] == pytest.approx(1.0)


def test_corporate_actions_use_implemented_ex_dates_and_per_share_units():
    raw = pd.DataFrame(
        [
            {
                "SECURITY_CODE": "600000",
                "EX_DIVIDEND_DATE": "2024-06-01",
                "ASSIGN_PROGRESS": "实施分配",
                "PRETAX_BONUS_RMB": 4.2,
                "BONUS_IT_RATIO": 2.0,
            },
            {
                "SECURITY_CODE": "600000",
                "EX_DIVIDEND_DATE": None,
                "ASSIGN_PROGRESS": "董事会预案",
                "PRETAX_BONUS_RMB": 99.0,
                "BONUS_IT_RATIO": None,
            },
        ]
    )
    actions = normalize_corporate_actions(raw)
    assert len(actions) == 2
    cash = actions.loc[actions.action_type.eq("cash_dividend")].iloc[0]
    bonus = actions.loc[actions.action_type.eq("bonus")].iloc[0]
    assert cash.cash_per_share == pytest.approx(0.42)
    assert bonus.share_multiplier == pytest.approx(1.2)
    assert actions.action_date.eq(pd.Timestamp("2024-06-01")).all()


def test_no_network_is_allowed_in_offline_mode(monkeypatch):
    monkeypatch.setenv("QUANT_RESEARCH_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="offline"):
        DirectValuationProvider().fetch("SH600000")


def test_qlib_volume_restores_raw_shares_with_factor(monkeypatch, tmp_path):
    import sys
    import types
    from quant_research.portal import QlibDailyBarSource

    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2024-01-02"), "SH600000")], names=["datetime", "instrument"]
    )
    result = pd.DataFrame({"$factor": [0.5], "$volume": [2000.0]}, index=index)
    fake = types.ModuleType("qlib.data")
    fake.D = types.SimpleNamespace(features=lambda *a, **k: result.copy())
    monkeypatch.setitem(sys.modules, "qlib.data", fake)
    source = QlibDailyBarSource(tmp_path)
    source._initialized = True
    loaded = source.load(["SH600000"], "2024-01-02", "2024-01-02", ["volume"], "raw")
    assert loaded.volume.iloc[0] == pytest.approx(100000.0)


def test_rule_limits_use_ex_right_reference_price():
    from quant_research.data.market_state import build_market_state

    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    features = pd.DataFrame(
        {
            "symbol": ["SH600000"] * 2,
            "trade_date": dates,
            "open": [1.0, 1.0],
            "high": [1.01, 1.01],
            "low": [0.99, 0.99],
            "close": [1.0, 1.0],
            "volume": [100.0, 100.0],
            "factor": [0.1, 0.2],
        }
    )
    master = pd.DataFrame(
        {
            "symbol": ["SH600000"],
            "start_date": [pd.Timestamp("2000-01-01")],
            "end_date": [dates[-1]],
            "board": ["main"],
        }
    )
    state = build_market_state(features, dates, master, ["SH600000"])
    assert state.previous_raw_close.iloc[-1] == pytest.approx(5.0)
    assert state.high_limit.iloc[-1] == pytest.approx(5.5)


def test_cash_dividend_precedes_same_day_bonus_shares():
    raw = pd.DataFrame(
        [
            {
                "SECURITY_CODE": "600000",
                "EX_DIVIDEND_DATE": "2024-06-03",
                "ASSIGN_PROGRESS": "实施分配",
                "PRETAX_BONUS_RMB": 5.0,
                "BONUS_IT_RATIO": 10.0,
            }
        ]
    )
    result = normalize_corporate_actions(raw)
    assert result.action_type.tolist() == ["cash_dividend", "bonus"]


def test_panel_feature_calculation_never_backfills_future_market_cap():
    from quant_research.data.research_panel import compute_symbol_features

    dates = pd.bdate_range("2024-01-02", periods=25)
    p = pd.DataFrame(
        {
            "symbol": "SH600000",
            "trade_date": dates,
            "open": np.arange(25) * 0.01 + 1.0,
            "high": np.arange(25) * 0.01 + 1.01,
            "low": np.arange(25) * 0.01 + 0.99,
            "close": np.arange(25) * 0.01 + 1.0,
            "volume": 10000.0,
            "amount": 100000.0,
            "factor": 0.1,
        }
    )
    value = pd.DataFrame(
        {
            "trade_date": dates,
            "circulating_shares": 1000000.0,
            "circulating_market_cap": np.arange(25) + 10000000.0,
        }
    )
    state = pd.DataFrame(
        {
            "trade_date": dates,
            "paused": False,
            "is_st": False,
            "high_limit": 100.0,
            "low_limit": 0.1,
            "buy_blocked": False,
            "sell_blocked": False,
            "status_quality": "B",
            "st_quality": "B",
            "limit_quality": "B",
            "previous_raw_close": 10.0,
        }
    )
    cal = pd.bdate_range("2020-01-01", "2024-12-31")
    a = compute_symbol_features(p, value, pd.DataFrame(), state, cal, "2020-01-01", pd.DataFrame())
    value.loc[24, "circulating_market_cap"] = 999999999.0
    b = compute_symbol_features(p, value, pd.DataFrame(), state, cal, "2020-01-01", pd.DataFrame())
    assert a.cap_lag.equals(b.cap_lag)
    assert a.cap_lag.iloc[-1] == pytest.approx(10000023.0)
    assert a.volume.iloc[-1] == pytest.approx(100000.0)


def test_corporate_update_uses_a_new_snapshot_instead_of_old_pages(tmp_path, monkeypatch):
    from quant_research.data import local_setup
    from quant_research.data.store import ResearchDataStore

    monkeypatch.setattr(local_setup, "data_home", lambda: tmp_path)
    store = ResearchDataStore(tmp_path / "research")
    old = tmp_path / "downloads/corporate-actions/sorted-by-report-and-code/page-001.json"
    old.parent.mkdir(parents=True)
    old.write_text("old immutable source")
    row = {
        "SECURITY_CODE": "600000",
        "EX_DIVIDEND_DATE": "2026-06-03",
        "ASSIGN_PROGRESS": "实施分配",
        "PRETAX_BONUS_RMB": 5.0,
        "BONUS_IT_RATIO": 0.0,
    }
    payload = {"success": True, "result": {"count": 1, "pages": 1, "data": [row]}}
    monkeypatch.setattr(local_setup, "fetch_json", lambda *a, **k: payload)
    actions, manifest = local_setup.prepare_corporate_actions(store, refresh=True)
    assert len(actions) == 1
    assert old.read_text() == "old immutable source"
    assert "snapshot-" in manifest.source_files[0]["path"]
    monkeypatch.setattr(
        local_setup, "fetch_json", lambda *a, **k: pytest.fail("cache used network")
    )
    cached, cached_manifest = local_setup.prepare_corporate_actions(store)
    assert cached.equals(actions)
    assert cached_manifest.row_count == 1
