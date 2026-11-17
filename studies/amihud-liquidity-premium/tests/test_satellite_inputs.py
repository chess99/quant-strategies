"""输入绑定只读来源，不运行账户；内容漂移必须拒绝。"""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
import pytest


@pytest.fixture
def source():
    path = Path(__file__).resolve().parents[1] / "satellite_inputs.py"
    spec = importlib.util.spec_from_file_location("satellite_input_tests", path)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_public_request_snapshot_changes_on_content_without_exporting_cache_inventory(source, tmp_path):
    request = dict(api_name="dividend", params={"ts_code": "600785.SH"}, fields="")
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    path = tmp_path / (key + ".json"); path.write_text('{"status":"success"}')
    first = source.request_snapshot(tmp_path, ["SH600785"])
    path.write_text('{"status":"changed"}')
    second = source.request_snapshot(tmp_path, ["SH600785"])
    assert first["version"] != second["version"]
    assert first["existing_request_count"] == second["existing_request_count"] == 1
    assert not first["credential_files_read"] and not first["private_cache_inventory_exported"]
    assert key not in json.dumps(first) and str(tmp_path) not in json.dumps(first)


def test_bind_rejects_changed_stock_and_etf_bytes_and_never_calls_account(source, tmp_path, monkeypatch):
    store = source.ResearchDataStore(tmp_path / "stock"); store.initialize()
    for name in source.DATASETS:
        file = store.root / (name + ".bin"); file.write_bytes(name.encode())
        store.manifest_path(name).write_text(json.dumps(dict(row_count=0,
            data_files=[dict(path=file.name, sha256=source.sha256_file(file))])))
    benchmark = tmp_path / "etf"; benchmark.mkdir()
    artifacts = {}
    for name in ("bars", "actions", "calendar"):
        path = benchmark / (name + ".bin"); path.write_bytes(name.encode())
        artifacts[name] = dict(path=path.name, sha256=source.sha256_file(path))
    (benchmark / "summary.json").write_text(json.dumps(dict(confirmation_ready=True,
        symbols=sorted(source.ETFS), artifacts=artifacts, period=dict(start="2014-01-02", end="2026-10-23"))))
    qlib = tmp_path / "qlib"; (qlib / "calendars").mkdir(parents=True)
    (qlib / "source-manifest.json").write_text('{}'); (qlib / "calendars/day.txt").write_text('2024-01-02\n')
    monkeypatch.setattr(source, "data_path", lambda value: qlib)
    monkeypatch.setattr(source, "request_snapshot", lambda *args: dict(version="fixed-test"))
    monkeypatch.setattr(source.MATRIX.RUNNER.STRICT.ACCOUNT, "run_account",
        lambda *args, **kwargs: pytest.fail("metadata binding must not run an account"))
    result = source.bind_metadata(store.root, benchmark, stock_symbols=[])
    assert result["stock_data_files_verified"] and result["investment_accounts_run"] == 0
    changed = store.root / "security_master.bin"; original = changed.read_bytes(); changed.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="stock data file fingerprint"):
        source.bind_metadata(store.root, benchmark, stock_symbols=[])
    changed.write_bytes(original)
    (benchmark / "bars.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="ETF artifact fingerprint"):
        source.bind_metadata(store.root, benchmark, stock_symbols=[])


def test_absent_legacy_etf_pause_column_keeps_original_semantics_in_mixed_rows(source):
    legacy=pd.DataFrame(dict(symbol=sorted(source.ETFS),buy_blocked=[False,True,False,False],
                             sell_blocked=[False,False,True,False]))
    fixed=source.legacy_etf_execution_state(legacy)
    stock=pd.DataFrame([dict(symbol="SZ000001",paused=pd.NA,buy_blocked=pd.NA,sell_blocked=pd.NA)])
    small=pd.DataFrame([dict(symbol="SH512100",paused=True,buy_blocked=True,sell_blocked=True)])
    mixed=pd.concat([stock,fixed,small],ignore_index=True).set_index("symbol")
    assert "paused" not in legacy
    assert mixed.loc[sorted(source.ETFS),"paused"].eq(False).all()
    assert mixed.loc["SH512100","paused"] == True
    assert pd.isna(mixed.loc["SZ000001","paused"])
    pd.testing.assert_frame_equal(fixed.drop(columns="paused"),legacy)
    explicit=legacy.assign(paused=[True,False,pd.NA,False])
    pd.testing.assert_frame_equal(source.legacy_etf_execution_state(explicit),explicit)
