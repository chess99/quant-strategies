import json
import socket

import numpy as np
import pandas as pd
import pytest

from quant_research.data.contracts import DatasetManifest, QualityGrade
from quant_research.data.store import ResearchDataStore
from tools import prepare_local_research as setup


@pytest.fixture
def local_store(tmp_path, monkeypatch):
    store = ResearchDataStore(tmp_path / "research")
    qlib = tmp_path / "qlib"
    for name, text in {
        "calendars/day.txt": "2026-10-22\n2026-10-23\n",
        "instruments/all.txt": "SH600000\t2026-10-22\t2026-10-23\n",
    }.items():
        path = qlib / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    for field in ("open", "high", "low", "close", "volume", "amount", "factor"):
        path = qlib / "features/sh600000" / f"{field}.day.bin"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.array([0, 1, 2], dtype="<f4").tofile(path)
    monkeypatch.setattr(setup, "data_path", lambda name: qlib)
    for name in setup.REQUIRED:
        frame = pd.DataFrame({"trade_date": pd.to_datetime(["2026-10-23"])})
        artifact = store.write_parquet(name, frame)
        store.write_manifest(
            DatasetManifest(
                schema_version=1,
                dataset=name,
                provider="fixture",
                quality_grade=QualityGrade.B,
                row_count=1,
                columns=list(frame),
                data_files=[artifact],
                date_range={"start": "2026-10-23", "end": "2026-10-23"},
            )
        )
    return store, qlib


def test_offline_readiness_cannot_attempt_a_connection(local_store, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("readiness attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    store, _ = local_store
    assert setup.readiness(store, verify_hashes=True)["local_research_ready"]
    monkeypatch.setenv("QUANT_RESEARCH_OFFLINE", "1")
    monkeypatch.setattr(setup, "ResearchDataStore", lambda: store)
    assert setup.main(["--offline", "--verify-hashes"]) == 0


@pytest.mark.parametrize("damage", ["manifest", "file", "empty", "size", "invalid_json"])
def test_missing_or_damaged_dataset_fails_readiness(local_store, damage):
    store, _ = local_store
    path = store.manifest_path("daily_valuation")
    manifest = json.loads(path.read_text())
    target = store.root / manifest["data_files"][0]["path"]
    if damage == "manifest":
        path.unlink()
    elif damage == "file":
        target.unlink()
    elif damage == "size":
        target.write_bytes(b"broken")
    elif damage == "invalid_json":
        path.write_text("{")
    else:
        manifest["data_files"] = []
        path.write_text(json.dumps(manifest))
    report = setup.readiness(store)
    assert not report["local_research_ready"]
    assert not report["datasets"]["daily_valuation"]["ready"]


def test_full_verification_detects_same_size_corruption(local_store):
    store, _ = local_store
    path = store.normalized_path("fundamentals_pit")
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 1
    path.write_bytes(raw)
    assert not setup.readiness(store, verify_hashes=True)["local_research_ready"]


def test_new_calendar_requires_rebuilding_daily_state_and_panel(local_store):
    store, qlib = local_store
    (qlib / "calendars/day.txt").write_text("2026-10-22\n2026-10-23\n2026-10-26\n")
    report = setup.readiness(store)
    assert not report["local_research_ready"]
    assert "stale_date_range" in report["datasets"]["price_liquidity_panel"]["problems"]


def test_coverage_threshold_failure_is_not_ready(local_store):
    store, _ = local_store
    path = store.manifest_path("fundamentals_pit")
    manifest = json.loads(path.read_text())
    manifest["checks"] = {"current_core_coverage_passed": False}
    path.write_text(json.dumps(manifest))
    report = setup.readiness(store)
    assert not report["local_research_ready"]
    assert not report["fundamentals_preloaded"]


def test_missing_qlib_feature_fails_readiness(local_store):
    store, qlib = local_store
    (qlib / "features/sh600000/volume.day.bin").unlink()
    assert not setup.readiness(store)["qlib_ready"]
