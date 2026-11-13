import importlib.util
from pathlib import Path

import pandas as pd
import pytest


def load():
    root = Path(__file__).resolve().parents[4]
    spec = importlib.util.spec_from_file_location("bank_credit_builder", root / "tools/build_bank_credit_snapshot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture():
    return pd.DataFrame([dict(symbol="SH600000", report_date="2024-12-31",
        notice_date="2025-03-29", npl_ratio=1.36, provision_coverage=186.96, cet1_ratio=8.92)])


def test_backup_uses_conservative_publication_boundary_and_not_future_report():
    m = load()
    assert m.records_from_frame(fixture(), "2025-04-29") == []
    assert m.records_from_frame(fixture(), "2025-04-30") == [
        ["600000.XSHG", "2024-12-31", "2025-04-30", 1.36, 186.96, 8.92]]
    future = fixture().assign(report_date="2025-12-31", notice_date="2026-03-31")
    assert m.records_from_frame(future, "2025-12-01") == []


def test_missing_ratios_and_duplicate_reports_cannot_silently_enter_backup():
    m = load()
    with pytest.raises(ValueError):
        m.records_from_frame(fixture().assign(cet1_ratio=float("nan")), "2026-11-12")
    with pytest.raises(ValueError):
        m.records_from_frame(pd.concat([fixture(), fixture()]), "2026-11-12")


def test_builder_replaces_only_single_marked_data_block():
    m = load()
    source = "head\n# BEGIN_CREDIT_BACKUP\nold\n# END_CREDIT_BACKUP\ntail\n"
    updated = m.replace_block(source, [["A", "2024-12-31", "2025-04-30", 1, 200, 9]], "2026-11-12")
    assert updated.startswith("head\n# BEGIN_CREDIT_BACKUP\n")
    assert updated.endswith("# END_CREDIT_BACKUP\ntail\n")
    assert "2026-11-12" in updated and "old" not in updated
    with pytest.raises(ValueError):
        m.replace_block("unmarked", [], "2026-11-12")
