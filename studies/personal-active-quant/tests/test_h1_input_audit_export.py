"""公共输入审计不能把数值更新误写成已证实的历史回填。"""

import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def exporter():
    path = Path(__file__).resolve().parents[1] / "h1_input_audit_export.py"
    spec = importlib.util.spec_from_file_location("h1_audit_export", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_backfill_requires_initial_date_and_later_final_value_match(exporter):
    comparison = exporter.classify_provider_update(
        "11958811147.26", "11977327023.54", "11977327023.54",
        original_notice="2025-02-22", provider_notice="2025-02-22 00:00:00",
    )
    assert comparison["demonstrated_final_value_backfill"]
    assert comparison["change_from_initial_cny"] == "18515876.28"
    assert not exporter.classify_provider_update(
        "100", "100", "105", original_notice="2025-02-22", provider_notice="2025-02-22"
    )["demonstrated_final_value_backfill"]
    assert not exporter.classify_provider_update(
        "100", "105", "105", original_notice="2025-02-22", provider_notice="2025-04-19"
    )["demonstrated_final_value_backfill"]


def test_private_cache_locations_do_not_enter_public_audit(exporter):
    raw = {"errors": ["incomplete-announcement-search:SH600519"], "input_event_count": 1,
           "ready_for_h1_event_construction": False,
           "events": [{"event_id": "original-1", "document_id": "1222206660",
                       "document_file": "originals/1222206660.pdf",
                       "private_root": "/Users/example/private-cache",
                       "document_url": "https://static.cninfo.com.cn/finalpage/2025-01-03/1222206660.PDF",
                       "value_lower": "85700000000", "status": "incremental-information"}]}
    cleaned = exporter.public_contract_audit(raw)
    assert cleaned["status"] == "input-not-ready"
    assert not cleaned["h1_returns_tested"]
    assert "document_file" not in cleaned["events"][0]
    assert "private_root" not in cleaned["events"][0]
    assert cleaned["events"][0]["document_id"] == "1222206660"


def test_context_amount_requires_its_actual_financial_label(exporter):
    text = "单位：元\n营业总收入 92,485,545,703.86 89,341,177,610.40 3.52%"
    assert exporter.first_amount_after_label(text, "营业总收入") == "92485545703.86"
    with pytest.raises(ValueError, match="financial label"):
        exporter.first_amount_after_label(text, "营业收入")


def test_nonfinite_values_cannot_support_a_backfill_claim(exporter):
    with pytest.raises(ValueError, match="finite"):
        exporter.classify_provider_update("100", "NaN", "105",
                                         original_notice="2025-02-22", provider_notice="2025-02-22")
