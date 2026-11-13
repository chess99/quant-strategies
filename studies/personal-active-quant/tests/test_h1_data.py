"""H1 原件、事件时序和重复信息的合同测试；不计算投资收益。"""

import copy
import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "h1_data.py"


@pytest.fixture
def module():
    spec = importlib.util.spec_from_file_location("personal_h1_data", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sample(tmp_path):
    events = []
    for index, (kind, date, value) in enumerate([
        ("forecast", "2025-01-10", "100000000"),
        ("express", "2025-02-20", "120000000"),
        ("statement", "2025-04-20", "121000000"),
    ], 1):
        data = f"%PDF-1.4\noriginal-contract-fixture-{index}\n%%EOF\n".encode()
        path = tmp_path / ("document-%d.pdf" % index)
        path.write_bytes(data)
        events.append({
            "event_id": "event-%d" % index,
            "symbol": "SH600519",
            "report_period": "2024-12-31",
            "metric": "parent_net_profit",
            "basis": "cumulative",
            "accounting_scope": "consolidated",
            "kind": kind,
            "document_id": "document-%d" % index,
            "document_url": "https://static.cninfo.com.cn/finalpage/%s/%d.PDF" % (date, index),
            "document_file": path.name,
            "document_sha256": hashlib.sha256(data).hexdigest(),
            "published_at": date + "T00:00:00+08:00",
            "time_precision": "date",
            "observed_at": "2026-11-13T12:00:00+08:00",
            "value_lower": value,
            "value_upper": value,
            "value_unit": "CNY",
            "value_origin": "original-document",
            "value_form": "reported-point",
            "extraction": {"page": 1, "verified": True, "method": "manual-original-check"},
            "version": 1,
            "supersedes_event_id": None,
        })
    coverage = {
        "symbols": ["SH600519"],
        "report_periods": ["2024-12-31"],
        "required_metrics": ["parent_net_profit"],
        "start": "2024-01-01",
        "end": "2025-06-30",
        "selection_rule": "fixed input-feasibility example; no return selection",
        "required_document_kinds": ["forecast", "express", "statement", "operating_update", "correction"],
        "searches": [{
            "symbol": "SH600519", "start": "2024-01-01", "end": "2025-06-30",
            "query_mode": "all-announcements", "reported_total": 3, "received_total": 3,
            "all_pages_received": True, "classification_complete": True,
            "document_ids": [x["document_id"] for x in events],
        }],
        "relevant_documents": [{
            "document_id": x["document_id"], "symbol": x["symbol"],
            "report_period": x["report_period"], "kind": x["kind"],
            "published_at": x["published_at"], "time_precision": x["time_precision"],
            "required_metrics": ["parent_net_profit"],
        } for x in events],
    }
    return events, coverage, tmp_path


def audit(module, sample):
    events, coverage, root = sample
    return module.audit_disclosure_events(events, coverage, artifact_root=root)


def test_complete_original_chain_passes_in_chronological_order(module, sample):
    events, coverage, root = sample
    report = module.audit_disclosure_events(list(reversed(events)), coverage, artifact_root=root)
    assert report["ready_for_h1_event_construction"]
    assert [x["event_id"] for x in report["events"]] == ["event-1", "event-2", "event-3"]
    assert report["events"][0]["first_information_for_metric"]
    assert report["events"][1]["prior_event_id"] == "event-1"


def test_repeated_statement_is_retained_but_excluded_as_new_information(module, sample):
    events, coverage, root = sample
    events[-1]["value_lower"] = events[-1]["value_upper"] = events[-2]["value_lower"]
    result = audit(module, sample)
    assert result["ready_for_h1_event_construction"]
    assert result["events"][-1]["status"] == "repeated-information"
    selected = module.require_incremental_events(events, coverage, artifact_root=root)
    assert [x["event_id"] for x in selected] == ["event-1", "event-2"]


@pytest.mark.parametrize("field", ["document_id", "document_url", "document_sha256", "published_at", "version", "extraction"])
def test_missing_provenance_blocks_event_construction(module, sample, field):
    del sample[0][0][field]
    assert not audit(module, sample)["ready_for_h1_event_construction"]
    with pytest.raises(module.DisclosureContractError):
        module.require_incremental_events(sample[0], sample[1], artifact_root=sample[2])


def test_changed_original_bytes_are_rejected(module, sample):
    (sample[2] / sample[0][0]["document_file"]).write_bytes(b"%PDF-1.4\nchanged")
    assert "document-hash-mismatch" in str(audit(module, sample)["errors"])


def test_artifact_path_cannot_escape_cache(module, sample):
    sample[0][0]["document_file"] = "../outside.pdf"
    assert "unsafe-document-path" in str(audit(module, sample)["errors"])


def test_vendor_current_value_is_not_original_disclosure(module, sample):
    sample[0][0]["value_origin"] = "provider-current"
    assert "non-original-value" in str(audit(module, sample)["errors"])


def test_date_precision_is_available_only_after_that_calendar_day(module, sample):
    event = audit(module, sample)["events"][0]
    assert event["available_after"] == "2025-01-11T00:00:00+08:00"


def test_date_precision_uses_china_calendar_when_source_is_utc(module, sample):
    sample[0][0]["published_at"] = "2025-01-09T16:00:00+00:00"
    sample[1]["relevant_documents"][0]["published_at"] = sample[0][0]["published_at"]
    assert audit(module, sample)["events"][0]["available_after"] == "2025-01-11T00:00:00+08:00"


def test_naive_publication_time_is_rejected(module, sample):
    sample[0][0]["published_at"] = "2025-01-10T18:00:00"
    assert "timezone-required" in str(audit(module, sample)["errors"])


def test_unknown_order_of_different_values_on_same_day_is_rejected(module, sample):
    sample[0][1]["published_at"] = sample[0][0]["published_at"]
    sample[1]["relevant_documents"][1]["published_at"] = sample[0][0]["published_at"]
    assert "ambiguous-publication-order" in str(audit(module, sample)["errors"])


def test_date_and_minute_precision_overlap_cannot_establish_first_event(module, sample):
    sample[0][1].update(published_at="2025-01-10T16:00:00+08:00", time_precision="minute")
    sample[1]["relevant_documents"][1].update(published_at=sample[0][1]["published_at"], time_precision="minute")
    result = audit(module, sample)
    assert not result["ready_for_h1_event_construction"]
    assert "ambiguous-publication-order" in str(result["errors"])


def test_correction_must_link_previous_original_for_same_metric(module, sample):
    event = sample[0][1]
    event.update(kind="correction", version=2, supersedes_event_id="event-1")
    sample[1]["relevant_documents"][1]["kind"] = "correction"
    assert audit(module, sample)["ready_for_h1_event_construction"]
    event["supersedes_event_id"] = "absent-original"
    result = audit(module, sample)
    assert "missing-revision-predecessor" in str(result["errors"])
    assert not result["events"][1]["eligible_new_information"]


def test_correction_cannot_link_another_reporting_period(module, sample):
    sample[0][1].update(kind="correction", version=2, supersedes_event_id="event-1", report_period="2024-09-30")
    assert "revision-chain-mismatch" in str(audit(module, sample)["errors"])


def test_report_date_cannot_be_used_as_publication_date(module, sample):
    sample[0][0]["published_at"] = "2024-12-31T00:00:00+08:00"
    assert "document-publication-mismatch" in str(audit(module, sample)["errors"])


def test_numerical_range_and_currency_are_validated(module, sample):
    sample[0][0]["value_upper"] = "1"
    assert "invalid-value-range" in str(audit(module, sample)["errors"])
    sample[0][0]["value_lower"] = "NaN"
    assert "invalid-value-range" in str(audit(module, sample)["errors"])


@pytest.mark.parametrize("change", [
    {"all_pages_received": False},
    {"classification_complete": False},
    {"received_total": 2},
    {"query_mode": "keyword-only"},
])
def test_partial_announcement_search_cannot_certify_first_disclosure(module, sample, change):
    sample[1]["searches"][0].update(change)
    assert not audit(module, sample)["ready_for_h1_event_construction"]


def test_unparsed_relevant_original_blocks_coverage(module, sample):
    sample[0].pop(1)
    assert "missing-document-metric" in str(audit(module, sample)["errors"])


def test_missing_regular_report_for_one_period_blocks_coverage(module, sample):
    sample[1]["report_periods"].append("2024-09-30")
    assert "missing-period-statement" in str(audit(module, sample)["errors"])


def test_same_event_id_cannot_be_counted_twice(module, sample):
    sample[0].append(copy.deepcopy(sample[0][0]))
    assert "duplicate-event-id" in str(audit(module, sample)["errors"])


def test_capture_time_cannot_precede_original_publication(module, sample):
    sample[0][0]["observed_at"] = "2024-12-01T12:00:00+08:00"
    assert "capture-before-publication" in str(audit(module, sample)["errors"])


def test_unverified_numeric_extraction_blocks_contract(module, sample):
    sample[0][0]["extraction"]["verified"] = False
    assert "unverified-extraction" in str(audit(module, sample)["errors"])


def test_empty_event_identifier_is_rejected(module, sample):
    sample[0][0]["event_id"] = ""
    assert "empty-event-or-document-id" in str(audit(module, sample)["errors"])


def test_original_outside_searched_calendar_window_is_rejected(module, sample):
    sample[1]["end"] = sample[1]["searches"][0]["end"] = "2025-01-31"
    assert "publication-outside-search-window" in str(audit(module, sample)["errors"])


def test_revenue_metric_must_distinguish_total_income_from_operating_revenue(module, sample):
    sample[0][0]["metric"] = "revenue"
    assert "invalid-kind-or-metric" in str(audit(module, sample)["errors"])


def test_parent_only_statements_cannot_mix_with_consolidated_figures(module, sample):
    sample[0][0]["accounting_scope"] = "parent-only"
    assert "unsupported-accounting-scope" in str(audit(module, sample)["errors"])


def test_approximate_disclosure_is_retained_as_approximate(module, sample):
    sample[0][0]["value_form"] = "approximate-point"
    assert audit(module, sample)["events"][0]["value_form"] == "approximate-point"


def test_annual_original_can_restate_a_prior_quarter_at_its_new_publication_time(module, sample):
    events, coverage, _ = sample
    first = copy.deepcopy(events[0])
    first.update(event_id="quarter-original", document_id="quarter-document", kind="statement", report_period="2024-03-31")
    correction = copy.deepcopy(events[-1])
    correction.update(event_id="quarter-correction", kind="correction", report_period="2024-03-31", version=2,
                      supersedes_event_id="quarter-original")
    events.extend([first, correction])
    coverage["report_periods"].append("2024-03-31")
    for event in [first, correction]:
        coverage["relevant_documents"].append({
            **{key: event[key] for key in ["document_id", "symbol", "report_period", "kind", "published_at", "time_precision"]},
            "required_metrics": ["parent_net_profit"],
        })
    coverage["searches"][0]["document_ids"].append("quarter-document")
    coverage["searches"][0].update(reported_total=4, received_total=4)
    result = audit(module, sample)
    assert result["ready_for_h1_event_construction"], result["errors"]
    amendment = next(x for x in result["events"] if x["event_id"] == "quarter-correction")
    assert amendment["available_after"] == "2025-04-21T00:00:00+08:00"
