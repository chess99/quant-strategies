"""固定格式试验的失败保留、分类与保守定位测试，不计算收益。"""

import importlib.util
import hashlib
import json
import sys
from pathlib import Path

import pytest


@pytest.fixture
def module():
    path = Path(__file__).resolve().parents[1] / "h1_format_probe.py"
    spec = importlib.util.spec_from_file_location("h1_format_probe", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def row(title, document_id="123", **updates):
    return {"secCode": "600079", "orgId": "org", "announcementId": document_id,
            "announcementTitle": title, "announcementTime": 1556553600000,
            "adjunctUrl": "finalpage/2019-04-30/%s.PDF" % document_id,
            "adjunctType": "PDF", **updates}


def test_missing_historical_industry_stops_selection(module):
    with pytest.raises(ValueError, match="missing-historical-industry"):
        module.select_sample(["SH600001", "SH600002"], [{
            "symbol": "SH600001", "classification": "sw_l1", "industry_code": "370000",
            "start_date": "2010-01-01", "end_date": "2099-12-31"}], "2018-01-02")


def test_current_industry_cannot_fill_history(module):
    with pytest.raises(ValueError, match="missing-historical-industry"):
        module.select_sample(["SH600001"], [{
            "symbol": "SH600001", "classification": "eastmoney-current-proxy",
            "industry_code": "370000", "start_date": "2010-01-01",
            "end_date": "2099-12-31"}], "2018-01-02")


def test_selection_is_stable_under_input_order_and_ties(module):
    rows = [{"symbol": "SH%06d" % (i + j * 10), "classification": "sw_l1",
             "industry_code": code, "start_date": "2010-01-01", "end_date": "2099-12-31"}
            for j, code in enumerate(["370000", "270000", "480000"])
            for i in range(1, 5)]
    symbols = [r["symbol"] for r in rows]
    a = module.select_sample(symbols, rows, "2018-01-02", industry_count=2)
    b = module.select_sample(symbols[::-1], rows[::-1], "2018-01-02", industry_count=2)
    assert a == b
    assert [x["industry_code"] for x in a] == ["270000", "370000"]
    assert all(len(x["selected_symbols"]) == 3 for x in a)


def test_revised_report_is_never_original_statement(module):
    r = module.classify_announcement(row("2018年年度报告（更正后）"), [2018])
    assert r["kind"] == "correction"
    assert r["underlying_kind"] == "statement"
    assert not r["base_candidate"]
    assert r["manual_review_required"]


@pytest.mark.parametrize("title", [
    "关于2021年年度报告预约披露时间变更的公告", "关于举行2018年年度报告网上说明会的通知",
    "2018年度持续督导年度报告书", "2018年年度报告问询函的回复", "董事会关于2018年年度报告的说明",
])
def test_report_related_attachment_does_not_replace_original_statement(module, title):
    assert not module.classify_announcement(row(title), [2018, 2021])["base_candidate"]


@pytest.mark.parametrize("title", ["金发科技2024年第一季度报告", "人福医药2021年年度报告",
                                  "浙江华海药业股份有限公司2021年一季度报告"])
def test_company_short_name_and_one_quarter_report_titles_remain_candidates(module, title):
    assert module.classify_announcement(row(title), [2021, 2024])["base_candidate"]


def test_industry_priority_is_fixed_first_company_earliest_year_q1_and_fy(module):
    protocol = {"selected_industries": [{"selected_symbols": ["SH600001", "SH600002", "SH600003"]}],
                "reports": {"report_years": [2018, 2021, 2024]}}
    assert module.priority_report_keys(protocol) == {("SH600001", "2018-03-31"),
                                                    ("SH600001", "2018-12-31")}


def test_withdrawn_or_updated_full_report_does_not_become_original(module):
    for title in ["2018年年度报告（已取消）", "2018年第一季度报告全文（更新后）"]:
        result = module.classify_announcement(row(title), [2018])
        assert not result["base_candidate"]
        assert result["manual_review_required"]


def test_withdrawn_earlier_report_blocks_automatic_replacement(module):
    protocol = {"samples": [{"symbol": "SH600079"}], "reports": {
        "report_years": [2018], "periods": {"FY": "12-31"}}}
    withdrawn = module.classify_announcement(row("2018年年度报告（已取消）"), [2018])
    replacement = module.classify_announcement(row("2018年年度报告", "456",
        announcementTime=1556640000000, adjunctUrl="finalpage/2019-05-01/456.PDF"), [2018])
    result = module.report_slots(protocol, [withdrawn, replacement])[0]
    assert result["status"] == "unresolved-original-version-chain"
    assert result["document_id"] is None


def test_summary_and_english_are_retained_but_do_not_fill_base_slot(module):
    for title in ["2018年年度报告摘要", "2018年年度报告（英文版）", "2018年第一季度报告正文"]:
        r = module.classify_announcement(row(title), [2018])
        assert r["kind"] == "statement"
        assert not r["base_candidate"]


def test_duplicate_pagination_repaired_by_nonoverlapping_date_windows(module):
    def fetch(start, end):
        if start != end:
            return [row("a", "1"), row("a", "1")], 2
        return [row("a", "1" if start == "2019-04-29" else "2")], 1
    rows, audit = module.repair_directory(fetch, "2019-04-29", "2019-04-30", "600079")
    assert [r["announcementId"] for r in rows] == ["1", "2"]
    assert audit["pagination_repaired"]
    assert audit["reported_total"] == audit["received_total"] == 2


def test_single_day_duplicate_directory_is_not_silently_deduplicated(module):
    with pytest.raises(ValueError, match="duplicate-document-id"):
        module.repair_directory(lambda start, end: ([row("a"), row("b")], 2),
                                "2019-04-30", "2019-04-30", "600079")


def test_classification_failure_marks_window_failed_without_partial_documents(module, tmp_path, monkeypatch):
    protocol = {"samples": [{"symbol": "SH600079"}], "network": {}, "reports": {
        "report_years": [2018], "metadata_windows": [{"report_year": 2018,
        "start": "2018-01-01", "end": "2019-06-30"}]}}
    folder = tmp_path / "metadata"
    folder.mkdir()
    (folder / "600079-lookup.json").write_text(json.dumps([{"code": "600079", "orgId": "org"}]))
    (folder / "600079-2018-page-001.json").write_text(json.dumps({"totalAnnouncement": 2,
        "announcements": [row("a", "1"), row("b", "2")]}))
    original = module.classify_announcement
    def classify(item, years):
        if item["announcementId"] == "2":
            raise ValueError("classification-failed")
        return original(item, years)
    monkeypatch.setattr(module, "classify_announcement", classify)
    module.collect_metadata(protocol, tmp_path)
    inventory = json.loads((tmp_path / "metadata-inventory.json").read_text())
    assert inventory["searches"][0]["status"] == "failed"
    assert inventory["documents"] == []


def test_metadata_small_batch_preserves_previously_completed_other_companies(module, tmp_path):
    protocol = {"samples": [{"symbol": "SH600079"}, {"symbol": "SH600080"}], "network": {},
        "reports": {"report_years": [2018], "metadata_windows": [{"report_year": 2018,
        "start": "2018-01-01", "end": "2019-06-30"}]}}
    module.write_json(tmp_path / "metadata-inventory.json", {"searches": [{"symbol": "SH600080",
        "report_year": 2018, "status": "complete"}], "documents": []})
    module.write_json(tmp_path / "metadata/600079-lookup.json", [{"code": "600079", "orgId": "org"}])
    module.write_json(tmp_path / "metadata/600079-2018-page-001.json", {"totalAnnouncement": 0,
        "announcements": []})
    module.collect_metadata(protocol, tmp_path, sample_limit=1)
    inventory = module.read_json(tmp_path / "metadata-inventory.json")
    assert len(inventory["searches"]) == 2
    assert {s["symbol"] for s in inventory["searches"]} == {"SH600079", "SH600080"}


def test_stale_extraction_is_not_counted_after_original_corruption(module, tmp_path):
    protocol = {"samples": [{"symbol": "SH600079"}], "reports": {"report_years": [2018],
        "periods": {"FY": "12-31"}, "metadata_windows": [{}]}}
    digest = hashlib.sha256(b"%PDF-original").hexdigest()
    module.write_json(tmp_path / "metadata-inventory.json", {"searches": [], "documents": []})
    module.write_json(tmp_path / "original-inventory.json", {"documents": {"123": {
        "symbol": "SH600079", "report_period": "2018-12-31", "document_id": "123",
        "status": "downloaded", "document_sha256": digest, "document_file": "originals/123.pdf"}}})
    module.write_json(tmp_path / "extracted/123.json", {"document_id": "123", "status": "extracted",
        "document_sha256": digest, "text_extractable": True, "both_metrics_located": True})
    (tmp_path / "originals").mkdir()
    (tmp_path / "originals/123.pdf").write_bytes(b"corrupted")
    result = module.summarize(protocol, tmp_path)
    assert result["downloaded_count"] == result["extracted_count"] == 0
    assert any(f["reason"] == "document-hash-mismatch" for f in result["failures"])


def test_operating_announcement_and_unspecified_correction_are_retained(module):
    r = module.classify_announcement(row("2018年度主要经营数据公告"), [2018])
    assert r["kind"] == "operating_update"
    assert r["report_period"] == "2018-12-31"
    r = module.classify_announcement(row("关于会计差错更正及追溯调整的公告"), [2018])
    assert r["kind"] == "correction" and r["report_period"] is None
    assert r["download_candidate"]


def test_conflicting_announcement_and_path_dates_are_retained_as_error(module):
    r = module.classify_announcement(row("2018年年度报告",
        announcementTime=1556467200000), [2018])
    assert "announcement-path-date-mismatch" in r["errors"]
    assert r["time_precision"] == "date"
    assert r["available_after"] == "2019-04-30T00:00:00+08:00"
    assert not r["base_candidate"]


def test_incomplete_or_duplicate_directory_rejected(module):
    with pytest.raises(ValueError, match="directory-count-mismatch"):
        module.validate_directory([row("2018年年度报告")], 2, "600079")
    with pytest.raises(ValueError, match="duplicate-document-id"):
        module.validate_directory([row("a"), row("b")], 2, "600079")
    with pytest.raises(ValueError, match="unexpected-security"):
        module.validate_directory([row("a", secCode="600080")], 1, "600079")


def test_unsafe_original_url_rejected(module):
    for url in ["https://example.com/a.pdf", "http://static.cninfo.com.cn/a.pdf",
                "https://static.cninfo.com.cn/../../a.pdf"]:
        with pytest.raises(ValueError, match="unsafe-original-url"):
            module.validate_original_url(url)


def test_original_stream_size_limit_and_not_pdf_fail(module):
    with pytest.raises(ValueError, match="original-size-limit"):
        module.read_original_chunks([b"%PDF-1.4", b"x" * 20], 10)
    with pytest.raises(ValueError, match="not-pdf-original"):
        module.read_original_chunks([b"<html>oops</html>"], 100)


def test_anchor_candidates_never_claim_numerical_correctness(module):
    text = "单位：万元\n本期 上年同期 调整前 调整后\n归属于上市公司股东的净利润 12.35 11.28 11.29\n归属于上市公司股东的扣除非经常性损益的净利润 10.28 9.16\n同一控制下企业合并"
    r = module.locate_metric_candidates([{"page": 1, "text": text}])
    assert r["text_extractable"]
    assert set(r["metrics_with_candidates"]) == {"parent_net_profit", "deducted_parent_net_profit"}
    assert r["numerically_verified"] is False
    assert "restatement-or-adjustment" in r["manual_review_reasons"]
    assert "comparative-columns-need-verification" in r["manual_review_reasons"]
    assert r["candidates"][0]["page"] == 1


def test_missing_reports_remain_in_denominator_and_same_day_order_ambiguous(module):
    protocol = {"samples": [{"symbol": "SH600079"}], "reports": {
        "report_years": [2018], "periods": {"FY": "12-31", "Q1": "03-31"}}}
    rows = [module.classify_announcement(row("2018年年度报告", str(i)), [2018])
            for i in [123, 124]]
    r = module.report_slots(protocol, rows)
    assert len(r) == 2
    assert {x["status"] for x in r} == {"missing-directory-candidate", "ambiguous-first-publication"}
