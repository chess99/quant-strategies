"""新浪独立分红来源：原始表字段、每10股单位和固定覆盖，不计算收益。"""

import importlib.util
import json
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[1] / "h1_sina_actions.py"
SYMBOL = "300679.SZ"
HEADER = """<table id='sharebonus_1'><thead><tr><th colspan='9'>分红</th></tr>
<tr><th>公告日期</th><th colspan='3'>分红方案(每10股)</th><th>进度</th><th>除权除息日</th><th>股权登记日</th><th>红股上市日</th><th>查看详细</th></tr>
<tr><th>送股(股)</th><th>转增(股)</th><th>派息(税前)(元)</th></tr></thead><tbody>"""


@pytest.fixture
def module():
    spec = importlib.util.spec_from_file_location("personal_h1_sina", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def html(*rows):
    return HEADER + "".join("<tr>" + "".join("<td>" + str(x) + "</td>" for x in row) + "</tr>" for row in rows) + "</tbody></table>"


def row(cash="0.00000", bo="0", co="8", status="实施", ex="2018-06-07", ann="2018-05-30", listed="2018-06-07"):
    return [ann, bo, co, cash, status, ex, "2018-06-06", listed, "查看"]


def test_per_ten_units_explicit_zero_and_source_fields(module):
    result = module.parse_sina_dividends(html(row()), SYMBOL)
    event = result["actions"][0]
    assert event["cash_per_share"] == 0 and event["stock_bonus_rate"] == 0
    assert event["capital_conversion_rate"] == .8 and event["share_multiplier"] == 1.8
    assert event["pay_date"] is None
    assert event["share_available_date"] == "2018-06-07" and event["record_date"] == "2018-06-06"
    assert result["records"][0]["raw"]["cash_per_10"] == "0.00000"
    evidence = result["cash_evidence"][(SYMBOL, "2018-06-07")]
    assert evidence["cash_per_share"] == 0 and "money.finance.sina.com.cn" in evidence["source_ref"]
    assert result["source_units"]["cash"] == "gross CNY per 10 pre-action shares"


def test_missing_cells_remain_unknown_and_proposed_rows_not_actions(module):
    result = module.parse_sina_dividends(html(row(cash="--", bo="", listed="--"),
        row(cash="3", status="预案", ex="--", ann="2024-03-01")), SYMBOL)
    event = result["actions"][0]
    assert event["cash_per_share"] is None and event["stock_bonus_rate"] is None
    assert event["share_multiplier"] is None and event["share_available_date"] is None
    assert not result["cash_evidence"] and len(result["records"]) == 2 and len(result["actions"]) == 1


def test_cash_scale_and_unknown_pay_date_are_never_inferred_from_ex_date(module):
    result = module.parse_sina_dividends(html(row(cash="4.74661", bo="0", co="0")), SYMBOL)
    assert result["actions"][0]["cash_per_share"] == pytest.approx(.474661)
    assert result["actions"][0]["pay_date"] is None


def test_conflicting_implemented_cash_is_retained_and_never_chosen_silently(module):
    result = module.parse_sina_dividends(html(row(cash="0"), row(cash="1")), SYMBOL)
    assert len(result["records"]) == 2 and not result["cash_evidence"] and not result["actions"]
    assert all("implemented-action-conflict" in r["audit_flags"] for r in result["records"])


def test_schema_requires_per_ten_gross_cash_unit_and_correct_dividend_table(module):
    result = module.parse_sina_dividends(html(row()).replace("每10股", "每股"), SYMBOL)
    assert result["status"] == "schema-error" and not result["actions"]
    result = module.parse_sina_dividends("<table id='sharebonus_2'><tr><td>配股</td></tr></table>", SYMBOL)
    assert result["status"] == "schema-error"


def test_gbk_and_explicit_numeric_only_and_period_filter(module):
    result = module.parse_sina_dividends(html(row(cash="0元"), row(ex="2017-06-07")).encode("gb18030"), SYMBOL)
    assert len(result["actions"]) == 1 and result["actions"][0]["cash_per_share"] is None
    assert not result["cash_evidence"]
    assert "invalid-cash-per-10" in result["records"][0]["audit_flags"]


def test_scope_is_predefined_vendor_only_or_unknown_cash_stock_and_dated(module):
    audit = {"market": {"corporate_action_reconciliation": {"unresolved_candidates": [
        dict(symbol="SZ300679", ex_date="2018-06-07", status="conflict", vendor_cash_per_share=None, vendor_share_multiplier=1.8),
        dict(symbol="SH600519", ex_date="2020-06-01", status="vendor-only", vendor_cash_per_share=.1, vendor_share_multiplier=1),
        dict(symbol="SZ002415", ex_date="2020-06-01", status="local-only", vendor_cash_per_share=None, vendor_share_multiplier=None),
        dict(symbol="SZ000001", ex_date="2017-06-01", status="vendor-only"),
    ]}}}
    scope = module.select_scope(audit)
    assert scope["symbols"] == ["300679.SZ", "600519.SH"] and scope["candidate_rows"] == 2
    assert scope["scope_sha256"] == module.select_scope(audit)["scope_sha256"]


def test_collection_keeps_all_scope_failures_and_original_html_without_credentials(module, tmp_path):
    calls = []
    class Reply:
        status_code = 200
        headers = {"content-type": "text/html; charset=gbk"}
        def iter_content(self, chunk_size):
            yield html(row()).encode("gb18030")
        def close(self):
            pass
    def transport(url, **kwargs):
        calls.append((url, kwargs))
        if "600519" in url:
            raise OSError("network-down")
        return Reply()
    result = module.collect_sina_actions([SYMBOL, "600519.SH"], tmp_path, transport=transport, workers=1,
        max_attempts=1, minimum_interval=0)
    assert result["scope"]["symbols"] == [SYMBOL, "600519.SH"]
    assert result["coverage"]["success"] == 1 and result["coverage"]["failed"] == 1
    assert (tmp_path / "300679.html").exists() and not (tmp_path / "600519.html").exists()
    assert len(result["sources"]) == 2
    assert calls[0][1]["allow_redirects"] is False and calls[0][1]["verify"] is True
    assert result["cash_evidence"][(SYMBOL, "2018-06-07")]["cash_per_share"] == 0
    assert len(json.loads((tmp_path / "sources.json").read_text())) == 2


def test_scope_adds_real_cross_source_conflicts_but_excludes_float_representation_only(module):
    rows = [dict(symbol="SH600519", ex_date="2020-06-01", status="conflict", reasons=[reason],
                 vendor_cash_per_share=.3, vendor_share_multiplier=1., local_cash_per_share=.31,
                 local_share_multiplier=1.) for reason in ["local-vendor-cash-conflict", "cash_per_share-conflict"]]
    rows.append(dict(symbol="SZ002415", ex_date="2020-06-01", status="conflict", reasons=["share_multiplier-conflict"]))
    result = module.select_scope({"corporate_action_reconciliation": {"unresolved_candidates": rows}})
    assert result["symbols"] == ["002415.SZ", "600519.SH"] and result["candidate_rows"] == 2
    assert len(result["candidate_records"]) == 2 and result["candidate_records_sha256"]
    assert all(r["selection_reasons"] for r in result["candidate_records"])


def test_offline_loader_restores_tuple_cash_keys_and_validates_original_html(module, tmp_path):
    (tmp_path / "300679.html").write_text(html(row()), encoding="gb18030")
    module.collect_sina_actions([SYMBOL], tmp_path, minimum_interval=0)
    saved = json.loads((tmp_path / "cash-evidence.json").read_text())
    assert isinstance(saved, list) and saved[0]["share_multiplier"] == 1.8
    result = module.load_sina_actions(tmp_path, {"symbols": [SYMBOL], "start": "2018-01-02", "end": "2026-10-23"})
    assert result["cash_evidence"][(SYMBOL, "2018-06-07")]["cash_per_share"] == 0
    assert result["scope_summary"]["success"] == 1 and result["scope_summary"]["failed"] == 0
    (tmp_path / "300679.html").write_text("changed raw source")
    altered = module.load_sina_actions(tmp_path)
    assert not altered["cash_evidence"] and not altered["actions"]
    assert altered["scope_summary"]["failed"] == 1


def test_offline_loader_rejects_changed_scope_and_derived_json(module, tmp_path):
    (tmp_path / "300679.html").write_text(html(row()), encoding="gb18030")
    module.collect_sina_actions([SYMBOL], tmp_path, minimum_interval=0)
    with pytest.raises(ValueError, match="scope"):
        module.load_sina_actions(tmp_path, {"symbols": ["600519.SH"], "start": "2018-01-02", "end": "2026-10-23"})
    (tmp_path / "cash-evidence.json").write_text("[]")
    with pytest.raises(ValueError, match="hash"):
        module.load_sina_actions(tmp_path)


def test_cli_fixed_scope_is_preserved_without_deriving_from_resolved_audit(module, tmp_path, monkeypatch):
    import sys
    declared = module.select_scope({"corporate_action_reconciliation": {"unresolved_candidates": [
        dict(symbol="SZ300679", ex_date="2018-06-07", status="vendor-only")]}})
    fixed = tmp_path / "fixed.json"
    fixed.write_text(json.dumps(declared))
    output = tmp_path / "cache"
    monkeypatch.setattr(module, "select_scope", lambda *a: pytest.fail("fixed scope was rederived"))
    received = []
    def collect(symbols, directory, **kwargs):
        assert json.loads((directory / "scope-evidence.json").read_text()) == declared
        assert kwargs["start"] == declared["start"] and kwargs["end"] == declared["end"]
        received.append(symbols)
        return dict(coverage={"success": 1, "failed": 0}, cash_evidence={}, actions=[])
    monkeypatch.setattr(module, "collect_sina_actions", collect)
    monkeypatch.setattr(sys, "argv", ["h1_sina_actions.py", "--scope-file", str(fixed), "--output", str(output)])
    assert module.main() == 0 and received == [declared["symbols"]]
    monkeypatch.setattr(sys, "argv", ["h1_sina_actions.py", "--scope-file", str(fixed), "--prepared-audit", "new.json"])
    with pytest.raises(SystemExit):
        module.main()


@pytest.mark.parametrize("damaged", ["scope_sha256", "candidate_records_sha256"])
def test_cli_rejects_fixed_scope_or_detail_hash_before_any_collection(module, tmp_path, monkeypatch, damaged):
    import sys
    declared = module.select_scope({"corporate_action_reconciliation": {"unresolved_candidates": [
        dict(symbol="SZ300679", ex_date="2018-06-07", status="vendor-only")]}})
    declared[damaged] = "changed"
    fixed = tmp_path / "fixed.json"
    fixed.write_text(json.dumps(declared))
    monkeypatch.setattr(module, "collect_sina_actions", lambda *a, **kw: pytest.fail("invalid declaration collected"))
    monkeypatch.setattr(sys, "argv", ["h1_sina_actions.py", "--scope-file", str(fixed), "--output", str(tmp_path / "cache")])
    with pytest.raises(ValueError, match="hash"):
        module.main()
    assert not (tmp_path / "cache/scope-evidence.json").exists()
