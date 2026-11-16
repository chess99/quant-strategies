"""宽财务缓存恢复保留版本和请求覆盖，不选择收益样本。"""

import hashlib
import json

import pytest

from quant_research.factors.input_cache import load_cached_income


FIELDS = ["ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "comp_type",
          "n_income_attr_p", "n_income", "revenue", "oper_cost", "operate_profit"]


def write(tmp_path, name, *, status="success", first="20180101", last="20181231",
          kind="1", symbol="600000.SH", rows=None):
    payload = {"api_name": "income", "status": status,
        "params": {"ts_code": symbol, "report_type": kind, "start_date": first, "end_date": last},
        "response_fields": FIELDS, "items": rows or []}
    path = tmp_path / (hashlib.sha256(name.encode()).hexdigest() + ".json")
    path.write_text(json.dumps(payload))


def row(profit=10, kind="1", symbol="600000.SH"):
    return [symbol, "20180301", "20180301", "20171231", kind, "1", profit, 12, 100, 70, 20]


def test_full_width_needed_by_initial_batch_is_retained_and_conflicts_not_overwritten(tmp_path):
    write(tmp_path, "a", rows=[row()])
    write(tmp_path, "b", rows=[row(), row(11)])
    write(tmp_path, "c", kind="4", rows=[row(12, kind="4")])
    result = load_cached_income(tmp_path, symbols=["SH600000"], start="20180101", end="20181231")
    assert result.audit["request_scope_complete"]
    assert len(result.records) == 3
    assert {x["n_income_attr_p"] for x in result.records} == {10, 11, 12}
    assert all(x["n_income"] == 12 and x["oper_cost"] == 70 for x in result.records)
    assert result.audit["duplicate_projected_rows"] == 1
    assert "cache_files" not in result.audit


def test_truncated_parent_never_establishes_coverage_but_successful_subwindows_do(tmp_path):
    write(tmp_path, "parent", status="potential_truncation", rows=[row()])
    write(tmp_path, "first", first="20180101", last="20180630", rows=[row()])
    partial = load_cached_income(tmp_path, symbols=["600000.SH"], start="20180101", end="20181231")
    assert not partial.audit["request_scope_complete"]
    write(tmp_path, "second", first="20180701", last="20181231", status="empty")
    write(tmp_path, "adjusted", kind="4", status="empty")
    complete = load_cached_income(tmp_path, symbols=["600000.SH"], start="20180101", end="20181231")
    assert complete.audit["request_scope_complete"]
    assert complete.audit["input_version"] != partial.audit["input_version"]


def test_missing_company_request_remains_an_explicit_gap(tmp_path):
    write(tmp_path, "a", rows=[row()])
    out = load_cached_income(tmp_path, symbols=["SH600000", "SZ000001"], start="20180101", end="20181231")
    assert not out.audit["request_scope_complete"]
    assert any(x["symbol"] == "SZ000001" for x in out.audit["coverage_gaps"])


def test_record_outside_declared_request_or_corrupt_schema_is_rejected(tmp_path):
    write(tmp_path, "a", rows=[row(symbol="000001.SZ")])
    with pytest.raises(ValueError, match="request"):
        load_cached_income(tmp_path)


def test_later_available_version_is_not_loaded_into_earlier_input_as_of(tmp_path):
    values = row()
    values[2] = "20200301"
    write(tmp_path, "a", rows=[values])
    out = load_cached_income(tmp_path, start="20180101", end="20181231")
    assert not out.records
    assert out.audit["after_as_of_rows"] == 1
    assert len(out.disclosure_barriers) == 1
    barrier = out.disclosure_barriers[0]
    assert barrier["ann_date"] == "20180301" and barrier["end_date"] == "20171231"
    assert "f_ann_date" not in barrier and "n_income_attr_p" not in barrier


def test_unrelated_summary_file_is_not_a_response_and_no_machine_paths_escape(tmp_path):
    (tmp_path / "progress.json").write_text('{"token":"must-not-be-read-as-data"}')
    write(tmp_path, "a", status="empty")
    out = load_cached_income(tmp_path, symbols=["SH600000"], start="20180101", end="20181231")
    assert str(tmp_path) not in json.dumps(out.audit)
    assert out.audit["request_status_counts"] == {"empty": 1}


def test_future_amount_change_cannot_change_known_disclosure_barrier(tmp_path):
    values = row()
    values[2] = "20200301"
    write(tmp_path, "a", rows=[values])
    before = load_cached_income(tmp_path, start="20180101", end="20181231")
    changed = list(values)
    changed[6:11] = [99999, -50000, 1e20, 99, -800]
    write(tmp_path, "a", rows=[changed])
    after = load_cached_income(tmp_path, start="20180101", end="20181231")
    assert before.disclosure_barriers == after.disclosure_barriers
    assert before.audit["input_version"] == after.audit["input_version"]


def test_adjusted_report_and_impossible_early_date_do_not_fabricate_initial_disclosures(tmp_path):
    values = row(kind="4")
    values[2] = "20200301"
    write(tmp_path, "adjusted", kind="4", rows=[values])
    impossible = row()
    impossible[1] = "20160101"
    impossible[2] = "20200301"
    write(tmp_path, "impossible", rows=[impossible])
    out = load_cached_income(tmp_path, start="20160101", end="20181231")
    assert not out.disclosure_barriers
    assert out.audit["invalid_initial_timing_rows"] == 1


def test_type5_requires_explicit_dataset_scope_and_preserves_request_gaps(tmp_path):
    write(tmp_path, "current", rows=[row()])
    write(tmp_path, "adjusted", kind="4", status="empty")
    write(tmp_path, "original", kind="5", rows=[row(9, kind="5")])
    old = load_cached_income(tmp_path, symbols=["SH600000"], start="20180101", end="20181231")
    assert len(old.records) == 1
    new = load_cached_income(tmp_path, symbols=["SH600000"], start="20180101", end="20181231",
                             report_types=("1", "4", "5"))
    assert new.audit["request_scope_complete"] and len(new.records) == 2
    assert new.audit["requested_report_types"] == ["1", "4", "5"]
    assert old.audit["input_version"] != new.audit["input_version"]
    missing = load_cached_income(tmp_path, symbols=["SH600000", "SZ000001"], start="20180101", end="20181231",
                                 report_types=("1", "4", "5"))
    assert any(r["symbol"] == "SZ000001" and r["report_type"] == "5" for r in missing.audit["coverage_gaps"])
