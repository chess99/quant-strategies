"""复验中国核电2018Q3的已核type5行；只读本地材料，无网络或凭据读取。

金额与表格列已由原件人工核对。本脚本重复核身份、精确十进制金额、版本差额
和可选PDF指纹，不把字符串匹配或文件指纹冒称独立的PDF表格提取。
"""
import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MONEY_FIELDS = ("revenue", "oper_cost", "operate_profit", "n_income", "n_income_attr_p")


def _number(value):
    if value is None or isinstance(value, bool):
        raise ValueError("missing or invalid reviewed monetary field")
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("invalid reviewed monetary field") from None
    if not number.is_finite():
        raise ValueError("nonfinite reviewed monetary field")
    return number


def verify_row(row, review):
    expected = review["probe_identity"]
    required = {"ts_code": expected["ts_code"], "end_date": expected["period"],
                **{key: expected[key] for key in ("report_type", "comp_type", "ann_date", "f_ann_date")}}
    for key, value in required.items():
        actual = row.get(key)
        if key in {"report_type", "comp_type"}:
            if _number(actual) != _number(value):
                raise ValueError("reviewed row identity differs: " + key)
        elif str(actual) != value:
            raise ValueError("reviewed row identity differs: " + key)
    checks = {item["field"]: item for item in review["field_checks"]}
    if set(checks) != set(MONEY_FIELDS):
        raise ValueError("review does not cover exactly five fields")
    for field in MONEY_FIELDS:
        if _number(row.get(field)) != _number(checks[field]["original_cny"]):
            raise ValueError("cached amount differs from original evidence: " + field)
    return len(checks)


def verify(review_path, probe_dir, pdf_dir=None):
    review = json.loads(Path(review_path).read_text(encoding="utf-8"))
    identity = review["probe_identity"]
    requested = {key: identity[key] for key in ("ts_code", "period", "report_type")}
    candidates, exact_fingerprints = [], set()
    for path in sorted(Path(probe_dir).glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        request = record.get("request", {})
        if request.get("api_name") != "income" or request.get("params") != requested:
            continue
        if record.get("status") != "success" or record.get("api_code") != 0:
            raise ValueError("reviewed probe is not a successful exact query")
        fields = record.get("response_fields", [])
        if len(fields) != len(set(fields)):
            raise ValueError("duplicate cached field identity")
        for values in record.get("items", []):
            if not isinstance(values, list) or len(values) != len(fields):
                raise ValueError("invalid cached row shape")
            row = dict(zip(fields, values))
            if str(row.get("ann_date")) != identity["ann_date"] or str(row.get("f_ann_date")) != identity["f_ann_date"]:
                continue
            verify_row(row, review)
            candidates.append(row)
            exact_fingerprints.add(hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest())
    if not candidates or review["probe_evidence"]["row_sha256"] not in exact_fingerprints:
        raise ValueError("the exact reviewed original-date row was not recovered")
    original = review["version_chain"][0]["values_cny"]
    correction = review["version_chain"][1]
    for field, difference in correction["changes_cny"].items():
        if _number(original[field]) + _number(difference) != _number(correction["changed_fields_cny"][field]):
            raise ValueError("correction amount does not reconcile")
    fingerprints_checked = 0
    if pdf_dir is not None:
        for name in ("original_document", "correction_document", "later_comparative_document"):
            document = review[name]
            path = Path(pdf_dir) / (document["document_id"] + ".pdf")
            if hashlib.sha256(path.read_bytes()).hexdigest() != document["content_sha256"]:
                raise ValueError("source PDF differs from the manually reviewed original")
            fingerprints_checked += 1
    return {"status": "passed", "scope": "reviewed-original-row-only",
            "original_date_rows_checked": len(candidates), "exact_money_fields": len(MONEY_FIELDS),
            "pdf_fingerprints_checked": fingerprints_checked,
            "original_available_at": review["time_contract"]["available_at"],
            "correction_available_at": review["time_contract"]["correction_available_at"],
            "runtime_projection_applied_by_this_verifier": False,
            "whole_vendor_vintage_verified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=HERE / "inputs/type5-q3-original-review.json")
    parser.add_argument("--probe-dir", type=Path,
                        default=ROOT / "data/quant-research/experiments/factor-research/type5-probes")
    parser.add_argument("--pdf-dir", type=Path, help="可选；核对三份已审原件的字节指纹")
    args = parser.parse_args()
    try:
        result = verify(args.review, args.probe_dir, args.pdf_dir)
    except (ValueError, OSError, KeyError, TypeError):
        print("复验未通过：已核原件、缓存行或版本差额不一致。")
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
