"""离线核对旧 Amihud 两主账的58个持有权益键，不运行策略或账户。

只验证既有持仓路径的最小输入样本，不缩减六相位回放的全主板信号池。
官方原件的人工逐页结论绑定PDF指纹；未取得相同原件时不应用该结论。
"""

import argparse
from collections import Counter
from copy import deepcopy
from decimal import Decimal, InvalidOperation
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quant_research.data.store import ResearchDataStore


HERE = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "data/quant-research/experiments/personal-active-quant/h1-tushare"
DEFAULT_WORK = ROOT / "data/quant-research/experiments/factor-research/amihud-action-census"
READINESS = HERE / "inputs/amihud-replay-readiness.json"
FIELDS = ("cash_per_share", "share_multiplier", "record_date", "pay_date", "share_available_date",
          "stock_bonus_rate", "capital_conversion_rate", "bonus_tax_par_value_per_share",
          "bonus_tax_basis_source_ref")
DATES = {"record_date", "pay_date", "share_available_date"}

# 页码为PDF物理页。内容经全文抽取及关键完整页视觉核对，下载只是取得原件。
ORIGINAL_DOCUMENTS = [
    dict(id="600540-2015-implementation", file="600540-1201755532.pdf",
         url="https://static.cninfo.com.cn/finalpage/2015-11-06/1201755532.PDF",
         sha256="02f71a0984aa3d2d8a6698926c494cce8dd85d11d48b5ace5091e644c7237571",
         published_on="2015-11-06", pages=[1, 2, 3],
         finding="完整实施方案仅资本公积每股转增0.3，不派现金、不送红股；登记11月12日、除权11月13日、上市11月16日。零现金是完整方案与本地0的核对结论，并非将TS空值视为0。"),
    dict(id="603938-2020-implementation", file="603938-1209712656.pdf",
         url="https://static.cninfo.com.cn/finalpage/2021-04-17/1209712656.PDF",
         sha256="b895feb0145520e33fd3e40b099ff09f3b3e6d83abd283b5e7ce3bc356ee2868",
         published_on="2021-04-17", pages=[1, 2, 3],
         finding="每股现金0.08、送红股0.3；登记4月22日、除息及派现4月23日、红股上市4月26日。QFII税后现金0.042与送股计税相互印证。"),
    dict(id="603938-ipo-par-value", file="603938-1203616562.pdf",
         url="https://static.cninfo.com.cn/finalpage/2017-06-15/1203616562.PDF",
         sha256="5646e7435ca5961335f16ecdeb29a82d8bfabf8f5917c189ac5cb8686429988f",
         published_on="2017-06-15", pages=[29],
         finding="首次公开发行股票招股说明书摘要第二节明列：每股面值人民币1.00元；用于普通A股送红股税基，不使用发行价或净资产。"),
    dict(id="603158-2020-implementation", file="603158-1210238634.pdf",
         url="https://static.cninfo.com.cn/finalpage/2021-06-16/1210238634.PDF",
         sha256="f4a3788434d1c8b50ed4436d53288858bdfb2be444c94e82b7d200549868484b",
         published_on="2021-06-16", pages=[1, 2, 3],
         finding="登记股东每股实际权益为现金0.15、送红股0.4；登记6月21日、除息及派现6月22日、上市6月23日。0.1470与0.3920用于全股本除权参考价，不能替代个户权益。"),
    dict(id="603158-charter-par-value", file="603158-1209859152.pdf",
         url="https://static.cninfo.com.cn/finalpage/2021-04-29/1209859152.PDF",
         sha256="d9807e0e799b396a85976bb129d1a93bffc2ffeaf4f47d842627b6da9223e6d9",
         published_on="2021-04-29", pages=[5],
         finding="公司章程第十八条明列普通股每股面值一元；实施公告QFII税后现金0.095与送股按面值计税相符。"),
]
DOCS = {doc["id"]: doc for doc in ORIGINAL_DOCUMENTS}
ORIGINAL_FACTS = {
    "SH600540@2015-11-13": dict(
        documents=["600540-2015-implementation"],
        terms=dict(cash_per_share=0., share_multiplier=1.3, record_date="2015-11-12", pay_date=None,
                   share_available_date="2015-11-16", stock_bonus_rate=0., capital_conversion_rate=.3)),
    "SH603938@2021-04-23": dict(
        documents=["603938-2020-implementation", "603938-ipo-par-value"],
        terms=dict(cash_per_share=.08, share_multiplier=1.3, record_date="2021-04-22", pay_date="2021-04-23",
            share_available_date="2021-04-26", stock_bonus_rate=.3, capital_conversion_rate=0.,
            bonus_tax_par_value_per_share=1., bonus_tax_basis_source_ref=DOCS["603938-ipo-par-value"]["url"])),
    "SH603158@2021-06-22": dict(
        documents=["603158-2020-implementation", "603158-charter-par-value"],
        terms=dict(cash_per_share=.15, share_multiplier=1.4, record_date="2021-06-21", pay_date="2021-06-22",
            share_available_date="2021-06-23", stock_bonus_rate=.4, capital_conversion_rate=0.,
            bonus_tax_par_value_per_share=1., bonus_tax_basis_source_ref=DOCS["603158-charter-par-value"]["url"])),
}


def self_test():
    """有限合成错误用例；不读取市场缓存或计算投资收益。"""
    base = dict(cash_per_share=0., share_multiplier=1.3, record_date=None, pay_date=None,
        share_available_date=None, stock_bonus_rate=None, capital_conversion_rate=None,
        bonus_tax_par_value_per_share=None, bonus_tax_basis_source_ref=None)
    fact = dict(cash_per_share=0., share_multiplier=1.3, record_date="2015-11-12", pay_date=None,
        share_available_date="2015-11-16", stock_bonus_rate=0., capital_conversion_rate=.3)
    versions = [dict(cash_dividend_per_pre_action_share=None, share_multiplier="1.3",
        record_date="2015-11-12", cash_available_date=None, share_available_date="2015-11-16",
        stock_bonus_rate="0", capital_conversion_rate="0.3")]
    terms, problems = reviewed_terms(base, versions, ["vendor-unknown-or-invalid-terms"], fact)
    assert not problems and not term_problems(terms, "2015-11-13")
    changed = deepcopy(versions); changed[0]["cash_dividend_per_pre_action_share"] = "0.1"
    assert reviewed_terms(base, changed, ["vendor-unknown-or-invalid-terms"], fact)[1]
    changed = deepcopy(versions); changed[0]["record_date"] = "2015-11-11"
    assert reviewed_terms(base, changed, [], fact)[1]
    assert reviewed_terms(base, versions, ["vendor-implemented-conflict"], fact)[1]
    assert reviewed_terms(base, versions, ["vendor-unknown-or-invalid-terms"], None)[1]
    cash = dict(cash_per_share=.1, share_multiplier=1., record_date="2021-04-22",
                pay_date="2021-04-23", share_available_date=None)
    assert not term_problems(cash, "2021-04-23")
    bad = dict(cash, record_date="2021-04-23")
    assert "record-date-missing-or-invalid" in term_problems(bad, "2021-04-23")
    bonus = dict(cash, share_multiplier=1.3, stock_bonus_rate=.3, capital_conversion_rate=0.,
                 share_available_date="2021-04-26")
    assert "bonus-tax-basis-missing" in term_problems(bonus, "2021-04-23")
    assert not term_problems(dict(bonus, bonus_tax_par_value_per_share=1.,
        bonus_tax_basis_source_ref="https://static.cninfo.com.cn/original.PDF"), "2021-04-23")
    assert term_problems(dict(bonus, stock_bonus_rate=.2, bonus_tax_par_value_per_share=1.,
        bonus_tax_basis_source_ref="https://static.cninfo.com.cn/original.PDF"), "2021-04-23")
    assert "share-availability-missing-or-invalid" in term_problems(dict(bonus,
        share_available_date="2021-04-22"), "2021-04-23")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "sample.pdf"; path.write_bytes(b"%PDF-synthetic")
        doc = dict(file="sample.pdf", sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        assert verify_documents([doc], folder)[0]["verified"]
        path.write_bytes(b"%PDF-tampered")
        assert not verify_documents([doc], folder)[0]["verified"]
    return dict(passed=True, assertions=13, scope="synthetic-input-audit-only")


def number(value):
    if value is None or pd.isna(value):
        return None
    try:
        result = Decimal(str(value))
        return result if result.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


def day(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str) and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return None
    return pd.Timestamp(value).date().isoformat()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, Decimal):
        return format(value.normalize(), "f")
    if isinstance(value, pd.Timestamp):
        return day(value)
    return None if value is None or pd.isna(value) else value


def term_problems(terms, ex_date):
    errors = []
    cash, mult = number(terms.get("cash_per_share")), number(terms.get("share_multiplier"))
    record, pay, listed = (day(terms.get(field)) for field in ("record_date", "pay_date", "share_available_date"))
    if cash is None or cash < 0 or mult is None or mult < 1:
        errors.append("cash-or-share-terms-missing-or-invalid")
    if record is None or record >= ex_date:
        errors.append("record-date-missing-or-invalid")
    if cash is not None and cash > 0 and (pay is None or pay < ex_date):
        errors.append("cash-payment-missing-or-invalid")
    if mult is not None and mult != 1:
        if listed is None or listed < ex_date:
            errors.append("share-availability-missing-or-invalid")
        bo, co = number(terms.get("stock_bonus_rate")), number(terms.get("capital_conversion_rate"))
        if bo is None or co is None or min(bo, co) < 0 or abs(1 + bo + co - mult) > Decimal("1e-9"):
            errors.append("share-components-missing-or-conflicting")
        if bo is not None and bo > 0:
            par = number(terms.get("bonus_tax_par_value_per_share"))
            if par is None or par <= 0 or not terms.get("bonus_tax_basis_source_ref"):
                errors.append("bonus-tax-basis-missing")
    return errors


def reviewed_terms(base, versions, reasons, fact):
    """只补证据支持的未知字段；已有已知条款矛盾保留阻断，不覆盖任一原行。"""
    terms = {field: clean(base.get(field)) for field in FIELDS}
    if fact is None:
        return terms, list(reasons)
    aliases = dict(cash_per_share="cash_dividend_per_pre_action_share", pay_date="cash_available_date")
    problems = [reason for reason in reasons if reason != "vendor-unknown-or-invalid-terms"]
    for field, expected in fact.items():
        if field not in FIELDS or expected is None:
            continue
        known = [terms.get(field)] + [v.get(aliases.get(field, field)) for v in versions]
        for value in known:
            if value is None or pd.isna(value):
                continue
            if field in DATES:
                agrees = day(value) == expected
            elif field == "bonus_tax_basis_source_ref":
                agrees = value == expected
            else:
                actual, target = number(value), number(expected)
                agrees = actual is not None and target is not None and abs(actual - target) <= Decimal("1e-9")
            if not agrees:
                problems.append("official-known-term-conflict:" + field)
        if terms.get(field) is None:
            terms[field] = expected
    return terms, sorted(set(problems))


def verify_documents(documents, folder):
    result = []
    for doc in documents:
        path = Path(folder) / doc["file"]
        payload = path.read_bytes() if path.is_file() else b""
        result.append(dict(doc, verified=bool(payload.startswith(b"%PDF-")
            and hashlib.sha256(payload).hexdigest() == doc["sha256"])))
    return result


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def public_versions(comparison):
    return [{name: version.get(name) for name in ("source_ref", "cash_dividend_per_pre_action_share",
        "share_multiplier", "record_date", "cash_available_date", "share_available_date",
        "stock_bonus_rate", "capital_conversion_rate", "stock_component_source", "derived_fields",
        "exclusion_reasons", "audit_flags")} for version in comparison.get("vendor_versions", [])]


def audit(cache_dir, original_dir, store_root=None):
    checks = self_test()
    readiness = json.loads(READINESS.read_text())
    scope = readiness["prior_ledger_sample"]
    issuers = sorted(scope["issuers_outside_h1_scope"] + scope["issuers_already_in_h1_scope"])
    symbols = [symbol[2:] + "." + symbol[:2] for symbol in issuers]
    sample, source_summaries = {}, []
    for source in scope["sources"]:
        path = ROOT / source["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError("legacy-entitlement-sample-fingerprint-changed")
        rows = pd.read_csv(path)
        held = rows[rows.status.eq("applied")]
        source_summaries.append(dict(path=source["path"], sha256=source["sha256"], applied_rows=len(held)))
        for row in held.itertuples(index=False):
            key = row.symbol + "@" + row.trade_date
            sample.setdefault(key, set()).add(row.action_type)
    if len(sample) != scope["unique_symbol_date_keys"] or len({key.split("@")[0] for key in sample}) != scope["issuers"]:
        raise ValueError("legacy-entitlement-sample-scope-changed")
    vendor_module = load_module("amihud_action_audit_tushare", ROOT / "studies/personal-active-quant/h1_tushare.py")
    market = load_module("amihud_action_audit_market", ROOT / "studies/personal-active-quant/h1_market.py")
    vendor = vendor_module.load_dividend_cache(cache_dir, symbols, start="20140102", end="20261023")
    store = ResearchDataStore(store_root) if store_root is not None else ResearchDataStore()
    raw = store.read_parquet("corporate_actions")
    local = market._prepare_actions(raw[raw.symbol.isin(issuers)], None, issuers, "2014-01-02", "2026-10-23")
    reconciliation = market.reconcile_corporate_actions(local, vendor, symbols=issuers,
                                                       start="2014-01-02", end="2026-10-23")
    comparisons = {(row["symbol"] + "@" + row["ex_date"]): row for row in reconciliation["comparisons"]}
    prepared = {row["symbol"] + "@" + day(row["ex_date"]): row for row in reconciliation["actions"].to_dict("records")}
    sources = {source["symbol"]: source for source in vendor["cache_sources"]}
    documents = verify_documents(ORIGINAL_DOCUMENTS, original_dir)
    verified = {doc["id"]: doc["verified"] for doc in documents}
    events = []
    for key in sorted(sample):
        symbol, ex = key.split("@")
        comparison, base = comparisons.get(key, {}), prepared.get(key, {})
        reasons = list(comparison.get("reasons", []))
        if not comparison or not base:
            reasons.append("event-not-reconciled")
        ts_code = symbol[2:] + "." + symbol[:2]
        if sources[ts_code]["status"] != "success":
            reasons.append("vendor-coverage-unresolved")
        before = sorted(set(reasons + term_problems(base, ex)))
        review = ORIGINAL_FACTS.get(key)
        docs = [] if review is None else review["documents"]
        usable = bool(review and all(verified[doc] and DOCS[doc]["published_on"] < ex for doc in docs))
        terms, residual = reviewed_terms(base, comparison.get("vendor_versions", []), reasons,
                                         review["terms"] if usable else None)
        problems = sorted(set(residual + term_problems(terms, ex)))
        events.append(dict(event_key=key, legacy_applied_action_types=sorted(sample[key]),
            raw_reconciliation_status=comparison.get("status", "absent"),
            raw_reconciliation_reasons=comparison.get("reasons", []), initial_input_gaps=before,
            local_terms=dict(cash_per_share=comparison.get("local_cash_per_share"),
                             share_multiplier=comparison.get("local_share_multiplier")),
            vendor_versions=public_versions(comparison), reviewed_terms=terms, original_document_ids=docs,
            original_fingerprints_verified=usable if docs else None,
            economic_term_status="sufficient-for-this-known-key" if not problems else "unresolved",
            remaining_problems=problems, runtime_projection_applied=False))
    held_keys = set(sample)
    additional = [dict(event_key=row["symbol"] + "@" + (row.get("ex_date") or "undated"),
                       status=row.get("status"), reasons=row.get("reasons", []),
                       local_cash_per_share=row.get("local_cash_per_share"),
                       local_share_multiplier=row.get("local_share_multiplier"),
                       vendor_versions=public_versions(row)) for row in reconciliation["unresolved_candidates"]
                  if row["symbol"] + "@" + (row.get("ex_date") or "undated") not in held_keys]
    source_hashes = [{"ts_code": source["symbol"], "response_sha256": source.get("sha256")}
                     for source in vendor["cache_sources"]]
    public_documents = [{key: value for key, value in doc.items() if key != "file"} for doc in documents]
    remaining = [dict(event_key=row["event_key"], problems=row["remaining_problems"])
                 for row in events if row["remaining_problems"]]
    return clean(dict(schema_version=1, study="frozen-amihud-known-entitlement-input-audit",
        code_entry="studies/factor-research/audit_amihud_actions.py", account_or_strategy_executed=False,
        scope=dict(legacy_account_sources=source_summaries, event_keys=len(events), issuers=len(issuers),
                   share_event_keys=scope["share_event_keys"], frozen_replay_universe_reduced=False),
        input_summary=dict(local_dataset="corporate_actions", selected_local_rows=len(local),
            requested_dividend_issuers=len(symbols), dividend_cache_status_counts=vendor["cache_status_counts"],
            dividend_original_rows=len(vendor["records"]),
            dividend_response_fingerprints_sha256=hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest(),
            row_count_range=[min(source.get("row_count", 0) for source in vendor["cache_sources"]),
                             max(source.get("row_count", 0) for source in vendor["cache_sources"])],
            complete_history_proven=False),
        counts=dict(raw_held_statuses=dict(Counter(row["raw_reconciliation_status"] for row in events)),
                    held_keys_requiring_originals_initially=sum(bool(row["initial_input_gaps"]) for row in events),
                    held_keys_with_sufficient_terms=sum(not row["remaining_problems"] for row in events),
                    remaining_held_keys=len(remaining), verified_official_documents=sum(doc["verified"] for doc in documents),
                    additional_unresolved_candidates_outside_legacy_sample=len(additional)),
        minimum_remaining_original_requests=remaining, original_document_reviews=public_documents,
        share_event_review=[row for row in events if row["event_key"] in scope["share_event_keys"]],
        events=events, additional_unresolved_candidates=additional, synthetic_validation=checks,
        limitations=["只核对旧两主账58个持有权益键；56发行人不是新回放的全股票池，54次扩展请求不是全部六相位覆盖。",
            "其余55个匹配键沿用本地金额/倍率与TS日期相互核对的B级回溯证据，不宣称逐件核验原件或证明全史完整。",
            "既有58键条款充足不证明新路径登记权益相同；新持仓、六相位、生命周期和额外权益仍须独立验收。",
            "送股税按有据面值预留；实际个户税款扣缴日未获原件证明。账户既定上市日扣税属于保守压力假设，不作为历史事实补入。",
            "保留原始匹配状态和所有冲突；本审计只输出字段证据，未改变TS缓存、本地行动、冻结账户或策略源码，未运行净值。"] ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--original-dir", type=Path, default=DEFAULT_WORK / "originals")
    parser.add_argument("--store", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_WORK / "audit.json")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test())); return
    result = audit(args.cache_dir, args.original_dir, args.store)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
