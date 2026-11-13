"""H1 原始披露事件合同：检查来源与时序，不产生投资信号或收益。

数值核对和公告分类必须先对原件完成。本模块检验其记录、覆盖和因果顺序，
不会把一份填写完整的元数据表当作对原件内容真实性的独立证明。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit


KINDS = {"forecast", "express", "statement", "operating_update", "correction"}
METRICS = {"total_operating_income", "operating_revenue", "parent_net_profit",
           "deducted_parent_net_profit", "operating_cash_flow"}
OFFICIAL_HOSTS = {"cninfo.com.cn", "sse.com.cn", "szse.cn"}
CHINA_TIME = timezone(timedelta(hours=8))
REQUIRED = {
    "event_id", "symbol", "report_period", "metric", "basis", "kind",
    "document_id", "document_url", "document_file", "document_sha256",
    "published_at", "time_precision", "observed_at", "value_lower",
    "value_upper", "value_unit", "value_origin", "value_form", "accounting_scope",
    "extraction", "version",
}


class DisclosureContractError(ValueError):
    """原始披露输入不满足构建新增信息事件的条件。"""


def _aware(value):
    stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("timezone-required")
    return stamp


def _available_after(stamp, precision):
    stamp = stamp.astimezone(CHINA_TIME)
    if precision == "date":
        return datetime.combine(stamp.date() + timedelta(days=1), time(), stamp.tzinfo)
    if precision == "minute":
        return stamp.replace(second=0, microsecond=0) + timedelta(minutes=1)
    if precision == "second":
        return stamp.replace(microsecond=0) + timedelta(seconds=1)
    raise ValueError("invalid-time-precision")


def _publication_interval(event):
    stamp = _aware(event["published_at"]).astimezone(CHINA_TIME)
    if event["time_precision"] == "date":
        lower = datetime.combine(stamp.date(), time(), CHINA_TIME)
    elif event["time_precision"] == "minute":
        lower = stamp.replace(second=0, microsecond=0)
    else:
        lower = stamp.replace(microsecond=0)
    return lower, _available_after(stamp, event["time_precision"])


def _decimal(value):
    if isinstance(value, bool):
        raise ValueError("invalid-value-range")
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError("invalid-value-range")
    return number


def _chain(event):
    return tuple(event.get(k) for k in ("symbol", "report_period", "metric", "basis", "accounting_scope"))


def _coverage_errors(coverage, events):
    errors = []
    symbols = coverage.get("symbols", [])
    periods = coverage.get("report_periods", [])
    metrics = coverage.get("required_metrics", [])
    if not symbols or not periods or not metrics or not coverage.get("selection_rule"):
        errors.append("missing-fixed-coverage-scope")
    if set(coverage.get("required_document_kinds", [])) != KINDS:
        errors.append("incomplete-disclosure-type-search")
    try:
        start, end = date.fromisoformat(coverage["start"]), date.fromisoformat(coverage["end"])
        if start > end or any(start > date.fromisoformat(p).replace(month=1, day=1) for p in periods):
            errors.append("search-starts-after-report-year")
    except (KeyError, ValueError, TypeError):
        errors.append("invalid-search-date-range")
    searches = coverage.get("searches", [])
    for symbol in symbols:
        matches = [x for x in searches if x.get("symbol") == symbol]
        if len(matches) != 1:
            errors.append("missing-or-duplicate-security-search:" + symbol)
            continue
        query = matches[0]
        ids = query.get("document_ids", [])
        if (query.get("query_mode") != "all-announcements"
                or query.get("start") != coverage.get("start") or query.get("end") != coverage.get("end")
                or query.get("all_pages_received") is not True
                or query.get("classification_complete") is not True
                or not isinstance(query.get("reported_total"), int)
                or query.get("reported_total") != query.get("received_total")
                or query.get("received_total") != len(ids) or len(ids) != len(set(ids))):
            errors.append("incomplete-announcement-search:" + symbol)
    documents = coverage.get("relevant_documents", [])
    if not documents:
        errors.append("missing-relevant-document-inventory")
    by_document, scopes = {}, set()
    for document in documents:
        identifier = document.get("document_id")
        scope = tuple(document.get(k) for k in ("document_id", "symbol", "report_period", "kind"))
        if not identifier or scope in scopes:
            errors.append("missing-or-duplicate-inventory-document-scope")
        scopes.add(scope)
        by_document.setdefault(identifier, []).append(document)
        query_ids = {i for q in searches if q.get("symbol") == document.get("symbol") for i in q.get("document_ids", [])}
        if identifier not in query_ids:
            errors.append("original-outside-search-inventory:" + str(identifier))
        for metric in document.get("required_metrics", []):
            if not any(e.get("document_id") == identifier and e.get("metric") == metric
                       and e.get("report_period") == document.get("report_period")
                       and e.get("kind") == document.get("kind") for e in events):
                errors.append("missing-document-metric:%s:%s" % (identifier, metric))
    for event in events:
        candidates = by_document.get(event.get("document_id"), [])
        if not candidates:
            errors.append("uninventoried-original:" + str(event.get("document_id")))
            continue
        matching = [doc for doc in candidates if all(event.get(k) == doc.get(k)
                    for k in ("symbol", "report_period", "kind"))]
        doc = matching[0] if matching else candidates[0]
        for key in ("symbol", "report_period", "kind", "published_at", "time_precision"):
            if event.get(key) != doc.get(key):
                errors.append("document-publication-mismatch" if key in {"published_at", "time_precision"}
                              else "document-scope-mismatch:" + key)
        if event.get("symbol") not in symbols or event.get("report_period") not in periods:
            errors.append("event-outside-fixed-scope")
        try:
            published_day = _aware(event["published_at"]).astimezone(CHINA_TIME).date()
            if not date.fromisoformat(coverage["start"]) <= published_day <= date.fromisoformat(coverage["end"]):
                errors.append("publication-outside-search-window")
        except (KeyError, ValueError, TypeError):
            pass  # The event validator reports missing or malformed timestamps.
    for symbol in symbols:
        for period in periods:
            for metric in metrics:
                if not any(e.get("symbol") == symbol and e.get("report_period") == period
                           and e.get("metric") == metric and e.get("kind") == "statement" for e in events):
                    errors.append("missing-period-statement:%s:%s:%s" % (symbol, period, metric))
    return errors


def audit_disclosure_events(events, coverage, *, artifact_root):
    """审核给定有限范围。日期精度的公告最早只能在该日结束后使用。

    ``coverage`` 的分页与人工分类记录是声明，须另由采集/核对流程提供证据。
    该检查不证明全市场完整性，不替代财报解析、语义核验或投资规格冻结。
    """
    root = Path(artifact_root).resolve()
    events = list(events)
    errors = _coverage_errors(coverage, events)
    prepared, ids, document_fingerprints = [], set(), {}
    for event in events:
        label = str(event.get("event_id", "<missing>"))
        local = []
        if REQUIRED.difference(event):
            local.append("missing-required-fields:" + ",".join(sorted(REQUIRED.difference(event))))
        if any(not isinstance(event.get(k), str) or not event[k].strip() for k in ("event_id", "document_id")):
            local.append("empty-event-or-document-id")
        if label in ids:
            local.append("duplicate-event-id")
        ids.add(label)
        if not re.fullmatch(r"(?:SH|SZ|BJ)\d{6}", str(event.get("symbol", ""))):
            local.append("invalid-symbol")
        try:
            period = date.fromisoformat(event["report_period"])
            if (period.month, period.day) not in {(3, 31), (6, 30), (9, 30), (12, 31)}:
                local.append("invalid-report-period")
        except (ValueError, TypeError, KeyError):
            local.append("invalid-report-period")
        if event.get("kind") not in KINDS or event.get("metric") not in METRICS:
            local.append("invalid-kind-or-metric")
        if event.get("basis") != "cumulative" or event.get("value_unit") != "CNY":
            local.append("unsupported-period-basis-or-currency")
        if event.get("value_origin") != "original-document":
            local.append("non-original-value")
        if event.get("accounting_scope") != "consolidated":
            local.append("unsupported-accounting-scope")
        if event.get("value_form") not in {"reported-point", "reported-range", "approximate-point"}:
            local.append("missing-value-form")
        extraction = event.get("extraction", {})
        if (not isinstance(extraction, dict) or extraction.get("verified") is not True
                or type(extraction.get("page")) is not int or extraction["page"] < 1
                or extraction.get("method") != "manual-original-check"):
            local.append("unverified-extraction")
        host = urlsplit(str(event.get("document_url", ""))).hostname or ""
        if urlsplit(str(event.get("document_url", ""))).scheme != "https" or not any(
                host == official or host.endswith("." + official) for official in OFFICIAL_HOSTS):
            local.append("non-official-document-url")
        try:
            relative = Path(event["document_file"])
            target = (root / relative).resolve()
            if relative.is_absolute() or ".." in relative.parts or not target.is_relative_to(root):
                raise ValueError("unsafe-document-path")
            payload = target.read_bytes()
            if not payload.startswith(b"%PDF-"):
                local.append("not-pdf-original")
            digest = hashlib.sha256(payload).hexdigest()
            if digest != event.get("document_sha256"):
                local.append("document-hash-mismatch")
        except (OSError, TypeError, KeyError, ValueError) as exc:
            local.append(str(exc) if str(exc) == "unsafe-document-path" else "missing-document-file")
        try:
            published, observed = _aware(event["published_at"]), _aware(event["observed_at"])
            available = _available_after(published, event["time_precision"])
            if observed < published:
                local.append("capture-before-publication")
            lo, hi = _decimal(event["value_lower"]), _decimal(event["value_upper"])
            if lo > hi:
                raise ValueError("invalid-value-range")
        except (KeyError, ValueError, TypeError, InvalidOperation) as exc:
            local.append(str(exc) if str(exc) in {"timezone-required", "invalid-time-precision", "invalid-value-range"}
                         else "invalid-time-or-value")
        if type(event.get("version")) is not int or event.get("version", 0) < 1:
            local.append("invalid-version")
        fingerprint = tuple(event.get(k) for k in ("document_sha256", "document_url", "published_at", "time_precision"))
        doc_id = event.get("document_id")
        if doc_id in document_fingerprints and document_fingerprints[doc_id] != fingerprint:
            local.append("conflicting-document-identity")
        document_fingerprints[doc_id] = fingerprint
        if local:
            errors.extend(label + ":" + item for item in local)
            continue
        prepared.append((available, event, (lo, hi)))

    previous_by_chain, valid_by_id, output, seen_intervals = {}, {}, [], {}
    for available, event, values in sorted(prepared, key=lambda x: (x[0], x[1]["event_id"])):
        sequence_error_count = len(errors)
        chain = _chain(event)
        prior = previous_by_chain.get(chain)
        predecessor = event.get("supersedes_event_id")
        if event["kind"] == "correction":
            target = valid_by_id.get(predecessor)
            if target is None:
                errors.append(event["event_id"] + ":missing-revision-predecessor")
            elif _chain(target) != chain or event["version"] != target["version"] + 1:
                errors.append(event["event_id"] + ":revision-chain-mismatch")
        elif predecessor or event["version"] != 1:
            errors.append(event["event_id"] + ":unlinked-version")
        lower, upper = _publication_interval(event)
        for old_lower, old_upper, old_values, old_record in seen_intervals.get(chain, []):
            if lower < old_upper and old_lower < upper and old_values != values:
                errors.append(event["event_id"] + ":ambiguous-publication-order")
                old_record.update(eligible_new_information=False, status="rejected-sequence",
                                  first_information_for_metric=False)
        repeated = prior is not None and prior[2] == values
        record = dict(event)
        record.update(publication_not_before=lower.isoformat(), available_after=available.isoformat(),
                      value_lower=str(values[0]), value_upper=str(values[1]),
                      first_information_for_metric=prior is None,
                      prior_event_id=prior[1]["event_id"] if prior else None,
                      eligible_new_information=not repeated,
                      status="repeated-information" if repeated else "incremental-information")
        if len(errors) > sequence_error_count:
            record.update(eligible_new_information=False, status="rejected-sequence",
                          first_information_for_metric=False)
        output.append(record)
        seen_intervals.setdefault(chain, []).append((lower, upper, values, record))
        previous_by_chain[chain] = (available, event, values)
        valid_by_id[event["event_id"]] = event
    errors = list(dict.fromkeys(errors))
    ready = not errors and bool(output)
    return {"schema_version": 1, "audit_scope": "original-provenance-and-event-sequence-contract",
            "ready_for_h1_event_construction": ready,
            "content_verification": "Original numerical extraction and full announcement classification are externally supplied checks.",
            "errors": errors, "input_event_count": len(events),
            "incremental_event_count": sum(x["eligible_new_information"] for x in output),
            "repeated_information_count": sum(x["status"] == "repeated-information" for x in output),
            "rejected_sequence_count": sum(x["status"] == "rejected-sequence" for x in output),
            "events": output}


def require_incremental_events(events, coverage, *, artifact_root):
    report = audit_disclosure_events(events, coverage, artifact_root=artifact_root)
    if not report["ready_for_h1_event_construction"]:
        raise DisclosureContractError("; ".join(report["errors"]) or "no-valid-events")
    return [event for event in report["events"] if event["eligible_new_information"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_disclosure_events(json.loads(args.events.read_text(encoding="utf-8")),
                                    json.loads(args.coverage.read_text(encoding="utf-8")),
                                    artifact_root=args.artifact_root)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0 if report["ready_for_h1_event_construction"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
