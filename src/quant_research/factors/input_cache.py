"""离线恢复宽income所需字段和请求覆盖，不联网、不读取认证、不计算收益。"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import gzip

import pandas as pd

from quant_research.data.security_master import normalize_symbol
from quant_research.paths import data_path


PROJECTED_FIELDS = (
    "ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "comp_type", "update_flag",
    "n_income_attr_p", "n_income", "revenue", "total_revenue", "oper_cost", "operate_profit",
)
AMOUNT_FIELDS = frozenset(PROJECTED_FIELDS[7:])


@dataclass(frozen=True)
class CachedIncome:
    records: tuple
    audit: dict
    disclosure_barriers: tuple = ()


def _symbol(value):
    text = str(value).strip().upper()
    if re.fullmatch(r"\d{6}\.(?:SH|SZ|BJ)", text):
        text = text[7:] + text[:6]
    return normalize_symbol(text)


def _day(value):
    text = str(value)
    if not re.fullmatch(r"\d{8}", text):
        raise ValueError("cached request dates must be explicit YYYYMMDD")
    return pd.to_datetime(text, format="%Y%m%d").date()


def _code(value):
    try:
        number = Decimal(str(value))
        if number.is_finite() and number == number.to_integral_value():
            return str(int(number))
    except InvalidOperation:
        pass
    return str(value)


def _canonical(row):
    output = dict(row)
    for key in AMOUNT_FIELDS:
        if output[key] is not None and not isinstance(output[key], bool):
            try:
                number = Decimal(str(output[key]))
                if number.is_finite():
                    output[key] = str(number.normalize())
            except InvalidOperation:
                pass
    return json.dumps(output, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def _gaps(intervals, first, last):
    cursor, result = first, []
    for begin, end in sorted(intervals):
        if end < cursor or begin > last:
            continue
        if begin > cursor:
            result.append((cursor, min(last, begin - timedelta(days=1))))
        cursor = max(cursor, end + timedelta(days=1))
        if cursor > last:
            break
    if cursor <= last:
        result.append((cursor, last))
    return result


def _reject_constant(value):
    raise ValueError("non-JSON numeric constant in cached response: " + value)


def load_cached_income(cache_dir, *, symbols=None, start="20140101", end="20261023", report_types=("1", "4")):
    """保留投影字段的全部版本，不把潜在截断父响应当完整请求。

    symbols不提供时只枚举缓存已有请求证券，绝不代表全A请求完整。仅保留有效
    可见日max(ann_date,f_ann_date)在[start,end]内的版本。投影金额冲突不覆盖；
    相同经济行去重，来源标识为内容摘要，不输出个人缓存路径或认证字段。
    """
    first, last = _day(start), _day(end)
    kinds = tuple(str(kind) for kind in report_types)
    if not kinds or len(kinds) != len(set(kinds)) or set(kinds).difference({"1", "4", "5"}):
        raise ValueError("explicit report types must be unique among1,4,5")
    kinds = tuple(sorted(kinds))
    if first > last:
        raise ValueError("invalid cached income period")
    expected = None if symbols is None else {_symbol(s) for s in symbols}
    if expected is not None and not expected:
        raise ValueError("cached income requires at least one requested symbol")
    scope, intervals, counts, seen, records = set(), defaultdict(list), Counter(), set(), []
    request_metadata, raw_rows, duplicates, before, after = [], 0, 0, 0, 0
    barriers, invalid_initial_timing = {}, 0
    for path in sorted(Path(cache_dir).glob("*.json")):
        if not re.fullmatch(r"[a-f0-9]{64}\.json", path.name):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
            if not isinstance(payload, dict) or payload.get("api_name") != "income":
                continue
            params = payload["params"]
            symbol, kind = _symbol(params["ts_code"]), _code(params.get("report_type"))
            if kind not in kinds or (expected is not None and symbol not in expected):
                continue
            begin, finish = _day(params["start_date"]), _day(params["end_date"])
            if begin > finish:
                raise ValueError("reversed request window")
            scope.add(symbol)
            status = payload.get("status", "missing-status")
            counts[status] += 1
            request_metadata.append((symbol, kind, begin.isoformat(), finish.isoformat(), status))
            if status in {"success", "empty"}:
                intervals[(symbol, kind)].append((begin, finish))
            if status not in {"success", "empty", "potential_truncation"}:
                continue
            fields, items = payload["response_fields"], payload["items"]
            if (not isinstance(fields, list) or not all(isinstance(f, str) for f in fields)
                    or len(fields) != len(set(fields)) or not isinstance(items, list)
                    or (status == "empty" and items)):
                raise ValueError("invalid response schema or empty status")
            if items and {"ts_code", "ann_date", "end_date", "report_type"}.difference(fields):
                raise ValueError("missing response identity")
            for values in items:
                if not isinstance(values, list) or len(values) != len(fields):
                    raise ValueError("response row width differs from schema")
                raw = dict(zip(fields, values))
                if _symbol(raw["ts_code"]) != symbol or _code(raw["report_type"]) != kind:
                    raise ValueError("response row outside request")
                raw_rows += 1
                announced = _day(raw["ann_date"])
                actual = announced if raw.get("f_ann_date") is None else _day(raw["f_ann_date"])
                public = max(announced, actual)
                if public < first:
                    before += 1
                    continue
                if public > last:
                    after += 1
                    if kind == "1" and announced <= last:
                        period = _day(raw["end_date"])
                        if period > announced or period.strftime("%m%d") not in {"0331", "0630", "0930", "1231"}:
                            invalid_initial_timing += 1
                        else:
                            # 原公告身份可知，但金额仍被截止日隔离。摘要不依未来金额或f_ann。
                            identity_fields = dict(ts_code=symbol[2:] + "." + symbol[:2],
                                end_date=period.strftime("%Y%m%d"), ann_date=announced.strftime("%Y%m%d"),
                                report_type="1")
                            signature = json.dumps(identity_fields, sort_keys=True).encode()
                            identity = hashlib.sha256(signature).hexdigest()
                            barriers[identity] = dict(identity_fields,
                                source_ref="cached-tushare-compatible/income-date-identity-only",
                                source_row_id=identity)
                    continue
                row = {field: raw.get(field) for field in PROJECTED_FIELDS}
                fingerprint = _canonical(row)
                if fingerprint in seen:
                    duplicates += 1
                    continue
                seen.add(fingerprint)
                identity = hashlib.sha256(fingerprint).hexdigest()
                row.update(source_record_id=identity, source_ref="cached-tushare-compatible/income")
                records.append(row)
        except (ValueError, TypeError, KeyError, OSError) as error:
            raise ValueError("invalid cached income request or response") from error
    requested = sorted(scope if expected is None else expected)
    if not requested:
        raise ValueError("no cached income request scope; supply requested symbols explicitly")
    gaps = [dict(symbol=symbol, report_type=kind, start=a.isoformat(), end=b.isoformat())
            for symbol in requested for kind in kinds
            for a, b in _gaps(intervals[(symbol, kind)], first, last)]
    digest = hashlib.sha256(b"wide-income-with-timing-only-barriers-v2")
    if kinds != ("1", "4"):
        digest.update(json.dumps(kinds).encode())
    for item in sorted(seen):
        digest.update(item)
    for item in sorted(request_metadata):
        digest.update(json.dumps(item).encode())
    for identity in sorted(barriers):
        digest.update(json.dumps(barriers[identity], sort_keys=True).encode())
    audit = dict(dataset="versioned-wide-income-projection", provider="Tushare-compatible cached responses",
        period=dict(start=first.isoformat(), end=last.isoformat()),
        scope_basis="explicit-symbols" if expected is not None else "existing-cached-request-universe-only",
        requested_symbols=len(requested), request_scope_complete=not gaps, coverage_gaps=gaps,
        requested_report_types=list(kinds),
        request_status_counts=dict(counts), input_rows=raw_rows, retained_rows=len(records),
        duplicate_projected_rows=duplicates, before_start_rows=before, after_as_of_rows=after,
        timing_only_disclosure_barriers=len(barriers), invalid_initial_timing_rows=invalid_initial_timing,
        disclosure_presence_scope="Original type1 ann_date only, not an exhaustive record of all issuer disclosures; no future amounts or f_ann dates in barriers.",
        input_version=digest.hexdigest(), fields=list(PROJECTED_FIELDS),
        limitations=["Request coverage does not certify complete issuer disclosure vintages.",
                     "Projected field conflicts are retained for field-specific point-in-time selection."])
    return CachedIncome(tuple(records), audit, tuple(barriers[key] for key in sorted(barriers)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--symbols-file", type=Path,
                        help="JSON list or object with symbols; absence means cached requests only")
    parser.add_argument("--start", default="20140101")
    parser.add_argument("--end", default="20261023")
    parser.add_argument("--report-types", nargs="+", choices=("1", "4", "5"), default=["1", "4"])
    parser.add_argument("--output", type=Path,
        default=data_path("quant-research/experiments/factor-research/inputs/income-projection-audit.json"))
    parser.add_argument("--projection", type=Path,
                        help="optional typed private .jsonl.gz, retaining income and timing-only barriers")
    args = parser.parse_args()
    symbols = None
    if args.symbols_file is not None:
        supplied = json.loads(args.symbols_file.read_text(encoding="utf-8"))
        symbols = supplied["symbols"] if isinstance(supplied, dict) else supplied
        if not isinstance(symbols, list):
            raise ValueError("symbols-file must contain an explicit list")
    result = load_cached_income(args.cache, symbols=symbols, start=args.start, end=args.end,
                                report_types=args.report_types)
    audit = dict(result.audit, source={"kind": "local-reference",
        "files": ["src/quant_research/factors/input_cache.py"]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    if args.projection is not None:
        args.projection.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(args.projection, "wt", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(kind="input_metadata", schema_version=2,
                input_version=audit["input_version"]), ensure_ascii=False) + "\n")
            for row in result.records:
                handle.write(json.dumps(dict(kind="income", record=row), ensure_ascii=False, allow_nan=False) + "\n")
            for row in result.disclosure_barriers:
                handle.write(json.dumps(dict(kind="known_disclosure", record=row),
                                        ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({key: audit[key] for key in ("requested_symbols", "request_scope_complete",
        "retained_rows", "request_status_counts", "input_version")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
