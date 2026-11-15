"""新浪公开分红表独立证据：每10股送/转/税前现金，原HTML与失败范围完整保留。

只下载无需认证的固定公开URL，不读取密钥；不计算收益、不推断支付日或股票面值。
解析出的动作是交叉核验候选，不能把表格完整性当作供应商历史版本完整性。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
import threading
import time


START, END = "2018-01-02", "2026-10-23"
BASE = "https://money.finance.sina.com.cn/corp/go.php/vISSUE_ShareBonus/stockid/{}.phtml"
UNITS = {"cash": "gross CNY per 10 pre-action shares", "bonus": "shares per 10 pre-action shares",
         "conversion": "shares per 10 pre-action shares"}
RAW_FIELDS = ("ann_date", "stock_bonus_per_10", "capital_conversion_per_10", "cash_per_10",
              "progress", "ex_date", "record_date", "share_available_date", "detail")


def _symbol(value):
    value = str(value).upper()
    if re.fullmatch(r"(?:SH|SZ)\d{6}", value):
        value = value[2:] + "." + value[:2]
    if not re.fullmatch(r"\d{6}\.(?:SH|SZ)", value):
        raise ValueError("invalid-sina-stock-symbol")
    return value


def _day(value):
    try:
        return date.fromisoformat(str(value))
    except (ValueError, TypeError):
        return None


def _scope(symbols, start, end, **extra):
    symbols = sorted({_symbol(s) for s in symbols})
    digest = hashlib.sha256(json.dumps(dict(symbols=symbols, start=start, end=end), sort_keys=True).encode()).hexdigest()
    return dict(symbols=symbols, start=start, end=end, scope_sha256=digest, **extra)


def select_scope(audit, start=START, end=END):
    """固定取事前reconciliation的vendor-only及现金未知且有送转的证券并集。"""
    if isinstance(audit, (str, Path)):
        audit = json.loads(Path(audit).read_text())
    market = audit.get("market", audit)
    rows = market.get("corporate_action_reconciliation", {}).get("unresolved_candidates", [])
    symbols, selected = set(), []
    for row in rows:
        ex = _day(row.get("ex_date"))
        if ex is None or not _day(start) <= ex <= _day(end):
            continue
        try:
            stock = float(row.get("vendor_share_multiplier"))
        except (ValueError, TypeError):
            stock = math.nan
        reasons = []
        if row.get("status") == "vendor-only":
            reasons.append("vendor-only")
        if row.get("vendor_cash_per_share") is None and math.isfinite(stock) and stock > 1:
            reasons.append("unknown-cash-positive-stock")
        reasons.extend(sorted(set(row.get("reasons", [])) & {"local-vendor-cash-conflict", "share_multiplier-conflict"}))
        if reasons:
            symbols.add(_symbol(row["symbol"]))
            selected.append(dict({key: row.get(key) for key in ("symbol", "ex_date", "status", "reasons",
                "local_cash_per_share", "local_share_multiplier", "vendor_cash_per_share", "vendor_share_multiplier")},
                selection_reasons=reasons))
    selected.sort(key=lambda r: (r["symbol"], r["ex_date"], str(r["selection_reasons"])))
    return _scope(symbols, start, end, candidate_rows=len(selected), candidate_records=selected,
        candidate_records_sha256=hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest(),
        selection_rule="pre-return vendor-only / unknown cash with positive stock / explicit local-vendor cash or multiplier conflicts")


class _DividendTable(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth, self.rows, self.cells, self.chunks = 0, [], None, None
    def _cell(self):
        if self.chunks is not None and self.cells is not None:
            self.cells.append(re.sub(r"\s+", " ", "".join(self.chunks)).strip())
        self.chunks = None
    def handle_starttag(self, tag, attrs):
        if tag == "table":
            if self.depth:
                self.depth += 1
            elif dict(attrs).get("id") == "sharebonus_1":
                self.depth = 1
        if not self.depth:
            return
        if tag == "tr":
            self.cells = []
        elif tag in {"td", "th"}:
            self._cell()
            self.chunks = []
    def handle_endtag(self, tag):
        if not self.depth:
            return
        if tag in {"td", "th"}:
            self._cell()  # 新浪原表有<th>...</td>，两种结束均明确收格。
        elif tag == "tr":
            self._cell()
            if self.cells:
                self.rows.append(self.cells)
            self.cells = None
        elif tag == "table":
            self.depth -= 1
    def handle_data(self, data):
        if self.depth and self.chunks is not None:
            self.chunks.append(data)


def _decode(payload):
    if isinstance(payload, str):
        return payload
    marker = re.search(rb"charset\s*=\s*[\"']?([a-zA-Z0-9_-]+)", payload[:4096], re.I)
    encoding = marker.group(1).decode().lower() if marker else "gb18030"
    return payload.decode("utf-8" if encoding in {"utf8", "utf-8"} else "gb18030")


def parse_sina_dividends(payload, symbol, start=START, end=END):
    symbol = _symbol(symbol)
    url = BASE.format(symbol[:6])
    result = dict(symbol=symbol, status="schema-error", source_url=url, source_units=dict(UNITS),
                  records=[], actions=[], cash_evidence={}, errors=[], complete_history_proven=False)
    parser = _DividendTable()
    try:
        parser.feed(_decode(payload))
    except (UnicodeError, ValueError):
        result["errors"].append("invalid-html-encoding")
        return result
    header = "".join("".join(row) for row in parser.rows[:3])
    if not all(marker in header for marker in ("公告日期", "每10股", "送股(股)", "转增(股)", "派息(税前)(元)", "除权除息日")):
        result["errors"].append("missing-independent-per-ten-gross-dividend-schema")
        return result
    result["status"] = "success"
    groups = {}
    for index, cells in enumerate(parser.rows):
        if not cells or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", cells[0]):
            continue
        if len(cells) != 9:
            result["errors"].append("invalid-dividend-row-shape:" + str(index))
            result["status"] = "schema-error"
            continue
        raw, flags = dict(zip(RAW_FIELDS, cells)), []
        def number(field):
            text = raw[field]
            if text in {"", "--", "—", "-"}:
                return None
            try:
                if not re.fullmatch(r"[+]?(?:\d+(?:\.\d*)?|\.\d+)", text):
                    raise ValueError
                value = Decimal(text)
                if not value.is_finite() or value < 0:
                    raise ValueError
                return float(value / 10)
            except (ValueError, InvalidOperation, OverflowError):
                flags.append("invalid-" + field.replace("_", "-"))
                return None
        bonus, conversion, cash = number("stock_bonus_per_10"), number("capital_conversion_per_10"), number("cash_per_10")
        dates = {field: _day(raw[field]) for field in ("ann_date", "ex_date", "record_date", "share_available_date")}
        record = dict(ts_code=symbol, source_url=url, source_ref=url + "#sharebonus_1", source_row_index=index,
            raw=raw, cash_per_share=cash, stock_bonus_rate=bonus, capital_conversion_rate=conversion,
            share_multiplier=1 + bonus + conversion if bonus is not None and conversion is not None else None,
            pay_date=None, progress=raw["progress"], audit_flags=flags,
            **{key: value.isoformat() if value else None for key, value in dates.items()})
        result["records"].append(record)
        ex = dates["ex_date"]
        if raw["progress"] == "实施" and ex and _day(start) <= ex <= _day(end):
            groups.setdefault(ex.isoformat(), []).append(record)
    compared = ("cash_per_share", "stock_bonus_rate", "capital_conversion_rate", "record_date", "share_available_date")
    for ex, versions in groups.items():
        if any(len({r[key] for r in versions if r[key] is not None}) > 1 for key in compared):
            for record in versions:
                record["audit_flags"].append("implemented-action-conflict")
            continue
        chosen = max(versions, key=lambda r: sum(r[key] is not None for key in compared))
        result["actions"].append({**{key: value for key, value in chosen.items() if key != "raw"},
                                  "symbol": symbol, "quality_grade": "B",
                                  "entitlement_basis": "pre-action-share"})
        known = [r for r in versions if r["cash_per_share"] is not None]
        if known:
            result["cash_evidence"][(symbol, ex)] = dict(cash_per_share=known[0]["cash_per_share"],
                share_multiplier=known[0]["share_multiplier"],
                source_ref=known[0]["source_ref"], source_row_index=known[0]["source_row_index"], ann_date=known[0]["ann_date"],
                raw_cash_per_10=known[0]["raw"]["cash_per_10"], source_unit=UNITS["cash"])
    if result["status"] != "success":
        result["actions"], result["cash_evidence"] = [], {}
    return result


def _json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def collect_sina_actions(symbols, cache_dir, *, start=START, end=END, workers=3, max_attempts=2,
                         minimum_interval=.5, transport=None, progress=None):
    """固定证券集逐只记录成功/失败；默认HTTPS只读，无环境认证或代理继承。"""
    if not 1 <= workers <= 4 or not 1 <= max_attempts <= 3 or minimum_interval < 0:
        raise ValueError("invalid-public-collection-bounds")
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    scope = _scope(symbols, start, end)
    _json(cache / "scope.json", scope)  # 在任何下载结果出现前固定完整范围。
    lock, next_start = threading.Lock(), [0.]
    def fetch(symbol):
        target, meta = cache / (symbol[:6] + ".html"), cache / (symbol[:6] + ".json")
        source = dict(symbol=symbol, source_url=BASE.format(symbol[:6]), status="network-error", fetched_at_utc=None)
        payload = target.read_bytes() if target.exists() else None
        for attempt in range(max_attempts if payload is None else 0):
            with lock:
                time.sleep(max(0., next_start[0] - time.monotonic()))
                next_start[0] = time.monotonic() + minimum_interval
            reply, session = None, None
            try:
                if transport is None:
                    import requests
                    session = requests.Session()
                    session.trust_env = False
                    caller = session.get
                else:
                    caller = transport
                reply = caller(source["source_url"], timeout=(10, 30), allow_redirects=False, verify=True,
                    stream=True, headers={"User-Agent": "Mozilla/5.0 public dividend source research"})
                source["http_status"] = reply.status_code
                if reply.status_code != 200:
                    source["status"] = "http-error"
                    continue
                body = bytearray()
                for chunk in reply.iter_content(chunk_size=65536):
                    body.extend(chunk)
                    if len(body) > 2000000:
                        break
                if len(body) > 2000000:
                    source["status"] = "response-too-large"
                    continue
                payload = bytes(body)
                target.write_bytes(payload)
                source["fetched_at_utc"] = datetime.now(timezone.utc).isoformat()
                break
            except Exception:
                source["status"] = "network-error"
            finally:
                if reply is not None:
                    reply.close()
                if session is not None:
                    session.close()
        if payload is None:
            parsed = dict(records=[], actions=[], cash_evidence={})
        else:
            parsed = parse_sina_dividends(payload, symbol, start, end)
            source.update(status=parsed["status"], html_sha256=hashlib.sha256(payload).hexdigest(),
                records=len(parsed["records"]), actions=len(parsed["actions"]), errors=parsed["errors"], source_units=UNITS)
            if meta.exists() and source["fetched_at_utc"] is None:
                source["fetched_at_utc"] = json.loads(meta.read_text()).get("fetched_at_utc")
        _json(meta, source)
        return source, parsed
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, symbol) for symbol in scope["symbols"]]
        for future in as_completed(futures):
            results.append(future.result())
            if progress:
                progress(dict(completed=len(results), total=len(futures), symbol=results[-1][0]["symbol"], status=results[-1][0]["status"]))
    sources = sorted((source for source, _ in results), key=lambda source: source["symbol"])
    records = [r for _, parsed in results for r in parsed["records"]]
    actions = [r for _, parsed in results for r in parsed["actions"]]
    records.sort(key=lambda r: (r["ts_code"], r["ann_date"] or "", r["source_row_index"]))
    actions.sort(key=lambda r: (r["ts_code"], r["ex_date"] or "", r["source_row_index"]))
    evidence = {key: value for _, parsed in results for key, value in parsed["cash_evidence"].items()}
    _json(cache / "sources.json", sources)
    _json(cache / "records.json", records)
    _json(cache / "actions.json", actions)
    _json(cache / "cash-evidence.json", [dict(ts_code=symbol, ex_date=ex, **value) for (symbol, ex), value in sorted(evidence.items())])
    coverage = dict(success=sum(s["status"] == "success" for s in sources), failed=sum(s["status"] != "success" for s in sources))
    artifact_hashes = {name: hashlib.sha256((cache / name).read_bytes()).hexdigest()
                       for name in ("sources.json", "records.json", "actions.json", "cash-evidence.json")}
    _json(cache / "coverage.json", dict(coverage, schema_version=1, artifacts_sha256=artifact_hashes,
        scope_sha256=scope["scope_sha256"], complete_history_proven=False))
    return dict(scope=scope, sources=sources, records=records, actions=actions, cash_evidence=evidence,
                coverage=coverage, complete_history_proven=False)


def read_fixed_scope(scope_file):
    """验证已声明的证券/日期集及原始差异明细；不重新派生研究范围。"""
    declared = json.loads(Path(scope_file).read_text()) if isinstance(scope_file, (str, Path)) else dict(scope_file)
    start, end = declared.get("start"), declared.get("end")
    symbols, records = declared.get("symbols", []), declared.get("candidate_records", [])
    if not symbols or len(symbols) != len(set(symbols)) or not _day(start) or not _day(end) or _day(start) > _day(end):
        raise ValueError("invalid-fixed-sina-scope")
    expected = _scope(symbols, start, end)
    if declared.get("scope_sha256") != expected["scope_sha256"]:
        raise ValueError("fixed-sina-scope-hash-mismatch")
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    if declared.get("candidate_rows") != len(records) or declared.get("candidate_records_sha256") != digest:
        raise ValueError("fixed-sina-candidate-records-hash-mismatch")
    if ({_symbol(row["symbol"]) for row in records} != set(expected["symbols"])
            or any(not _day(row.get("ex_date")) or not _day(start) <= _day(row["ex_date"]) <= _day(end) for row in records)):
        raise ValueError("fixed-sina-candidate-records-outside-scope")
    return declared


def load_sina_actions(cache_dir, scope_file=None):
    """只读已采集证据，恢复现金tuple key；不下载、不按可用结果缩小固定范围。

    磁盘cash-evidence.json是稳定list，含ts_code/ex_date及金额、倍率、原单位/来源。
    派生JSON校验失败会拒绝装载；单个原HTML缺失/变化则该证券列失败并移除其证据。
    """
    cache = Path(cache_dir)
    declared = scope_file
    if declared is None:
        declared = cache / ("scope-evidence.json" if (cache / "scope-evidence.json").exists() else "scope.json")
    if isinstance(declared, (str, Path)):
        declared = json.loads(Path(declared).read_text())
    if "candidate_records" in declared:
        declared = read_fixed_scope(declared)
    expected = _scope(declared["symbols"], declared.get("start", START), declared.get("end", END))
    saved = json.loads((cache / "scope.json").read_text())
    coverage = json.loads((cache / "coverage.json").read_text())
    if expected["scope_sha256"] != saved.get("scope_sha256") or expected["scope_sha256"] != coverage.get("scope_sha256"):
        raise ValueError("sina-scope-mismatch")
    artifacts = coverage.get("artifacts_sha256", {})
    for name in ("sources.json", "records.json", "actions.json", "cash-evidence.json"):
        if hashlib.sha256((cache / name).read_bytes()).hexdigest() != artifacts.get(name):
            raise ValueError("sina-derived-artifact-hash-mismatch")
    sources = json.loads((cache / "sources.json").read_text())
    indexed = {source["symbol"]: source for source in sources}
    if len(indexed) != len(sources) or set(indexed) != set(expected["symbols"]):
        raise ValueError("sina-source-scope-mismatch")
    valid, errors = set(), []
    for symbol in expected["symbols"]:
        source = indexed[symbol]
        if source["status"] != "success":
            errors.append(dict(symbol=symbol, reason=source["status"]))
            continue
        original = cache / (symbol[:6] + ".html")
        if not original.exists() or hashlib.sha256(original.read_bytes()).hexdigest() != source.get("html_sha256"):
            errors.append(dict(symbol=symbol, reason="original-html-hash-mismatch"))
        else:
            valid.add(symbol)
    actions = [row for row in json.loads((cache / "actions.json").read_text()) if row["ts_code"] in valid]
    cash = {}
    for row in json.loads((cache / "cash-evidence.json").read_text()):
        key = row["ts_code"], row["ex_date"]
        if key[0] not in valid:
            continue
        if key in cash or row.get("source_unit") != UNITS["cash"]:
            raise ValueError("invalid-independent-cash-evidence")
        cash[key] = {name: value for name, value in row.items() if name not in {"ts_code", "ex_date"}}
    return dict(actions=actions, cash_evidence=cash, sources=sources,
        scope_summary=dict(expected, candidate_rows=declared.get("candidate_rows"),
            candidate_records_sha256=declared.get("candidate_records_sha256"), success=len(valid),
            failed=len(expected["symbols"]) - len(valid), errors=errors, source_units=UNITS,
            complete_history_proven=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scope_input = parser.add_mutually_exclusive_group(required=True)
    scope_input.add_argument("--scope-file", type=Path, help="复用已冻结的证券/日期及差异明细，校验双hash")
    scope_input.add_argument("--prepared-audit", type=Path, help="首次准备时按输入差异派生范围")
    parser.add_argument("--output", type=Path, default=Path("data/quant-research/experiments/personal-active-quant/h1-sina-actions"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    scope = (read_fixed_scope(args.scope_file) if args.scope_file else dict(select_scope(args.prepared_audit),
        prepared_audit_sha256=hashlib.sha256(args.prepared_audit.read_bytes()).hexdigest()))
    args.output.mkdir(parents=True, exist_ok=True)
    _json(args.output / "scope-evidence.json", scope)
    result = collect_sina_actions(scope["symbols"], args.output, start=scope["start"], end=scope["end"], workers=args.workers,
        progress=lambda value: print(json.dumps(value), flush=True))
    print(json.dumps(dict(result["coverage"], cash_evidence_rows=len(result["cash_evidence"]), actions=len(result["actions"]))))
    return 0 if result["coverage"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
