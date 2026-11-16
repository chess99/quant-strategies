"""H1 Tushare 兼容财务采集：保留供应商版本，仅供输入审计，不产生投资信号。

认证只从专用环境变量或终端隐蔽输入取得。缓存不含认证；供应商消息和异常
正文不记录。公告日只有日精度，结构化数值仍需原件及完整覆盖验收。
"""

import argparse
import getpass
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit


APIS = ("income", "forecast", "express")
DIVIDEND_DATES = {"ann_date", "record_date", "ex_date", "imp_ann_date"}
SAFE_ROW_THRESHOLD = 100  # 本地防截断阈值；不是供应商已声明的行上限。
DEFAULT_CACHE = Path("data/quant-research/experiments/personal-active-quant/h1-tushare")
SUCCESS = {"success", "empty", "potential_truncation"}
SYMBOL = re.compile(r"\d{6}\.(?:SH|SZ|BJ)")


class _RateLimiter:
    def __init__(self):
        self.lock, self.next = threading.Lock(), 0.0

    def __call__(self):
        with self.lock:
            time.sleep(max(0, self.next - time.monotonic()))
            self.next = time.monotonic() + 0.5


_GLOBAL_LIMITER = _RateLimiter()


def _day(value):
    text = str(value)
    if not re.fullmatch(r"\d{8}", text):
        raise ValueError("invalid-date")
    return datetime.strptime(text, "%Y%m%d").date()


def _request(api, params, fields):
    allowed = ({"ts_code"} | DIVIDEND_DATES) if api == "dividend" else (
        {"ts_code", "start_date", "end_date"} | ({"report_type"} if api == "income" else set()))
    if api not in APIS + ("dividend",) or not isinstance(params, dict) or set(params) - allowed:
        raise ValueError("unsupported-api-or-params")
    if "ts_code" in params or api != "dividend":
        if not SYMBOL.fullmatch(str(params.get("ts_code", ""))):
            raise ValueError("invalid-symbol")
    elif not set(params) & DIVIDEND_DATES:
        raise ValueError("invalid-symbol")
    if api == "dividend":
        for key in set(params) & DIVIDEND_DATES:
            _day(params[key])
    elif _day(params.get("start_date")) > _day(params.get("end_date")):
        raise ValueError("invalid-date-range")
    if api == "income" and params.get("report_type") not in {"1", "4", "5"}:
        raise ValueError("income-requires-report-type-1-4-or-5")
    if not isinstance(fields, str) or not re.fullmatch(r"(?:[a-zA-Z_][a-zA-Z_0-9]*(?:,[a-zA-Z_][a-zA-Z_0-9]*)*)?", fields):
        raise ValueError("invalid-fields")
    public = {"api_name": api, "params": dict(params), "fields": fields}
    if len(json.dumps(public).encode()) > 32768:
        raise ValueError("request-too-large")
    return public


class TushareClient:
    """HTTPS JSON 客户端；transport 仅用于无网络测试，生产默认 requests.post。"""

    def __init__(self, endpoint, token, *, cache_dir=DEFAULT_CACHE, transport=None,
                 max_attempts=3, max_response_bytes=10000000, limiter=None, sleep=time.sleep):
        try:
            parts = urlsplit(endpoint)
            safe = (parts.scheme == "https" and parts.hostname and parts.port != 0
                    and parts.username is None and parts.password is None
                    and "?" not in endpoint and "#" not in endpoint
                    and not re.search(r"[\s\\]", endpoint))
        except (ValueError, TypeError):
            safe = False
        if not safe:
            raise ValueError("endpoint-must-be-explicit-https-without-credentials-query-fragment")
        if not isinstance(token, str) or not token.strip() or re.search(r"\s", token):
            raise ValueError("invalid-token")
        if not 1 <= max_attempts <= 4 or not 1 <= max_response_bytes <= 25000000:
            raise ValueError("invalid-request-limits")
        self.endpoint, self._token, self.cache_dir = endpoint, token, Path(cache_dir)
        self.transport, self.max_attempts = transport, max_attempts
        self.max_response_bytes = max_response_bytes
        self.limiter, self.sleep = limiter or _GLOBAL_LIMITER, sleep

    def _redact(self, value):
        # 即使服务商把认证回显到成功数据中，也不让其进入返回值或磁盘。
        if isinstance(value, str):
            return value.replace(self._token, "[REDACTED]")
        if isinstance(value, list):
            return [self._redact(item) for item in value]
        if isinstance(value, dict):
            return {self._redact(key): self._redact(item) for key, item in value.items()}
        return value

    def fetch(self, api_name, params, fields="", *, refresh=False):
        public = _request(api_name, params, fields)
        if self._token in json.dumps(public) or self._token in self.endpoint:
            raise ValueError("credential-in-public-request")
        key = hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()
        target = self.cache_dir / (key + ".json")
        if target.exists() and not refresh:
            try:
                cached = json.loads(target.read_text(encoding="utf-8"))
                if cached.get("status") in SUCCESS and all(cached.get(k) == v for k, v in public.items()):
                    return self._redact(cached)
            except (OSError, ValueError, TypeError):
                pass
        result = {**public, "schema_version": 1, "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                  "response_fields": [], "items": [], "status": "network_error",
                  "coverage": {"provider_cap": "unknown", "safe_row_threshold": SAFE_ROW_THRESHOLD,
                               "complete_history_proven": False}}
        if api_name == "dividend":
            result["coverage"]["official_documented_cap"] = 2000  # 官方doc103，不保证兼容中转的上限。
        for attempt in range(self.max_attempts):
            self.limiter()
            reply, session, retry = None, None, False
            try:
                if self.transport is None:
                    import requests
                    session = requests.Session()
                    session.trust_env = False  # 不读 .netrc 或带认证的代理环境变量。
                    transport = session.post
                else:
                    transport = self.transport
                reply = transport(self.endpoint, json={**public, "token": self._token},
                                  timeout=(10, 45), allow_redirects=False, verify=True, stream=True)
                status = reply.status_code
                if 300 <= status < 400:
                    result["status"] = "redirect_rejected"
                elif status != 200:
                    result["status"] = "http_error"
                    result["http_status"] = status
                    retry = status == 429 or status >= 500
                else:
                    body = bytearray()
                    for chunk in reply.iter_content(chunk_size=65536):
                        body.extend(chunk)
                        if len(body) > self.max_response_bytes:
                            break
                    if len(body) > self.max_response_bytes:
                        result["status"] = "response_too_large"
                    else:
                        payload = json.loads(body)
                        if not isinstance(payload, dict) or type(payload.get("code")) is not int:
                            result["status"] = "protocol_error"
                        elif payload["code"] != 0:
                            result["status"], result["provider_code"] = "provider_error", payload["code"]
                        else:
                            data = payload.get("data")
                            names, items = (data.get("fields"), data.get("items")) if isinstance(data, dict) else (None, None)
                            if (not isinstance(names, list) or not all(isinstance(n, str) for n in names)
                                    or len(set(names)) != len(names) or not isinstance(items, list)
                                    or not all(isinstance(row, list) and len(row) == len(names) for row in items)):
                                result["status"] = "protocol_error"
                            else:
                                result.update(response_fields=names, items=items,
                                              status=("potential_truncation" if len(items) >= SAFE_ROW_THRESHOLD
                                                      else "success" if items else "empty"))
            except (ValueError, TypeError, AttributeError):
                result["status"] = "protocol_error"
            except Exception:
                result["status"], retry = "network_error", True
            finally:
                if reply is not None:
                    try:
                        reply.close()
                    except Exception:
                        pass
                if session is not None:
                    try:
                        session.close()
                    except Exception:
                        pass
            result["attempts"] = attempt + 1
            if not retry or attempt + 1 == self.max_attempts:
                break
            self.sleep(min(2 ** attempt, 4))
        result = self._redact(result)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.cache_dir, delete=False) as handle:
            json.dump(result, handle, ensure_ascii=False)
            temp = Path(handle.name)
        temp.replace(target)
        return result

    def collect(self, symbols, start, end, *, workers=2, apis=APIS, progress=None,
                refresh=False, date_window="full", max_requests=1000):
        if not 1 <= workers <= 4 or date_window not in {"full", "year"} or not symbols or max_requests < 1:
            raise ValueError("invalid-collection-scope")
        lo, hi = _day(start), _day(end)
        if lo > hi or set(apis) - set(APIS) or not apis:
            raise ValueError("invalid-collection-scope")
        windows, cursor = [], lo
        while cursor <= hi:
            stop = min(hi, date(cursor.year, 12, 31)) if date_window == "year" else hi
            windows.append((cursor, stop))
            cursor = stop + timedelta(days=1)
        plan = []
        for symbol in dict.fromkeys(symbols):
            for api in dict.fromkeys(apis):
                for first, last in windows:
                    for report_type in (("1", "4") if api == "income" else (None,)):
                        params = {"ts_code": symbol, "start_date": first.strftime("%Y%m%d"),
                                  "end_date": last.strftime("%Y%m%d")}
                        if report_type:
                            params["report_type"] = report_type
                        _request(api, params, "")
                        plan.append((api, params))
        if len(plan) > max_requests:
            raise ValueError("initial-plan-exceeds-request-budget")
        results, completed, total = [], 0, len(plan)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(self.fetch, api, params, refresh=refresh) for api, params in plan}
            while pending:
                future = next(as_completed(pending))
                pending.remove(future)
                item = future.result()
                results.append(item)
                completed += 1
                first, last = _day(item["params"]["start_date"]), _day(item["params"]["end_date"])
                if item["status"] == "potential_truncation" and first < last:
                    if total + 2 > max_requests:
                        item["coverage"]["split_budget_exhausted"] = True
                    else:
                        middle = first + (last - first) // 2
                        for a, b in ((first, middle), (middle + timedelta(days=1), last)):
                            params = {**item["params"], "start_date": a.strftime("%Y%m%d"), "end_date": b.strftime("%Y%m%d")}
                            pending.add(pool.submit(self.fetch, item["api_name"], params, refresh=refresh))
                            total += 1
                if progress:
                    progress({"completed": completed, "total": total, "symbol": item["params"]["ts_code"],
                              "api": item["api_name"], "status": item["status"]})
        return sorted(results, key=lambda x: (x["params"]["ts_code"], x["api_name"], json.dumps(x["params"], sort_keys=True)))

    def collect_dividends(self, symbols, *, workers=2, max_requests=1000, refresh=False, progress=None):
        symbols = list(dict.fromkeys(symbols))
        if not symbols or not 1 <= workers <= 4 or len(symbols) > max_requests:
            raise ValueError("invalid-dividend-collection-scope")
        for symbol in symbols:
            _request("dividend", {"ts_code": symbol}, "")
        results = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self.fetch, "dividend", {"ts_code": s}, refresh=refresh) for s in symbols]
            for future in as_completed(futures):
                item = future.result()
                results.append(item)  # 中转上限未知；不按公告区间盲目拆分公司行动请求。
                if progress:
                    progress({"completed": len(results), "total": len(symbols), "symbol": item["params"]["ts_code"],
                              "api": "dividend", "status": item["status"]})
        return sorted(results, key=lambda x: x["params"]["ts_code"])


def _public_evidence_url(value):
    try:
        parts = urlsplit(str(value or ""))
        return bool(parts.scheme == "https" and parts.hostname and not parts.username and not parts.password)
    except (ValueError, TypeError):
        return False


def cash_precision_compatibility(left, right, evidence=None, *, share_multiplier=None, base_tolerance=1e-8):
    """统一现金显示精度合同；不改金额，零须相等，扩展最多每股0.0000005元。

    扩展只允许有来源的非零税前每10股原显示字符串，且单位、归一值和倍率一致。
    原显示末位半单位再除10，与绝对上限取小；两数还须同在该显示区间内。
    """
    cap = Decimal("0.0000005")
    base = min(Decimal(str(base_tolerance)), Decimal("0.00000001"))
    if not base.is_finite() or base < 0:
        raise ValueError("invalid-cash-precision-base-tolerance")
    audit = dict(compatible=False, comparison="incompatible", left_cny=None, right_cny=None,
        difference_cny=None, base_tolerance_cny=format(base, "f"),
        effective_tolerance_cny=format(base, "f"), display_cap_cny=format(cap, "f"),
        precision_evidence_valid=False)
    try:
        a, b = Decimal(str(left)), Decimal(str(right))
        if not a.is_finite() or not b.is_finite() or a < 0 or b < 0:
            return audit
        difference = a - b
        audit.update(left_cny=format(a, "f"), right_cny=format(b, "f"), difference_cny=format(difference, "f"))
        if difference == 0:
            audit.update(compatible=True, comparison="exact")
            return audit
        if a == 0 or b == 0:
            audit.update(zero_requires_exact=True, effective_tolerance_cny="0")
            return audit
        if abs(difference) <= base:
            audit.update(compatible=True, comparison="representation-compatible")
            return audit
        supplied = evidence or {}
        raw = supplied.get("raw_cash_per_10")
        if (not isinstance(raw, str) or len(raw) > 128
                or not re.fullmatch(r"[+]?(?:\d+(?:\.\d*)?|\.\d+)", raw)
                or supplied.get("source_unit") != "gross CNY per 10 pre-action shares"
                or not _public_evidence_url(supplied.get("source_ref"))):
            return audit
        displayed, normalized = Decimal(raw), Decimal(str(supplied.get("cash_per_share")))
        stated_mult, required_mult = Decimal(str(supplied.get("share_multiplier"))), Decimal(str(share_multiplier))
        if (not displayed.is_finite() or displayed <= 0 or not normalized.is_finite() or normalized <= 0
                or not stated_mult.is_finite() or not required_mult.is_finite()
                or stated_mult <= 0 or required_mult <= 0
                or abs(stated_mult - required_mult) > Decimal("0.000000001")
                or abs(normalized - displayed / 10) > base):
            return audit
        half_unit = Decimal(10) ** displayed.as_tuple().exponent / 2 / 10
        tolerance, anchor = min(half_unit, cap), displayed / 10
        audit.update(precision_evidence_valid=True, raw_cash_per_10=raw,
            source_unit=supplied["source_unit"], source_ref=supplied["source_ref"],
            display_anchor_cny=format(anchor, "f"), display_half_unit_cny=format(half_unit, "f"),
            effective_tolerance_cny=format(tolerance, "f"))
        if (abs(difference) <= tolerance and abs(a - anchor) <= tolerance and abs(b - anchor) <= tolerance):
            audit.update(compatible=True, comparison="rounded-compatible")
    except (InvalidOperation, TypeError, ValueError, OverflowError):
        pass
    return audit


def normalize_dividend_records(rows, *, start=None, end=None, share_multipliers=None,
                               cash_evidence=None, tax_basis_evidence=None):
    """保留进度版本；账户权益按拆前每股，缺失不填零，冲突同行全部排除。

    share_multipliers 以 (TS代码, ISO除权日) 为键，由调用方提供独立已验收来源。
    总送转和一个成分明确时，唯一推导另一个并留来源；现金空值不据此填零。
    这里只产生结构化候选；不证明服务商完整性或原件真实性。
    """
    lower, upper = _day(start) if start else date.min, _day(end) if end else date.max
    if lower > upper:
        raise ValueError("invalid-ex-date-range")
    records, groups, actions = [], {}, []
    for index, row in enumerate(rows):
        reasons, flags = [], []
        def day(key):
            try:
                return _day(row.get(key)).isoformat()
            except (ValueError, TypeError):
                return None
        def number(value):
            try:
                value = Decimal(str(value))
                return value if value.is_finite() and value >= 0 else None
            except InvalidOperation:
                return None
        ex, pay, listed = day("ex_date"), day("pay_date"), day("div_listdate")
        gross, stock = number(row.get("cash_div_tax")), number(row.get("stk_div"))
        action_source = "tushare-compatible/dividend/%s/%s/%s" % (
            row.get("ts_code"), ex or "unknown", row.get("end_date", "unknown"))
        cash_source = action_source if gross is not None else None
        key = row.get("ts_code"), ex
        independent_cash = dict((cash_evidence or {}).get(key) or {})
        tax_evidence = dict((tax_basis_evidence or {}).get(key) or {})
        bo, co = number(row.get("stk_bo_rate")), number(row.get("stk_co_rate"))
        for value, field, reason in ((bo, "stk_bo_rate", "invalid-stock-bonus-rate"),
                                     (co, "stk_co_rate", "invalid-capital-conversion-rate")):
            if value is None and row.get(field) not in (None, ""):
                reasons.append(reason)
        external = number((share_multipliers or {}).get((row.get("ts_code"), ex)))
        source = "tushare-stk-div"
        if stock is None and row.get("stk_div") not in (None, ""):
            reasons.append("invalid-stock-dividend-rate")
        if stock is None and row.get("stk_div") in (None, "") and external is not None and external >= 1:
            stock, source = external - 1, "external-crosscheck"
        derived_fields = []
        component_source = "tushare-reported-components" if bo is not None and co is not None else "unavailable"
        if stock is not None:
            if bo is None and row.get("stk_bo_rate") in (None, "") and co is not None:
                inferred = stock - co
                if inferred >= 0:
                    bo, component_source = inferred, "derived-total-minus-capital-conversion"
                    derived_fields.append("stock_bonus_rate")
                else:
                    reasons.append("stock-dividend-component-conflict")
            elif co is None and row.get("stk_co_rate") in (None, "") and bo is not None:
                inferred = stock - bo
                if inferred >= 0:
                    co, component_source = inferred, "derived-total-minus-stock-bonus"
                    derived_fields.append("capital_conversion_rate")
                else:
                    reasons.append("stock-dividend-component-conflict")
        cash_status, precision_audit = "not-supplied", None
        if gross is None and row.get("cash_div_tax") not in (None, ""):
            reasons.append("invalid-gross-cash-dividend")
        if independent_cash:
            independent_amount = number(independent_cash.get("cash_per_share"))
            independent_mult = number(independent_cash.get("share_multiplier"))
            if (not _public_evidence_url(independent_cash.get("source_ref"))
                    or independent_amount is None or independent_mult is None or independent_mult <= 0
                    or stock is None):
                cash_status = "invalid-or-unverifiable"
                flags.append("invalid-independent-cash-evidence")
            elif abs(independent_mult - 1 - stock) > Decimal("0.000000001"):
                cash_status = "share-conflict"
                reasons.append("independent-share-multiplier-conflict")
            elif gross is not None:
                precision_audit = cash_precision_compatibility(gross, independent_amount,
                    independent_cash, share_multiplier=1 + stock)
                if not precision_audit["compatible"]:
                    cash_status = "amount-conflict"
                    reasons.append("independent-cash-amount-conflict")
                elif precision_audit["comparison"] == "rounded-compatible":
                    cash_status = "rounded-compatible"
                    flags.append("cash-rounded-compatible")
                else:
                    cash_status = "matches-reported-gross"
            elif gross is None and row.get("cash_div_tax") in (None, ""):
                gross, cash_source = independent_amount, independent_cash["source_ref"]
                cash_status = "filled-from-independent-evidence"
                derived_fields.append("cash_dividend_per_pre_action_share")
            else:
                cash_status = "matches-reported-gross"
        par_value = row.get("bonus_tax_par_value_per_share")
        par_source = row.get("bonus_tax_basis_source_ref")
        if tax_evidence:
            evidenced_par = number(tax_evidence.get("bonus_tax_par_value_per_share",
                                                    tax_evidence.get("par_value_per_share")))
            evidenced_source = tax_evidence.get("bonus_tax_basis_source_ref", tax_evidence.get("source_ref"))
            if (evidenced_par is None or evidenced_par <= 0 or not _public_evidence_url(evidenced_source)):
                flags.append("invalid-independent-tax-basis-evidence")
            elif par_value in (None, ""):
                par_value, par_source = format(evidenced_par.normalize(), "f"), evidenced_source
                derived_fields.append("bonus_tax_par_value_per_share")
            elif number(par_value) != evidenced_par:
                reasons.append("bonus-tax-basis-evidence-conflict")
            elif not par_source:
                par_source = evidenced_source
        if row.get("div_proc") != "实施": reasons.append("not-implemented")
        if not SYMBOL.fullmatch(str(row.get("ts_code", ""))): reasons.append("invalid-symbol")
        if ex is None: reasons.append("invalid-ex-date")
        elif not lower <= date.fromisoformat(ex) <= upper: reasons.append("outside-ex-date-range")
        if day("record_date") is None: reasons.append("missing-record-date")
        if gross is None: reasons.append("missing-gross-cash-dividend")
        if stock is None: reasons.append("missing-stock-dividend-rate")
        if bo is None or co is None: flags.append("stock-components-unavailable")
        elif stock is not None and abs(stock - bo - co) > Decimal("0.000000001"):
            reasons.append("stock-dividend-component-conflict")
        if external is not None and stock is not None and abs(external - 1 - stock) > Decimal("0.000000001"):
            reasons.append("external-share-multiplier-conflict")
        if gross is not None and gross > 0 and pay is None: reasons.append("missing-pay-date")
        if stock is not None and stock > 0 and listed is None: reasons.append("missing-share-available-date")
        if ex and pay and pay < ex: reasons.append("payment-before-ex-date")
        if ex and listed and listed < ex: reasons.append("share-availability-before-ex-date")
        record = {"row_index": index, "raw": dict(row), "symbol": row.get("ts_code"), "ex_date": ex,
                  "cash_dividend_per_pre_action_share": format(gross.normalize(), "f") if gross is not None else None,
                  "cash_amount_source_ref": cash_source, "cash_evidence_status": cash_status,
                  "cash_precision_audit": precision_audit,
                  "independent_cash_evidence": independent_cash or None,
                  "share_multiplier": format((1 + stock).normalize(), "f") if stock is not None else None,
                  "share_multiplier_source": source, "cash_available_date": pay,
                  "share_available_date": listed, "record_date": day("record_date"),
                  "implementation_announcement_date": day("imp_ann_date"),
                  "stock_bonus_rate": format(bo.normalize(), "f") if bo is not None else None,
                  "capital_conversion_rate": format(co.normalize(), "f") if co is not None else None,
                  "stock_component_source": component_source, "derived_fields": derived_fields,
                  "bonus_tax_par_value_per_share": par_value,
                  "bonus_tax_basis_source_ref": par_source,
                  "independent_tax_basis_evidence": tax_evidence or None,
                  "bonus_tax_pay_date": day("bonus_tax_pay_date"),
                  "source_ref": action_source,
                  "entitlement_basis": "pre-action-share", "cash_tax_basis": "gross-before-tax",
                  "exclusion_reasons": reasons, "audit_flags": flags}
        records.append(record)
        if row.get("div_proc") == "实施" and ex is not None:
            groups.setdefault((record["symbol"], ex), []).append(record)
    keys = ("cash_dividend_per_pre_action_share", "share_multiplier", "cash_available_date",
            "share_available_date", "record_date", "stock_bonus_rate", "capital_conversion_rate",
            "bonus_tax_par_value_per_share", "bonus_tax_basis_source_ref", "bonus_tax_pay_date")
    for versions in groups.values():
        conflict = False
        for key in keys:
            known = [r for r in versions if r[key] is not None]
            if key == "cash_dividend_per_pre_action_share" and known:
                reference = known[0]
                for other in known[1:]:
                    check = cash_precision_compatibility(reference[key], other[key],
                        reference.get("independent_cash_evidence"), share_multiplier=reference["share_multiplier"])
                    conflict |= not check["compatible"]
                    if check["comparison"] == "rounded-compatible":
                        for record in (reference, other):
                            record.setdefault("cash_version_precision_audit", []).append(check)
                            if "cash-rounded-compatible" not in record["audit_flags"]:
                                record["audit_flags"].append("cash-rounded-compatible")
            else:
                conflict |= len({r[key] for r in known}) > 1
        chosen = False
        # 同条款兼容版本优先保留较完整的税成分；全部原行与重复版本仍留在 records。
        for record in sorted(versions, key=lambda r: -sum(r[k] is not None for k in keys)):
            if conflict: record["exclusion_reasons"].append("implemented-action-conflict")
            if not record["exclusion_reasons"]:
                if chosen: record["exclusion_reasons"].append("duplicate-action-version")
                else:
                    actions.append({k: v for k, v in record.items() if k not in {"raw", "exclusion_reasons"}})
                    chosen = True
    return {"records": records, "actions": actions, "complete_history_proven": False}


def _accepted_dividend_supplement(cache_dir, symbol, payload, source, entry, start, end,
                                  share_multipliers):
    """验收仅覆盖明确复核的已知日期，不把100行阈值改成完整历史保证。"""
    def day(value):
        return _day(value) if re.fullmatch(r"\d{8}", str(value)) else date.fromisoformat(str(value))
    if (entry.get("all_crosschecks_match") is not True or not entry.get("check_method")
            or entry.get("full_request_status") != source["status"]
            or entry.get("full_request_rows") != len(payload["items"])):
        raise ValueError("review-not-accepted-or-stale-request")
    if entry.get("full_cache_sha256") not in (None, source["sha256"]):
        raise ValueError("review-full-cache-hash-mismatch")
    if not start or not end:
        raise ValueError("review-requires-explicit-date-range")
    lower, upper = day(start), day(end)
    if ((entry.get("coverage_start") and lower < day(entry["coverage_start"]))
            or (entry.get("coverage_end") and upper > day(entry["coverage_end"]))):
        raise ValueError("review-outside-validated-range")
    validated = {day(value).isoformat() for value in entry.get("validated_ex_dates", [])}
    full_rows = [dict(zip(payload["response_fields"], row)) for row in payload["items"]]
    known = set()
    for row in full_rows:
        if row.get("div_proc") == "实施" and row.get("ex_date"):
            ex = day(row["ex_date"])
            if lower <= ex <= upper:
                known.add(ex.isoformat())
    for (ts_code, ex), _ in (share_multipliers or {}).items():
        if ts_code == symbol and lower <= day(ex) <= upper:
            known.add(day(ex).isoformat())
    if not known.issubset(validated):
        raise ValueError("unvalidated-known-ex-date")
    if entry.get("request_count", -1) < len(validated):
        raise ValueError("review-request-count-mismatch")
    supplements = []
    for ex in sorted(validated):
        public = {"api_name": "dividend", "params": {"ts_code": symbol,
                  "ex_date": day(ex).strftime("%Y%m%d")}, "fields": ""}
        key = hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()
        path = Path(cache_dir) / (key + ".json")
        try:
            daily = json.loads(path.read_text(encoding="utf-8"))
            if (any(daily.get(k) != v for k, v in public.items())
                    or daily.get("status") not in {"success", "empty"}):
                raise ValueError("daily-supplement-not-successful")
            fields, items = daily["response_fields"], daily["items"]
            if (not isinstance(fields, list) or not isinstance(items, list)
                    or len(fields) != len(set(fields))
                    or any(not isinstance(row, list) or len(row) != len(fields) for row in items)):
                raise ValueError("daily-supplement-shape-invalid")
            rows = [dict(zip(fields, item)) for item in items]
            if any(row.get("ts_code") != symbol or day(row.get("ex_date")).isoformat() != ex
                   for row in rows):
                raise ValueError("daily-supplement-outside-query")
            # 父请求已经报告的该日原行不能在日查询中消失；新增日行保留以补已知日期。
            canon = lambda row: json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
            reported = {canon(row) for row in full_rows
                        if row.get("ex_date") and day(row["ex_date"]).isoformat() == ex}
            if not reported.issubset({canon(row) for row in rows}):
                raise ValueError("daily-supplement-parent-row-mismatch")
            for index, row in enumerate(rows):
                supplements.append((row, {"cache_file": path.name,
                    "cache_row_index_zero_based": index,
                    "cache_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))
        except (OSError, KeyError, TypeError):
            raise ValueError("missing-or-invalid-daily-supplement") from None
    return supplements, sorted(validated)


def load_dividend_cache(cache_dir, symbols, *, start=None, end=None, share_multipliers=None,
                        review=None, cash_evidence=None, tax_basis_evidence=None):
    """离线重读单证券全史分红缓存；只定位固定证券的已知请求键，不扫描财务正文。

    与 collect_dividends 的公开请求完全相同，不初始化认证客户端、不联网。
    缺文件、失败响应与疑似截断保留审计，不将其当作无分红的完整历史。
    """
    symbols = sorted(set(symbols))
    if not symbols or any(not SYMBOL.fullmatch(str(s)) for s in symbols):
        raise ValueError("invalid-fixed-dividend-symbols")
    if isinstance(review, (str, Path)):
        review = json.loads(Path(review).read_text(encoding="utf-8"))
    entries = {}
    for entry in (review or {}).get("accepted_supplements", []):
        if entry.get("ts_code") in entries:
            raise ValueError("duplicate-dividend-review-entry")
        entries[entry.get("ts_code")] = entry
    rows, provenance, sources, counts, accepted = [], [], [], {}, 0
    for symbol in symbols:
        public = {"api_name": "dividend", "params": {"ts_code": symbol}, "fields": ""}
        key = hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()
        path = Path(cache_dir) / (key + ".json")
        source = {"symbol": symbol, "cache_file": path.name, "status": "missing-cache"}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or any(payload.get(k) != v for k, v in public.items()):
                raise ValueError("request-key-mismatch")
            source.update(status=payload.get("status", "invalid-cache"),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          coverage=payload.get("coverage", {}),
                          fetched_at_utc=payload.get("fetched_at_utc"))
            if source["status"] in SUCCESS:
                fields, items = payload.get("response_fields"), payload.get("items")
                if (not isinstance(fields, list) or not isinstance(items, list)
                        or len(fields) != len(set(fields))
                        or any(not isinstance(row, list) or len(row) != len(fields) for row in items)):
                    raise ValueError("invalid-response-shape")
                prepared = [dict(zip(fields, item)) for item in items]
                if any(row.get("ts_code") != symbol for row in prepared):
                    raise ValueError("unexpected-security")
                combined = [(row, {"cache_file": path.name, "cache_row_index_zero_based": i})
                            for i, row in enumerate(prepared)]
                if symbol in entries:
                    try:
                        supplements, validated = _accepted_dividend_supplement(cache_dir, symbol,
                            payload, source, entries[symbol], start, end, share_multipliers)
                        combined.extend(supplements)
                        source.update(effective_coverage_status="accepted-known-date-supplement",
                            validated_ex_dates=validated, unknown_date_omissions_excluded=False)
                        accepted += 1
                    except (ValueError, InvalidOperation) as exc:
                        source["review_rejection_reason"] = str(exc)
                indices, deduplicated = {}, []
                for row, alias in combined:
                    fingerprint = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
                    if fingerprint in indices:
                        deduplicated[indices[fingerprint]][1]["cache_source_aliases"].append(alias)
                    else:
                        indices[fingerprint] = len(deduplicated)
                        deduplicated.append((row, {**alias, "cache_source_aliases": [alias]}))
                rows.extend(row for row, _ in deduplicated)
                provenance.extend(alias for _, alias in deduplicated)
                source["row_count"] = len(items)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError):
            source.update(status="invalid-cache")
        counts[source["status"]] = counts.get(source["status"], 0) + 1
        sources.append(source)
    report = normalize_dividend_records(rows, start=start, end=end,
        share_multipliers=share_multipliers, cash_evidence=cash_evidence,
        tax_basis_evidence=tax_basis_evidence)
    for record in report["records"] + report["actions"]:
        record.update(provenance[record["row_index"]])
    report.update(requested_symbols=symbols, cache_sources=sources, cache_status_counts=counts,
                  accepted_supplement_count=accepted)
    return report


def normalize_records(api_name, rows):
    """逐行逐指标保留；重复披露留链，同日不同值报告冲突，不选最终版本。"""
    if api_name not in APIS:
        raise ValueError("unsupported-api")
    specs = {"income": [("parent_net_profit", "n_income_attr_p", "n_income_attr_p"),
                        ("total_operating_income", "total_revenue", "total_revenue"),
                        ("operating_revenue", "revenue", "revenue")],
             "forecast": [("parent_net_profit", "net_profit_min", "net_profit_max")],
             "express": [("net_profit_unverified_scope", "n_income", "n_income"),
                         ("operating_revenue", "revenue", "revenue")]}
    events, groups = [], {}
    for row_index, row in enumerate(rows):
        flags, published, available = [], None, None
        for key in ("f_ann_date", "ann_date"):
            if row.get(key):
                try:
                    day = _day(row[key])
                    published = day.isoformat() + "T00:00:00+08:00"
                    available = (day + timedelta(days=1)).isoformat() + "T00:00:00+08:00"
                    break
                except (ValueError, TypeError):
                    flags.append("invalid-publication-date:" + key)
        if published is None:
            flags.append("missing-publication-date")
        if api_name == "income" and str(row.get("report_type")) not in {"1", "4"}:
            flags.append("unknown-report-type")
        for metric, lower_key, upper_key in specs[api_name]:
            if row.get(lower_key) is None and row.get(upper_key) is None:
                continue
            local = list(flags)
            try:
                lower, upper = Decimal(str(row.get(lower_key))), Decimal(str(row.get(upper_key)))
                if not lower.is_finite() or not upper.is_finite() or lower > upper:
                    raise ValueError
                scale = 10000 if api_name == "forecast" else 1
                values = (format(lower * scale, "f"), format(upper * scale, "f"))
            except (ValueError, InvalidOperation):
                values = (None, None)
                local.append("invalid-value-range")
            if metric == "net_profit_unverified_scope":
                local.append("parent-scope-requires-original")
            event = {"api_name": api_name, "row_index": row_index, "symbol": row.get("ts_code"),
                     "report_period": row.get("end_date"), "metric": metric, "raw": dict(row),
                     "basis": "cumulative", "value_origin": "provider-structured-unverified",
                     "accounting_scope": "unverified" if metric == "net_profit_unverified_scope" else "consolidated",
                     "published_at": published, "time_precision": "date", "available_after": available,
                     "value_lower": values[0], "value_upper": values[1], "value_unit": "CNY",
                     "raw_value_lower": row.get(lower_key), "raw_value_upper": row.get(upper_key),
                     "raw_unit": "10k-CNY" if api_name == "forecast" else "CNY",
                     "h1_contract_eligible": False, "audit_flags": local, "status": "unverified-information"}
            chain = (event["symbol"], event["report_period"], metric)
            groups.setdefault(chain, []).append(event)
            events.append(event)
    for chain in groups.values():
        seen, same_day = set(), {}
        for event in sorted(chain, key=lambda e: (e["published_at"] or "9999", e["row_index"])):
            values = event["value_lower"], event["value_upper"]
            if values in seen and None not in values:
                event["status"] = "repeated-information"
            seen.add(values)
            same_day.setdefault(event["published_at"], []).append(event)
        for records in same_day.values():
            if len({(e["value_lower"], e["value_upper"]) for e in records}) > 1:
                for event in records:
                    event["audit_flags"].append("version-value-conflict")
    return events


def coverage_report(results, ipo_dates=None):
    """原报季度缺期诊断；截止日仅按法定季度披露截止日作预计，不补值。"""
    ipo_dates, output = ipo_dates or {}, []
    for symbol in sorted({r["params"]["ts_code"] for r in results}):
        selected = [r for r in results if r["params"]["ts_code"] == symbol]
        start = min(_day(r["params"]["start_date"]) for r in selected)
        end = max(_day(r["params"]["end_date"]) for r in selected)
        income = [r for r in selected if r["api_name"] == "income" and r["params"].get("report_type") == "1"]
        present = {dict(zip(r["response_fields"], row)).get("end_date") for r in income for row in r["items"]}
        ipo = _day(ipo_dates[symbol]) if symbol in ipo_dates else None
        expected = []
        for year in range(start.year - 1, end.year + 1):
            for period, due in [(date(year, 3, 31), date(year, 4, 30)), (date(year, 6, 30), date(year, 8, 31)),
                                (date(year, 9, 30), date(year, 10, 31)), (date(year, 12, 31), date(year + 1, 4, 30))]:
                if start <= due <= end and (ipo is None or period >= ipo):
                    expected.append(period.strftime("%Y%m%d"))
        output.append({"symbol": symbol, "provider_cap": "unknown", "complete_history_proven": False,
                       "ipo_date_known": ipo is not None, "expected_periods": expected,
                       "missing_or_unresolved_periods": [p for p in expected if p not in present],
                       "failed_requests": sum(r["status"] not in SUCCESS for r in selected),
                       "split_budget_exhausted_windows": sum(r.get("coverage", {}).get("split_budget_exhausted", False) for r in selected),
                       "potentially_truncated_windows": sum(r["status"] == "potential_truncation" for r in selected)})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--symbols", nargs="+", help="显式 Tushare 代码，如 002415.SZ")
    scope.add_argument("--symbols-file", type=Path, help="固定证券范围JSON：数组或包含symbols数组的对象")
    parser.add_argument("--start", required=True, help="公告日期 YYYYMMDD")
    parser.add_argument("--end", required=True, help="公告日期 YYYYMMDD")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--date-window", choices=["full", "year"], default="full")
    parser.add_argument("--max-requests", type=int, default=1000, help="含拆窗的查询预算，不含有限重试")
    parser.add_argument("--apis", nargs="+", choices=APIS, default=APIS)
    parser.add_argument("--dividends-only", action="store_true", help="独立基础分红接口；start/end仅用于本地除权日筛选")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    try:
        if args.symbols_file:
            payload = json.loads(args.symbols_file.read_text(encoding="utf-8"))
            args.symbols = payload.get("symbols") if isinstance(payload, dict) else payload
            if (not isinstance(args.symbols, list) or not args.symbols
                    or any(not isinstance(symbol, str) or not SYMBOL.fullmatch(symbol)
                           for symbol in args.symbols)):
                raise ValueError("invalid-fixed-symbol-file")
        token = os.environ.get("PERSONAL_QUANT_TUSHARE_TOKEN")
        if not token:
            if not sys.stdin.isatty():
                raise ValueError("interactive-terminal-required-for-hidden-token-input")
            token = getpass.getpass("Tushare token (hidden): ")
        client = TushareClient(args.endpoint, token, cache_dir=args.cache_dir)
        progress = lambda p: print("{completed}/{total} {symbol} {api} {status}".format(**p), flush=True)
        if args.dividends_only:
            results = client.collect_dividends(args.symbols, workers=args.workers,
                                               refresh=args.refresh, max_requests=args.max_requests,
                                               progress=progress)
            rows = [dict(zip(result["response_fields"], row)) for result in results
                    if result["status"] in SUCCESS for row in result["items"]]
            report = normalize_dividend_records(rows, start=args.start, end=args.end)
            report_name = "dividend-coverage.json"
        else:
            results = client.collect(args.symbols, args.start, args.end, workers=args.workers,
                                     apis=args.apis, refresh=args.refresh, date_window=args.date_window,
                                     max_requests=args.max_requests, progress=progress)
            report = coverage_report(results)
            report_name = "coverage.json"
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        (args.cache_dir / report_name).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("completed requests=%d failed=%d" % (len(results), sum(r["status"] not in SUCCESS for r in results)))
        return int(any(r["status"] not in SUCCESS for r in results))
    except Exception:
        # 不让第三方异常、路径或验证输入通过 traceback 泄漏认证。
        print("collection-failed; no provider error text recorded")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
