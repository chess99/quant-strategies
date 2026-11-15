"""有界type5样例采集；默认只显示计划，实际HTTPS仅由显式执行入口触发。

成功仅指请求身份和type5响应合同通过，不证明金额是原版、日期可提前或可用于投资。
凭据只存在于进程内的JSON请求体；缓存/回执不保留任意响应、消息或异常repr。
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request


TOKEN_ENV = "PERSONAL_QUANT_TUSHARE_TOKEN"
DEFAULT_FIELDS = (
    "ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "comp_type",
    "revenue", "oper_cost", "operate_profit", "n_income", "n_income_attr_p", "update_flag",
)
IDENTITY_FIELDS = frozenset(DEFAULT_FIELDS[:6])
AMOUNT_FIELDS = frozenset(DEFAULT_FIELDS[6:11])
MAX_REQUESTS = 6
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PLAN = ROOT / "studies/factor-research/type5-probe-plan.json"
DEFAULT_CACHE = ROOT / "data/quant-research/experiments/factor-research/type5-probes"


@dataclass(frozen=True)
class HTTPResponse:
    status_code: int
    body: bytes


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # 不向另一个URL重新发送含凭据的请求体。
        return None


def _https_post(url, payload, timeout, max_response_bytes):
    request = urllib.request.Request(
        url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "quant-factor-type5-probe/1"},
    )
    opener = urllib.request.build_opener(_NoRedirect())
    try:
        with opener.open(request, timeout=timeout) as response:
            return HTTPResponse(response.status, response.read(max_response_bytes + 1))
    except urllib.error.HTTPError as error:
        # 错误体、Location和异常reason可能回显请求，均不进入日志或缓存。
        return HTTPResponse(error.code, b"")


def _endpoint(value):
    if not isinstance(value, str):
        raise ValueError("an explicit HTTPS endpoint is required")
    try:
        parsed = urllib.parse.urlsplit(value)
        port = parsed.port
    except ValueError:
        raise ValueError("invalid HTTPS endpoint") from None
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment or port == 0):
        raise ValueError("endpoint must be HTTPS without userinfo, query or fragment")
    return urllib.parse.urlunsplit(("https", parsed.netloc.lower(), parsed.path or "/", "", ""))


def _period(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{8}", value):
        raise ValueError("period requires one explicit YYYYMMDD date")
    try:
        datetime.strptime(value, "%Y%m%d")
    except ValueError:
        raise ValueError("invalid exact report period") from None
    return value


def _symbol(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", value):
        raise ValueError("ts_code requires one explicit stock symbol")
    return value


def _fields(value):
    names = value.split(",") if isinstance(value, str) else list(value) if isinstance(value, (tuple, list)) else []
    if (not all(isinstance(name, str) for name in names) or len(names) != len(DEFAULT_FIELDS)
            or len(set(names)) != len(names) or set(names) != set(DEFAULT_FIELDS)):
        raise ValueError("fields must contain exactly the registered identity and income fields")
    return ",".join(DEFAULT_FIELDS)


def _integer_code(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = Decimal(str(value))
        if not number.is_finite() or number != number.to_integral_value():
            return None
        return int(number)
    except (InvalidOperation, ValueError, OverflowError):
        return None


def _numeric(value):
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    try:
        number = Decimal(str(value))
        return number.is_finite() and math.isfinite(float(number))
    except (InvalidOperation, ValueError, TypeError, OverflowError):
        return False


def _validate_data(data, params):
    base = {"response_fields": [], "items": [], "row_count": 0, "pending_fields": []}
    if not isinstance(data, dict):
        return dict(base, status="invalid_response", reason="missing-data-object")
    names, rows = data.get("fields"), data.get("items")
    if (not isinstance(names, list) or not all(isinstance(name, str) for name in names)
            or len(names) != len(set(names)) or not isinstance(rows, list)):
        return dict(base, status="invalid_rows", reason="invalid-fields-or-items-shape")
    base["row_count"] = len(rows)
    if any(not isinstance(row, list) or len(row) != len(names) for row in rows):
        return dict(base, status="invalid_rows", reason="row-field-width-mismatch")
    kept = [name for name in names if name in DEFAULT_FIELDS]
    pending = set(DEFAULT_FIELDS).difference(kept)
    if not rows:
        return dict(base, status="empty", response_fields=kept, pending_fields=sorted(pending),
                    dropped_response_columns=len(names) - len(kept))
    if IDENTITY_FIELDS.difference(names):
        return dict(base, status="invalid_rows", reason="missing-identity-fields")
    items, mismatches = [], set()
    for values in rows:
        row = dict(zip(names, values))
        if row.get("ts_code") != params["ts_code"]:
            mismatches.add("ts_code")
        end = str(row.get("end_date"))
        if end != params["period"]:
            mismatches.add("end_date")
        if _integer_code(row.get("report_type")) != 5:
            mismatches.add("report_type")
        safe = {}
        for name in kept:
            value = row[name]
            if value is None:
                pending.add(name)
            elif name in AMOUNT_FIELDS and not _numeric(value):
                return dict(base, status="invalid_rows", reason="non-numeric-income-field")
            elif name in {"ann_date", "f_ann_date"}:
                try:
                    _period(str(value))
                except ValueError:
                    return dict(base, status="invalid_rows", reason="invalid-publication-date-field")
            elif name in {"comp_type", "update_flag"} and _integer_code(value) is None:
                return dict(base, status="invalid_rows", reason="invalid-income-metadata-field")
            safe[name] = value
        items.append([safe[name] for name in kept])
    if mismatches:
        return dict(base, status="identity_mismatch", reason="response-does-not-match-exact-request",
                    identity_mismatch_fields=sorted(mismatches))
    return dict(base, status="empty" if not rows else "success", response_fields=kept,
                items=items, pending_fields=sorted(pending),
                dropped_response_columns=len(names) - len(kept))


def _secret_variants(secret):
    encoded = secret.encode("utf-8")
    return {secret, urllib.parse.quote(secret, safe=""), urllib.parse.quote_plus(secret),
            base64.b64encode(encoded).decode(), base64.urlsafe_b64encode(encoded).decode()}


def _sanitize(value, secrets):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            compact = re.sub(r"[^a-z]", "", str(key).lower())
            if any(part in compact for part in ("token", "authorization", "cookie", "password", "secret", "apikey")) or compact == "auth":
                continue
            result[key] = _sanitize(item, secrets)
        return result
    if isinstance(value, list):
        return [_sanitize(item, secrets) for item in value]
    if isinstance(value, str):
        for secret in sorted(secrets, key=len, reverse=True):
            if secret and (len(secret) >= 8 or value == secret):
                value = value.replace(secret, "[REDACTED]")
        return value
    return value


def _atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=".type5-", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


class Type5ProbeClient:
    """单次精确报告期读取；无自动重试，总HTTP次数受六次硬上限约束。"""
    def __init__(self, endpoint, token, cache_dir, *, transport=None, max_requests=MAX_REQUESTS,
                 max_rows=1000, max_response_bytes=8 * 1024 * 1024, timeout=30):
        self.endpoint = _endpoint(endpoint)
        if not isinstance(token, str) or not token.strip():
            raise ValueError("a process-local credential is required")
        self._secret = token.strip()
        self._variants = _secret_variants(self._secret)
        if any(value and value in self.endpoint for value in self._variants):
            raise ValueError("credential material must not be part of endpoint")
        if type(max_requests) is not int or not 1 <= max_requests <= MAX_REQUESTS:
            raise ValueError("request budget must be between one and six")
        if type(max_rows) is not int or not 1 <= max_rows <= 5000:
            raise ValueError("invalid response-row ceiling")
        if type(max_response_bytes) is not int or not 1 <= max_response_bytes <= 8 * 1024 * 1024:
            raise ValueError("invalid response-byte ceiling")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid HTTPS timeout")
        self.cache_dir, self.transport = Path(cache_dir), transport or _https_post
        self.transport_mode = "stdlib-https" if transport is None else "injected"
        self.max_requests, self.requests_performed = max_requests, 0
        self.max_rows, self.max_response_bytes, self.timeout = max_rows, max_response_bytes, timeout

    def _base(self, request, identity):
        return {"schema_version": 1, "cache_id": identity, "request": request,
                "requested_at_utc": datetime.now(timezone.utc).isoformat(),
                "cache_hit": False, "vintage_verified": False, "items": [],
                "response_fields": [], "row_count": 0, "pending_fields": [],
                "availability_policy": "report_type5 does not automatically advance publication availability"}

    def probe(self, ts_code, period, fields=DEFAULT_FIELDS):
        params = {"ts_code": _symbol(ts_code), "period": _period(period), "report_type": "5"}
        request = {"endpoint": self.endpoint, "api_name": "income", "params": params, "fields": _fields(fields)}
        identity = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        target = self.cache_dir / (identity + ".json")
        if target.exists():
            try:
                cached = json.loads(target.read_text(encoding="utf-8"))
                checked = _validate_data({"fields": cached.get("response_fields"), "items": cached.get("items")}, params)
                fetched_at = datetime.fromisoformat(cached.get("requested_at_utc", ""))
                http_status = cached.get("http_status")
                if (cached.get("schema_version") == 1 and cached.get("request") == request
                        and cached.get("cache_id") == identity and type(cached.get("api_code")) is int
                        and cached["api_code"] == 0 and type(http_status) is int and 200 <= http_status < 300
                        and fetched_at.tzinfo is not None
                        and cached.get("status") in {"success", "empty"}
                        and checked["status"] == cached["status"] and cached.get("row_count") == checked["row_count"]):
                    result = self._base(request, identity)
                    result.update(checked, cache_hit=True, api_code=0, http_status=http_status,
                                  requested_at_utc=cached["requested_at_utc"])
                    return _sanitize(result, self._variants)
            except (ValueError, TypeError, AttributeError, OSError):
                pass
        if self.requests_performed >= self.max_requests:
            raise ValueError("type5 request budget exhausted")
        self.requests_performed += 1
        result = self._base(request, identity)
        payload = {"api_name": "income", "token": self._secret, "params": params, "fields": request["fields"]}
        try:
            response = self.transport(self.endpoint, payload, self.timeout, self.max_response_bytes)
        except Exception as error:
            result.update(status="transport_error", error_kind=type(error).__name__, reason="HTTPS-request-failed")
        else:
            result.update(self._parse(response, params))
        result = _sanitize(result, self._variants)
        _atomic_json(target, result)
        return result

    def _parse(self, response, params):
        base = {"status": "invalid_response"}
        if not isinstance(response, HTTPResponse) or type(response.status_code) is not int or not isinstance(response.body, bytes):
            return dict(base, reason="unsupported-transport-response")
        base["http_status"] = response.status_code
        if response.status_code in {401, 403}:
            return dict(base, status="permission_denied", reason="HTTP-access-denied")
        if not 200 <= response.status_code < 300:
            return dict(base, status="http_error", reason="HTTP-request-failed")
        if len(response.body) > self.max_response_bytes:
            return dict(base, status="response_too_large", reason="response-byte-ceiling-reached")
        try:
            provider = json.loads(response.body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return dict(base, status="invalid_json", reason="response-is-not-UTF8-JSON")
        if not isinstance(provider, dict) or type(provider.get("code")) is not int:
            return dict(base, reason="missing-or-invalid-provider-code")
        code = provider["code"]
        base["api_code"] = code
        if code != 0:
            message = str(provider.get("msg") or "")
            permission = code in {2002, -2001, -2002, 401, 403} or re.search(
                r"权限|积分|令牌|token|permission|access.denied", message, re.I)
            return dict(base, status="permission_denied" if permission else "api_error",
                        reason="provider-access-denied" if permission else "provider-code-not-zero")
        if "data" not in provider:
            return dict(base, reason="missing-provider-data-field")
        if provider["data"] is None:
            return dict(base, status="empty", reason="provider-null-data", response_fields=[],
                        items=[], row_count=0, pending_fields=list(DEFAULT_FIELDS))
        checked = _validate_data(provider["data"], params)
        if checked["status"] in {"success", "empty"}:
            data = provider["data"]
            if (checked["row_count"] >= self.max_rows or provider.get("has_more") is True
                    or data.get("has_more") is True or data.get("truncated") is True):
                checked.update(status="potential_truncation", reason="response-may-be-truncated")
        return dict(base, **checked)


def load_probe_plan(path=DEFAULT_PLAN):
    try:
        plan = json.loads(Path(path).read_text(encoding="utf-8"))
    except (ValueError, OSError):
        raise ValueError("invalid type5 probe plan") from None
    if (not isinstance(plan, dict) or type(plan.get("schema_version")) is not int or plan["schema_version"] != 1
            or plan.get("api_name") != "income" or plan.get("report_type") != "5"
            or type(plan.get("max_requests")) is not int or not 1 <= plan["max_requests"] <= MAX_REQUESTS):
        raise ValueError("plan must declare bounded exact-period income type5 reads")
    if not isinstance(plan.get("plan_id"), str) or not plan["plan_id"].strip():
        raise ValueError("plan needs an explicit identity")
    _fields(plan.get("fields"))
    probes = plan.get("probes")
    if not isinstance(probes, list) or not 1 <= len(probes) <= plan["max_requests"]:
        raise ValueError("invalid probe count")
    identities, ids = set(), set()
    for probe in probes:
        if not isinstance(probe, dict) or not isinstance(probe.get("id"), str) or not probe["id"]:
            raise ValueError("probe needs an explicit identity")
        pair = (_symbol(probe.get("ts_code")), _period(probe.get("period")))
        if pair in identities or probe["id"] in ids:
            raise ValueError("duplicate probe identity")
        identities.add(pair)
        ids.add(probe["id"])
    if any(key in plan for key in {"endpoint", "token", "auth", "cookie"}):
        raise ValueError("runtime endpoint and credential material cannot be part of probe plan")
    return plan


def run_probe_plan(plan, client):
    results = []
    for probe in plan["probes"]:
        result = client.probe(probe["ts_code"], probe["period"], fields=plan["fields"])
        results.append({"probe_id": probe["id"], **{key: result[key] for key in
                        ("status", "cache_id", "row_count", "cache_hit", "pending_fields")}})
        if result["status"] not in {"success", "empty"}:
            break
    return _sanitize({"plan_id": plan["plan_id"], "results": results,
            "live_request_performed": client.requests_performed > 0 and client.transport_mode == "stdlib-https",
            "transport_mode": client.transport_mode,
            "requests_performed": client.requests_performed, "vintage_verified": False,
            "not_attempted": [probe["id"] for probe in plan["probes"][len(results):]]}, client._variants)


class _SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(2, "参数无效；请运行 --help 查看允许的参数。\n")


def main(argv=None):
    parser = _SafeArgumentParser(description="固定六项type5样例；默认只显示计划，无HTTP、无凭据读取。")
    parser.add_argument("--execute", action="store_true", help="显式执行既有授权下的固定请求；不是购买")
    parser.add_argument("--endpoint", help="实际执行时必须显式提供不含凭据的HTTPS地址")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args(argv)
    try:
        plan = load_probe_plan(args.plan)
        if not args.execute:
            print(json.dumps({"status": "plan-only", "probes": [
                {key: probe[key] for key in ("id", "ts_code", "period")} for probe in plan["probes"]
            ], "requests_performed": 0}, ensure_ascii=False))
            return 0
        endpoint = _endpoint(args.endpoint)
        token = os.environ.get(TOKEN_ENV)
        if not token:
            if not sys.stdin.isatty():
                raise ValueError("existing private environment or interactive terminal required")
            token = getpass.getpass("请输入既有订阅的访问凭据（不回显）：")
        client = Type5ProbeClient(endpoint, token, args.cache_dir, max_requests=plan["max_requests"])
        receipt = run_probe_plan(plan, client)
        _atomic_json(args.cache_dir / "receipt.json", receipt)
        print(json.dumps(receipt, ensure_ascii=False))
        return 0 if not receipt["not_attempted"] and all(
            row["status"] in {"success", "empty"} for row in receipt["results"]) else 1
    except (ValueError, OSError, TypeError):
        print("样例请求未完成：输入、缓存或传输合同未通过；未输出凭据或原始错误。", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
