"""精确旧分红/定向抵债记录的资格范围复核，不恢复任何缺失经济字段。"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd


ALL_CASH_SCOPE = "all-cash-no-initial-shares-or-receivables"
MIRROR = "https://finance.sina.com.cn/stock/company/sh/600238/9_1.shtml"


def row_fingerprint(row):
    # 与h1_tushare去重序列化完全一致；不能改用无空格JSON重算另一个签名。
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def validate(review, cache_dir, originals, *, account_start, initial_state):
    start = pd.Timestamp(account_start).normalize()
    if (initial_state != ALL_CASH_SCOPE or review.get("changes_strategy_rules") is not False
            or review.get("mutates_vendor_source") is not False
            or review.get("status") != "accepted-exact-old-rights-scope-only"
            or review.get("account_initial_state") != ALL_CASH_SCOPE
            or pd.Timestamp(review["account_start"]) != start):
        raise ValueError("old-rights scope requires the registered all-cash account and accepted review")
    ids, keys, verified = set(), set(), []
    for entry in review["entries"]:
        if entry["id"] in ids:
            raise ValueError("duplicate old-rights review id")
        ids.add(entry["id"])
        upper = pd.Timestamp(entry["qualification_upper_bound"])
        if pd.isna(upper) or upper >= start:
            raise ValueError("old entitlement qualification must precede account start")
        binding, documents = entry["vendor_binding"], entry["documents"]
        request = binding["request"]
        if (request.get("api_name") != "dividend" or set(request.get("params", {})) != {"ts_code"}
                or request.get("fields") != ""):
            raise ValueError("old-rights binding must use the exact public full-history request")
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        if key != binding["request_sha256"] or key in keys:
            raise ValueError("duplicate or conflicting old-rights request binding")
        keys.add(key)
        raw_bytes = (Path(cache_dir) / (key + ".json")).read_bytes()
        if hashlib.sha256(raw_bytes).hexdigest() != binding["cache_sha256"]:
            raise ValueError("old-rights exact cache fingerprint changed")
        payload = json.loads(raw_bytes)
        if any(payload.get(field) != value for field, value in request.items()) or payload.get("status") != "success":
            raise ValueError("old-rights cache request or success status conflicts")
        fields, items = payload.get("response_fields"), payload.get("items")
        if (not isinstance(fields, list) or not isinstance(items, list) or len(fields) != len(set(fields))
                or len(items) != binding["cache_row_count"] or any(len(row) != len(fields) for row in items)):
            raise ValueError("old-rights cache shape or row count changed")
        rows = [dict(zip(fields, item)) for item in items]
        index, raw = binding["cache_row_index_zero_based"], binding["raw_row"]
        if (not isinstance(index, int) or isinstance(index, bool) or index < 0 or index >= len(rows)
                or rows[index] != raw or row_fingerprint(raw) != binding["raw_row_sha256"]
                or sum(row_fingerprint(row) == binding["raw_row_sha256"] for row in rows) != 1
                or raw.get("ts_code") != request["params"]["ts_code"]
                or raw.get("ex_date") is not None or raw.get("div_proc") != "实施"):
            raise ValueError("old-rights source row is not the unique reviewed invalid-ex record")
        if not documents:
            raise ValueError("old-rights scope needs independently reviewed original evidence")
        for document in documents:
            url = urlsplit(document["url"])
            official = url.scheme == "https" and url.hostname == "static.cninfo.com.cn" and url.path.startswith("/finalpage/")
            specific_mirror = document["url"] == MIRROR and document.get("source_grade") == "B-issuer-report-text-mirror"
            if (not (official or specific_mirror) or url.username or url.password
                    or Path(document["file"]).name != document["file"]):
                raise ValueError("old-rights document is not the reviewed source")
            payload = (Path(originals) / document["file"]).read_bytes()
            if hashlib.sha256(payload).hexdigest() != document["sha256"]:
                raise ValueError("old-rights original document fingerprint changed")
            if str(document["file"]).lower().endswith(".pdf") and not payload.startswith(b"%PDF-"):
                raise ValueError("old-rights original is not a PDF")
        verified.append(dict(id=entry["id"], raw=raw, raw_row_sha256=binding["raw_row_sha256"],
            symbol=raw["ts_code"][-2:] + raw["ts_code"][:6], request_sha256=key,
            cache_sha256=binding["cache_sha256"], cache_row_index_zero_based=index,
            qualification_upper_bound=upper.date().isoformat()))
    return verified


def apply(inputs, review, cache_dir, originals, *, initial_state):
    """仅移除完全匹配的旧权利阻断归属；其余候选与原actions逐值保持。"""
    verified = validate(review, cache_dir, originals, account_start=inputs.calendar[0], initial_state=initial_state)
    remaining, audit = deepcopy(inputs.unresolved_actions), []
    for entry in verified:
        matches = []
        for index, candidate in enumerate(remaining):
            versions = candidate.get("vendor_versions", [])
            if (candidate.get("symbol") != entry["symbol"] or candidate.get("ex_date") is not None
                    or candidate.get("record_date") is not None or candidate.get("reasons") != ["vendor-invalid-ex-date"]
                    or not isinstance(versions, list) or len(versions) != 1):
                continue
            version = versions[0]
            if (version.get("raw") == entry["raw"] and row_fingerprint(version["raw"]) == entry["raw_row_sha256"]
                    and version.get("cache_file") == entry["request_sha256"] + ".json"
                    and version.get("cache_row_index_zero_based") == entry["cache_row_index_zero_based"]):
                matches.append(index)
        if len(matches) != 1:
            raise ValueError("old-rights review must match exactly one candidate without extra conflict reasons")
        remaining.pop(matches[0])
        audit.append({key: value for key, value in entry.items() if key != "raw"})
    inputs.unresolved_actions = remaining
    inputs.metadata["old_entitlement_scope"] = dict(initial_state=initial_state,
        account_start=str(pd.Timestamp(inputs.calendar[0]).date()), reviewed_exact_rows=audit,
        source_values_mutated=False, ex_record_pay_dates_restored=False, unknown_cash_filled=False,
        issuer_wide_unknowns_ignored=False, note="仅排除2015后新买入不取得的两条精确旧资格；并非全部历史现金已结清。")
    inputs.metadata["unresolved_action_candidates"] = len(remaining)
    return inputs
