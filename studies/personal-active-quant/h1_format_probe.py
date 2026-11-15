"""H1 免费原件格式试验：固定样本、分页目录、可恢复下载和未经验收的数值候选。

默认结果写入忽略目录。每次最多下载24份，显式重复执行可恢复；不产生投资收益。
提取阶段需要 pypdf。数值、单位、比较期和披露顺序仍须对原件人工验收。
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = Path(__file__).with_name("h1-format-protocol.json")
DEFAULT_OUTPUT = ROOT / "data/quant-research/experiments/personal-active-quant/h1-format-probe"
CHINA_TIME = timezone(timedelta(hours=8))
PERIODS = {"Q1": "03-31", "H1": "06-30", "Q3": "09-30", "FY": "12-31"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def select_sample(members, industries, observation_date, *, seed=20261113,
                  industry_count=8, members_per_industry=3):
    """只依赖历史有效区间；任一成员缺历史行业或区间重叠均停止。"""
    members = sorted(set(members))
    matches = {symbol: [] for symbol in members}
    for row in industries:
        if (row.get("symbol") in matches and row.get("classification") == "sw_l1"
                and str(row["start_date"])[:10] <= observation_date
                <= str(row["end_date"])[:10]):
            matches[row["symbol"]].append(str(row["industry_code"]))
    missing = [s for s, values in matches.items() if not values]
    overlapping = [s for s, values in matches.items() if len(values) > 1]
    if missing:
        raise ValueError("missing-historical-industry:" + ",".join(missing))
    if overlapping:
        raise ValueError("overlapping-historical-industry:" + ",".join(overlapping))
    grouped = {}
    for symbol, values in matches.items():
        if values[0] not in {"480000", "490000"}:
            grouped.setdefault(values[0], []).append(symbol)
    ranked = sorted(grouped, key=lambda code: (-len(grouped[code]), code))[:industry_count]
    if len(ranked) != industry_count:
        raise ValueError("insufficient-historical-industries")
    rng = random.Random(seed)
    result = []
    for code in ranked:
        if len(grouped[code]) < members_per_industry:
            raise ValueError("insufficient-industry-members:" + code)
        result.append({"industry_code": code, "member_count": len(grouped[code]),
                       "selected_symbols": sorted(rng.sample(sorted(grouped[code]),
                                                              members_per_industry))})
    return result


def validate_original_url(url):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.hostname != "static.cninfo.com.cn"
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or ".." in parsed.path.split("/")
            or not re.fullmatch(r"/finalpage/\d{4}-\d{2}-\d{2}/\d+\.[Pp][Dd][Ff]", parsed.path)):
        raise ValueError("unsafe-original-url")
    return url


def classify_announcement(row, report_years):
    title = html.unescape(re.sub(r"<[^>]*>", "", str(row.get("announcementTitle", ""))))
    compact = re.sub(r"\s+", "", title)
    years = sorted(set(int(x) for x in re.findall(r"(?<!\d)(20\d{2})(?!\d)", compact)))
    relevant_years = sorted(set(years) & set(report_years))
    year = relevant_years[0] if len(relevant_years) == 1 else None
    period = None
    if re.search(r"第一季度|一季度|一季报", compact):
        period = "Q1"
    elif re.search(r"半年度|半年报|上半年|中期", compact):
        period = "H1"
    elif re.search(r"第三季度|三季度|三季报|前三季度|1[—\-至]9月", compact):
        period = "Q3"
    elif re.search(r"年度|年年报|年报|全年", compact):
        period = "FY"
    underlying = "other-needs-content-review"
    if re.search(r"(?:季度|季|半年度|年度)报告|季报|半年报|年报", compact):
        underlying = "statement"
    elif "业绩预告" in compact or "盈利预警" in compact:
        underlying = "forecast"
    elif "业绩快报" in compact:
        underlying = "express"
    elif re.search(r"经营|主要财务|主要会计|业绩说明|业绩情况", compact):
        underlying = "operating_update"
    correction = bool(re.search(r"更正|修订|修正|补充|追溯|差错|更新后|更新版", compact))
    withdrawn = bool(re.search(r"已取消|撤回|撤销|作废", compact))
    kind = "correction" if correction else underlying
    summary = "摘要" in compact or bool(re.search(r"季度报告正文", compact))
    english = bool(re.search(r"英文|英语|English|ENGLISH", compact))
    report_match = re.fullmatch(
        r"(?P<prefix>.*?)20\d{2}年?(?:第?一季度|第?三季度|半年度|年度)报告"
        r"(?:全文|正文)?(?:[（(][^）)]*[）)])?", compact)
    pure_report = bool(report_match) and not re.search(
        r"关于|董事|监事|审计|督导|意见|通知|召开|举行|事后|问询|回复|说明|披露|预约|会计师|核查",
        report_match.group("prefix") if report_match else "")
    errors = []
    stamp = available = None
    try:
        stamp = datetime.fromtimestamp(int(row["announcementTime"]) / 1000,
                                       CHINA_TIME).date()
        available = datetime.combine(stamp + timedelta(days=1), datetime.min.time(),
                                     CHINA_TIME).isoformat()
    except (ValueError, TypeError, KeyError, OverflowError):
        errors.append("invalid-announcement-date")
    path = str(row.get("adjunctUrl", ""))
    url = "https://static.cninfo.com.cn/" + path.lstrip("/")
    try:
        validate_original_url(url)
        path_date = re.search(r"/finalpage/(\d{4}-\d{2}-\d{2})/", url).group(1)
        if stamp and path_date != stamp.isoformat():
            errors.append("announcement-path-date-mismatch")
    except ValueError:
        errors.append("unsafe-original-url")
    report_period = "%d-%s" % (year, PERIODS[period]) if year and period else None
    base = (kind == "statement" and pure_report and not summary and not english and not withdrawn
            and report_period is not None and not errors)
    relevant = bool(relevant_years) or not years
    return {"symbol": ("SH" if str(row.get("secCode", "")).startswith("6") else "SZ")
            + str(row.get("secCode", "")),
            "document_id": str(row.get("announcementId", "")),
            "announcement_title": title, "announcement_date": stamp.isoformat() if stamp else None,
            "time_precision": "date", "available_after": available,
            "report_period": report_period, "title_years": years,
            "kind": kind, "underlying_kind": underlying, "is_summary": summary,
            "pure_report_title": pure_report,
            "publication_status": "withdrawn-title" if withdrawn else "unverified",
            "language": "English" if english else "Chinese-or-unspecified",
            "base_candidate": base,
            "download_candidate": relevant and not english and not summary
            and kind != "other-needs-content-review" and not errors,
            "manual_review_required": True,
            "classification_status": "title-only-unverified",
            "document_url": url, "errors": errors, "raw_metadata": row}


def validate_directory(rows, expected, code):
    if len(rows) != expected:
        raise ValueError("directory-count-mismatch")
    ids = [str(x.get("announcementId", "")) for x in rows]
    if len(ids) != len(set(ids)) or any(not x for x in ids):
        raise ValueError("duplicate-document-id")
    if any(str(x.get("secCode")) != code for x in rows):
        raise ValueError("unexpected-security")


def repair_directory(fetch, start, end, code):
    """分页不稳定时二分同一日期范围；保留失败，不以静默去重伪装完整。"""
    rows, expected = fetch(start, end)
    try:
        validate_directory(rows, expected, code)
        return rows, {"reported_total": expected, "received_total": len(rows),
                      "pagination_repaired": False, "segments": [{"start": start, "end": end,
                                                                   "total": expected}]}
    except ValueError as exc:
        if str(exc) not in {"duplicate-document-id", "directory-count-mismatch"} or start == end:
            raise
        lower, upper = date.fromisoformat(start), date.fromisoformat(end)
        middle = lower + (upper - lower) // 2
        left, left_audit = repair_directory(fetch, start, middle.isoformat(), code)
        right, right_audit = repair_directory(fetch, (middle + timedelta(days=1)).isoformat(), end, code)
        repaired = left + right
        validate_directory(repaired, expected, code)
        return repaired, {"reported_total": expected, "received_total": len(repaired),
                          "pagination_repaired": True, "original_pagination_failure": str(exc),
                          "segments": left_audit["segments"] + right_audit["segments"]}


def read_original_chunks(chunks, maximum):
    output = bytearray()
    for chunk in chunks:
        if len(output) + len(chunk) > maximum:
            raise ValueError("original-size-limit")
        output.extend(chunk)
    if not output.startswith(b"%PDF-"):
        raise ValueError("not-pdf-original")
    return bytes(output)


def locate_metric_candidates(pages):
    """只输出原文上下文和数字候选，绝不自动填入财务事件值。"""
    patterns = {
        "parent_net_profit": re.compile(r"归属于(?:上市公司|母公司)(?:所有者|股东)的?净利润"),
        "deducted_parent_net_profit": re.compile(
            r"归属于(?:上市公司|母公司)(?:所有者|股东)的?扣除非经常性损益(?:后)?的?净利润|扣除非经常性损益后的?归属于(?:上市公司|母公司)(?:所有者|股东)的?净利润"),
    }
    candidates, reasons = [], {"numerical-values-unit-and-scope-unverified"}
    text_chars = 0
    for page in pages:
        original = page.get("text", "")
        compact = re.sub(r"\s+", "", original)
        text_chars += len(compact)
        if re.search(r"追溯|重述|调整前|调整后|同一控制|同控|会计差错", compact):
            reasons.add("restatement-or-adjustment")
        if re.search(r"上年同期|上年同期数|上年同期金额", compact):
            reasons.add("comparative-columns-need-verification")
        for metric, pattern in patterns.items():
            for match in pattern.finditer(compact):
                context = compact[max(0, match.start() - 120):match.end() + 300]
                candidates.append({"metric": metric, "page": page["page"],
                                   "label": match.group(), "context": context,
                                   "numeric_tokens": re.findall(r"[+\-−]?\d[\d,，]*(?:\.\d+)?%?", context),
                                   "units_on_page": sorted(set(re.findall(r"单位[:：]?(?:人民币)?(?:百万元|亿元|万元|千元|元)", compact))),
                                   "verified": False})
    metrics = sorted(set(x["metric"] for x in candidates))
    if len(metrics) < 2:
        reasons.add("missing-target-metric-anchor")
    return {"text_extractable": text_chars >= 50, "text_nonspace_chars": text_chars,
            "metrics_with_candidates": metrics, "both_metrics_located": len(metrics) == 2,
            "numerically_verified": False, "manual_review_reasons": sorted(reasons),
            "candidates": candidates}


def report_slots(protocol, documents):
    slots = []
    for sample in protocol["samples"]:
        for year in protocol["reports"]["report_years"]:
            for period, suffix in protocol["reports"]["periods"].items():
                report_period = "%d-%s" % (year, suffix)
                candidates = [x for x in documents if x["symbol"] == sample["symbol"]
                              and x["report_period"] == report_period and x["base_candidate"]]
                unresolved = [x for x in documents if x["symbol"] == sample["symbol"]
                              and x["report_period"] == report_period and x.get("pure_report_title")
                              and not x["is_summary"] and x["language"] != "English"
                              and (x["kind"] == "correction"
                                   or x.get("publication_status") == "withdrawn-title")]
                earliest = min((x["announcement_date"] for x in candidates), default=None)
                first = [x for x in candidates if x["announcement_date"] == earliest]
                status = "missing-directory-candidate" if not first else (
                    "directory-candidate" if len(first) == 1 else "ambiguous-first-publication")
                if unresolved and (earliest is None or any(x["announcement_date"] is None
                        or x["announcement_date"] <= earliest for x in unresolved)):
                    status = "unresolved-original-version-chain"
                slots.append({"symbol": sample["symbol"], "report_period": report_period,
                              "period": period, "status": status,
                              "document_id": first[0]["document_id"] if status == "directory-candidate" else None,
                              "first_date_candidate_ids": [x["document_id"] for x in first],
                              "unresolved_version_ids": [x["document_id"] for x in unresolved],
                              "all_original_candidate_ids": [x["document_id"] for x in candidates]})
    return slots


def priority_report_keys(protocol):
    """免费PDF与结构化渠道交叉核验：首家公司、最早固定年度Q1与FY。"""
    year = min(protocol["reports"]["report_years"])
    return {(min(industry["selected_symbols"]), "%d-%s" % (year, suffix))
            for industry in protocol["selected_industries"] for suffix in ["03-31", "12-31"]}


class PublicClient:
    """不建立Cookie会话，单并发限速，只访问冻结的公开HTTPS端点。"""

    def __init__(self, settings):
        self.settings = settings
        self.last_request = 0
        self.last_attempt_count = 0

    def request(self, method, url, **kwargs):
        import requests

        settings = self.settings
        for attempt in range(settings["max_attempts"]):
            self.last_attempt_count = attempt + 1
            time.sleep(max(0, settings["request_interval_seconds"]
                           - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            try:
                response = requests.request(method, url, headers={"User-Agent": "Mozilla/5.0",
                    "Referer": "https://www.cninfo.com.cn/"},
                    timeout=settings["timeout_seconds"], allow_redirects=False, **kwargs)
                response.raise_for_status()
                if (300 <= response.status_code < 400
                        or urlsplit(response.url).hostname != urlsplit(url).hostname):
                    response.close()
                    raise ValueError("unexpected-redirect-host")
                return response
            except (requests.RequestException, ValueError):
                if attempt + 1 == settings["max_attempts"]:
                    raise
                time.sleep(settings["retry_wait_seconds"][attempt])


def collect_metadata(protocol, output, *, sample_limit=None, symbols=None):
    client = PublicClient(protocol["network"])
    inventory_file = output / "metadata-inventory.json"
    previous = read_json(inventory_file) if inventory_file.exists() else {"documents": [], "searches": []}
    all_documents = {d["document_id"]: classify_announcement(d["raw_metadata"],
                     protocol["reports"]["report_years"]) for d in previous["documents"]}
    searches = list(previous["searches"])

    def save_search(search):
        searches[:] = [s for s in searches if (s["symbol"], s.get("report_year"), s.get("stage"))
                       != (search["symbol"], search.get("report_year"), search.get("stage"))]
        searches.append(search)
        write_json(inventory_file, {"observed_at": now(), "protocol_sha256": hashlib.sha256(
            json.dumps(protocol, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
            "searches": searches, "documents": list(all_documents.values())})
    requested = set(symbols or [s["symbol"] for s in protocol["samples"]])
    if requested.difference(s["symbol"] for s in protocol["samples"]):
        raise ValueError("security-outside-frozen-sample")
    samples = [s for s in protocol["samples"] if s["symbol"] in requested][:sample_limit]
    for sample in samples:
        symbol, code = sample["symbol"], sample["symbol"][-6:]
        org = None
        lookup_file = output / "metadata" / (code + "-lookup.json")
        try:
            client.last_attempt_count = 0
            if not lookup_file.exists():
                with client.request("POST", protocol["network"]["security_lookup_endpoint"],
                                    data={"keyWord": code, "maxNum": 10}) as response:
                    write_json(lookup_file, response.json())
            hits = [r for r in read_json(lookup_file) if str(r.get("code")) == code]
            if len(hits) != 1 or not hits[0].get("orgId"):
                raise ValueError("historical-security-lookup-unavailable")
            org = hits[0]["orgId"]
        except Exception as exc:
            save_search({"symbol": symbol, "stage": "lookup", "status": "failed",
                         "reason": str(exc), "attempts": client.last_attempt_count})
        for window in protocol["reports"]["metadata_windows"]:
            if org is None:
                continue
            search = {"symbol": symbol, **window, "status": "failed", "query_mode": "all-announcements"}
            try:
                client.last_attempt_count = 0
                pages_read = [0]

                def fetch(start, end):
                    rows, expected, page = [], None, 0
                    key = "%s-%d" % (code, window["report_year"])
                    if (start, end) != (window["start"], window["end"]):
                        key += "_%s_%s" % (start, end)
                    while expected is None or len(rows) < expected:
                        page += 1
                        pages_read[0] += 1
                        if page > 100:
                            raise ValueError("directory-page-limit")
                        page_file = output / "metadata" / ("%s-page-%03d.json" % (key, page))
                        if not page_file.exists():
                            payload = {"pageNum": str(page), "pageSize": str(protocol["network"]["metadata_page_size"]),
                                       "column": "szse", "tabName": "fulltext", "plate": "",
                                       "stock": code + "," + org, "searchkey": "", "secid": "",
                                       "category": "", "trade": "", "seDate": start + "~" + end,
                                       "sortName": "time", "sortType": "asc", "isHLtitle": "false"}
                            with client.request("POST", protocol["network"]["metadata_endpoint"], data=payload) as response:
                                write_json(page_file, response.json())
                        payload = read_json(page_file)
                        count = int(payload["totalAnnouncement"])
                        if expected is not None and count != expected:
                            raise ValueError("directory-total-changed")
                        expected = count
                        items = payload.get("announcements") or []
                        rows.extend(items)
                        if not items and len(rows) < expected:
                            raise ValueError("directory-premature-empty-page")
                    return rows, expected

                rows, audit = repair_directory(fetch, window["start"], window["end"], code)
                search.update(status="complete", **audit, all_pages_received=True,
                              pages_read=pages_read[0], classification_complete=False)
                classified_rows = {}
                for row in rows:
                    classified = classify_announcement(row, protocol["reports"]["report_years"])
                    document_id = classified["document_id"]
                    if (document_id in all_documents and all_documents[document_id]["raw_metadata"]
                            != classified["raw_metadata"]):
                        raise ValueError("conflicting-document-metadata:" + document_id)
                    classified_rows[document_id] = classified
                all_documents.update(classified_rows)
            except Exception as exc:
                search.update(status="failed", reason=str(exc), attempts=client.last_attempt_count)
            save_search(search)
            print(json.dumps({k: v for k, v in search.items() if k not in {"query_mode"}},
                             ensure_ascii=False), flush=True)
    return list(all_documents.values())


def download_originals(protocol, output, *, maximum=24, priority_only=False):
    documents = [classify_announcement(d["raw_metadata"], protocol["reports"]["report_years"])
                 for d in read_json(output / "metadata-inventory.json")["documents"]]
    inventory_file = output / "original-inventory.json"
    inventory = read_json(inventory_file) if inventory_file.exists() else {"documents": {}}
    client = PublicClient(protocol["network"])
    slots = report_slots(protocol, documents)
    if priority_only:
        wanted = priority_report_keys(protocol)
        slots = [s for s in slots if (s["symbol"], s["report_period"]) in wanted]
        write_json(output / "priority-slots.json", {"selection_rule":
            "fixed first company per selected industry, earliest fixed year, Q1 and FY; no substitution",
            "expected_count": len(wanted), "slots": slots})
    base_ids = {s["document_id"] for s in slots if s["document_id"]}
    selected = sorted([d for d in documents if d["download_candidate"]
                       and (not priority_only or d["document_id"] in base_ids)], key=lambda d:
                      (d["document_id"] not in base_ids, d["symbol"],
                       d["report_period"] or "", d["announcement_date"], d["document_id"]))
    attempted = 0
    for document in selected:
        doc_id = document["document_id"]
        target = output / "originals" / (doc_id + ".pdf")
        previous = inventory["documents"].get(doc_id, {})
        if (previous.get("status") == "downloaded" and target.exists()
                and hashlib.sha256(target.read_bytes()).hexdigest() == previous.get("document_sha256")):
            continue
        if attempted >= maximum:
            break
        attempted += 1
        record = {k: v for k, v in document.items() if k != "raw_metadata"}
        record.update(status="failed", observed_at=now(), stage="download")
        try:
            client.last_attempt_count = 0
            validate_original_url(document["document_url"])
            with client.request("GET", document["document_url"], stream=True) as response:
                size = int(response.headers.get("Content-Length") or 0)
                if size > protocol["network"]["max_original_bytes"]:
                    raise ValueError("original-size-limit")
                payload = read_original_chunks(response.iter_content(65536),
                                                protocol["network"]["max_original_bytes"])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            record.update(status="downloaded", bytes=len(payload),
                          document_sha256=hashlib.sha256(payload).hexdigest(),
                          document_file=target.relative_to(output).as_posix())
        except Exception as exc:
            record.update(reason=str(exc), attempts=client.last_attempt_count)
        inventory["documents"][doc_id] = record
        write_json(inventory_file, inventory)
        print(json.dumps({k: record[k] for k in ["symbol", "document_id", "status", "report_period"]}
                         | {"reason": record.get("reason")}, ensure_ascii=False), flush=True)
    if priority_only:
        crosscheck = []
        for slot in slots:
            record = inventory["documents"].get(slot["document_id"], {})
            crosscheck.append({**slot, "download_status": record.get("status", "not-downloaded"),
                **{key: record[key] for key in ["document_url", "announcement_date", "time_precision",
                    "document_file", "document_sha256", "bytes", "observed_at"] if key in record},
                "numerically_verified": False})
        write_json(output / "crosscheck-originals.json", {"expected_slots": len(slots),
            "selection": "first fixed company per industry, 2018 Q1 and FY; no substitution",
            "documents": crosscheck})


def extract_originals(protocol, output):
    from pypdf import PdfReader

    inventory = read_json(output / "original-inventory.json")
    for doc_id, document in inventory["documents"].items():
        if document.get("status") != "downloaded":
            continue
        extracted_file = output / "extracted" / (doc_id + ".json")
        target = output / document["document_file"]
        source_valid = target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == document["document_sha256"]
        if extracted_file.exists() and source_valid:
            prior = read_json(extracted_file)
            if (prior.get("document_sha256") == document["document_sha256"]
                    and prior.get("status") == "extracted"):
                continue
        record = {"document_id": doc_id, "document_sha256": document["document_sha256"],
                  "status": "failed", "observed_at": now()}
        try:
            if not source_valid:
                raise ValueError("document-hash-mismatch")
            reader = PdfReader(target)
            if len(reader.pages) > protocol["network"]["max_original_pages"]:
                raise ValueError("original-page-limit")
            pages = [{"page": i + 1, "text": page.extract_text() or ""}
                     for i, page in enumerate(reader.pages)]
            record.update(status="extracted", page_count=len(pages), pages=pages,
                          **locate_metric_candidates(pages))
        except Exception as exc:
            record.update(reason=str(exc))
        write_json(extracted_file, record)
        print(json.dumps({"document_id": doc_id, "status": record["status"],
                          "page_count": record.get("page_count"),
                          "both_metrics_located": record.get("both_metrics_located")}), flush=True)


def summarize(protocol, output):
    metadata = read_json(output / "metadata-inventory.json")
    originals_file = output / "original-inventory.json"
    originals = read_json(originals_file)["documents"] if originals_file.exists() else {}
    documents = [classify_announcement(d["raw_metadata"], protocol["reports"]["report_years"])
                 for d in metadata["documents"]]
    slots = report_slots(protocol, documents)
    failures, extraction, valid_originals = [], {}, {}
    for doc_id, record in originals.items():
        if record.get("status") != "downloaded":
            continue
        target = output / record["document_file"]
        if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != record["document_sha256"]:
            failures.append({"stage": "original-integrity", "document_id": doc_id,
                             "symbol": record["symbol"], "report_period": record["report_period"],
                             "reason": "document-hash-mismatch"})
        else:
            valid_originals[doc_id] = record
    for path in (output / "extracted").glob("*.json"):
        r = read_json(path)
        original = valid_originals.get(r["document_id"])
        if original and r.get("document_sha256") == original["document_sha256"]:
            extraction[r["document_id"]] = {k: v for k, v in r.items() if k not in {"pages", "candidates"}}
    for search in metadata["searches"]:
        if search["status"] != "complete":
            failures.append({"stage": "metadata", **search})
    for slot in slots:
        if slot["status"] != "directory-candidate":
            failures.append({"stage": "base-report-slot", **slot})
    for doc_id, original in originals.items():
        if original["status"] != "downloaded":
            failures.append({"stage": "download", **original})
        elif doc_id in extraction and (extraction[doc_id]["status"] != "extracted"
                                       or not extraction[doc_id].get("both_metrics_located")):
            failures.append({"stage": "metric-location", "symbol": original["symbol"],
                             "report_period": original["report_period"], **extraction[doc_id]})
    summary = {"schema_version": 1, "experiment_id": "h1-format-probe", "observed_at": now(),
        "status": "input-not-ready", "investment_returns_calculated": False,
        "sample_count": len(protocol["samples"]), "expected_base_report_slots": len(slots),
        "directory_searches_complete": sum(s["status"] == "complete" for s in metadata["searches"]),
        "directory_searches_expected": len(protocol["samples"]) * len(protocol["reports"]["metadata_windows"]),
        "metadata_document_count": len(documents),
        "title_kind_counts": dict(Counter(x["kind"] for x in documents)),
        "base_slot_status_counts": dict(Counter(x["status"] for x in slots)),
        "download_candidate_count": sum(x["download_candidate"] for x in documents),
        "downloaded_count": len(valid_originals),
        "extracted_count": sum(x["status"] == "extracted" for x in extraction.values()),
        "text_extractable_count": sum(bool(x.get("text_extractable")) for x in extraction.values()),
        "both_metrics_located_count": sum(bool(x.get("both_metrics_located")) for x in extraction.values()),
        "numerically_verified_count": 0, "all_announcement_content_classified": False,
        "limitation": "标题仅分类候选；原始单位、累计/单季、合并口径、比较期及更正前驱均未完成数值人工验收。文本与锚点命中不是数值正确率。",
        "slots": slots, "extraction": extraction, "failures": failures}
    write_json(output / "probe-summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in {"slots", "extraction", "failures"}},
                     ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["metadata", "download", "extract", "summary"])
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sample-limit", type=int)
    parser.add_argument("--symbols", nargs="+", help="仅续取冻结名单内指定证券的目录，其余结果保留")
    parser.add_argument("--max-downloads", type=int, default=24)
    parser.add_argument("--priority-only", action="store_true",
                        help="每行业固定首家公司、最早年度Q1和FY共16槽位，不替换缺失")
    args = parser.parse_args()
    if args.sample_limit is not None and args.sample_limit < 1 or args.max_downloads < 1:
        parser.error("batch limits must be positive")
    protocol = read_json(args.protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "metadata":
        collect_metadata(protocol, args.output, sample_limit=args.sample_limit, symbols=args.symbols)
    elif args.phase == "download":
        download_originals(protocol, args.output, maximum=args.max_downloads,
                           priority_only=args.priority_only)
    elif args.phase == "extract":
        extract_originals(protocol, args.output)
    else:
        summarize(protocol, args.output)


if __name__ == "__main__":
    main()
