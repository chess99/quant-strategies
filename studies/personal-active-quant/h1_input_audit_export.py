"""从显式提供的H1原件核对底稿导出公开输入审计；不联网、不计算收益。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from decimal import Decimal
from pathlib import Path


STUDY_DIR = Path(__file__).resolve().parent
ROOT = STUDY_DIR.parents[1]
for directory in (STUDY_DIR, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from h1_data import audit_disclosure_events  # noqa: E402
from quant_research.result_export import (  # noqa: E402
    input_summary, prepare_result_directory, write_local_result_manifest,
)


def classify_provider_update(initial, current, final, *, original_notice, provider_notice):
    values = [Decimal(str(value)) for value in (initial, current, final)]
    if not all(value.is_finite() for value in values):
        raise ValueError("finite monetary values are required")
    initial, current, final = values
    same_notice = str(original_notice)[:10] == str(provider_notice)[:10]
    return {
        "initial_value_cny": str(initial), "provider_current_value_cny": str(current),
        "final_report_value_cny": str(final), "notice_date_unchanged": same_notice,
        "change_from_initial_cny": str(current - initial),
        "matches_final_report": current == final,
        "demonstrated_final_value_backfill": same_notice and current != initial and current == final,
    }


def first_amount_after_label(text, label):
    pattern = re.escape(label) + r"\s+(\d{1,3}(?:,\d{3})+\.\d{2})"
    match = re.search(pattern, text)
    if match is None:
        raise ValueError("financial label and amount were not found: " + label)
    return str(Decimal(match.group(1).replace(",", "")))


def public_contract_audit(audit):
    fields = {"event_id", "symbol", "report_period", "metric", "basis", "accounting_scope",
              "kind", "document_id", "document_url", "document_sha256", "published_at",
              "time_precision", "observed_at", "value_lower", "value_upper", "value_unit",
              "value_origin", "value_form", "extraction", "version", "supersedes_event_id",
              "publication_not_before", "available_after", "first_information_for_metric",
              "prior_event_id", "eligible_new_information", "status"}
    return {
        "schema_version": 1, "status": "input-not-ready", "h1_returns_tested": False,
        "ready_for_h1_event_construction": audit["ready_for_h1_event_construction"],
        "input_event_count": audit["input_event_count"], "errors": audit["errors"],
        "scope": "Two fixed companies, four 2024 reporting periods; a data-mechanics pilot, not the investment universe.",
        "interpretation": "A structurally supported numerical update is not an earnings surprise or an investment signal.",
        "events": [{key: value for key, value in event.items() if key in fields}
                   for event in audit["events"]],
    }


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_evidence(cache_root):
    cache = Path(cache_root).resolve()
    events, coverage = _load(cache / "original-events.json"), _load(cache / "coverage.json")
    audit = public_contract_audit(audit_disclosure_events(events, coverage, artifact_root=cache))
    inventory = {doc["announcementId"]: doc for doc in _load(cache / "original-inventory.json")["documents"]}
    capture = _load(cache / "eastmoney-express-002415-2024fy.json")
    rows = (capture["response"].get("result") or {}).get("data") or []
    if len(rows) != 1 or rows[0].get("SECURITY_CODE") != "002415" or not rows[0]["REPORT_DATE"].startswith("2024-12-31"):
        raise ValueError("expected exactly one fixed-company, fixed-period provider capture")
    provider = rows[0]

    def original(identifier, page, label):
        doc = inventory[identifier]
        file = (cache / doc["document_file"]).resolve()
        if not file.is_relative_to(cache) or hashlib.sha256(file.read_bytes()).hexdigest() != doc["document_sha256"]:
            raise ValueError("original PDF identity could not be verified")
        text = _load(cache / "extracted" / (identifier + ".json"))[page - 1]["text"]
        match = re.search(r"\s*".join(re.escape(character) for character in label), text)
        if match is None:
            raise ValueError("the manually checked original page lacks its financial label")
        return {"document_id": identifier, "url": doc["document_url"], "page": page,
                "pdf_sha256": doc["document_sha256"],
                "context": re.sub(r"\s+", " ", text[match.start():match.start() + 430]).strip()}, text

    def value(identifier, period, kind):
        matching = [event for event in events if event["document_id"] == identifier
                    and event["report_period"] == period and event["metric"] == "parent_net_profit"
                    and event["kind"] == kind]
        if len(matching) != 1 or matching[0]["value_origin"] != "original-document" or not matching[0]["extraction"]["verified"]:
            raise ValueError("missing independently checked original numerical event")
        return matching[0]

    early = value("1222606264", "2024-12-31", "express")
    final = value("1223153152", "2024-12-31", "statement")
    early_ref, fast_text = original("1222606264", 1, "归属于上市公司股东的净利润")
    final_ref, annual_text = original("1223153152", 9, "归属于上市公司股东的净利润")
    np_update = classify_provider_update(early["value_lower"], provider["PARENT_NETPROFIT"], final["value_lower"],
                                         original_notice=early["published_at"], provider_notice=provider["NOTICE_DATE"])
    comparisons = [{"case": "preliminary-profit-backfill", "symbol": "SZ002415", "report_period": "2024-12-31",
                    "metric": "parent_net_profit", "accounting_scope": "consolidated", "unit": "CNY",
                    **np_update, "initial_original": early_ref, "later_original": final_ref}]
    fast_income = first_amount_after_label(fast_text, "营业总收入")
    annual_income = first_amount_after_label(annual_text, "营业收入（元）")
    comparisons.append({"case": "associated-income-field-update", "symbol": "SZ002415", "report_period": "2024-12-31",
                        "provider_field": "TOTAL_OPERATE_INCOME", "unit": "CNY",
                        **classify_provider_update(fast_income, provider["TOTAL_OPERATE_INCOME"], annual_income,
                                                   original_notice=early["published_at"], provider_notice=provider["NOTICE_DATE"]),
                        "demonstrated_final_value_backfill": False,
                        "initial_label": "营业总收入", "final_label": "营业收入",
                        "label_caution": "Preserve both original labels. This row alone does not validate interchangeability of operating revenue and total operating income.",
                        "initial_original": original("1222606264", 1, "营业总收入")[0],
                        "later_original": original("1223153152", 9, "营业收入（元）")[0]})
    first = value("1222206660", "2024-12-31", "operating_update")
    later = value("1222993920", "2024-12-31", "statement")
    comparisons.append({"case": "operating-update-precedes-annual-report", "symbol": "SH600519",
                        "report_period": "2024-12-31", "metric": "parent_net_profit", "unit": "CNY",
                        "initial_value_cny": first["value_lower"], "initial_value_form": first["value_form"],
                        "later_value_cny": later["value_lower"], "initial_notice": first["published_at"],
                        "later_notice": later["published_at"],
                        "initial_original": original("1222206660", 1, "归属于上市公司股东的净利润")[0],
                        "later_original": original("1222993920", 5, "归属于上市公司股东的净利润")[0]})
    first = value("1219703079", "2024-03-31", "statement")
    later = value("1223153152", "2024-03-31", "correction")
    comparisons.append({"case": "annual-report-restates-prior-quarter", "symbol": "SZ002415",
                        "report_period": "2024-03-31", "metric": "parent_net_profit", "unit": "CNY",
                        "initial_value_cny": first["value_lower"], "later_restated_value_cny": later["value_lower"],
                        "initial_notice": first["published_at"], "restatement_notice": later["published_at"],
                        "initial_original": original("1219703079", 1, "归属于上市公司股东的净利润")[0],
                        "later_original": original("1223153152", 10, "归属于上市公司股东的净利润")[0],
                        "restatement_reason": "Annual report explicitly restates quarterly data following a same-control combination."})
    provider_scope = {key: provider[key] for key in ["SECURITY_CODE", "REPORT_DATE", "NOTICE_DATE", "UPDATE_DATE", "EITIME", "PARENT_NETPROFIT", "TOTAL_OPERATE_INCOME"]}
    source_url = "https://datacenter.eastmoney.com/securities/api/data/v1/get?reportName=RPT_FCI_PERFORMANCEE&columns=ALL&filter=(SECURITY_CODE%3D%22002415%22)(REPORT_DATE%3D%272024-12-31%27)&pageSize=3&pageNumber=1"
    return {"audit": audit, "comparisons": comparisons,
            "provider_capture": {"captured_at": capture["captured_at"], "source_url": source_url,
                                 "fields": provider_scope},
            "metadata_counts": [{"symbol": search["symbol"], "reported_total": search["reported_total"],
                                 "received_total": search["received_total"], "all_pages_received": search["all_pages_received"],
                                 "classification_complete": search["classification_complete"]} for search in coverage["searches"]]}


def export_audit(cache_root, output=None):
    evidence = build_evidence(cache_root)
    target = prepare_result_directory(output, experiment="personal-active-quant-h1-input-audit", repo_root=ROOT)
    raw = target / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for filename, value in [("event-contract-audit.json", evidence["audit"]),
                            ("original-value-comparison.json", {key: evidence[key] for key in ["comparisons", "provider_capture", "metadata_counts"]})]:
        (raw / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    confirmed = evidence["comparisons"][0]["demonstrated_final_value_backfill"]
    manifest = {"schema_version": 1, "study_id": "personal-active-quant", "hypothesis": "H1",
                "experiment": "original-disclosure-input-audit", "archived_at": "2026-11-14",
                "status": "input-not-ready", "h1_returns_tested": False,
                "period": {"report_start": "2024-03-31", "report_end": "2024-12-31",
                           "announcement_search_start": "2024-01-01", "announcement_search_end": "2025-06-30"},
                "metrics": {"metadata_rows": sum(x["received_total"] for x in evidence["metadata_counts"]),
                            "original_documents_reviewed": 10, "transcribed_events": evidence["audit"]["input_event_count"],
                            "numeric_comparison_cases": len(evidence["comparisons"]),
                            "profit_backfill_confirmed": confirmed},
                "inputs": [input_summary("fixed-company-cninfo-announcement-directory", {"provider": "CNINFO public historical announcement search", "date_range": {"start": "2024-01-01", "end": "2025-06-30"}, "row_count": 295, "symbol_count": 2, "source_url": "https://www.cninfo.com.cn/new/hisAnnouncement/query"}),
                           input_summary("fixed-original-disclosure-pilot", {"provider": "CNINFO original company PDFs", "row_count": 10, "symbol_count": 2, "source_url": "https://www.cninfo.com.cn/"}),
                           input_summary("eastmoney-preliminary-current-capture", {"provider": "Eastmoney public data center", "date_range": {"start": "2024-12-31", "end": "2024-12-31"}, "row_count": 1, "symbol_count": 1, "source_url": evidence["provider_capture"]["source_url"]})],
                "limitations": ["Fixed feasibility examples are not an investment universe or an estimate of market-wide automatic extraction accuracy.",
                                "Announcement classification, additional metrics and comparative-period originals remain incomplete.",
                                "Workload scenarios are capacity estimates, not a census of historical documents.",
                                "The exporter reads explicitly supplied, manually prepared original-check evidence; it does not independently verify PDF semantics or perform network downloads."]}
    write_local_result_manifest(target, manifest, repo_root=ROOT,
                                source_paths=[Path(__file__), STUDY_DIR / "h1_data.py",
                                              ROOT / "src/quant_research/data/financial_statements.py",
                                              ROOT / "src/quant_research/data/index_membership.py"])
    report = REPORT.replace("{{BACKFILL}}", "确认" if confirmed else "尚未确认")
    (target / "report.md").write_text(report, encoding="utf-8")
    return target


REPORT = """# H1首次盈利披露：原件与历史版本输入审计

## 判定

当前状态为`input-not-ready`。本轮只检查输入与事件链，没有计算H1投资收益，也没有检验或否定公告后漂移机制。既有财务库不能直接用于确认性回测；免费原件已能恢复本次小样的初始值，进一步研究需要补齐完整披露链与比较基数。

样本事先固定为贵州茅台、海康威视，覆盖2024四个报告期及2024-01-01—2025-06-30公告搜索窗口，用于覆盖经营公告早于年报、快报早于年报两种数据机制。样本不按价格或策略收益选择，不代表完整投资池。

## 原件数值对照

| 案例与人民币口径 | 初次原件 | 后续值 | 具体问题 |
|---|---:|---:|---|
| 海康2024全年归母净利润，合并口径 | 2025-02-22快报11,958,811,147.26元 | 当前快报接口11,977,327,023.54元，与4月年报一致 | 接口仍保留2月22日公告日，但数值已更新；本次捕获{{BACKFILL}}最终值回填 |
| 海康同份快报收入 | 营业总收入92,485,545,703.86元 | 当前`TOTAL_OPERATE_INCOME`为92,495,525,118.30元 | 后者与年报“营业收入”一致；保留原标签差异，不以本行单独证明两口径可互换 |
| 茅台2024全年归母净利润 | 2025-01-03经营公告约85,700,000,000元 | 4月年报86,228,146,421.62元 | 年报前已有定量信息；年报同比增长不能全当新消息 |
| 海康2024Q1归母净利润 | 4月季度原件1,915,903,199.88元 | 次年年报季度数据重述为1,915,795,733.79元 | 同控合并追溯调整须在新披露日进入版本链，不能倒填旧季度 |

原件ID、公开URL、PDF页码、数值上下文、文档哈希与供应商捕获字段保存在`raw/original-value-comparison.json`。海康快报当前记录的`NOTICE_DATE`为2025-02-22，`UPDATE_DATE`为2026-01-21；“更新日晚于公告日”本身并不证明全部数值改变，本次结论来自原件与最终年报逐项对照。

主要来源：[海康首次快报](https://static.cninfo.com.cn/finalpage/2025-02-22/1222606264.PDF)、[海康年报](https://static.cninfo.com.cn/finalpage/2025-04-19/1223153152.PDF)、[海康Q1原件](https://static.cninfo.com.cn/finalpage/2024-04-20/1219703079.PDF)、[茅台经营公告](https://static.cninfo.com.cn/finalpage/2025-01-03/1222206660.PDF)、[茅台年报](https://static.cninfo.com.cn/finalpage/2025-04-03/1222993920.PDF)。

## 已有数据与可复用入口

审计时本机`fundamentals_pit`有346,418行、6,109只证券，公告日范围至2026-10-24，包含单季度营收、归母、扣非与经营现金流。2014年以来213,436行中，上述前三类季度字段非空率约99.4%，经营现金流约97.5%；字段覆盖不代表历史版本可靠。

既有`financial_statements.py`只采三表与主要指标；日期归一到日，相同报告期和公告日留最新更新记录，按当前返回的公告日序列生成`revision_sequence`。这些步骤保留了供应商记录，无法恢复已被覆盖的旧值。`LocalDataPortal.fundamentals()`返回观察日最新财务，不提供预告、快报与完整披露链。把可用日改成公告日与更新日的较晚者，只能推迟记录，不能还原初值。

本机AKShare 1.18.54的`stock_yjkb_em`按位置把`UPDATE_DATE`映射为“公告日期”，丢弃实际`NOTICE_DATE`，不宜直接用于H1定时。新适配器须按字段名保留原始JSON。`revenue`当前映射营业总收入，与营业收入也必须区分。

免费入口已经抽样连通：巨潮HTTPS历史公告查询`/new/hisAnnouncement/query`可返回公告ID、组织ID、日期和PDF路径；东财`RPT_PUBLIC_OP_NEWPREDICT`、`RPT_FCI_PERFORMANCEE`可以辅助发现记录，但当前结构化表不能代替原件版本。尚未验证到覆盖全历史原始版本的免费结构化接口。

## 本次完成与硬缺口

两家公司全类别公告元数据分别115、180份，295条已完整分页；固定下载10份中文原件，全部可提取文本，无需OCR。人工核对11个归母净利润事件，包含年报对Q1的更正。10份的文本可提取率不能外推全市场结构化数值正确率。

事件合同检查原件ID、官方URL、文件哈希、币种、合并口径、累计报告期、时间精度、原件页码及版本前驱。日精度不会被解释为00:00盘前发布；日期与分钟精度形成的发布时间区间重叠且值不同会阻断顺序判断。重复财务数值保留来源，但不作为新增信息。

`raw/event-contract-audit.json`明确保持不就绪：投资者关系材料、年度展望等公告还未全面核对；其他财务指标与比较期基数未完整恢复。完整分页仅证明目录收齐，不能证明每份文件的新增信息都已正确分类。结构上新增数值也不自动等于盈利惊喜或投资信号。

公开结果只保留必要来源与对照，没有复制PDF、研究脚本、个人缓存目录清单或任何净值。

## 全样本工程量与最小路径

本机Qlib历史成分区间显示，2018—2026年曾进入中证800的证券并集1,403只，逐年成员并集约846—896只；个别日期出现801条证券，成分映射仍需核对。它是B级社区成分资料，尚未逐次与官方调整公告交叉验收。

2018Q1—2026Q3共约35个报告期，按每期约800家及成分更换估算，基础定期原件约2.8万—3.2万份。若预告、快报、定量经营公告及更正额外增加25%、50%、100%，总文档容量情景约3.5万—6.4万份。这些是工程预算情景，未实际盘点全市场文档数量，也不以两家公司估计真实事件比例。2026全年报告尚未披露；本机旧财务缓存只到10月24日，不能视为已覆盖2026Q3全部公告。

最小现实路径是先固定不依赖收益的数据格式样本，例如24家公司、2018/2021/2024三个年度、全部四期，约288份基础报告并保留全部相关预告与更正。按行业、格式和重述情形分层验证原件提取、单位、比较基数与时序；缺失和失败保留在固定样本内。先测自动提取正确率及人工例外率，再决定全量恢复规模。

人工量可按`文档数×人工复核比例×每份分钟数÷60`预算。例如5万份中10%需每份3分钟，即250小时；这个比例是情景，不是已测完成率或工期承诺。确认性投资研究仍须冻结投资池、完整输入覆盖、信号及成本规格，不可把下载旧原件称为新的样本外。

## 复算

`h1_input_audit_export.py`只读取显式指定的本地原件核对底稿，重新运行事件合同并导出脱敏证据，不联网、不计算收益。示例在仓库研究环境运行：

```bash
python studies/personal-active-quant/h1_input_audit_export.py --cache-root <准备好的原件核对目录> --output <结果目录>
```

底稿需包含原件及哈希、人工数值核对事件、公告覆盖记录、页文本与供应商捕获。该导出步骤不替代原件语义核对；第三方可直接使用本报告和对照JSON列出的固定公开链接复核关键反例。代码通过`local-reference`引用仓库版本，不逐次复制。
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    target = export_audit(args.cache_root, args.output)
    print(json.dumps({"status": "input-not-ready", "output": str(target)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
