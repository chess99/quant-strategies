"""更新初轮银行研究的公开结果；本地代码用仓库引用，不复制源码或缓存清单。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quant_research.result_export import (input_summary, local_code_source,  # noqa: E402
    prepare_result_directory, write_result_manifest)


EXPERIMENT = "bank-initial-correction"
RESULT_NAME = "2026-11-12__frozen-v2__local-cn-v7"
LABELS = {
    "bank_equal": "银行等权季调", "quality_equal": "盈利代理筛选后等权",
    "quality_value_8": "盈利代理＋价值，最多8只", "dividend_8": "高股息，最多8只",
    "low_pb_8": "低PB，最多8只", "small_quality_value_8": "小银行＋盈利代理＋价值",
    "bank_quality_equal": "银行质量筛选后等权", "bank_quality_value_8": "银行质量＋价值，最多8只",
    "small_bank_quality_value_8": "小银行＋银行质量＋价值",
    "bank_quality_value_cap20": "银行质量＋价值，单股上限20%",
    "etf_SH512800": "银行ETF 512800", "etf_SH512890": "红利低波ETF 512890",
}
MAIN = list(LABELS)[:-1]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def plot_curves(run, output):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT/"data/quant-research/experiments/plot-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["bank_equal", "bank_quality_value_8", "dividend_8", "small_bank_quality_value_8",
             "etf_SH512800", "etf_SH512890"]
    labels = ["Banks equal weight", "Bank quality + value", "High dividend banks",
              "Small banks + quality + value", "Bank ETF 512800", "Dividend low-vol ETF 512890"]
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, label in zip(names, labels):
        frame = pd.read_parquet(run/name/"equity.parquet").set_index("trade_date").loc["2019-02-22":]
        ax.plot(frame.index, frame.total_value/frame.total_value.iloc[0], label=label, linewidth=1.7)
    ax.set(title="Bank selection versus ETFs | corrected point-in-time valuation",
           ylabel="Wealth (2019-02-22 close = 1)")
    ax.grid(alpha=.2)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output/"equity-comparison.png", dpi=160)
    plt.close(fig)


def full_table(results):
    lines = ["|组合|年化收益|最大回撤|Sharpe|年化双边换手|最长水下交易日|",
             "|---|---:|---:|---:|---:|---:|"]
    for name in MAIN:
        d = results[name]
        lines.append(f"|{LABELS[name]}|{d['annualized_return']:.2%}|−{d['maximum_drawdown']:.2%}|"
                     f"{d['sharpe']:.3f}|{d['annualized_two_sided_turnover']:.2f}|"
                     f"{d['longest_underwater_trading_days']}|")
    return "\n".join(lines)


def report_text(run, results, comparison, impact):
    main = results["bank_quality_value_8"]
    ci = comparison["bank_quality_value_minus_equal_bootstrap"]["annualized_difference_interval_95"]
    corrections = ["|组合|原年化（已撤回）|修正年化|原回撤（已撤回）|修正回撤|",
                   "|---|---:|---:|---:|---:|"]
    for name in ["bank_quality_value_8", "bank_quality_value_cap20", "small_bank_quality_value_8",
                 "quality_value_8", "bank_equal"]:
        d = impact["scenarios"][name]
        corrections.append(f"|{LABELS[name]}|{d['old_annualized_return']:.2%}|"
            f"{d['corrected_annualized_return']:.2%}|−{d['old_maximum_drawdown']:.2%}|"
            f"−{d['corrected_maximum_drawdown']:.2%}|")
    text = f"""# 银行质量、估值与红利：2018—2026年历史验证

## 2026-11-13修正说明

本次修正同一实验的输入与计算口径，原50组投资规则未择优替换。原实现直接使用供应商历史PB，发现分母在财报正式可见前切换，存在前视风险；现改为已披露每股净资产与观察日原始价重建PB。财务字段统一等待原公告日与完整财报法定截止日的较晚者，并补每股净资产的送转、配股单位桥。公开源可能事后修订，仍不具备严格历史版本数据。

原报告质量价值年化7.59%改为8.33%，单股20%上限7.57%改为8.25%，小银行质量价值2.96%改为4.40%；这是PB、财务可见时点和单位口径共同修正的影响，不能只归因于PB。原净值及其派生结论不再有效；旧数字仅在下表说明修正影响，代码与结果历史由Git保留。

{chr(10).join(corrections)}

相对银行等权的年化收益差bootstrap95%区间由原跨零修正为 **{ci[0]*100:.3f}至{ci[1]*100:.3f}个百分点**，本次区间不再包含零。此前“区间包含零”及“最长水下约5年”的表述一并撤回。修正后最长水下为{main['longest_underwater_trading_days']}个交易日；这些仍是同一段历史的回溯统计，不能解释成未来稳定超额收益保证。

## 判断

质量与价值结合在本样本优于银行等权，简单高股息仍是有竞争力的低复杂度参照。质量价值组合未超过同期红利低波ETF；限定市值较小的半数银行也没有显示优势。该初轮研究只比较9组基础组合及其对照，不代表银行内部轮动与择时已被充分穷尽；进一步机制研究见同策略研究目录的拓展实验。

## 事实：主比较

区间2018-01-02—2026-10-23，初始资金100万元，首日记录资产、次日开盘首次建仓。年化采用自然日；Sharpe按252交易日、无风险收益0；最大回撤与水下期均按日净值计算。

{full_table(results)}

原质量规则早期合格银行不足8只，可能高度集中；每股20%上限为原轮事后增加的可投资性诊断，剩余持有现金，未替换原规则。初期数据可用性与新上市银行年报不足三年也影响筛选范围。

银行ETF为98%初始预算分批买入后持有，无择时。红利低波ETF上市较晚，以下用2019-02-22—2026-10-23共同区间；银行组合沿用已有持仓净值切片，没有在切片起点重新选股。ETF自身调样和底层股息已反映于价格，不另加现金股息。

|组合|共同区间年化|最大回撤|
|---|---:|---:|
"""
    for name in ["bank_equal", "bank_quality_value_8", "bank_quality_value_cap20", "dividend_8",
                 "small_bank_quality_value_8", "etf_SH512800", "etf_SH512890"]:
        d = comparison["common_period"][name]
        text += f"|{LABELS[name]}|{d['annualized_return']:.2%}|−{d['maximum_drawdown']:.2%}|\n"
    text += "\n![修正后共同区间净值](assets/equity-comparison.png)\n\n## 分阶段表现\n\n"
    text += "|阶段|银行质量价值年化|银行等权年化|高股息年化|\n|---|---:|---:|---:|\n"
    for stage in ["2018-2021", "2022-2026"]:
        text += f"|{stage}|"+"|".join(f"{results[n]['stages'][stage]['annualized_return']:.2%}"
            for n in ["bank_quality_value_8", "bank_equal", "dividend_8"])+"|\n"
    fraction = np.log1p(main["yearly_returns"]["2024"])/np.log1p(main["total_return"])
    text += f"""
质量价值组合2024年收益{main['yearly_returns']['2024']:.2%}，约贡献全期对数累计收益的{fraction:.1%}，收益仍集中于少数阶段。滚动三个自然年最差累计收益{main['worst_3y_total_return']:.2%}。年度明细见`yearly-returns.csv`。

## 规则与执行

- 按观察日申万一级480000历史银行池，上市满365自然日，前一交易日收盘观察，下一交易日开盘执行。没有用当前固定名单回填过去。
- 盈利代理为连续三份已可见年报ROE均值至少8%、最小值至少6%，最新可比累计归母利润同比不低于−20%。银行质量再要求不良率不高于2%、拨备覆盖率至少200%、CET1至少9%；缺项不合格，指标报告距观察日不超过550天。
- 价值分数为近365日已实施现金股息率百分位与三年平均ROE/PB百分位各50%；股息按观察日股数单位调整。每季最多8只，原持仓排名未跌出12名可保留。小银行组先限制当日市值不超过银行池中位数。
- PB由已可见BPS重建；主要采用公告时股数单位桥，明确处理之后的送转与配股，不机械在除息日再次扣减BPS。财报权益可能已经反映批准分红，不能将除息日等同于首次权益入账日。
- 主账户目标98%，单股20%诊断另列。双边佣金3bp、最低5元，单边滑点5bp，股票卖出印花税按历史；100股整数手、T+1、停牌/ST/涨跌停约束，先卖后买。容量使用前20交易日平均股数的1%，缺失容量拒单，未完成目标最多重试5日。
- 原始价格加显式现金股息与送转；现金按除息前持仓形成应收，主情景未知付款日时滞后10交易日到账。FIFO股息税按持股期估算，每日净值扣假想清算应付税负；利润送红股面值计入税基，资本公积转增不计。
- 账户明确不参与2018年后的4次配股，承担实际除权影响；停牌期间按最后可见价格盯市。BPS单位桥的理想配股募资调整不代表账户进行了认购。

## 敏感性与负结果

|变化|银行质量价值年化|最大回撤|
|---|---:|---:|
"""
    for suffix, label in [("8", "原规则"), ("6", "最多6只"), ("10", "最多10只"),
                          ("annual", "年度调仓"), ("delay5", "额外延迟5交易日"),
                          ("cost2", "佣金滑点加倍"), ("tax0", "不计股息税"),
                          ("tax20", "股息税统一20%"), ("pay0", "除息日到账"), ("pay20", "滞后20交易日到账")]:
        d = results["bank_quality_value_"+suffix]
        text += f"|{label}|{d['annualized_return']:.2%}|−{d['maximum_drawdown']:.2%}|\n"
    quantile = comparison["random8_cagr_quantiles"]
    text += f"""
保留全部50组结果，含9组基础组合、18组敏感性、20组固定随机优先级银行对照、单股上限诊断和两个ETF。随机对照年化10%/中位/90%分位为{quantile[0]:.2%}/{quantile[1]:.2%}/{quantile[2]:.2%}。不因结果较差删除实验，也没有按本次收益重新选择参数。

## 数据边界与后续检验

公告与完整财报日期约束消除了已识别的PB前视使用，但供应商历史修订及BPS历史单位仍可能影响结果；本轮为B级历史数据下的回溯研究。PB/BPS并未重建剔除永续债与少数股东权益的完整普通股权益桥。缺少真实付款日、权益登记、部分新增股可交易日及逐笔盘口，费用和容量只能按日频假设验证，不适合直接外推大资金。

所有历史阶段已经被研究者查看，不是冻结之后的真正前瞻样本外。下一步应检验不同经济机制的银行内部轮动与择时，并将通用择时同时应用于ETF参照；不能靠反复调整同一批阈值追上某条历史曲线。本轮不验证AI终值预测的准确率，不将当前银行名单当交易指令。

## 结果与复验

`metrics.json`、`comparison.json`、`summary.csv`、`yearly-returns.csv`保存全部结果和统计。必要净值与成交统一位于`raw/`；基础组合另保留持仓与调仓统计。`manifest.json`使用`source.kind=local-reference`引用同一仓库代码，不复制脚本与引擎。

复算入口为`studies/bank-quality-value/extended/repair_initial.py`，默认在忽略的实验目录更新同一实验；公开更新入口为`extended/export_initial.py`。不得再用原`run_study.py --inputs`直接生成旧供应商PB口径的结果。`inputs/`暂保留原始基础行情、状态与财务底稿，PB仍须经新入口重建，不能把其中旧PB当可见事实。

公开数据来源包括[东方财富银行财务指标](https://datacenter.eastmoney.com/securities/api/data/get)、[腾讯历史行情](https://web.ifzq.gtimg.cn/appstock/app/fqkline/get)、申万历史行业和已实施分红数据。输入范围与版本摘要见清单；代码与旧结论历史由Git管理。
"""
    return text


def export(run, output):
    run, output = Path(run).resolve(), Path(output).resolve()
    results = json.loads((run/"metrics.json").read_text())
    comparison = json.loads((run/"comparison.json").read_text())
    impact = json.loads((run/"correction-impact.json").read_text())
    status = json.loads((run/"status.json").read_text())
    if status.get("status") != "complete" or len(results) != 50:
        raise ValueError("不得导出未完成的初轮纠正实验")
    old_protocol = json.loads((output/"protocol.json").read_text()) if (output/"protocol.json").exists() else {}
    output = prepare_result_directory(output, experiment=EXPERIMENT, repo_root=ROOT)
    # 仅替换同一正式实验的旧结果；后续研究读取的基础Parquet暂保留。
    for child in output.iterdir():
        if child.name == "inputs":
            for name in ["audit.json", "etf_SH512800_metadata.json", "etf_SH512890_metadata.json"]:
                (child/name).unlink(missing_ok=True)
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()
    raw = output/"raw"
    raw.mkdir()
    for name in results:
        for kind in ["equity", "trades"]:
            source = run/name/(kind+".parquet")
            shutil.copy2(source, raw/(name+"__"+kind+".parquet"))
        if name in LABELS:
            for kind in ["holdings", "rebalances"]:
                source = run/name/(kind+".parquet")
                if source.exists():
                    shutil.copy2(source, raw/(name+"__"+kind+".parquet"))
    write_json(output/"metrics.json", results)
    write_json(output/"comparison.json", comparison)
    write_json(output/"correction.json", {"corrected_at": "2026-11-13", "reason": impact["reason"],
        "additional_repairs": ["完整财报保守可见日", "BPS送转与配股单位桥"],
        "impact": impact["scenarios"]})
    shutil.copy2(run/"yearly-returns.csv", output/"yearly-returns.csv")
    rows = [{"scenario": name, **{key: value for key, value in d.items()
                                  if isinstance(value, (int, float))}}
            for name, d in results.items()]
    pd.DataFrame(rows).to_csv(output/"summary.csv", index=False)
    protocol = {**old_protocol, "corrected_at": "2026-11-13",
        "valuation": "已披露BPS重建PB；完整财报保守可见日；公告股数单位桥；不机械在除息日减BPS",
        "availability_policy": "deadline"}
    write_json(output/"protocol.json", protocol)
    plot_curves(run, output/"assets")
    (output/"report.md").write_text(report_text(run, results, comparison, impact))
    source = [HERE/"repair_initial.py", HERE/"export_initial.py", HERE/"run_extended.py",
              HERE/"pit_valuation.py", HERE/"features.py", HERE/"macro.py", BASE/"account.py",
              BASE/"run_study.py", BASE/"data_inputs.py", ROOT/"src/quant_research/backtest.py"]
    inputs = [input_summary("bank_daily_market_and_actions", {
        "provider": "Qlib community; public action records; historical market state",
        "version": "local-cn-2026-10-23", "start": "2018-01-02", "end": "2026-10-23",
        "symbol_count": 42, "quality_grade": "B/C"}),
        input_summary("bank_financials_and_pit_bps", {
        "provider": "Eastmoney RPT_F10_FINANCE_MAINFINADATA ALL; existing annual financials",
        "version": "public-history-2026-11-12; deadline availability; notice share basis",
        "start": "2014-01-01", "end": "2026-10-23", "symbol_count": 42,
        "quality_grade": "B", "source_url": "https://datacenter.eastmoney.com/securities/api/data/get"}),
        input_summary("historical_bank_universe", {"provider": "Shenwan historical classifications",
        "version": "sw_l1 480000 effective intervals", "start": "2018-01-02", "end": "2026-10-23",
        "symbol_count": 42, "quality_grade": "B"}),
        input_summary("etf_execution_prices_and_splits", {"provider": "Tencent; fund announcements",
        "version": "frozen execution bars through 2026-10-23", "start": "2018-01-02", "end": "2026-10-23",
        "symbol_count": 2, "quality_grade": "B", "source_url": "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"})]
    write_result_manifest(output, {"schema_version": 1, "study_id": "bank-quality-value",
        "experiment": "initial-bank-selection", "platform": "local-cn", "created_at": "2026-11-12",
        "corrected_at": "2026-11-13", "period": {"start": "2018-01-02", "end": "2026-10-23"},
        "benchmark": ["SH512800", "SH512890"], "scenario_count": len(results),
        "source": local_code_source(source, repo_root=ROOT), "inputs": inputs,
        "protocol": protocol, "metrics": {name: results[name] for name in MAIN},
        "correction": {"reason": "PB前视、完整财报可见日与BPS单位口径修正，原投资规则保持不变",
                       "impact_file": "correction.json"}}, repo_root=ROOT)
    print(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path,
                        default=ROOT/"data/quant-research/experiments/bank-initial-correction")
    parser.add_argument("--output", type=Path, default=BASE/"results"/RESULT_NAME)
    args = parser.parse_args()
    export(args.run, args.output)


if __name__ == "__main__":
    main()
