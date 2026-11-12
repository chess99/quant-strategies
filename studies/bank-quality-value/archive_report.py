"""生成银行研究报告、图表及不可变归档。"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LABELS = {
    "bank_equal":"银行等权季调", "quality_equal":"盈利代理筛选后等权",
    "quality_value_8":"盈利代理＋价值，最多8只", "dividend_8":"高股息，最多8只",
    "low_pb_8":"低PB，最多8只", "small_quality_value_8":"小银行＋盈利代理＋价值",
    "bank_quality_equal":"银行质量筛选后等权", "bank_quality_value_8":"银行质量＋价值，最多8只",
    "small_bank_quality_value_8":"小银行＋银行质量＋价值", "bank_quality_value_cap20":"银行质量＋价值，单股上限20%",
    "etf_SH512800":"银行ETF 512800", "etf_SH512890":"红利低波ETF 512890",
}
MAIN = list(LABELS)[:9]+["bank_quality_value_cap20","etf_SH512800"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")


def row_table(names,results):
    text = "|组合|年化收益|最大回撤|Sharpe|年化双边换手|最长水下交易日|\n|---|---:|---:|---:|---:|---:|\n"
    for name in names:
        d=results[name]
        text += (f"|{LABELS.get(name,name)}|{d['annualized_return']:.2%}|−{d['maximum_drawdown']:.2%}|"
                 f"{d['sharpe']:.3f}|{d['annualized_two_sided_turnover']:.2f}|{d['longest_underwater_trading_days']}|\n")
    return text


def plot_curves(run):
    names=["bank_equal","bank_quality_value_8","dividend_8","small_bank_quality_value_8",
           "etf_SH512800","etf_SH512890"]
    english=["Banks equal weight","Bank quality + value","High dividend banks",
             "Small banks + quality + value","Bank ETF 512800","Dividend low-vol ETF 512890"]
    fig,ax=plt.subplots(figsize=(12,6))
    for name,label in zip(names,english):
        d=pd.read_parquet(run/name/"equity.parquet").set_index("trade_date").loc["2019-02-22":]
        ax.plot(d.index,d.total_value/d.total_value.iloc[0],label=label,linewidth=1.7)
    ax.set(title="Bank selection versus investable ETFs | 2019-02-22 to 2026-10-23",
           ylabel="Wealth (2019-02-22 close = 1)")
    ax.grid(alpha=.2)
    ax.legend(loc="upper left",fontsize=9)
    fig.tight_layout()
    (run/"assets").mkdir()
    fig.savefig(run/"assets/equity-comparison.png",dpi=160)
    plt.close(fig)


def report(run,results,comparison):
    main=results["bank_quality_value_8"]
    yearly=main["yearly_returns"]
    log_fraction=np.log1p(yearly["2024"])/np.log1p(main["total_return"])
    ci=comparison["bank_quality_value_minus_equal_bootstrap"]["annualized_difference_interval_95"]
    reb=pd.read_parquet(run/"bank_quality_value_8/rebalances.parquet")
    selected=reb.selected
    text=f"""# 银行质量、估值与红利：2018—2026年历史验证

## 判断

银行质量与价值筛选在本样本优于银行等权配置，但没有证明优于更分散的红利低波ETF。缩小到市值较小的半数银行，没有改善表现。当前证据支持保留低频银行选股作为研究候选，不支持将AI高IRR排名直接转成交易规则，也不足以设定长期两位数收益目标。

银行质量＋价值原规则年化{main['annualized_return']:.2%}、最大回撤{main['maximum_drawdown']:.2%}，最长水下{main['longest_underwater_trading_days']}个交易日。早期仅1—3家合格，2018年初实际单股目标98%，因此必须连同20%单股上限诊断阅读，不能把“最多8只”理解为全程分散。

## 事实：主比较

区间2018-01-02—2026-10-23，初始资金100万元；第一日记录初始资产，第二日开盘首次建仓。全部使用原始价、明确公司行动和交易费用。下表年化采用自然日，Sharpe采用252交易日、无风险收益0；最长水下按历史最高净值未收复的交易日连续计数。

{row_table(MAIN,results)}

银行ETF按同样1%滞后ADV容量分批建仓，保留初始现金的2%；建仓{results['etf_SH512800']['entry_start']}至{results['etf_SH512800']['entry_end']}。基金管理托管费用已体现在价格中。股票组每日按当日假想卖出的应付股息税扣减净值；这是一种清算净值口径，并非所有税款已实际支付。

红利低波ETF上市较晚，以下共同区间从2019-02-22至2026-10-23。ETF均按实际账户持有，银行组合使用同期已有持仓净值切片，不在共同区间起点重新选股。共同区间仅衡量收益和风险，换手仍见各完整账户。

|组合|共同区间年化|最大回撤|
|---|---:|---:|
"""
    for name in ["bank_equal","bank_quality_value_8","bank_quality_value_cap20","dividend_8",
                 "small_bank_quality_value_8","etf_SH512800","etf_SH512890"]:
        d=comparison["common_period"][name]
        text+=f"|{LABELS[name]}|{d['annualized_return']:.2%}|−{d['maximum_drawdown']:.2%}|\n"
    text+="\n![共同区间净值](assets/equity-comparison.png)\n\n## 收益来自哪些阶段\n\n"
    text+="|阶段|银行质量＋价值年化|银行等权年化|高股息年化|\n|---|---:|---:|---:|\n"
    for stage in ["2018-2021","2022-2026"]:
        text+=f"|{stage}|"+"|".join(f"{results[n]['stages'][stage]['annualized_return']:.2%}"
            for n in ["bank_quality_value_8","bank_equal","dividend_8"])+"|\n"
    text+=f"""
2024年银行质量＋价值收益{yearly['2024']:.2%}，约贡献全期对数累计收益的{log_fraction:.1%}。这说明收益集中于特定阶段；2018—2021的长期停滞不能用全期年化掩盖。滚动三个自然年最差累计收益为{main['worst_3y_total_return']:.2%}。

63交易日配对区块bootstrap，2000次重采样：相对银行等权的年化收益差95%区间为{ci[0]*100:.3f}至{ci[1]*100:.3f}个百分点。区间包含零；重采样结果不足以证明稳定超额收益，也不是未来获胜概率。20组固定随机优先级银行组合的年化10%/中位/90%分位分别为{comparison['random8_cagr_quantiles'][0]:.2%}/{comparison['random8_cagr_quantiles'][1]:.2%}/{comparison['random8_cagr_quantiles'][2]:.2%}；原规则超过其中{comparison['bank_quality_value_beats_random_fraction']:.0%}，不能据20个种子作精确显著性结论。

## 规则与约束

- 股票池取观察日申万一级480000历史成员，上市满365自然日；用前一交易日观察，下一交易日开盘成交。研究没有用当前42家名单回填历史。
- 盈利代理要求最近连续三份已公告年报ROE均值至少8%、最小值至少6%，最新可比累计归母利润同比至少−20%。没有使用单季度ROE乘四。
- 银行质量再要求不良率不高于2%、拨备覆盖率至少200%、CET1至少9%。逐项使用观察日前已公告、报告距观察日不超过550天的最近非空值；缺失不合格。三项在各季度历史银行池均无缺失，不代表披露数字能够穿透最终信用损失。
- 价值分数为已实施近365日现金股息率百分位与三年平均ROE/PB百分位各50%。送转前股息换算到观察日股份单位；PE不参与排名。每季选择最多8只，已有持仓排名未落出12名可保留。
- 原规则等权目标98%，未达到8只不自动补其他银行；选中数量{selected.min()}—{selected.max()}，银行质量原规则平均现金{main['average_cash_ratio']:.2%}。小银行组先限制为当日银行池总市值不超过中位数，其平均现金{results['small_bank_quality_value_8']['average_cash_ratio']:.2%}，因此该组差异同时含股票选择与现金暴露影响。
- 20%单股上限是发现早期合格数量不足后的可投资性诊断；剩余留现金，保留原规则结果，不按较好结果替换基线。
- 双边佣金3bp、最低5元，单边滑点5bp，历史股票卖出印花税；100股整数手、T+1、停牌/ST/涨跌停与卖出失败约束。开盘容量取前20交易日平均股数的1%，停牌成交量计零，缺失容量拒绝成交。未完成目标最多重试5个交易日，不假定卖出失败已释放资金。
- 现金分红按除息前持仓形成应收，未知实际支付日时主情景滞后10交易日；FIFO批次按持有期计0/10/20%股息税，送红股面值计税，资本公积转增不计。扣税日以卖出当日近似实际次日，不对税务结果作逐账户精确认证。

## 敏感性：银行质量＋价值

|变化|年化收益|最大回撤|
|---|---:|---:|
"""
    for suffix in ["8","6","10","annual","delay5","cost2","tax0","tax20","pay0","pay20"]:
        d=results["bank_quality_value_"+suffix]
        label={"8":"原规则","6":"最多6只","10":"最多10只","annual":"年度调仓",
               "delay5":"额外延迟5交易日","cost2":"佣金与滑点加倍","tax0":"不计股息税",
               "tax20":"股息税统一20%","pay0":"除息日到账","pay20":"20交易日到账"}[suffix]
        text+=f"|{label}|{d['annualized_return']:.2%}|−{d['maximum_drawdown']:.2%}|\n"
    text+="""
## 数据验收与具体限制

1. 财务及银行专用指标来自公开供应商历史表，公告日期门禁通过，但可能含供应商事后修订，属于B级数据。全期均为回溯验证，2018—2021/2022—2026只是固定分段，没有冻结后的真正前瞻样本外。本次不能验证2026年AI研究模型的预测准确率。
2. 42家银行通用资产负债表缓存为空。PB采用历史供应商估值、ROE采用年报指标，没有重建扣除永续债和少数股东权益的普通股权益桥；与个股深研的普通股模型不完全同口径。
3. 原始价格与显式分红/送转分别入账，不把复权价格再次加现金。2018年以来4次配股（江苏2020、宁波2021、青岛2022、浙商2023）均不参与，承担实际除权影响。其登记日和复牌原始价均与独立公开源逐分一致；停牌期间用最后可见价格盯市，不按价值归零。未发现其他未解释的单次0.5%以上复权因子变化；较小遗漏仍可能存在。
4. 江阴2019、苏农2019、瑞丰2023共3次利润送红股，已按面值1元补税基。个别新增股份的可交易日未完整建模，但实际命中送转当日没有出售尚不可交易的沪市新增股。
5. 日线开盘近似缺少盘口排队与逐笔冲击验证；没有模拟除权以外的权利交易，也未计细项过户费。100万元情景不能直接外推到大资金容量。
6. 区间止于本机冻结行情2026-10-23，不用11月现价与旧预测混算。约束和规则均保留，不对历史最好参数进行回填。

## 推断与后续实验

本轮质量价值组合相对银行ETF有一定改善，幅度有限；与简单高股息银行组合接近，新增质量模型的收益优势尚不充分。红利低波ETF在共同区间收益更高、回撤更低，暂时没有必要为了更窄的银行池增加集中度与维护成本。

下一轮只值得检验冻结规则的前瞻表现、普通股财务口径和银行信用迁徙信息的增量价值；本轮不升级正式策略族，不修改个股研究，不把当前名单当交易指令。

## 文件与复现

- `metrics.json`、`comparison.json`、`yearly-returns.csv`保留全部主实验、敏感性和随机对照，失败规则没有删除。
- 每个组合子目录保存净值、成交、持仓、订单、公司行动和信号Parquet；ETF无选股信号。
- `inputs/`保存银行和ETF冻结输入，`input-sha256.json`提供哈希；`source/`与`source-sha256.json`保存实际运行源码及撮合器，`audit/`保存配股和公司行动核对。
- 在仓库研究环境运行：`python studies/bank-quality-value/run_study.py --inputs <本目录>/inputs --output <新的空目录>`。回放使用冻结输入，不访问网络或改写原归档。
- 银行专用公开源：`https://datacenter.eastmoney.com/securities/api/data/get`，类型`RPT_F10_FINANCE_MAINFINADATA`，字段`ALL`；原始响应哈希在输入审计中。行情、分红、行业和各ETF来源见相应输入审计及元数据。
"""
    return text


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    shutil.copytree(args.run,args.output)
    run=args.output
    results=json.loads((run/"metrics.json").read_text())
    comparison=json.loads((run/"comparison.json").read_text())
    audit=run/"audit"
    audit.mkdir()
    for path in (ROOT/"data/bank-quality-value/rights").glob("*.json"):
        if path.name!="sina-all-bank-rights.json":
            shutil.copy2(path,audit/path.name)
    plot_curves(run)
    (run/"report.md").write_text(report(run,results,comparison))
    summary=pd.DataFrame([{k:v for k,v in d.items() if isinstance(v,(int,float))}
                          | {"scenario":name} for name,d in results.items()])
    summary.to_csv(run/"summary.csv",index=False)
    shutil.copy2(__file__,run/"source/archive_report.py")
    json_write(run/"source-sha256.json",{p.name:digest(p) for p in (run/"source").iterdir()})
    json_write(run/"manifest.json",{
        "schema_version":1,"study_id":"bank-quality-value","platform":"local-cn",
        "variant":"frozen-v2-with-cap-diagnostic","archived_at":"2026-11-12",
        "period":{"start":"2018-01-02","end":"2026-10-23"},
        "benchmark":"SH512800; common window SH512890",
        "source_file":"source/run_study.py","source_sha256":digest(run/"source/run_study.py"),
        "protocol":json.loads((run/"protocol.json").read_text()),
        "metrics":{name:results[name] for name in MAIN},
        "run_id":"local-cn-v2-final-v7","scenario_count":len(results),
        "source_links":["https://datacenter.eastmoney.com/securities/api/data/get",
                        "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"],
        "files":[{"path":str(p.relative_to(run)),"bytes":p.stat().st_size,"sha256":digest(p)}
                 for p in sorted(run.rglob("*")) if p.is_file()]})
    print(run)


if __name__=="__main__":
    main()
