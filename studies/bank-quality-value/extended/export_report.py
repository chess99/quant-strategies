"""导出必要结果与研究报告，公开文件只引用仓库代码及输入摘要。"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant_research.result_export import local_code_source,prepare_result_directory,write_result_manifest
from run_extended import HERE,ROOT,SELECTORS,TIMINGS,base


LABELS={"equal":"银行等权","dividend":"股息率","low_pb":"低PB","high_roe":"高ROE",
    "roe_value":"ROE/PB","roe_residual":"ROE–PB相对便宜","credit_dividend":"信用缓冲代理×股息",
    "improvement":"盈利与资本改善","value_momentum":"价值＋中期动量",
    "reversal_improvement":"盈利改善＋短反转","pb_history":"自身PB历史分位",
    "growth_value":"增长调整价值","macro_switch":"PMI因子切换代理","strict_quality":"严格质量＋价值"}
ENGLISH=["Equal banks","Dividend","Low PB","High ROE","ROE/PB","ROE-PB residual",
    "Credit x dividend","Fundamental changes","Value + momentum","Improving + reversal",
    "Own PB percentile","Growth-adjusted value","PMI switch","Strict quality"]


def table_row(name,value):
    return (f"|{name}|{value['annualized_return']:.2%}|−{value['maximum_drawdown']:.2%}|"
        f"{value['sharpe']:.3f}|{value['annualized_two_sided_turnover']:.2f}|"
        f"{value['longest_underwater_trading_days']}|\n")


def figures(run,output,results):
    assets=output/"assets"
    assets.mkdir(exist_ok=True)
    names=["credit_dividend__none","credit_dividend__contrarian120","value_momentum__none",
           "SH512800__none","SH512890__none","SH512890__contrarian120"]
    labels=["Credit buffer x dividend","Credit + contrarian","Value + momentum",
            "Bank ETF buy & hold","Dividend low-vol buy & hold","Dividend low-vol + contrarian"]
    fig,ax=plt.subplots(figsize=(12,6))
    for name,label in zip(names,labels):
        curve=pd.read_parquet(run/name/"equity.parquet").set_index("trade_date").total_value
        ax.plot(curve.index,curve/1e6,label=label,linewidth=1.5)
    ax.set(title="Bank selection and timing | 2019-02-22 to 2026-10-23",ylabel="Wealth / initial capital")
    ax.legend(loc="upper left",fontsize=9)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(assets/"equity-comparison.png",dpi=160)
    plt.close(fig)
    matrix=np.array([[results[s+"__"+t]["annualized_return"]*100 for t in TIMINGS]
                     for s in SELECTORS]+[[results[s+"__"+t]["annualized_return"]*100
                     for t in TIMINGS] for s in ["SH512800","SH512890"]])
    fig,ax=plt.subplots(figsize=(10,9))
    im=ax.imshow(matrix,cmap="RdYlGn",vmin=-5,vmax=15,aspect="auto")
    ax.set_yticks(range(16),ENGLISH+["Bank ETF","Dividend low-vol ETF"])
    ax.set_xticks(range(5),["No timing","10-month SMA","200-day band","120-day contrarian","Stock 120-day"])
    ax.tick_params(axis="x",labelrotation=16)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j,i,f"{matrix[i,j]:.1f}%",ha="center",va="center",fontsize=9)
    ax.set_title("All primary rules: net annualized return (no hindsight winner replacement)")
    fig.colorbar(im,ax=ax,label="Annualized return (%)",fraction=.025)
    fig.tight_layout()
    fig.savefig(assets/"timing-matrix.png",dpi=150)
    plt.close(fig)


def report(results,inference,long_results,exposure):
    winner=inference["selection"]["winner"]
    credit=results["credit_dividend__none"]
    locked=results[winner]
    fam=inference["family_test"]["candidates"]
    lowest=min(v["adjusted_p_one_sided"] for v in fam.values())
    text=f"""# 银行选股与择时：论文、社区规则及扩展历史验证

## 结论

银行内部有值得继续研究的方向，最清楚的是信用缓冲与现金股息结合，以及价值与中期动量结合。本轮不足以确认银行策略优于更分散的红利低波组合。趋势追随通常拖累银行收益；逆向择时能够降低风险，但应与同仓位静态组合及同规则ETF比较。

信用缓冲代理×股息、不加择时的最多8家规则年化{credit['annualized_return']:.2%}，最大回撤{credit['maximum_drawdown']:.2%}。它是有出处的机制候选，不能把原作者回测收益当成本地业绩，也不能把缺失关注贷款率的代理称为完整复现。

仅按2019—2021开发期Sharpe锁定的银行候选为`{winner}`，全期年化{locked['annualized_return']:.2%}、回撤{locked['maximum_drawdown']:.2%}；后段没有更换冠军。红利低波ETF采用相同逆向规则，年化{results['SH512890__contrarian120']['annualized_return']:.2%}、回撤{results['SH512890__contrarian120']['maximum_drawdown']:.2%}。因此，不能只把全样本收益最高的银行规则与无择时ETF比较。

## 研究依据及可复现边界

1. Cooper、Jackson、Patterson（2003）的[银行收益论文](https://home.business.utah.edu/finmc/JBF_vol27_pgs817850.pdf)提供盈利与资本变化、价格反转的假设；美国、欧洲和亚洲结论有差异，不预设A股方向。
2. 中信证券原作者2026年[银行量化研究摘要](https://finance.sina.com.cn/wm/2026-04-16/doc-inhuryef7833187.shtml)支持盈利相对估值及信用缓冲与股息结合。公开摘要缺完整交易参数与宏观四象限映射，本轮独立定义可执行代理。
3. Asness等（2013）的[价值与动量研究](https://www.aqr.com/Insights/Research/Journal-Article/Value-and-Momentum-Everywhere)提供两种信号互补的依据，不直接移植其多空收益。
4. [Faber作者规则](https://mebfaber.com/2017/12/13/episode-86-quantitative-approach-tactical-asset-allocation/)提供月末10个月均线基准；本地延至下一交易日开盘成交。既有120日逆向规则来自2026年研究，明确是已知事后规则。

[论文笔记](../../extended/papers.md)、[社区源码与机构摘要审计](../../extended/community.md)、[数据问题与修正](../../extended/data-audit.md)保留原始来源、规则和限制。社区宣传的高收益数字没有作为本地策略的业绩证据。

## 实验范围和账户

主交易区间2019-02-22—2026-10-23，2018年价格及此前可见财报用于暖身。全部账户从同日100万元重新建仓；与前轮已有持仓净值切片的初始条件不同。按实际容量分批成交，不假定第一笔部分成交已满仓。

预设14组选股或对照×5种进出场规则，另有两个ETF同规则、相对价格回归与固定仓位对照，共90组主比较及控制。随后仅对开发期锁定候选及其无择时消融进行敏感性检查；不以敏感性中的最高收益替换原参数。附加5组2016年起方向检查，所有负实验保留。

- 多数规则采用研究底线：最近年报ROE为正、不良率≤3%、拨备覆盖率≥120%、CET1≥8%、最新累计归母利润同比≥−30%；缺失不合格。该底线不代表监管安全认证。信用缓冲仅在同一报告期计算：拨贷比缺失或报告期不同，则以同一期不良率×拨备覆盖率回推；没有同一期数据就不计算该项，不把跨期差额当缓冲。
- 月初选最多8家，等权目标合计98%，单股最多20%；排名未落出12名可保留。过滤后的空缺留现金，不将剩余资金集中给少数银行。
- 现金主情景收益0；双边佣金3bp最低5元、单边滑点5bp、历史卖出印花税；100股整数手、T+1、停牌/ST/涨跌停、未成交重试和卖出失败均入账。
- 开盘容量取此前20交易日平均成交股数的1%，停牌计零，缺失容量拒单。现金分红形成应收，主情景滞后10交易日到账；FIFO持股期现金及红股面值税基入账，每日净值扣估计清算税负。
- 原始价格与公司行动分离，不参与配股并承担除权影响。技术信号用税前理论总收益，实际账户另处理到账、税费和持股批次。
- 银行及ETF择时各自使用其总收益信号。红利ETF上市前仅以官方H20269历史暖身，上市后以实际ETF价格续接，不用未来数据填暖身。

## 主比较

|组合|年化收益|最大回撤|Sharpe|年化双边换手|最长水下交易日|
|---|---:|---:|---:|---:|---:|
"""
    names=[("银行等权","equal__none"),("高股息银行","dividend__none"),
        ("ROE/PB","roe_value__none"),("信用缓冲×股息","credit_dividend__none"),
        ("价值＋中期动量","value_momentum__none"),("严格质量＋价值","strict_quality__none"),
        ("信用缓冲＋逆向（开发期锁定）",winner),("银行ETF持有","SH512800__none"),
        ("红利低波ETF持有","SH512890__none"),("红利低波ETF＋同逆向","SH512890__contrarian120")]
    for label,name in names:
        text+=table_row(label,results[name])
    text+="\n![共同初始条件的净值](assets/equity-comparison.png)\n\n信用缓冲候选历史上同时覆盖全国性大行和区域银行。以下为全期平均持仓权重，不是当前推荐名单或个股收益贡献。\n\n|历史银行|全期平均权重|\n|---|---:|\n"
    for row in exposure.head(8).itertuples(index=False):
        text+=f"|{row.bank}|{row.average_weight:.2%}|\n"
    text+="\n### 全部择时机制\n\n"
    text+="|规则|无择时|月末10月均线|每日200日带宽|120日逆向|个股120日带宽|\n|---|---:|---:|---:|---:|---:|\n"
    for selector in SELECTORS:
        text+=f"|{LABELS[selector]}|"+"|".join(f"{results[selector+'__'+t]['annualized_return']:.2%}" for t in TIMINGS)+"|\n"
    text+="""
![全部固定主规则的年化收益](assets/timing-matrix.png)

月末均线与趋势带宽分别定义独立买入和卖出，信号均截至前一交易日。120日逆向为评分≤3持有98%、≥7降至49%，中间保持；本轮将既有价差公式移植到含股息的总收益序列，与原H30269价格指数口径有差别，不能称原策略精确复现。个股趋势只投资固定入选股票中通过120日正负2%带宽的份额，未通过者不递补。相对价格回归在126日标准化偏离<−1.5时买入、≥0或持满63交易日退出，超期者必须恢复后重新触发，不能当日自动续期。

相对回归与趋势类规则的负结果没有删除。银行多头/现金回归不是市场中性套利，未测试融券可用性、A/H交易、日内盘口或全套宏观四象限。

## 时间切分、风险暴露与统计

|组合|2019—2021开发年化|2022—2023验证年化|2024—2026后段年化|
|---|---:|---:|---:|
"""
    for label,name in [names[3],names[4],names[6],names[8],names[9]]:
        text+=f"|{label}|"+"|".join(f"{results[name][period]['annualized_return']:.2%}" for period in ["development","validation","later"])+"|\n"
    text+=f"""
2024年信用缓冲无择时收益{credit['yearly_returns']['2024']:.2%}，后段不是纯压力样本。本轮同时保留2020疫情窗口、逐年表现、最长水下和最差滚动三个自然年收益。所有后段历史已在前轮观察过，这些是滚动/回溯检查，不能称完全未见样本外。

信用缓冲逆向平均股票仓位{locked['average_exposure']:.1%}，与同一信用缓冲选股组合固定75%配置（实际平均仓位{results['credit_dividend__fixed75']['average_exposure']:.1%}）的年化{results['credit_dividend__fixed75']['annualized_return']:.2%}/回撤{results['credit_dividend__fixed75']['maximum_drawdown']:.2%}比较，额外择时优势有限。不能把降低仓位本身全部解释为预测能力。

对2022年起的67个银行主候选共同进行63交易日区块、2000次重采样，零假设中心化后用近似studentized max-t调整多重比较。检验对象为相对红利ETF的日算术均值差，不是复合年化；家族调整p值最小值约{lowest:.3f}，没有在5%水平通过者。价值＋动量未经调整p值较小，调整后仍约{fam['value_momentum__none']['adjusted_p_one_sided']:.3f}，不能忽略尝试数量。

开发期锁定候选相对红利ETF在2022年起的复合年化差为{inference['locked_winner']['comparisons']['SH512890__none']['cagr_difference']*100:.2f}个百分点，配对95%区间为{inference['locked_winner']['comparisons']['SH512890__none']['cagr_difference_95_interval'][0]*100:.2f}至{inference['locked_winner']['comparisons']['SH512890__none']['cagr_difference_95_interval'][1]*100:.2f}个百分点。该诊断区间跨零，且不是选择调整后的前瞻保证。HAC回归也只用于风险暴露诊断，不把alpha自动解释为银行特有收益。

## 稳健性与更长历史

|信用缓冲无择时变化|年化收益|最大回撤|
|---|---:|---:|
"""
    for label,suffix in [("原8家参数",""),("6家","__count6"),("10家","__count10"),
        ("额外延迟1日","__delay1"),("佣金滑点加倍","__cost2"),("股息税统一20%","__tax20"),
        ("等待修订日期","__revision")]:
        d=results["credit_dividend__none"+suffix]
        text+=f"|{label}|{d['annualized_return']:.2%}|−{d['maximum_drawdown']:.2%}|\n"
    text+="\n原8家参数不因6/10家结果较高而替换。修订日期敏感性等待`max(完整披露期限,NOTICE_DATE,UPDATE_DATE)`，会使用更陈旧的数据，既不是严格历史版本，也不能忽略收益降幅。逆向100/120/140日、现金2%等完整结果见`summary.csv`。\n\n"
    text+="|预设长窗规则|2016—2018年化|同期最大回撤|2016—2026年化|全期最大回撤|\n|---|---:|---:|---:|---:|\n"
    for name,d in long_results.items():
        early=d["early_2016_2018"]
        label=LABELS.get(d["scenario"]["selector"],name)
        if d["scenario"]["timing"]!="none":
            label+="＋个股趋势"
        text+=f"|{label}|{early['annualized_return']:.2%}|−{early['maximum_drawdown']:.2%}|{d['annualized_return']:.2%}|−{d['maximum_drawdown']:.2%}|\n"
    text+="""
长窗固定五例没有根据早期结果改变规则，2015年仅暖身，2016年开始交易。2018年前市值和PE缺失保持空值，不参与排名；PB仍由当时可见报告期BPS构造。此表是早期方向检查，没有把未上市ETF当作当时可交易产品，也不将不同区间收益直接横比。

## 数据修正、限制与后续判断

供应商历史PB曾在财报公布前使用新报告BPS。此前发布的初轮银行结论已在[原结果目录修正](../2026-11-12__frozen-v2__local-cn-v7/report.md)，质量价值全期年化从7.59%改为8.33%，共同区间从8.91%改为9.84%；相对等权bootstrap区间也发生变化。修正影响不只PB，还包含完整字段可得日期门禁，不能单独归因。

主口径使用供应商报告期BPS，至少等待法定完整报告披露期限；送转以公告列示单位为基准，不使用事实上恒定为当前股数的ALL TOTAL_SHARE。现金股息可能已从报表权益扣除，因此不再机械按除息日减一次。供应商历史重述、快报字段混合和个别每股单位仍未完全恢复，属于B级数据；日期门禁零违规不等于严格vintage验收。

信用缓冲代理缺少关注贷款率，拨备余量也不等于可立即分配现金。成本和容量采用日线近似，未验证盘口排队和大资金冲击。所有规则均已查看历史，真正前瞻验证只能来自固定规则后的新增数据。

对银行行业配置，信用缓冲与股息的低频组合在本样本优于单纯低PB；对一般权益回报目标，现有证据不足以承担额外维护与集中度去替代红利低波。关注贷款原件、收益归因、逐行剔除、真实年度滚动与容量检验现已在[信用红利验收](../2026-11-13__credit-completion__bank-research/report.md)完成，后续结果未支持新增独立银行实盘基线。本报告保留原固定规则与全部负实验，不按追加检验中的最好收益替换参数。

## 文件与复验

`summary.csv`与`metrics.json`保留全部主规则及敏感性；`inference.json`保存统计结果；`raw/`保存全部净值与成交及主要候选的必要持仓/信号，`assets/`保存图表。源码由仓库管理，`manifest.json`声明`local-reference`及数据范围，不逐次复制脚本和输入缓存。

复验入口：`extended/run_extended.py`运行主矩阵，`extended/evaluate.py --robustness`做锁定候选检查，`extended/long_window.py`运行固定长窗，`extended/export_report.py --output <明确目录>`导出本报告。默认试跑均写忽略的研究目录，同参数程序修复更新同一实验。
"""
    return text


def export(run,long_run,output):
    output=prepare_result_directory(output,experiment="bank-selection-and-timing",repo_root=ROOT)
    results=json.loads((run/"metrics.json").read_text())
    inference=json.loads((run/"inference.json").read_text())
    long_results=json.loads((long_run/"metrics.json").read_text())
    raw=output/"raw"
    raw.mkdir(exist_ok=True)
    for filename in ["metrics.json","inference.json","protocol.json","development-selection.json","summary.csv","yearly-returns.csv"]:
        (output/filename).write_bytes((run/filename).read_bytes())
    base.write_json(output/"long-history-metrics.json",long_results)
    core={"credit_dividend__none",inference["selection"]["winner"],"value_momentum__none",
          "strict_quality__none","SH512800__none","SH512890__none","SH512890__contrarian120"}
    for filename in ["equity","trades","holdings","signals","decisions","cash"]:
        frames=[]
        for name in results:
            if filename in {"holdings","signals","decisions","cash"} and name not in core:
                continue
            frame=pd.read_parquet(run/name/(filename+".parquet"))
            if len(frame):
                frames.append(frame.assign(scenario=name))
        pd.concat(frames,ignore_index=True).to_parquet(raw/(filename+".parquet"),index=False)
    for filename in ["equity","trades"]:
        frames=[]
        for name in long_results:
            frame=pd.read_parquet(long_run/name/(filename+".parquet"))
            if len(frame):
                frames.append(frame.assign(scenario=name))
        pd.concat(frames,ignore_index=True).to_parquet(raw/("long-"+filename+".parquet"),index=False)
    figures(run,output,results)
    held=pd.read_parquet(run/"credit_dividend__none/holdings.parquet")
    nav=pd.read_parquet(run/"credit_dividend__none/equity.parquet")[["trade_date","total_value"]]
    held=held.merge(nav,on="trade_date")
    held["weight"]=held.market_value/held.total_value
    exposure=(held.groupby("symbol").weight.sum()/len(nav)).sort_values(ascending=False).rename("average_weight").reset_index()
    master=pd.read_parquet(HERE.parent/"results/2026-11-12__frozen-v2__local-cn-v7/inputs/master.parquet").set_index("symbol")
    exposure["bank"]=exposure.symbol.map(master.display_name)
    exposure.to_csv(output/"historical-exposure.csv",index=False)
    (output/"report.md").write_text(report(results,inference,long_results,exposure))
    metadata=json.loads((run/"manifest.json").read_text())
    source=[ROOT/p for p in metadata["source"]["files"]]
    metadata["source"]=local_code_source(source+[HERE/"export_report.py",HERE/"evaluate.py",HERE/"long_window.py",HERE/"prepare_inputs.py"],repo_root=ROOT)
    long_manifest=json.loads((long_run/"manifest.json").read_text())
    metadata["inputs"]+=long_manifest["inputs"]
    metadata["long_history_metrics"]=long_results
    metadata["metrics"]={name:{key:results[name][key] for key in [
        "annualized_return","maximum_drawdown","sharpe","annualized_two_sided_turnover",
        "longest_underwater_trading_days","average_exposure"]} for name in core}
    metadata["all_results_file"]="metrics.json"
    metadata["created_at"]="2026-11-13"
    metadata["inference_summary"]={"development_winner":inference["selection"]["winner"],
        "family_count":inference["selection"]["family_candidate_count"],
        "minimum_adjusted_p":min(x["adjusted_p_one_sided"] for x in inference["family_test"]["candidates"].values())}
    metadata["long_history_period"]={"start":"2016-01-04","end":"2026-10-23"}
    metadata["report"]="report.md"
    write_result_manifest(output,base.clean(metadata),repo_root=ROOT)
    print(output)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,default=ROOT/"data/quant-research/experiments/bank-selection-and-timing")
    parser.add_argument("--long-run",type=Path,default=ROOT/"data/quant-research/experiments/bank-long-history")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    export(args.run,args.long_run,args.output)


if __name__=="__main__":
    main()
