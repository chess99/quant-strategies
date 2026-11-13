"""信用红利补充检验的公开结果和研究结论。"""

import argparse
import json
from pathlib import Path

import pandas as pd

from quant_research.result_export import input_summary,local_code_source,prepare_result_directory,write_result_manifest
from run_extended import BASE,HERE,ROOT,base


LABELS={"credit_dividend":"原季度信用代理","reported_credit_proxy":"同覆盖同报告期代理",
    "complete_credit_half":"扣50%关注率","complete_credit":"扣100%关注率完整因子",
    "complete_credit_positive":"完整缓冲为正才投资","complete_credit_buffer":"完整缓冲不乘股息"}


def report(factor,diagnostics,attribution,coverage,paired,observations,bank_names):
    proxy=factor["reported_credit_proxy__none"]
    complete=factor["complete_credit__none"]
    stats=attribution["credit_dividend__none"]
    delta=paired["complete_credit__none_minus_reported_credit_proxy__none"]
    text=f"""# 银行信用红利：关注贷款、收益来源与实现验收

状态：关注数据、匹配比较、收益归因、逐行剔除、年度滚动与容量情景均已完成。现有证据不支持为一般权益收益目标新增独立银行实盘系统；银行行业配置需求可保留原固定信用红利规则作为研究工具。

## 结论

补入关注贷款率没有提高主样本的交易效果。完整因子年化{complete['annualized_return']:.2%}、最大回撤{complete['maximum_drawdown']:.2%}；相同数据池和同报告期、不扣关注率的代理为{proxy['annualized_return']:.2%}/{proxy['maximum_drawdown']:.2%}。完整版本的收益略低、回撤更大，不能把相较旧季度代理的差额归功于关注率。

严格金额口径敏感性下，完整版本与匹配代理的收益方向略有不同，显示效果依赖样本与口径。没有选择其中最好的一组替换预设主系数。关注率仍是银行基本面风险指标；本轮没有发现它带来稳定的额外交易收益。

同口径下，红利低波ETF持有为{factor['SH512890__none']['annualized_return']:.2%}/{factor['SH512890__none']['maximum_drawdown']:.2%}，同逆向规则为{factor['SH512890__contrarian120']['annualized_return']:.2%}/{factor['SH512890__contrarian120']['maximum_drawdown']:.2%}。后者的历史收益与回撤组合优于银行完整因子。该逆向是已知事后规则的迁移检验，不据此承诺前瞻胜出。

## 原始信用数据

关注率来自上市银行年报、半年报及公开全文业绩公告，保留原始公告日、原文链接、贷款金额与总额、主体、当前报告期和物理页。原件来源包括[新浪公告目录](https://vip.stock.finance.sina.com.cn/corp/go.php/vCB_AllBulletin/stockid/600036.phtml?ftype=ndbg)及[港交所披露](https://www.hkexnews.hk/)。未使用需要授权的CBD或需要Token的付费接口。

本轮从原件排除了信用卡分项、‘不良＋关注’合计、旧年份图表、本行混集团等误取。交行与浙商的HTML缺文字或字体映射损坏，另从原PDF逐表核对后补齐。不能把1430份下载成功公告当作1430条合格贷款数据。

研究使用原始版本记录及补充核验，按实际公告日与完整财报保守截止日的较晚者可见；不把新报告中的比较列提前倒填旧日期。NPL、拨贷比和关注率必须来自同一报告期，缺失不补零，过旧不进入因子。

原件资料至少覆盖{observations.symbol.nunique()}家银行。主回测每月可核对的关注资料为{int(coverage.verified_attention.min())}—{int(coverage.verified_attention.max())}家、平均{coverage.verified_attention.mean():.1f}家；同期历史银行候选平均{coverage.bank_candidates.mean():.1f}家。‘完整因子’指三个信用组成项齐备，不表示全部银行每个季度均有同质量数据。因此采用相同覆盖的代理对照。

有原表总贷款和辅助源金额时，即使标明集团也要求换算后与同期间GROSSLOANS误差不超过1%；缺金额时须有明确集团或独立主体等效证据。原文独立核对不自动把本行变成集团。另将可核金额误差收紧至0.1%，这是样本/列报口径敏感性，会排除部分含应计利息定义差异的合法集团记录，不代表一概更真实。与不良率辅助源冲突超过0.1个百分点的记录不进入主因子。拨备优先使用同来源、明确集团的原件字段，缺失或字段冲突时标记API回退；这仍没有恢复所有供应商历史版本。

## 因子对比：2019-02-22—2026-10-23

全部从100万元同日建仓，沿用月度复核、最多8家、单股20%、佣金滑点和FIFO股息税规则。原系数1不按全样本收益改为0.5。

|规则|年化收益|最大回撤|Sharpe|平均股票仓位|
|---|---:|---:|---:|---:|
"""
    for selector in LABELS:
        for timing in ["none","contrarian120"]:
            d=factor[selector+"__"+timing]
            label=LABELS[selector]+("＋逆向" if timing!="none" else "")
            text+=f"|{label}|{d['annualized_return']:.2%}|−{d['maximum_drawdown']:.2%}|{d['sharpe']:.3f}|{d['average_exposure']:.1%}|\n"
    text+="\n![关注率与匹配对照](assets/credit-factor-comparison.png)\n\n|金额/拨备口径敏感性|匹配代理年化 / 回撤|完整因子年化 / 回撤|\n|---|---:|---:|\n"
    for suffix,label in [("strict_scope","贷款总额误差≤0.1%"),("api_reserve","全部使用同报告期API拨备")]:
        a=factor["reported_credit_proxy__"+suffix]
        b=factor["complete_credit__"+suffix]
        text+=f"|{label}|{a['annualized_return']:.2%} / {a['maximum_drawdown']:.2%}|{b['annualized_return']:.2%} / {b['maximum_drawdown']:.2%}|\n"
    text+=f"""
2022年起完整因子相对匹配代理的年化差为{delta['cagr_difference']*100:.2f}个百分点，63交易日配对区块重采样95%区间为{delta['interval_95'][0]*100:.2f}至{delta['interval_95'][1]*100:.2f}个百分点。区间跨零，没有确认关注率带来稳定增益。所有历史已被观察，均为回溯诊断，不能称真正未见样本外；原完整矩阵的多重比较结论见[前轮报告](../2026-11-13__selection-timing__bank-research/report.md)。

## 信用信息变化的事后延伸检验

新增资料还用于检验变化信号：负关注率同比变化×股息，以及完整缓冲同比变化×股息。后者同时包含拨备、不良和关注，避免把关注迁入不良简单理解为整体改善。上一年必须同报告期且在当前观察日已可见；缺失不补零。对照静态完整因子也限制在相同变化资料覆盖内，未改原主系数。

这些是事后延伸，不能与原先锁定的开发期候选混为真正样本外；相对排名可以选到负分银行，不保证全部入选者指标都在改善。

|相同变化资料覆盖|无择时年化 / 回撤 / Sharpe|逆向年化 / 回撤 / Sharpe|
|---|---:|---:|
"""
    for selector,label in [("credit_delta_matched","静态完整因子对照"),("attention_change","关注率变化×股息"),
                           ("credit_buffer_change","完整缓冲变化×股息")]:
        a=factor[selector+"__none"]
        b=factor[selector+"__contrarian120"]
        text+=f"|{label}|{a['annualized_return']:.2%} / {a['maximum_drawdown']:.2%} / {a['sharpe']:.3f}|{b['annualized_return']:.2%} / {b['maximum_drawdown']:.2%} / {b['sharpe']:.3f}|\n"
    text+=f"""
变化版本没有同时改善全期收益和Sharpe，部分年份有效并未转成全期优势。因此不围绕这一结果继续搜索权重或阈值，保留负实验。

## 原信用代理的收益来源

以下诊断针对上一轮固定信用代理，不把结果转嫁为新完整因子的稳健性证明。

按逐银行现金净流、期末市值、股息应收及FIFO期末估税精确重放，累计利润{stats['account_profit']/10000:.2f}万元，最大单行贡献{stats['top1_share_of_profit']:.2%}、前三家合计{stats['top3_share_of_profit']:.2%}；{stats['positive_banks']}家盈利、{stats['negative_banks']}家亏损。原组合并不靠单一银行支撑。

2024年贡献全期对数累计收益的{stats['years']['largest_year_share']:.2%}，前三个贡献年份占{stats['years']['top3_year_share']:.2%}。年份集中显著，不能把全期年化理解成稳定逐年收益。

逐一剔除对象只按2019—2021开发期平均持仓确定，不按全样本利润挑名单。以下账户统一在2022-01-04重新建仓：

|对照或剔除|年化收益|最大回撤|
|---|---:|---:|
"""
    for name in ["control_2022"]+[k for k in diagnostics if k.startswith("without_")]:
        d=diagnostics[name]
        label="同初始条件基准" if name=="control_2022" else "剔除"+bank_names.get(name[8:],name[8:])
        text+=f"|{label}|{d['annualized_return']:.2%}|−{d['maximum_drawdown']:.2%}|\n"
    text+="\n剔除上海、农业、贵阳、南京、北京其中一家均未使规则失效。银行名称、开发期权重与逐银行金额见对应CSV。\n\n## 年度滚动与容量\n\n"
    text+="|2022年同日新账户|年化收益|最大回撤|\n|---|---:|---:|\n"
    for name,label in [("control_2022","固定原信用规则"),("annual_walkforward","只用过去36月逐年选规则"),
        ("SH512800__2022_none","银行ETF持有"),("SH512890__2022_none","红利低波持有"),
        ("SH512890__2022_contrarian120","红利低波逆向")]:
        d=diagnostics[name]
        text+=f"|{label}|{d['annualized_return']:.2%}|−{d['maximum_drawdown']:.2%}|\n"
    text+="\n本节滚动与容量也仅针对原季度信用代理。滚动账户在固定五候选中、每年只用此前最多36个月且至少24个月Sharpe选下一年规则，真实接续持仓、现金和税基。没有拼接已运行账户的收益或重置本金。滚动没有胜过固定规则，不增加这一层复杂度。\n\n|初始资金|年化收益|最大回撤|平均股票仓位|\n|---|---:|---:|---:|\n"
    for cash in [1000000,10000000,100000000]:
        d=diagnostics["capacity_"+str(cash)]
        text+=f"|{cash/10000:.0f}万元|{d['annualized_return']:.2%}|−{d['maximum_drawdown']:.2%}|{d['average_exposure']:.1%}|\n"
    text+="""
容量只检验固定5bp滑点和滞后ADV的1%限制，不能解释为1亿元真实开盘冲击已验收。资金规模改变了建仓速度、整数手和现金轨迹，收益差异不是规模越大越有优势的证明。

## 投资判断

本轮预定的关键问题均有结果：关注率未改善主比较，原代理没有单行依赖但有年份集中，逐年换冠军未增益，给定成交模型下容量没有造成规则失效。银行信用红利可作为银行配置的增强研究工具；对一般权益收益目标，历史收益没有建立足以覆盖维护成本、集中度和模型不确定性的独特优势。

研究在固定规则处收敛，不新增独立银行实盘基线。主结果保留原系数，没有按敏感性最高收益替换。结论限于所述历史与数据口径，固定规则后的真实前瞻表现不在已观测样本中。

## 文件与复验

`metrics.json`保留全部信用因子及口径对照，`diagnostics.json`保留13个真实诊断账户，`raw/`保留净值、成交、必要持仓、贡献表和实际使用的原报告数值与链接。`manifest.json`引用仓库代码及简洁数据范围，不复制源码或个人缓存。

`raw/attention-source.parquet`仅保存实际使用的报告数值和公开来源，不含HTML/PDF或私人缓存清单。可用`credit_completion.py --attention <本目录>/raw/attention-source.parquet --public-input`复算，明确禁用额外本机核验缓存。`credit_reports.py`可从公开原件重新提取，`credit_diagnostics.py`重算归因、剔除与真实滚动，`credit_completion_export.py --output <目录>`显式导出。基础市场与供应商指标以后可能更新，不能承诺严格历史版本重现。
"""
    return text


def export(factor_dir,diagnostic_dir,output):
    output=prepare_result_directory(output,experiment="bank-credit-completion",repo_root=ROOT)
    factor=json.loads((factor_dir/"metrics.json").read_text())
    diagnostics=json.loads((diagnostic_dir/"metrics.json").read_text())
    attribution=json.loads((diagnostic_dir/"attribution.json").read_text())
    paired=json.loads((factor_dir/"paired-comparisons.json").read_text())
    observations=pd.read_parquet(factor_dir/"resolved-attention.parquet")
    coverage=pd.read_csv(factor_dir/"coverage.csv")
    raw=output/"raw"
    raw.mkdir(exist_ok=True)
    old_evidence=raw/"attention-evidence.parquet"
    if old_evidence.exists():
        old_evidence.unlink()
    if (factor_dir/"attention-source.parquet").exists():
        (raw/"attention-source.parquet").write_bytes((factor_dir/"attention-source.parquet").read_bytes())
    for name,data in [("metrics.json",factor),("diagnostics.json",diagnostics),("attribution.json",attribution),
                      ("paired-comparisons.json",paired)]:
        base.write_json(output/name,data)
    for source in [factor_dir/"coverage.csv",factor_dir/"strict-coverage.csv",diagnostic_dir/"rolling-plan.json",
                   diagnostic_dir/"development-top-banks.csv"]+list(diagnostic_dir.glob("*bank-contribution.csv")):
        (output/source.name).write_bytes(source.read_bytes())
    for group,cases,directory in [("factor",factor,factor_dir),("diagnostic",diagnostics,diagnostic_dir)]:
        for kind in ["equity","trades","holdings"]:
            frames=[pd.read_parquet(directory/name/(kind+".parquet")).assign(scenario=name) for name in cases]
            pd.concat(frames,ignore_index=True).to_parquet(raw/(group+"-"+kind+".parquet"),index=False)
    signals=[]
    for name in ["reported_credit_proxy__none","complete_credit__none","complete_credit__contrarian120",
                 "reported_credit_proxy__strict_scope","complete_credit__strict_scope"]:
        signals.append(pd.read_parquet(factor_dir/name/"signals.parquet").assign(scenario=name))
    s=pd.concat(signals,ignore_index=True)
    s.to_parquet(raw/"factor-signals.parquet",index=False)
    columns=["symbol","observation_date","credit_report_date","credit_notice_date","credit_npl_ratio",
             "credit_provision_ratio","credit_provision_source","credit_attention_ratio","credit_buffer",
             "attention_url","attention_scope","attention_confidence","attention_npl_difference",
             "attention_loan_total_error"]
    evidence=s[columns].drop_duplicates().reset_index(drop=True)
    evidence.to_parquet(raw/"credit-observations.parquet",index=False)
    top=pd.read_csv(diagnostic_dir/"development-top-banks.csv").set_index("symbol").bank.to_dict()
    (output/"report.md").write_text(report(factor,diagnostics,attribution,coverage,paired,observations,top))
    import os
    os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"data/quant-research/experiments/plot-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    assets=output/"assets"
    assets.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(11,5.5))
    names=["reported_credit_proxy__none","complete_credit__none","complete_credit__contrarian120",
           "SH512890__none","SH512890__contrarian120"]
    labels=["Matched credit proxy","Full credit incl. attention","Full credit + contrarian",
            "Dividend low-vol ETF","ETF + same contrarian"]
    for name,label in zip(names,labels):
        e=pd.read_parquet(factor_dir/name/"equity.parquet").set_index("trade_date")
        ax.plot(e.index,e.total_value/1e6,label=label,linewidth=1.6)
    ax.set(title="Credit factor and ETF controls | 2019-02-22 to 2026-10-23",ylabel="Wealth / initial capital")
    ax.grid(alpha=.2)
    ax.legend(loc="upper left",fontsize=8)
    fig.tight_layout()
    fig.savefig(assets/"credit-factor-comparison.png",dpi=150)
    plt.close(fig)
    pd.DataFrame([{**{k:d[k] for k in ["annualized_return","maximum_drawdown","sharpe",
        "annualized_two_sided_turnover","longest_underwater_trading_days","average_exposure"]},"scenario":name}
        for name,d in factor.items()]).to_csv(output/"summary.csv",index=False)
    source=[HERE/p for p in ["credit_completion.py","credit_completion_export.py","credit_reports.py",
        "credit_diagnostics.py","run_extended.py","features.py","pit_valuation.py"]]+[BASE/"account.py"]
    metadata=dict(schema_version=1,study_id="bank-quality-value",experiment="bank-credit-completion",
        platform="local-cn",created_at="2026-11-13",period={"start":"2019-02-22","end":"2026-10-23"},
        source=local_code_source(source,repo_root=ROOT),inputs=[input_summary("coherent-credit-observations",dict(
            provider="上市银行公开原报告与同报告期信用指标",version="2026-11-13核验",symbol_count=evidence.symbol.nunique(),
            row_count=len(evidence),date_range={"start":str(pd.to_datetime(evidence.observation_date).min().date()),
            "end":str(pd.to_datetime(evidence.observation_date).max().date())},
            source_url="https://vip.stock.finance.sina.com.cn",quality_grade="原件核对与口径匹配")),
            input_summary("bank-and-etf-market",dict(provider="公开Qlib/腾讯/历史申万及公司行动",
                version="2026-10-23",symbol_count=44,quality_grade="B/C",
                date_range={"start":"2018-01-02","end":"2026-10-23"},
                source_url="https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"))],
        protocol=json.loads((HERE/"credit_completion_protocol.json").read_text()),
        metrics={name:factor[name] for name in ["reported_credit_proxy__none","complete_credit__none",
            "complete_credit__contrarian120","SH512890__none","SH512890__contrarian120"]},
        benchmark=["SH512800","SH512890"],factor_scenarios=len(factor),diagnostic_accounts=len(diagnostics),report="report.md")
    write_result_manifest(output,base.clean(metadata),repo_root=ROOT)
    print(output)


def main():
    parser=argparse.ArgumentParser()
    folder=ROOT/"data/quant-research/experiments/bank-credit-completion"
    parser.add_argument("--factor-dir",type=Path,default=folder/"factor")
    parser.add_argument("--diagnostic-dir",type=Path,default=folder/"diagnostics")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    export(args.factor_dir,args.diagnostic_dir,args.output)


if __name__=="__main__":
    main()
