"""只归档全部验账通过的冻结账户矩阵；保留全部对照而不挑选新策略。"""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from run_account_matrix import scenarios
from run_strategy_accounts import HERE,ROOT,plain
from quant_research.data.store import sha256_file
from quant_research.factors.strategy_contract import load_frozen_contract
from quant_research.paths import data_path
from quant_research.result_export import input_summary,write_local_result_manifest


LABELS={'family-simple':'家族简单组合','validation-selected-learning':'年度验证选择学习组合',
        'market-etf':'70/30市场ETF','three-asset-monthly-reference':'原H1月度三资产参考'}
DIAGNOSTIC_LABELS={'drop-liquidity-price-impact':'去价格冲击族','drop-past-return':'去历史收益族',
    'drop-profitability':'去盈利能力族','drop-trading-activity':'去交易活跃族',
    'drop-valuation':'去估值族','drop-volatility-tail-risk':'去波动风险族',
    'no-buffer':'去持仓缓冲','no-risk-overlay':'去波动覆盖',
    'validation-selected-learning__slippage-0.003':'单边滑点30bp',
    'validation-selected-learning__slippage-0.005':'单边滑点50bp',
    'validation-selected-learning__delay-1':'延迟1交易日',
    'validation-selected-learning__delay-2':'延迟2交易日',
    'validation-selected-learning__max_adv-0.005':'参与率上限0.5%',
    'validation-selected-learning__cash_tax-0.0':'现金和送股税0场景'}


def interval(values,block,seed=20261116):
    """已实现两账户同日收益差的循环区块区间；不重拟合策略、不作为未来保证。"""
    x=np.asarray(values,dtype=float);rng=np.random.default_rng(seed)
    starts=rng.integers(0,len(x),size=(2000,int(np.ceil(len(x)/block))))
    indices=(starts[:,:,None]+np.arange(block)[None,None,:])%len(x)
    means=x[indices.reshape(2000,-1)[:,:len(x)]].mean(axis=1)*250
    return np.quantile(means,[.025,.975]).tolist()


def summarize(accounts,output):
    accounts,output=Path(accounts),Path(output)
    contract=load_frozen_contract(HERE/'strategy-contract.json',repo_root=ROOT)
    summary=json.loads((accounts/'matrix-summary.json').read_text())
    expected={row['id'] for row in scenarios(contract)}
    if (summary['status']!='complete' or not summary['all_passed']
            or {row['id'] for row in summary['scenarios']}!=expected
            or summary['contract_sha256']!=sha256_file(HERE/'strategy-contract.json')):
        raise ValueError('complete accepted registered matrix required before archive')
    output.mkdir(parents=True,exist_ok=True);metrics=[];years=[];fees=[];manifests={}
    for item in summary['scenarios']:
        folder=accounts/item['id'];m=json.loads((folder/'manifest.json').read_text())
        v=json.loads((folder/'validation.json').read_text())
        if m['status']!='passed-independent-account' or not v['all_passed'] or m['contract_sha256']!=summary['contract_sha256']:
            raise ValueError('invalid individual account '+item['id'])
        manifests[item['id']]=m
        row=dict(scenario=item['id'],case=item['case'],group=item['group'],**item['arguments'])
        metrics.append(dict(row,**{k:v for k,v in m['metrics'].items() if not isinstance(v,(dict,list))}))
        years.extend(dict(row,year=year,return_value=value) for year,value in m['metrics']['yearly_returns'].items())
        trades=pd.read_csv(folder/'raw/trades.csv.gz')
        fees.append(dict(row,**{key:float(trades[key].sum()) for key in
            ('commission','stamp_tax','transfer_fee') if key in trades},
            gross_traded=float(trades.gross_value.sum()) if 'gross_value' in trades else 0.,
            filled_orders=len(trades)))
        # 所有账户保留验账与净值；主账户另保留完整成交、现金、股份及权益证据。
        target=output/'accounts'/item['id'];target.mkdir(parents=True,exist_ok=True)
        for name in ('manifest.json','validation.json'):shutil.copy2(folder/name,target/name)
        raw=target/'raw';raw.mkdir(exist_ok=True)
        files=list((folder/'raw').glob('*.csv.gz')) if item['group']=='primary' else [folder/'raw/equity.csv.gz']
        for path in files:shutil.copy2(path,raw/path.name)
    pd.DataFrame(metrics).to_csv(output/'case-metrics.csv',index=False)
    pd.DataFrame(years).to_csv(output/'yearly-returns.csv',index=False)
    pd.DataFrame(fees).to_csv(output/'fees.csv',index=False)
    primary={case:pd.read_csv(accounts/case/'raw/equity.csv.gz').set_index('trade_date') for case in LABELS}
    paired=[]
    for case in ('family-simple','validation-selected-learning'):
        for reference in ('market-etf','three-asset-monthly-reference'):
            left,right=primary[case],primary[reference]
            if not left.index.equals(right.index):raise ValueError('paired account calendars differ')
            delta=left.daily_return.to_numpy()-right.daily_return.to_numpy()
            row=dict(case=case,reference=reference,sessions=len(delta),
                annual_mean_daily_return_difference=float(delta.mean()*250),
                tracking_error=float(delta.std(ddof=1)*np.sqrt(250)))
            for block in (20,60):
                low,high=interval(delta,block);row.update({f'block{block}_low':low,f'block{block}_high':high})
            paired.append(row)
    pd.DataFrame(paired).to_csv(output/'paired-differences.csv',index=False)
    scores=json.loads((accounts.parent/'outer-scores/summary.json').read_text())
    folds=[dict(year=r['year'],selected_learning_model=r['selected_learning_model'],
        representatives=r['representatives'],signs=r['signs']) for r in scores['folds'] if r['case']=='all']
    (output/'annual-models.json').write_text(json.dumps(plain(folds),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    draw(primary,output/'assets/nav-drawdown.png')
    report=render_report(metrics,paired,folds)
    decision=output/'decision.md'
    if decision.is_file():
        report=report.replace('\n\n','\n\n资金判断见[研究决策](decision.md)。\n\n',1)
    (output/'report.md').write_text(report)
    result=dict(experiment='initial16-longonly-walkforward',status='complete-registered-account-matrix',
        period=contract['evaluation'],account_count=len(metrics),all_independent_accounts_passed=True,
        adoption=False,decision='Complete account evidence; capital decision requires separate assessment of all cases.',
        contract_sha256=summary['contract_sha256'],
        inputs=[input_summary('initial16-historical800',dict(provider='versioned financial statements and dated public market inputs',
            version=contract['freeze_binding']['initial_panel_signature'],symbol_count=1403,quality_grade='B/C-retrospective',
            start='2018-01-01',end='2026-10-23'))],
        primary_metrics={case:manifests[case]['metrics'] for case in LABELS},
        paired_interval='circular block20/60 sessions;2000 replications;seed20261116; realized account path conditional, no strategy refit')
    if decision.is_file():result['capital_decision_document']=dict(path='decision.md',sha256=sha256_file(decision))
    write_local_result_manifest(output,result,source_paths=[Path(__file__),HERE/'run_account_matrix.py',HERE/'run_strategy_accounts.py',
        ROOT/'src/quant_research/factors/rolling.py',ROOT/'src/quant_research/factors/execution.py',
        ROOT/'src/quant_research/factors/portfolio.py'],repo_root=ROOT)
    return result


def draw(primary,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['Family simple','Selected learning','Market ETF 70/30','Three asset monthly']
    path.parent.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True,gridspec_kw={'height_ratios':[2,1]})
    for (case,frame),name in zip(primary.items(),names):
        dates=pd.to_datetime(frame.index);initial=frame.total_value.iloc[0]/(1+frame.daily_return.iloc[0])
        value=frame.total_value/initial
        axes[0].plot(dates,value,label=name,lw=1.4)
        peak=np.maximum.accumulate(np.r_[1.,value.to_numpy()])[1:]
        axes[1].plot(dates,value/peak-1,lw=1.1)
    axes[0].set_ylabel('NAV');axes[1].set_ylabel('Drawdown');axes[0].legend(loc='upper left',ncol=2)
    for ax in axes:ax.grid(alpha=.2)
    axes[0].set_title('Initial16 | frozen walk-forward | net account returns')
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def render_report(metrics,paired,folds):
    primary={r['case']:r for r in metrics if r['group']=='primary'}
    lines=['# 首批16因子的纯多头账户检验','',
        '这里归档38个预定账户的完整证据；资金判断需结合净收益、风险、阶段、消融、成本与容量，不能将某个删除因子后的较好曲线直接升格为新策略。','',
        '## 范围与主账户','',
        '区间为2023年首个交易日至2026年10月23日，250交易日年化、夏普无风险利率0。历史800观察日股票池、原始价格、现金分红与送股税20%固定预留；这不是券商实际FIFO税款。50席、行业最多12席、75名缓冲、20日调仓、次日开盘及两次重试，风险目标12%只降仓不加杠杆。完整规则及冻结记录见`../../strategy-contract.json`。','',
        '| 账户 | 年化 | 最大回撤 | 夏普 | 实现波动 | 年双边换手 | 最长水下交易日 |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for case,label in LABELS.items():
        r=primary[case];lines.append(f"| {label} | {r['annualized_return']:.2%} | {r['maximum_drawdown']:.2%} | {r['sharpe']:.3f} | {r['annualized_volatility']:.2%} | {r['annualized_turnover']:.2f} | {r['longest_underwater_trading_days']} |")
    lines+=['','![四主账户净值与回撤](assets/nav-drawdown.png)','',
        '市场ETF按70/30持有沪深300/中证500ETF并用同一风险估计过程，不能声称精确复制历史800权重。三资产参考是既有H1月度38/38/19及5%现金，未人为加杠杆；其实现风险更低。相同风险目标并未保证相同实现波动。','',
        '## 模型与增量','',
        '每年用过去36个月训练、24个月验证，标签按实际结束时点剔除越界样本；只重拟合当时选定模型的数值系数，代表与方向不读取测试期。年度所选模型：'+ '；'.join(f"{r['year']}：{r['selected_learning_model']}" for r in folds)+'。', '',
        '同日账户收益差的区间保存在`paired-differences.csv`。使用20/60交易日循环区块、2000次抽样；仅描述已实现账户路径的不确定性，不包含整套研究选择不确定性，也不证明未来正超额。','',
        '## 消融、成本与容量','',
        '| 冻结对照 | 年化 | 最大回撤 | 夏普 |','| --- | ---: | ---: | ---: |']
    for r in metrics:
        if r['group'] in ('ablation','stress'):
            lines.append(f"| {DIAGNOSTIC_LABELS[r['scenario']]} | {r['annualized_return']:.2%} | {r['maximum_drawdown']:.2%} | {r['sharpe']:.3f} |")
    lines+=['','删除家族会在相同完整16输入池、相同过去窗口重新训练；未恢复额外股票。缓冲与风险层分别删除，简单组合单独保留。不能根据本表重新选择一个新赢家，再把同一区间称为未见验证。税0与税20独立回放，持仓和交易路径可能改变，不是严格收益上下界。','',
        '| 学习组合资金 | 年化 | 夏普 | 平均现金 |','| ---: | ---: | ---: | ---: |']
    selected=[r for r in metrics if r['case']=='validation-selected-learning' and r['group'] in ('primary','capacity')]
    for r in sorted(selected,key=lambda r:r.get('capital',1000000)):
        lines.append(f"| {r.get('capital',1000000):,.0f} | {r['annualized_return']:.2%} | {r['sharpe']:.3f} | {r['average_cash_ratio']:.2%} |")
    lines+=['','四个主账户均在10万、30万、100万、300万、1000万、3000万元逐档独立回放，完整数据见`case-metrics.csv`。容量约束为过去20条实际行情成交量中位数的1%，另测0.5%；整手、最低佣金、真实现金和未成交全部保留。测试上限不是可承诺容量；日开盘代理未验证真实排队、买卖价差及随参与率上升的市场冲击函数。','',
        '## 证据与限制','',
        '38个预定账户均须通过真实持仓权益、生命周期、成交报价及独立全账本核对后才归档。`accounts/`保留每例清单、验证与净值，四个主账户另保留完整股份、现金、成交和权益表；费用及分年表现见并列CSV。缺送股税基时中断并补原件，同投资实验修复重跑，不发布中途净值、不将输入错误当负策略。','',
        '数据是公开市场历史及现有订阅的B/C级回溯重建，未认证全域发行人原始vintage；共同16完整样本存在非随机可恢复性选择。此前开发已阅读部分旧历史，本结果属于时间隔离回溯，真正前向只能从完整规则冻结后的新数据开始。本轮未做执行相位择优，也未建立多个调仓相位的稳健性。','',
        '后续研究按本批完整证据决定；资产负债、现金流质量和投资信息的候选须先验收原始版本与披露日期再登记。不通过翻转分数、添加窗口或叠加模型反复挽救已见结果。未部署模拟盘或真实账户。','']
    return '\n'.join(lines)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--accounts',type=Path,default=data_path('quant-research/experiments/factor-research/strategy-accounts'))
    p.add_argument('--output',type=Path,default=data_path('quant-research/experiments/factor-research/strategy-summary'))
    a=p.parse_args();print(json.dumps(plain(summarize(a.accounts,a.output)),ensure_ascii=False,allow_nan=False))
