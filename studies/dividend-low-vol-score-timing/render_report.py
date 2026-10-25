"""生成研究报告及静态图；仅补齐不存在的说明/图片，不覆盖既有结果。"""
from pathlib import Path
import json,hashlib,shutil
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parent
P=ROOT/'results/2026-10-24__frozen-v1__run-02-official'
font_manager.fontManager.addfont('/System/Library/Fonts/Supplemental/Arial Unicode.ttf')
plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
assets=P/'assets';assets.mkdir(exist_ok=True)
fig,axes=plt.subplots(2,2,figsize=(15,9),sharex='col',layout='constrained',gridspec_kw={'height_ratios':[1.5,1]})
for j,prefix,title in [(0,'','实际ETF：512890，次日开盘成交'),(1,'index_close_proxy_','官方全收益指数假想组合：次日收盘成交')]:
 for name,label,color in [('primary_hysteresis','固定阈值策略','#26745c'),('buy_hold','买入持有','#4a709e'),('static_75','75%股票＋25%现金','#b08555')]:
  e=pd.read_csv(P/'raw'/f'{prefix}{name}__equity.csv',index_col=0,parse_dates=True);nav=e.nav/1e6
  axes[0,j].plot(nav.index,nav,color=color,label=label,lw=1.6)
  dd=nav/np.maximum.accumulate(np.r_[1.,nav.values])[1:]-1;axes[1,j].plot(nav.index,dd*100,color=color,lw=1.1)
 axes[0,j].set_title(title);axes[0,j].legend(frameon=False,fontsize=10);axes[0,j].set_ylabel('净值（起始＝1）');axes[1,j].set_ylabel('回撤（%）')
 for i in [0,1]:axes[i,j].grid(alpha=.2)
fig.suptitle('固定公式回测：实际ETF样本有改善，跨更长周期的稳定超额尚未成立',fontsize=18)
fig.supxlabel('公式、3/7阈值及50%底仓均冻结；主模型含佣金、滑点、现金收益；指数假想组合不代表可交易ETF历史。',fontsize=10)
image=assets/'equity-and-drawdown.png'
if image.exists():raise SystemExit('拒绝覆盖已有图')
fig.savefig(image,dpi=170);plt.close(fig)
m=pd.read_csv(P/'metrics.csv').set_index('name');long=pd.read_csv(P/'index-diagnostic-metrics.csv').set_index('name');factor=pd.read_csv(P/'factor-pre_discovery.csv');ci=json.loads((P/'paired-bootstrap.json').read_text())
periods=pd.read_csv(P/'periods.csv');yearly=pd.read_csv(P/'yearly.csv')

def table(frame,cols):
 rows=['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']
 for _,row in frame.iterrows():rows.append('| '+' | '.join(str(row[c]) for c in cols)+' |')
 return '\n'.join(rows)
def metric_table(df,names):
 out=[]
 for name in names:
  x=df.loc[name];out.append({'方案':name,'年化收益':f'{x.cagr:.2%}','最大回撤':f'{x.max_drawdown:.2%}','超额现金Sharpe':f'{x.sharpe_excess_cash:.3f}','平均股票仓位':f'{x.mean_equity_weight:.1%}','年化单边换手':f'{x.turnover_annual_one_way:.2f}','最长水下交易日':int(x.longest_underwater_sessions)})
 return table(pd.DataFrame(out),list(out[0]))
text='''# 固定红利低波评分的策略与因子检验

研究日期：2026-10-24。状态：回溯研究完成，暂不升级正式策略，不提交。

## 结论

事实：2019年以来512890的固定阈值策略在扣费后提高了年化收益与Sharpe；对约73%股票仓位的静态组合也有改善。2014年以来官方全收益指数的假想组合降低了回撤，但没有超过满仓持有的累计收益，风险匹配后的优势置信区间包含零。563020的同信号实现受早期流动性显著影响。

判断：存在可继续验证的中期逆向择时信号，不能视为纯噪声；证据尚不足以宣布跨周期稳定alpha，也没有形成独立于120日乖离率的新信息。

## 先冻结再检验

按用户指定，公式固定为 `clip(4.68+0.50×100×(H30269收盘/SMA120−1),0,10)`，没有重估系数。未截断时，与负120日乖离率仿射等价。3分、7分对应偏离均线约−3.36%、+4.64%。

主策略初始50%底仓；分数≤3调到100%，≥7调回50%，中间保持最近目标。信号收盘后形成，ETF最早下一交易日开盘执行；固定本金，无外部定投现金流。次策略为每周按分数线性分配50%—100%仓位。

方案冻结见 `protocol.json`；所有33个ETF情景及4个长指数情景保留，参数邻域没有择优。第一轮较短缓存样本也保留。另有12个事后容量诊断及区块长度敏感性，均明确标记事后，不能拿最好的诊断替代主结果。

## 数据和实现

- 官方H30269价格及H20269全收益自2014年取得；交易日历剔除2014-01-01、2018-06-18两个非交易锚点。与此前东方财富1648个交易日收盘核验，最大差0.01点。
- ETF实际行情来自腾讯分段原始/复权日线，512890首次报价2019-01-18；统一等待20日ADV完备，实际账户区间2019-02-22至2026-10-23。563020区间2024-01-12至2026-10-23，不补造上市前价格。
- 本金100万元；股票ETF T+1；100份整数手；双边佣金3bp、最低5元，单边滑点5bp，无股票印花税。现金按2%年利率、自然日复利；另做0利率敏感性。
- 每次最多成交前20日平均成交量的1%，不使用未来成交量预算；停牌/缺价、锁定涨跌停不成交，未完成目标后续排队。开盘是日线近似，并非已验证的集合竞价容量；缺少逐笔盘口，冲击成本只是情景假设。
- 512890没有基金层面现金分红，底层股票分红保留在基金净值；2021-10-22暂停报价进行1:2拆分，10-25恢复后的原始持仓数量翻倍，绝不把价格减半算亏损。563020的10次现金分红按除息日计应收、实际付款日收盘入账，下一交易日才可再投资。
- 两个实际账户以独立代码从成交和公司行为重放，净值最大差低于0.000001元。复权序列仅作总收益核对及因子收益标签，实际账户不把复权价格与显式分红混用。
- 官方全收益指数不提供开盘，长历史假想组合严格延迟到下一交易日收盘交易，按相同8bp比例成本、无最小佣金，无单位整数手或流动性约束。此口径不是可交易ETF回测，不能与次日开盘ETF结果直接归因比较。

## 实际ETF结果

'''
text+=metric_table(m,['primary_hysteresis','secondary_weekly_linear','buy_hold','static_50','static_75','expost_exposure_matched'])
text+='''

expost_exposure_matched使用实际平均仓位约72.8%构建事后静态归因对照，不是事先知道的可交易基准。主策略相对买入持有的年化收益高约1.88个百分点；63日配对区块bootstrap中，年化平均主动收益95%区间约[−2.25%,4.55%]，Sharpe差区间约[0.071,0.492]。相对静态75%组合，主动收益区间约[0.86%,6.64%]。

HAC市场beta归因得到主策略beta约0.706、年化算术alpha约4.09%，两条策略假设Holm校正p约0.018；这是该历史样本中的统计证据，不是对未来收益的保证。

## 分阶段与实现稳健性

'''
pp=periods[periods.name.isin(['primary_hysteresis','buy_hold','static_75'])].copy()
for col in ['cagr','max_drawdown']:pp[col]=pp[col].map(lambda x:f'{x:.2%}')
text+=table(pp,['name','period','cagr','max_drawdown'])
text+='''

2026年7月以后公式发现区间中，主策略与买入持有基本一致，不能用这段收益证明评分的增量价值。2026年尚未结束，不将部分年度的年化结果冒充完整年度收益。

- 主策略额外延迟一交易日，年化约12.04%，仍高于买入持有10.94%；单边滑点提高至30bp（另加佣金），年化约12.46%。现金利率设0，主策略年化约12.24%。
- 100/120/140日、三组阈值的所有9组邻域结果完整保留，共同区间比较见 neighborhood-common-period.csv。它们仅是稳定性诊断，不采用其中最好的替换冻结主规则。
- 563020在100万元、1%ADV约束下，策略年化8.59%，持有9.58%。容量诊断发现2024-10-08减仓需多天排队，错过部分高价卖出。事后将本金降为10万元，策略约11.13%，持有约9.32%；取消容量约束也近似11.14%。这些结果只解释实现摩擦，不能成为挑选有利资金规模的新主结果。

## 长周期指数假想组合

'''
text+=metric_table(long,['primary_hysteresis','buy_hold','static_75','momentum_control'])
text+='''

主策略相对静态75%组合的年化平均主动收益95%区间约[−1.02%,4.14%]，Sharpe差区间约[−0.094,0.254]，均包含零。21、63、126日区块长度下结论一致。即使相比满仓回撤降低约10.9个百分点，最大回撤仍达31.6%，不能理解为低风险或不会深套。

## 时间序列因子

正方向定义为−评分，低分预期收益较高。所有特征只使用当时收盘及前119日；按1/5/20/60/120交易日检验随后总收益代理，HAC滞后h−1并对5个期限做Holm校正；另列非重叠样本和不同起始相位。没有将单指数结果称为横截面IC。

排除2026年7月以后发现区间的结果如下：

'''
ff=factor.copy()
for c in ['spearman','nonoverlap_spearman','forecast_oos_r2']:ff[c]=ff[c].map(lambda x:f'{x:.4f}')
ff['holm_p']=ff.holm_p.map(lambda x:f'{x:.5g}')
text+=table(ff,['horizon','n','spearman','holm_p','nonoverlap_n','nonoverlap_spearman','forecast_oos_r2'])
text+='''

逐年扩展预测仅使用当时已完整兑现的训练标签，至少3年训练，明确清除跨越训练截止日的未来收益标签；相对于历史均值预测报告R²。20日相关性为正且HAC显著，但时间切分预测R²约−2.03%，未胜过历史均值；60/120日预测改善，但非重叠样本更少。相关性、预测能力和可交易盈利不能混为一谈。

## 不确定性与限制

1. 公式在2026年数据上被探索发现；所有更早历史属于回溯迁移证据，不伪装真正未见的前瞻样本外。冻结日之后尚无交易数据。
2. 2014年以后是官方指数已发布区间；只使用历史指数，不以当前成分股倒推。仍缺少逐日历史数据版本，不能保证完全严格的供应商PIT版本复现。
3. 现金固定2%、盘口滑点、开盘成交及ADV容量均为透明假设，不是逐笔实盘成交证明。
4. 配对区块bootstrap是在既有策略收益上重采样，不覆盖所有未来结构变化；所有情景及失败版本保留，不能仅凭一个p值提升为正式策略。
5. ETF低于3分买入，可能在下跌趋势中加仓；长周期31.6%回撤证明该信号没有解决系统性风险。

## 可复现与验证

根目录入口 research.py / run_study.py；以本目录 inputs/ 冻结快照运行到新输出目录，不覆盖现有运行。inputs与实际执行源码的SHA-256见manifest.json。原始提供商来源和数据重建脚本见研究根目录 fetch_data.py；离线重建与归档CSV逐表一致。

本次专项14项测试通过，全仓446项测试通过（已有测试发出1条Mean of empty slice警告）；同时通过语法检查、仓库结构验证与差异空白检查。没有提交。

方法参考：AQR《Market Timing: Sin a Little》讨论样本内长期预测与实际样本外择时的差距；Bailey等《How Backtest Overfitting in Finance Leads to False Discoveries》讨论试验选择与多重检验。研究采用冻结协议、时间约束、配对区块重采样与完整实验保留，不以仓库目录检查代替科学证据。
'''
report=P/'report.md'
if report.exists():raise SystemExit('拒绝覆盖既有报告')
report.write_text(text,encoding='utf-8')
summary={'status':'research_candidate_not_validated_stable_alpha','primary_etf':m.loc['primary_hysteresis'].to_dict(),'buy_hold':m.loc['buy_hold'].to_dict(),'long_index_primary':long.loc['primary_hysteresis'].to_dict(),'long_index_buy_hold':long.loc['buy_hold'].to_dict(),'factor_primary_horizon_20':factor[factor.horizon==20].iloc[0].to_dict(),'tests':{'study':14,'repository':446,'warnings':1},'commit':False}
(P/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
# 补齐其他首次未写入的说明，不改任何旧原始文件、数值或源码。
notes={'2026-10-24__frozen-v1__run-01':'首次2020年以来缓存样本；随后补全官方历史并修正因子现金比较期限。原组合数值及源码全部保留，不作为最终主版本。','2026-10-24__implementation-audit-v1':'事后容量解释与独立现金/份额账本对账，不能作为调参或择优的主结果。','2026-10-24__inference-sensitivity-v1':'事后补充21/63/126日区块长度敏感性，所有结果保留；没有更改交易公式或规则。'}
for folder,note in notes.items():
 path=ROOT/'results'/folder/'report.md'
 if not path.exists():path.write_text('# 运行说明\n\n'+note+'\n\n最终汇总见 ../2026-10-24__frozen-v1__run-02-official/report.md。\n',encoding='utf-8')
# 研究总索引与数据来源登记在结果旁，避免修改原始manifest。
source_meta={'official_index_url':'https://www.csindex.com.cn/csindex-home/perf/index-perf','primary_etf_provider':'https://web.ifzq.gtimg.cn/appstock/app/fqkline/get','corporate_actions':'https://fundf10.eastmoney.com/fhsp_512890.html 与 fhsp_563020.html；拆分另经新浪hfq.js与原始报价交叉核实','normalized_collection_manifest':json.loads((ROOT.parents[1]/'data/dividend-low-vol-score-timing/offline-rebuild/collection-manifest.json').read_text()),'protocol_sha256':hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()}
(P/'provenance.json').write_text(json.dumps(source_meta,ensure_ascii=False,indent=2)+'\n')
print(report);print(image)
