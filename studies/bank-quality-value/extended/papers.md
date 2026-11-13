# 银行选股与择时：论文依据及可检验假设

资料核读日期：2026-11-13。本文记录原作者、期刊或机构公开来源的研究结论，并区分原论文证据与本地规则推导。海外银行、跨资产或多空组合的收益不能直接作为A股银行多头策略的预期收益。

## 优先检验的机制

|机制|最简可检验规则|关键对照|证据边界|
|---|---|---|---|
|盈利改善的信息扩散|按已公告盈利增长或ROE改善排序，并要求不良率不恶化、资本缓冲未下降|静态质量、仅盈利改善、仅信用改善|银行论文支持基本面变化可能有用，具体代理及方向仍需本地检验|
|近期回撤后的基本面修复|从盈利改善银行中选择过去一个月相对银行池跌幅较大者，按月复核|单独短期反转、单独盈利改善|Cooper等的银行双排序提供动机；不能把它改写成无条件越跌越买|
|盈利调整后的相对估值|比较PB与持续ROE、信用风险所能解释的水平，控制极端和缺失值|低PB、ROE/PB、上一轮股息＋价值|估值关系不保证价格在固定期限内收敛|
|价值与中期动量互补|固定价值分与12减1月动量各50%，按月复核，保留换仓缓冲|单独价值、单独动量、相同换手的随机对照|属于通用因子迁移，不能预设银行内成立|
|行业或持仓的趋势风险控制|月末检查10个月均线或12个月总收益，次日开盘调仓，退出后持现金|同规则施加于银行ETF及红利低波ETF|主要检验回撤和水下期；降低仓位本身不构成alpha|

信用改善代理可采用不良率同比变化、CET1同比变化；这与贷款损失准备/贷款、账面权益/资产并非同一指标。现有数据不含完整贷款批次回收和普通股权益桥，因此相关实验应使用代理名称。

## 银行专属证据

### 1. Cooper、Jackson III、Patterson（2003）：银行基本面的变化

《Evidence of predictability in the cross-section of bank stock returns》，Journal of Banking & Finance 27，817—850。[作者公开全文](https://home.business.utah.edu/finmc/JBF_vol27_pgs817850.pdf)，重点第1—2、19—27页。

美国银行样本为1986—1999年。盈利、非息收入占比、账面权益/资产等变化有预测信息；多变量中盈利变化与权益/资产变化较强，规模与账面市值比并非主要解释变量。价格与基本面双排序中，近期输家叠加盈利改善值得注意。滚动五年训练、逐年检验1991—1999年的模拟支持可预测性，同时显示明显样本内外退化和交易成本敏感性。

可迁移的是“变化与价格反应结合”的机制，不能直接照搬其收益，也不能把拨备覆盖率或CET1声称为原论文的准备金/贷款、权益/资产变量。

### 2. Damodaran：金融企业的PB需要盈利、增长和风险解释

《Valuing Financial Service Firms》，作者公开估值章节，PDF未在页首标注版本年份。[原文](https://people.stern.nyu.edu/adamodar/pdfiles/papers/finfirm.pdf)，重点第31—40页；[作者书目入口](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/Inv2ed.htm)。

银行估值应围绕权益而非工业企业EV/EBITDA。PB的主要伴随变量是ROE，同时受增长、派息和权益成本影响。拨备过低会暂时抬高利润和ROE；不同风险、经营结构与监管环境可以形成合理的持续估值差异。

本地可比较PB与持续盈利和信用约束的关系，或检验相对估值残差。该章节提供估值框架，未证明“低于预测PB即有交易alpha”；高ROE/PB也不能替代对利润可持续性的判断。

### 3. Demirgüç-Kunt、Detragiache、Merrouche（2010工作论文；2013期刊版）：资本的作用随危机变化

《Bank Capital: Lessons from the Financial Crisis》，IMF WP/10/286；Journal of Money, Credit and Banking 45，1147—1164。[IMF原始研究及全文入口](https://www.imf.org/en/publications/wp/issues/2016/12/31/bank-capital-lessons-from-the-financial-crisis-24494)，[期刊DOI](https://doi.org/10.1111/jmcb.12047)。

多国银行样本中，危机前资本差异对股价收益影响较小；危机期间较强资本与较好股价表现相关，部分高质量资本指标更有信息。杠杆资本指标与风险加权指标的作用并不相同。

CET1适合作为风险约束和信用改善代理，不应预设“资本越高，常态期收益越高”。本地应同时报告过滤造成的现金比例与持股集中度，避免将降低风险敞口解释为选股能力。

### 4. An、Na（2014）：亚洲银行的估值关系具有状态依赖

《The Determinants of Future Bank Stock Returns in Eight Asian Countries》，East Asian Economic Review 18(3)，253—276。[期刊开放全文](https://www.eaerweb.org/selectArticleInfo.do?ano=JE0001_2014_v18n3_253)。

研究176家银行、2000—2010年，包含中国；规模和BM字段主要覆盖2005—2010年。常态期规模、BM、汇率风险和盈利指标有解释力，危机期变量的重要性改变。部分低盈利银行的较高预期收益对应风险补偿，不能解释为经营质量更好。

这支持对估值与质量分别做消融、分阶段评价，并限制对“小银行溢价”的泛化。论文主要检验未来一年收益的统计关系，不是已经验证的A股日频交易系统。

### 5. Bessler、Drobetz、Erdmann、Zimmermann（2008）：欧洲与美国的因子方向存在差异

《Predictability in the cross-section of European bank stock returns》，2008年6月工作论文。[作者会议原稿](https://www.efmaefm.org/0EFMSYMPOSIUM/2009-Nantes/paper/Drobetz.pdf)，重点摘要及引言。

样本为235家欧洲银行、1991—2005年。贷款/资产、非息收入/收入、表外项目/资产等与后续收益相关，部分杠杆和非息收入方向与美国研究不同。原稿明确讨论跨市场结论差异。

这是一项面板解释研究，不能把显著关系直接改成可盈利的交易规则。对本地研究的主要启示是保留方向相反的假设与负结果，不用海外论文替A股结果背书。

## 通用选股与择时方法

### 6. Asness、Moskowitz、Pedersen（2013）：价值与动量的互补

《Value and Momentum Everywhere》，Journal of Finance 68(3)，929—985。[作者机构研究页](https://www.aqr.com/Insights/Research/Journal-Article/Value-and-Momentum-Everywhere)，[期刊DOI](https://doi.org/10.1111/jofi.12021)。

价值和动量在多种市场及资产类别中存在共同结构，二者在同一市场内及跨市场往往负相关，组合能够改善分散。论文研究对象广泛，并非只买A股银行的策略。

本地适合预先固定价值与中期动量的合成权重，分别与两项单因子对照。只有扣费后、后段历史及滚动检验仍有增量，才支持银行内采用；不能从组合较平滑直接推断银行专属alpha。

### 7. Moskowitz、Ooi、Pedersen（2012）：自身过去收益与横截面排名不同

《Time Series Momentum》，Journal of Financial Economics 104(2)，228—250。[作者机构研究页](https://www.aqr.com/Insights/Research/Journal-Article/Time-Series-Momentum)，[原论文因子数据](https://www.aqr.com/Insights/Datasets/Time-Series-Momentum-Original-Paper-Data)。

论文对58个期货及远期合约研究自身过去收益的预测性，过去12个月收益是核心信号；趋势延续后在更长期限可部分反转。其多空、跨资产和风险缩放与A股银行多头/现金账户差异很大。

本地可用银行行业或股票自身12个月总收益的正负决定持有/现金，并与横截面12减1月动量严格区分。相同择时必须施加到银行ETF和红利低波ETF，才能评估选股与择时各自的增量。

### 8. Faber（2007；2017作者回顾）：低频均线择时的透明基准

《A Quantitative Approach to Tactical Asset Allocation》及作者十年后回顾。[作者白皮书入口](https://mebfaber.com/white-papers/)，[2017年作者回顾及规则说明](https://mebfaber.com/2017/12/13/episode-86-quantitative-approach-tactical-asset-allocation/)。

作者明确说明月末价格高于10个月简单均线时持有，低于时退出到现金，月内忽略波动。该方法追求简单的风险控制，不要求提前预测经济拐点。作者原说明采用信号日收盘成交，本地必须延迟至下一交易日执行。

本地应保留8/10/12个月等有限邻域，检验稳定性而非选出历史最优窗口。现金收益、交易税费、反复穿越与踏空反弹都需报告。

### 9. Ehresmann、Morelli、Wang（2025）：银行风险暴露的归因参考

《Modeling Bank Stock Returns: A Factor-Based Approach》，Federal Reserve FEDS Notes，2025-06-06。[机构原始研究](https://www.federalreserve.gov/econres/notes/feds-notes/modeling-bank-stock-returns-a-factor-based-approach-20250606.html)。

用市场、规模、价值、期限及信用因素解释美国银行指数收益；期限风险作用随证券持仓和资产负债结构不同而变化。它是解释和监测框架，未提供可直接交易的银行择时收益证据。

本地报告至少应区分银行行业行情、价值暴露与选股增量。若没有冻结、无修订的利率和信用利差历史，不能临时用今天观察到的宏观拐点倒推过去的买卖时点。

## 验证标准

1. 先限定经济机制和少量参数，再运行所有候选。保留单因子、组合、无择时及ETF同择时对照，防止新增规则只是在降低股票仓位。
2. 所有价格信号使用截至观察日可见的总收益口径；除息、送转、配股和分红税分别处理。历史财务按公告日，不按报告期末提前使用。
3. 时间切分、滚动训练和逐年重选只允许使用过去数据。2022年以来历史已在此前研究中观察过，不能重新命名为完全未触碰的样本外；此类检验应称滚动历史验证，真正前瞻证据来自规则固定后的新增市场数据。
4. 同时报年化收益、回撤、最长水下、滚动三年最差收益、换手、平均仓位与贡献年份。统计推断考虑时间相关与多重尝试，不能只展示全样本最好组合。
5. 如改进只能胜银行ETF、无法胜红利低波，仍可形成针对银行配置需求的工具；若投资目标是一般权益回报，则需说明额外集中度、维护和择时成本是否值得。
