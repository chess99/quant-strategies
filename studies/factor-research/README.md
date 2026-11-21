# 历史中证800的16因子与20因子实验

首批16因子和增补4个财务因子的比较均已结束。新20因子的简单组合年化5.68%，学习组合2.84%，同期三资产参照7.55%。两种组合都没有进入资金配置。新线索由[个人量化研究队列](../personal-active-quant/discovery/queue.md)接续。

## 实验结果

| 实验 | 范围与结论 | 证据 |
| --- | --- | --- |
| 交易活跃度训练开发 | 四个因子、2018—2020历史800、36个有效市场截面。低换手有排序信息但分组均值不单调；两个稳定性因子2018方向反转。保留待组合检验，无策略采用、年化或容量结论 | [报告](results/2026-11-16__activity-development__inner-training/report.md)、[清单](results/2026-11-16__activity-development__inner-training/manifest.json) |
| 首批16训练矩阵 | 完成IC、毛分组收益相关、风格分层与X-only尾组目标变化；共同样本raw20没有强单因子依据，矩阵BY最小q=1。重复收益、规模差异和信号变化速度均影响组合判断 | [报告](results/2026-11-16__initial16-training__historical800/report.md)、[清单](results/2026-11-16__initial16-training__historical800/manifest.json) |
| 首批16组合验证 | 去重保留12代表、六经济族；2021—2022验证中simple IC−0.044，Ridge约+0.029、浅树约+0.026，后两者区间跨零且最高组均值弱。当前不分配资金 | [报告](results/2026-11-16__initial16-combinations__inner-validation/report.md)、[清单](results/2026-11-16__initial16-combinations__inner-validation/manifest.json) |
| 首批16冻结纯多头账户 | 2023—2026-10-23，38账户及成本/消融/10万—3000万元独立容量均过账；简单年化4.18%、夏普0.384，学习5.59%、0.443，学习50bp滑点降至2.80%。当前两规格均不配置资金 | [报告](results/2026-11-16__initial16-longonly__outer-account/report.md)、[资金判断](results/2026-11-16__initial16-longonly__outer-account/decision.md) |
| Amihud严格执行矩阵 | 原50规格全部完成；低触板15bp六相位年化14.07%—19.85%，30bp中位14.33%，50bp中位9.61%、最差回撤60.68%。20万元独立账户为正面证据，全额不采用；20%资金用途见下一项 | [执行与容量报告](../amihud-liquidity-premium/results/2026-11-16__strict-execution-matrix/report.md)、[卫星资本设计](../amihud-liquidity-premium/satellite-capital-design.md) |
| 固定20%卫星资本 | 完整42项已归档及独立复算；主30bp年化7.56%、回撤19.88%、Sharpe0.765，纯核心同期5.20%、18.51%、0.607。9门全过，研究资金建议固定20%预算；保留高早期现金、旧价及成本/区间反证，未部署 | [报告](../amihud-liquidity-premium/results/2026-11-18__satellite20-capital__full42/report.md)、[资金判断](../amihud-liquidity-premium/results/2026-11-18__satellite20-capital__full42/decision.md) |
| 四个经济因子前缀开发 | 固定568家深市、2018—2020、20日标签，20项诊断已完成；GP/A原始共同样本IC为0.05072，控制旧16后降至0.00859，四项条件IC区间均跨零。不能外推全A或据此配置资金 | [报告](results/2026-11-16__economic-four-prefix__training-development/report.md)、[同样本组合方案](economic-combination-plan.json) |
| 新增20同样本净组合 | 完整60项因子账本及53个新账户完成；学习年化2.84%/回撤24.78%/Sharpe0.266，简单5.68%/15.06%/0.477，同期三资产7.55%/10.66%/0.925。两规格均不配置资金，保留简单版和现金流信息的正面增量 | [资金判断](results/2026-11-19__economic20-longonly__matched16-vs20/decision.md)、[完整账户](results/2026-11-19__economic20-longonly__matched16-vs20/report.md)、[综合验收](results/2026-11-19__economic20-longonly__matched16-vs20/assessment.json) |

## 复验范围

[因子目录](catalog.json)记录73个定义和16个经济家族。[评估规则](evaluation-contract.json)给出标签成熟日、共同样本和训练窗口。[账户入口](economic-account-entry.md)说明怎样复算原16与增补20的配对比较、净交易成本及容量。

财务扩展取到4,109项合格响应，另有227项截断、一项连接失败、559项未经尝试。缺口集中在科创证券及一只CDR。共同20因子池有51,590个可用观测，2023年起每期500—533只，仅在这个可得样本内比较。覆盖统计与原始版本限制见[输入审查](inputs/economic-terminal-source-review.json)，字段、频率与来源见[数据准备度](data-readiness.md)及[四项财务经济因子的输入合同](economic-inputs.md)。

## 方法与公开实现依据

- [Qlib工作流](https://github.com/microsoft/qlib/blob/main/docs/component/workflow.rst)：公开实现分离数据、训练推断、信号评价和回测；这不是所有机构都采用同一模型的证据。
- [Alphalens IC实现](https://github.com/quantopian/alphalens/blob/master/alphalens/performance.py)：横截面Spearman IC、分组与收益诊断是工具，不替代账户和交易验收。
- [Open Source Asset Pricing](https://www.openassetpricing.com/code/)与[Alpha101原论文](https://arxiv.org/abs/1601.00991)：公开定义与代码是候选来源；美股历史、长短腿和短持有期不能自动移植成A股实盘证据。
- [Testing Strategies Based on Multiple Signals](https://mysimon.rochester.edu/novy-marx/research/MSES.pdf)：符号与信号组合选择也会产生严重过拟合，需要把整个选择过程纳入隔离。
- [A Backtesting Protocol in the Era of Machine Learning](https://people.duke.edu/~charvey/Research/Published_Papers/SSRN-id3275654.pdf)：研究协议、变换、成本与已见历史的处理。
- [AQR Trading Costs](https://www.aqr.com/insights/research/working-paper/trading-costs)：真实实施成本随交易与股票特征变化；境外机构的估计值不直接移作本地成本参数。
- [Finding Anomalies in China，2024年8月稿](https://eng.pbcsf.tsinghua.edu.cn/dfiles/wp6.pdf)：中国多信号组合的研究线索，不将其多空收益当成个人账户成绩。
