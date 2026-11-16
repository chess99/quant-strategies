# Amihud 独立研究

## 研究范围

策略事实源位于 `strategies/joinquant/amihud-liquidity-premium/`。这里保存统一实验协议、
外部参考证据、信号层分析入口和不可变实验结果。所有版本沿用同一数据、资金与执行假设
做逐层比较，失败结果同样保留。

初始协议为 `protocol.json`。2021 年至 2026 年 9 月已经参与外部研究与本次阅读，
视为开发资料。真正新增的前瞻证据须绑定冻结源码；后续修改投资规则另记版本。

## 实验记录

| 日期 | 证据 | 结果 |
| --- | --- | --- |
| 2026-10-23 | 合约测试、合成实验、外部参考指标复算 | [离线检查](results/2026-10-23__offline-contracts-v1/report.md) |
| 2026-10-24 | 本机真实行情、完整账户、94情景 | [研究报告](results/2026-10-24__local-market-v1/report.md) |
| 2026-10-24 | 同聚宽区间、7万元起始资金、5版本 | [对照报告](results/2026-10-24__reference-window-v1/report.md) |
| 2026-11-16 | 新原价权益账户、四个phase0参考 | [严格账户](results/2026-11-16__strict-phase0-account/report.md) |
| 2026-11-16 | 完整五个规模/成交额匹配独立账户 | [匹配控制与旧价风险](results/2026-11-16__strict-matched-controls/report.md) |
| 2026-11-16 | 两版×六相位×三档费用，主36全部合格 | [注册执行矩阵](results/2026-11-16__strict-execution-matrix/report.md) |
| 2026-11-16 | 600785三实权账户×四会计场景 | [股份信用敏感性](results/2026-11-16__compensation-accounting-sensitivity/report.md) |

首轮本机研究使用2015-01-05—2026-10-23，统一100万元、10只、30交易日刷新和15bp滑点。
基础版日历年化19.73%、最大回撤40.15%；低触板18.34%、34.15%。动量和后续增强链没有
一致改进。匹配对照、六种调仓起点、费用、资金、持仓数、持有期、红利税和终止结算共94情景
全部保留。相对匹配对照的收益差区间仍跨零，所有版本保持research。

严格账户主36使用有据支付/可卖日、滞后成交量预算、原每日补位及卖出失败停买规则。
每边15bp时，基础版六相位年化11.23%—19.51%、Sharpe0.546—0.950；低触板14.07%—19.85%、0.643—1.045。
每边50bp时，基础版年化0.64%—12.46%、最差回撤70.60%；低触板3.25%—12.02%、最差回撤60.68%。
调仓起点和费用显著影响路径，默认phase0不能代表稳健性。六个执行压力账户已进入下一阶段，资金容量尚未运行；不按通过子集推算结果。

600785非稀释股份补偿按到账日确认，登记日仅留资格；三档费用实际登记6400/6000/5600股，主场景到账8/8/7股。
四会计场景在到账前的10张账户表全部精确一致，后续差异来自碎股、预留税与整数股现金路径；未提前入账，也不称收益上下界。

## 本机真实行情账户实验

[数据准备与验收](../../docs/local-research/local-data.md)后执行：

```bash
python tools/prepare_local_research.py --offline
python studies/amihud-liquidity-premium/local_backtest.py \
  --scenario all --workers 2 \
  --output data/quant-research/experiments/amihud/replay-new-run
```

`--scenario primary` 仅运行主比较。政策与实验矩阵由 `protocol-local-market-v1.json`
约束，复用本策略族源码和自有账户撮合器；回放工作进程禁止IP网络连接。
结果包含完整净值、交易费用、现金、公司行动与事件诊断，五个主版本额外保存订单、成交和
每日持仓。`archive_local_results.py` 可在核对冻结输入后新增不可变归档，禁止复用既有结果目录。

全部区间属于回溯研究。本地采用申万历史行业，日线开盘成交仅为执行代理；平台校准、
真实到账日和冻结后前瞻样本继续单独验证。

2026-11-15[后续审查](../personal-active-quant/follow-up/2026-11-15-literature-screening.md)确认旧引擎现金及股份在行动日直接可用、开盘容量采用当日整日成交量，尚未满足新账户的支付日、可卖日和滞后容量合同。19.73%/18.34%保持旧口径线索，不作为已完成新合同审计的可投资结果；本次只修正证据说明，未改信号或重算收益。

## 复现离线验收

在仓库根目录、已激活研究环境时运行，每次指定新的结果目录：

```bash
python studies/amihud-liquidity-premium/research.py \
  --output data/quant-research/experiments/amihud/offline-check-001
```

输入资产保存于 `references/alpha-forge/`，保留来源提交、路径和 SHA-256；原始中文 CSV
使用 GB18030。外部 S5 与量 CV 的参考曲线只用于指标核对和相关性诊断。

## 历史特征面板实验

```bash
python studies/amihud-liquidity-premium/research.py \
  --panel data/quant-research/amihud/features.parquet \
  --calendar data/qlib/cn_data/calendars/day.txt \
  --as-of 2026-10-23 \
  --output data/quant-research/experiments/amihud/panel-001
```

面板按交易日提供完整日截面，不能只提供月末或当前幸存股票。证券代码与策略使用同一格式。
必需列：

| 列 | 含义 |
| --- | --- |
| `observation_date` | 收盘观察日 |
| `feature_available_on` | 全部特征实际可获知时间，最晚为观察日15:00 |
| `cap_observation_date` | 市值观察日，必须是日历中的前一交易日 |
| `code`、`eligible`、`tradable` | 证券代码与历史准入状态；两个状态列须为无缺失布尔值 |
| `cap_lag`、`amihud`、`turn_cv` | 滞后流通市值、20日Amihud与换手CV |
| `limit_freq`、`ovm`、`irm` | 20日触板频率、5日复权隔夜动量、21日行业残差动量 |
| `industry`、`close`、`amount_med20` | 历史行业、原始收盘价、20日成交额中位数 |
| `forward_open_return_30` | 观察日后首个交易日开盘至第31个交易日开盘的含公司行为总收益 |
| `label_end_date` | 上述固定终点；评价日尚未覆盖时整个截面不参与评价 |

交易日历须包含观察日前一个交易日及标签终点。无法提供已成熟标签的证券须修补数据契约，
不能按缺失标签删除，以免移除退市或极端样本。特征时间戳是输入契约，仍需另行审计原始数据
的公告日、历史行业与供应商版本。

固定从首个观察日开始每30个交易日取一次截面。匹配对照在相同规模带内，对每个目标按
市值和成交额分位的邻近20只候选，以固定哈希种子0–19各抽一只；同一组内不重复，且不读取
未来收益。目标和对照使用同一权重，闲置现金收益按0处理。

输出是**信号袖套持有期收益**与匹配对照的差异，未模拟费用、整手成交、补位、受阻卖出或
公司行为现金账，不能换算成账户年化。真实账户回测和平台校准对应协议 E04–E05。

## 证据分级

实现检查通过说明规则可表达且主要约束有测试覆盖；历史候选与模拟盘候选分别按协议的
独立证据要求评议。年化、回撤、Sharpe、换手和水下期均需来自完整账户路径，外部报告的
通过标签不参与本项目晋级。
