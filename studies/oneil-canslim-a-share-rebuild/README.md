# 欧奈尔思想启发的 A 股策略重建

本研究从选股 Alpha 开始重新验证 CANSLIM，而不是继续给失败的
`formal-candidate` 叠加条件。研究对象是跨行业的 A 股成长领导者；半导体、存储、新能源
和医药都只能作为事后诊断样本，禁止据此设定专属阈值。

## 研究纪律

- 运行前先在 `experiment-registry.jsonl` 登记假设、唯一差异、参数、区间和判据；
- 最多 30 个独立假设、原则上不超过 200 次回测；失败实验同样归档；
- 2024—2025 已被查看，只作污染诊断，不参与模型选择；
- 先比较直接买入的纯成长、纯动量和成长+动量，再研究突破、持仓和市场层；
- 历史行业不可用时拒绝行业强度实验，不以 2026 年行业快照回填；
- 最终候选必须通过滚动样本外、双倍成本、参数邻域、剔除前五股票和行业剔除等门槛。

## 最终结论

30 个独立假设预算已经用满。当前**没有通过全部强制门槛的正式策略**。唯一保留的
研究候选是 h18 `quality-growth-momentum`：全 A 月频横截面中，季度利润/营收增长、
12-1 价格领导力、最近完整年度 ROE 各占三分之一，选 30 只，95% 仓位，月度直接买入。

h18 在 2010—2021 累计 436.79%、年化 15.62%、最大回撤 51.99%、Sharpe 0.688；
同期中证 500 累计 63.16%、最大回撤 65.20%。双倍成本、延迟成交、参数邻域、剔除
前五股票和剔除最大贡献行业均保持正向；2026 年截至 7 月 23 日前瞻超额 32.87%。
但 30 次独立假设折扣后的 Deflated Sharpe 概率只有 59.34%，且历史财务修订版本、
历史 ST 与完整前瞻周期仍不足，故不得晋升为“合格策略”。

实验登记包含 9 个既有假设与 h10—h30，共 30 个独立研究假设、51 组登记参数和
54 次策略/事件执行；统计审计未额外改变参数。预算用尽后没有增加第 31 个假设。

所有突破入场、放量确认、结构化基底、8% 止损、50 日线退出、赢家延持和市场风险层
均未通过跨阶段消融，正式候选不包含这些规则。完整判决见
[`final-report.md`](final-report.md)。

研究边界和已知数据质量见 [`data-audit.md`](data-audit.md)，资料审计见
[`source-audit.md`](source-audit.md)，实验预算见
[`experiment-registry.jsonl`](experiment-registry.jsonl)。

## 复核与复算

`results/` 保留报告、结果清单、历史运行源码及净值、订单、成交、比较统计等复核证据。
v3 [选股表](results/2026-07-27__selection-alpha__quality-acceleration-v3/raw/selections.csv)
和 v4 [选股表](results/2026-07-27__selection-alpha__quality-backward-confirmation-v4/raw/selections.csv)
是入场、持仓、市场、压力验收及行业采集脚本的冻结输入。
[入场事件表](results/2026-07-27__entry-event-study__h18-v2/raw/events.csv)
供压力验收使用，[行业匹配明细](results/2026-07-27__acceptance-stress__h18-v1/raw/selections-with-industry.csv)
记录了当时使用的点时行业归属。

从仓库根目录运行本目录下的 `run_*.py`。默认输出到
`data/quant-research/experiments/`，也可用 `--result-dir` 指向其他本地目录。
本地输出保留逐日持仓以及选股中间表。将输出显式写入仓库的 `studies/` 时，
现行脚本省略可从本地复算生成的逐日持仓和重复选股表，重跑 v3 或 v4 归档时会更新其下游选股表。
复核历史选股模型时，以对应结果清单中的模型、期间和成本为准。
全 A 财务缓存由 [财务下载器](../../tools/download_oneil_financials.py) 生成。
若缺少原始财务缓存，可运行以下命令重建对应字段。

```sh
python tools/download_oneil_financials.py --universe all-a --skip-industry \
  --start-date 2010-01-01 --end-date 2025-12-31 --output-dir data/oneil-all-a
```

压力验收的本地行业历史由 [巨潮行业下载器](download_cninfo_industry.py) 生成。
重新下载的数据可能包含后来修订，逐行复现历史 CSV 需要当时的数据快照。
