# 全市场小市值平台对齐

本研究验收本地日线撮合和点时选股，不用于证明小市值因子的未来收益。

## 固定规则

2019-01-02—2023-06-30，每月首个交易日开盘调仓，以前一交易日观察。使用当时有效的历史 A 股，剔除北交所、上市不足 375 天、ST、停牌和缺少总市值的证券，按观察日总市值升序取 10 只等权。初始资金与平台一致为 1,000 万元。

本地采用 B 级估值、A/B 级交易状态和 Qlib 日线。免费源可靠历史涨跌停截至 2023-06-30，后续 C 级推导状态不进入本次正式撮合。

## 有效结果

| 目的 | 结果 |
| --- | --- |
| [本地自主选股](results/2026-07-29__monthly-small-cap__local-preflight-v12/report.md) | 年化 12.51%，最大回撤 47.56%；54 次月度调仓均取得完整目标。 |
| [自主选股对齐平台](results/2026-07-29__monthly-small-cap__joinquant-autonomous-v4/report.md) | 候选重合率 100.00%、持仓 98.70%、下单证券 98.59%；年化与回撤分别相差 +0.45、-0.46 个百分点。 |
| [平台目标的本地回放](results/2026-07-29__monthly-small-cap__local-jq-target-replay-v2/report.md) | 年化 13.03%，最大回撤 47.34%；用于隔离选股与撮合，不替代自主选股验收。 |

平台实际运行 `fd4f04ed4711b333961fec6244c16e84` 的源码、54 个月日志与统计保存在 [平台原始结果](results/2026-07-28__monthly-small-cap__joinquant-golden-v2/report.md)。对齐与目标回放复用该运行，没有新增平台运行。

首次平台运行因科创板保护限价缺失产生真实拒单，保留其实际源码和日志作为外部执行证据；正式结论使用修正后的运行。估值日历、状态有效期、历史风险简称和下单顺序已按当前实现处理。旧的低资金预检只用于平台资金匹配前的工程验收，没有独立资金敏感性结论。

## 使用

`joinquant_strategy.py` 为平台自包含源码，`run_local.py` 为本地入口。默认结果写入忽略的数据目录，同一实验可重跑更新。需要发布结果时显式指定输出：

```bash
.venv/bin/python studies/joinquant-small-cap-golden-comparison/run_local.py \
  --output studies/joinquant-small-cap-golden-comparison/results/2026-07-29__monthly-small-cap__local-preflight-v12
```

`--targets-csv` 可用于独立的给定目标撮合验收。参数或投资问题改变时使用不同实验名；程序、输入修复不再建立多份版本归档。本地源码由 Git 管理，平台实际运行源码单独保留。
