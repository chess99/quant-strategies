# 全市场价值质量平台对齐

本研究验收历史证券池、公告日财务、观察日估值、历史行业、交易状态和日线撮合的完整链路。

## 固定规则

2019-01-02—2023-06-30，每月首个交易日开盘调仓，以前一交易日观察。先在历史申万一级行业内综合低 PE/PB/PS、高 ROE/ROA/毛利率/净利率和低资产负债率，每行业最多 3 只，等权持有 20 只。北交所因免费历史涨跌停质量不足而排除。初始资金与平台一致为 1,000 万元。

财务只使用当时已公告报告，累计财务流量先转换为单季度再计算利润率和回报率；没有调整因子权重。依据为[聚宽股票 API 文档](https://www.joinquant.com/help/api/getContent?name=Stock)。

## 有效结果

| 目的 | 结果 |
| --- | --- |
| [本地自主选股](results/2026-07-29__monthly-value-quality__local-preflight-v9/report.md) | 年化 19.56%，最大回撤 25.68%；54 次月度调仓通过点时及交易质量门禁。 |
| [自主选股对齐平台](results/2026-07-29__monthly-value-quality__joinquant-autonomous-v4/report.md) | 候选重合率 88.15%、持仓 88.16%、下单证券 86.97%；年化和回撤差 +2.31、-1.29 个百分点。 |
| [平台目标的本地回放](results/2026-07-29__monthly-value-quality__local-jq-target-replay-v1/report.md) | 持仓和下单重合率 99.55%、99.42%；年化 15.25%、回撤 28.35%，用于隔离撮合差异。 |

有效平台运行 `c29fcd867c0701ef9254567a93475cef` 年化 17.26%、最大回撤 26.97%，完整 54 个月日志与实际源码保存在 [平台原始结果](results/2026-07-28__monthly-value-quality__joinquant-golden-v2/report.md)。自主选股对齐和目标回放均复用该运行。

首次平台运行日志被免费接口截断，保留其实际执行材料，正式结论使用完整日志。早期预检中的资金匹配、状态与财务口径修复已收敛到当前结果，没有形成额外的投资假设。

财务保持 B 级：公开源可能回填历史修订，部分 ROE 使用总权益代理母公司权益，不能宣称严格历史版本数据库。

## 使用

`joinquant_strategy.py` 是平台自包含源码，`run_local.py` 是本地入口。默认写入忽略的数据目录，同一实验允许更新；发布时显式指定输出：

```bash
.venv/bin/python studies/joinquant-value-quality-golden-comparison/run_local.py \
  --output studies/joinquant-value-quality-golden-comparison/results/2026-07-29__monthly-value-quality__local-preflight-v9
```

`--targets-csv` 只用于给定目标的撮合验收。本地代码由 Git 管理，平台实际运行源码保留快照；修错和补数据不新增永久调试版本。
