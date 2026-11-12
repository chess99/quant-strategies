# 沪深300中期反转策略复现

本研究用于验收统一数据入口和日线撮合器。原策略来自聚宽帖子
[30350](https://www.joinquant.com/post/30350)，实际启用的是沪深300成分内中期跌幅最低
25 只的反转分支，而不是源码中被注释掉的动量分支。

本地实现保留原策略异常的“6 个交易日计一周、30 周调仓”计数逻辑，并使用历史指数
成分、上一交易日信号、下一交易日开盘成交。结果差异应结合归档报告中的数据源和
`5d` 聚合近似限制解释。

运行：

运行前激活[研究环境](../../docs/local-research/environment.md)。

```bash
python \
  studies/joinquant-csi300-reversal-replication/run_backtest.py
```

默认结果写入忽略的 `data/quant-research/experiments/csi300-reversal-original-reversal/`。发布有效结果时可通过 `--output` 指定目录；同一实验修错重跑可更新原结果，投资假设或参数变化时另设实验。
