# AI形态复核试验

在固定候选与共同买卖规则下，检验AI承担人工图形判断是否改善交易。先提供32例隐藏股票、日期和原价的历史资料，锁定接受/观察/拒绝及理由，再解封后续行情。只检验量价形态环节，没有把未经原报核验的财务数值交给AI。

## 当前结论

**本轮没有正增量。** AI接受5例，实际成交2例均亏损；机械对照成交9例、3例盈利。AI筛掉了大赢家，不能依据其图形解释承诺替代专业交易判断。样本过小，也不将0/2外推为一般性能力结论。

详见 [报告](results/ai-shape-pilot/report.md)、[参数](protocol.json)、[原始固定判断](decisions.json) 和 [配对结果](results/ai-shape-pilot/case_results.json)。本试验不形成完整策略年化，也不与旧VCP/Clenow账户的年化直接排名。

## 执行与复验

```bash
.venv/bin/python studies/jlaw-vcp-a-share/ai-review/run_review.py prepare
.venv/bin/python studies/jlaw-vcp-a-share/ai-review/run_review.py lock \
  --prepared data/quant-research/experiments/jlaw-ai-review-pilot \
  --decisions studies/jlaw-vcp-a-share/ai-review/decisions.json
.venv/bin/python studies/jlaw-vcp-a-share/ai-review/run_review.py evaluate \
  --prepared data/quant-research/experiments/jlaw-ai-review-pilot \
  --decisions studies/jlaw-vcp-a-share/ai-review/decisions.json
```

默认准备与试跑写入忽略目录。准备阶段不计算未来收益；锁定后禁止静默换题或改协议。复验须使用相同数据版本，并核对已发布题面、协议与决策摘要。已有锁定资料无需再次prepare。正式保存结果需显式指定 `--output studies/jlaw-vcp-a-share/ai-review/results/ai-shape-pilot`，同实验程序修复更新原结果。

财报原始版本、公告时刻、历史一致预期、分钟和盘口尚未纳入。纯量价试验可以使用本地数据完成；增加这些环节须先验证历史可得性和权限，不能以今天的信息补历史判断。
