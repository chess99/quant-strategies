# J Law 战绩与 A 股趋势策略研究

J Law 在 2024、2025 年百万美元以上股票组的冠军及收益有赛事主办方确认，两年复利约 1499%。公开资料不足以独立核验完整风险、胜率及收益来自何种交易方法；原始来源和视频规则见 [sources.md](sources.md)。

本研究包含两个账户实验及一个AI形态筛选诊断，各自使用固定规则和比较对象，不将程序修错和数据修复算作新实验。

| 实验 | 核心问题 | 结果 |
| --- | --- | --- |
| [VCP 量价收缩代理](results/vcp-proxy/report.md) | 强势股突破加入量价收缩条件，是否改善 A 股账户表现？ | 年化 2.16%、最大回撤 43.18%；优于同规则普通突破，但绝对表现偏弱。 |
| [Clenow 社区趋势系统](related/results/clenow-community/report.md) | 完整回归动量、ATR 定仓和均线规则在历史沪深300主板交集上的表现如何？ | 年化 4.62%、最大回撤 47.62%；2023—2026 段累计 -9.10%，尚不足以支持实盘采用。 |
| [AI匿名图形复核](ai-review/results/ai-shape-pilot/report.md) | 相同首次回踩候选和买卖规则下，AI筛选是否有增量？ | 32例中AI放行5例、实际2笔均亏；机械对照9笔、3笔盈利。本轮未改善，不作完整策略年化。 |

VCP 实验仅是等长窗口的突破代理，未实现视频中的财务催化、多重支撑回踩和动态风险。视频分别声称普通突破约两成胜率、回踩方法四至五成；代理的 24.54% 胜率不能用来核验回踩方法。

旧代理的胜率是148笔扣费后净盈利/603笔闭合交易；“选中后曾上涨”另作诊断。按时间最早的交易例子及浮盈后转亏情况见 [实际交易诊断](results/vcp-proxy/report.md#胜率与实际交易例子)。新AI试验先隐藏身份与后续走势、记录并锁定判断，再解封评价；未提供未经原报核验的财务增长数值，因此仍只覆盖人的图形判断环节。

另尝试了 52 周高论文及六个月动量对照，但公司行动输入尚不完整，未形成可信的收益结论。没有将不合格净值作为策略效果发表。已有 CAN SLIM/VCP 研究及候选来源见 [相关研究索引](related/source-review.md)。

## 复现

数据准备见 [本地研究数据](../../docs/local-research/local-data.md)。行情截至 2026-10-23，包含历史结束证券并规范换码身份；所有结果为历史诊断，缺少今天规则下的前瞻样本。两个实验的资金和股票池不同，不作严格收益排名。

```bash
.venv/bin/python studies/jlaw-vcp-a-share/run_study.py \
  --output studies/jlaw-vcp-a-share/results/vcp-proxy
.venv/bin/python studies/jlaw-vcp-a-share/related/run_related.py \
  --output studies/jlaw-vcp-a-share/related/results/clenow-community
```

同一实验可在原目录重跑更新结果。代码由 Git 管理；各结果目录保留参数与数据摘要、指标、报告和必要原始账本。有效负结果保留，调试错误与错误输入不另建永久版本。
