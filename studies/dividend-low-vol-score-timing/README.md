# 红利低波评分的逆向择时研究

状态：研究完成；2026-10-26 经用户确认归档提交。保留候选，不升级正式策略。

固定公式为 `clip(4.68+0.50×100×(H30269收盘价/SMA120−1),0,10)`。全部系数、120日窗口、3/7阈值与50%底仓在主回测前冻结，没有择优替换。这里检验一个指数的时间序列逆向择时，不冒充横截面选股因子。

[完整研究报告](results/2026-10-24__frozen-v1__run-02-official/report.md)包含2019年以来真实ETF账户、2014年以来官方全收益指数假想组合、时间序列因子检验、时间切分、成本/延迟/参数邻域、配对区块bootstrap、容量约束及全部限制。

主要事实：512890主策略年化12.81%，持有10.94%；但2014年以来指数假想组合主策略11.58%，持有12.36%，长周期风险匹配优势区间包含零。563020早期低流动性导致百万元账户减仓排队，不能忽略实现摩擦。结论为有中期逆向择时线索，尚未证明跨周期稳定alpha。

## 运行与证据

- `protocol.json` 为冻结协议；`execution-notes.json` 记录更早数据取得及因子现金期限修正。
- `research.py` 为信号、账户和统计模块，`run_study.py` 为全部冻结情景。
- `fetch_data.py` 支持公开数据下载及离线重建；复现已归档结果无需重新联网，以结果目录的 `inputs/` 为准。
- `implementation_audit.py`、`robust_inference.py` 是明确标记事后的实现和推断敏感性，不用于挑选新的主规则。
- 第一轮缓存短样本、官方长样本版本、容量对账、区块敏感性分别保留在不同结果目录；原始结果与执行源码未覆盖。
- 本次专项14项、全仓446项测试通过；仓库结构和语法检查通过。

```sh
.venv/bin/python -m pytest studies/dividend-low-vol-score-timing/tests -q
.venv/bin/python studies/dividend-low-vol-score-timing/run_study.py --data studies/dividend-low-vol-score-timing/results/2026-10-24__frozen-v1__run-02-official/inputs --output <新的结果目录>
```

公式由2026年资料探索得到，所以更早历史仍属于回溯迁移证据。没有公式冻结日之后的真正前瞻样本外；没有创建未来监控任务。
