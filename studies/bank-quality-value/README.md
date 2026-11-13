# 银行盈利质量、估值与红利验证

## 配置取舍

**省心红利配置选择分散红利低波ETF直接持有；银行信用选股用于银行行业增强，逆向择时不作为默认操作。**

[聚宽同平台对照](results/2026-11-13__platform-comparison__bank-versus-dividend/report.md)已完成：同日期、100万元、同佣金滑点，银行年化12.86%、回撤18.95%，512890持有11.65%、16.33%。银行年化多1.21个百分点，最长水下期长170天；ETF仅一次买入，银行有465个交易日执行并需维护信用年报。一般红利配置采用ETF，银行参数研究在此收敛。

## 研究范围

检验历史银行池内，公开年报盈利持续性与股息、估值筛选是否优于银行等权配置，以及收益是否主要来自少数阶段或小银行暴露。

本轮通过独立公开源补齐不良率、拨备覆盖率与核心一级资本历史，并与年报盈利代理分别检验。高ROE与较好披露指标均不等于贷款回收可靠，研究不验证当前AI估值或终值预测的准确率。

投资规则见 `protocol.json`。主比较为银行等权、盈利代理筛选后等权、筛选后价值轮动、单独高股息、单独低PB及动态小银行子池。使用历史行业与原始价格，账户处理现金分红、送转和交易成本；PB按可见BPS重建，财务字段采用完整财报保守可见时点。

状态：初轮已修正，选股与择时扩展以及信用数据、归因、剔除、滚动和容量验收均已完成；本轮收敛，不新增独立银行实盘基线。

## 信用红利验收结论

[完整验收报告](results/2026-11-13__credit-completion__bank-research/report.md)补入42家银行原报告关注资料，并与同覆盖、同报告期、不扣关注率的代理比较。完整因子年化12.24%、最大回撤18.75%，匹配代理12.52%/17.13%；加入关注率没有改善主结果。严格金额口径结论也不稳定，未按最好结果重选系数。

原代理最大单行利润贡献14.65%、前三行41.41%，但2024年贡献44.74%的全期对数收益。按开发期前五高权重逐一剔除未使规则失效；只用过去信息逐年换规则，真实接续账户的收益与回撤均不及固定规则。固定滑点与1%ADV容量情景通过，不等于大资金真实冲击验收。

本轮已完成预定关键检验。信用红利可保留为银行行业配置研究工具；对一般权益回报，未建立足以替代更分散红利低波的独特优势，不继续向此路线叠加参数或升级实盘。

追加的信用变化机制也已检验：在相同变化资料覆盖下，静态完整因子10.93%年化；关注率变化7.98%，完整缓冲变化9.04%，没有同时提升全期收益与Sharpe。此项为事后延伸，未替换原主系数或开发期选定规则。

```sh
python studies/bank-quality-value/extended/credit_completion.py \
  --attention studies/bank-quality-value/results/2026-11-13__credit-completion__bank-research/raw/attention-source.parquet \
  --public-input
python studies/bank-quality-value/extended/credit_diagnostics.py
python studies/bank-quality-value/extended/credit_completion_export.py \
  --output studies/bank-quality-value/results/2026-11-13__credit-completion__bank-research
```

公开原件输入保留实际使用的指标、公告日、主体及URL，可直接复算而不依赖本机人工核验缓存。`credit_reports.py`是重新采集/提取工具，默认核心样例；全量重建需明确指定证券范围，并核对PDF及分项口径，不能将自动提取的候选直接当作合格输入。

## 选股与择时扩展

[扩展研究报告](results/2026-11-13__selection-timing__bank-research/report.md)比较14组选股及对照、5种进出场机制，并对银行ETF与红利低波ETF施加相同规则。90组主比较及控制、21组敏感性和5组早期方向检查均保留，未依据后段表现更换开发期锁定候选。

2019-02-22—2026-10-23，最多8家信用缓冲代理×股息规则年化11.68%、回撤17.12%；开发期锁定的同因子逆向版本9.37%/14.43%。红利低波持有11.00%/16.32%，同逆向12.70%/12.79%。趋势规则普遍拖累银行收益。修订日保守门禁下信用缓冲无择时为11.15%，2016—2018早期检查为5.71%；没有银行候选在多重比较后以5%水平确认优于红利ETF。信用缓冲按同报告期计算，不混用不同季度拨贷比与不良率。

该信用因子缺关注贷款率，仅为原机构研究的代理；历史报表版本仍有修订风险。结果支持继续核验银行内部信用与现金分配关系，尚不足以替代更分散的红利低波或直接用于实盘。

```sh
python studies/bank-quality-value/extended/prepare_inputs.py --offline
python studies/bank-quality-value/extended/run_extended.py
python studies/bank-quality-value/extended/evaluate.py --robustness
python studies/bank-quality-value/extended/long_window.py
python studies/bank-quality-value/extended/export_report.py \
  --output studies/bank-quality-value/results/2026-11-13__selection-timing__bank-research
```

首次准备缺少的银行与宏观公开缓存时，去掉`--offline`；既有行情与交易状态按仓库本地数据流程准备。公开源以后修订可能使重新获取的历史数值变化，不能称为严格vintage重现。默认试跑写忽略目录，导出必须明确指定目的地。

## 结果

[完整报告与可复验结果](results/2026-11-12__frozen-v2__local-cn-v7/report.md)已于2026-11-13在同一目录修正：原供应商历史PB存在财报分母提前切换风险，现按可见BPS、完整财报保守门禁和股数单位桥重算原50组规则，原净值及派生结论不再有效。质量价值年化由7.59%改为8.33%，详见报告开头的原/新影响表。

修正后2018-01-02—2026-10-23：银行质量＋价值年化8.33%、最大回撤26.92%，银行等权4.29%/27.44%，简单高股息7.55%/27.77%；限制在较小半数银行后4.40%/17.77%。原质量规则早期合格数量不足8只，不能视为全程分散；每股20%上限诊断为8.25%/17.17%，不替换原规则。

2019-02-22起共同区间，质量价值9.84%/17.20%，红利低波ETF11.01%/16.32%。相对银行等权的配对bootstrap年化差95%区间现为+0.93至+7.95个百分点，不再包含零；这仍不代表未来稳定超额保证。最长水下修正为518个交易日，撤回原约5年表述。

仍有供应商事后修订、普通股财务口径和实际分红到账日限制；部分新上市银行因可见年报不足三年而被排除，早期筛选同时受到数据可用性影响。全部主规则、敏感性与20组随机银行对照均保留。原始基础输入暂留作底稿，不可直接使用其中旧PB；公开结果采用仓库代码引用和简洁输入范围摘要。

## 复现

在仓库研究环境运行：

```sh
python studies/bank-quality-value/extended/repair_initial.py
python studies/bank-quality-value/extended/export_initial.py
python -m pytest studies/bank-quality-value/tests -q
```

修正入口默认在忽略的稳定实验目录更新同一实验；公开导出显式更新原结果目录。两步均读取已有基础行情、公开银行指标及宏观缓存，不在回放阶段下载。不要再用旧 `run_study.py --inputs` 直接复算供应商PB口径。后续银行轮动与择时机制研究位于 `extended/`，不与本轮基础比较混为独立验证。
