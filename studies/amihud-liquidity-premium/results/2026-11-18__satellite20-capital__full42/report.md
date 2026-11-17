# 固定20%卫星资本实验

研究资金判断及反对证据见[资金判断](decision.md)，独立复核见[independent-review.json](independent-review.json)。

全部42项均通过登记、来源及原独立审计门后发布。41项实际新账户按原来源归档，既有20万元phase0/15bp只引用；没有缩放或拼接独立净值。

联合账户初始100万元，月首目标20%卫星、80%既有H1核心；独立股票账户初始20万元。phase0/30bp为唯一主规格，其余相位与费用完整报告。股票每边15/30/50bp、ETF每边10bp，佣金每边3bp且最低5元，历史股票印花与过户费沿原合同；股票现金及送股税按20%固定预留压力入账，未复刻个人FIFO扣款时点，ETF投资人税为0。费用与滑点已进入各自净值，不重复扣减；容量为此前20条实际成交份额中位数的1%，现金利率0。

## 历史资金效用门

通过

|固定条件|结果|
|---|---|
|cagr_vs_h1|通过|
|cagr_vs_market|通过|
|sharpe_vs_both|通过|
|drawdown_vs_h1|通过|
|positive_phases|通过|
|median_phase_increment|通过|
|stress_cagr|通过|
|stress_drawdown|通过|
|not_dominated_by_smallcap_etf|通过|

## 全部账户

|账户|250日年化|最大回撤|Sharpe|双边年换手|最长水下交易日|平均现金|
|---|---:|---:|---:|---:|---:|---:|
|standalone-low-touch__phase-00__slip-15bp__capital-200000|20.57%|35.62%|0.916|26.54|341|18.66%|
|joint-low-touch-20-core-80__phase-00__slip-15bp__capital-1000000|8.50%|19.79%|0.850|5.65|638|8.75%|
|standalone-low-touch__phase-00__slip-30bp__capital-200000|16.57%|37.78%|0.773|26.22|344|18.91%|
|joint-low-touch-20-core-80__phase-00__slip-30bp__capital-1000000|7.56%|19.88%|0.765|5.64|918|8.80%|
|standalone-low-touch__phase-00__slip-50bp__capital-200000|10.32%|41.30%|0.536|25.59|1018|19.04%|
|joint-low-touch-20-core-80__phase-00__slip-50bp__capital-1000000|6.39%|20.02%|0.658|5.58|927|8.95%|
|standalone-low-touch__phase-05__slip-15bp__capital-200000|13.99%|38.81%|0.642|27.38|795|12.86%|
|joint-low-touch-20-core-80__phase-05__slip-15bp__capital-1000000|7.41%|19.25%|0.727|6.04|445|7.45%|
|standalone-low-touch__phase-05__slip-30bp__capital-200000|9.37%|46.61%|0.480|27.09|1570|13.23%|
|joint-low-touch-20-core-80__phase-05__slip-30bp__capital-1000000|6.46%|19.35%|0.644|6.01|557|7.45%|
|standalone-low-touch__phase-05__slip-50bp__capital-200000|3.13%|59.00%|0.250|26.46|2360|13.89%|
|joint-low-touch-20-core-80__phase-05__slip-50bp__capital-1000000|5.30%|19.49%|0.540|5.98|592|7.43%|
|standalone-low-touch__phase-10__slip-15bp__capital-200000|21.12%|39.08%|0.903|27.74|356|13.26%|
|joint-low-touch-20-core-80__phase-10__slip-15bp__capital-1000000|8.66%|15.35%|0.865|5.96|308|7.79%|
|standalone-low-touch__phase-10__slip-30bp__capital-200000|16.44%|39.52%|0.743|27.50|647|13.34%|
|joint-low-touch-20-core-80__phase-10__slip-30bp__capital-1000000|7.82%|15.39%|0.789|5.93|334|7.79%|
|standalone-low-touch__phase-10__slip-50bp__capital-200000|10.01%|41.92%|0.512|26.99|2049|13.52%|
|joint-low-touch-20-core-80__phase-10__slip-50bp__capital-1000000|6.57%|15.46%|0.675|5.88|375|7.81%|
|standalone-low-touch__phase-15__slip-15bp__capital-200000|19.26%|47.82%|0.829|27.53|865|13.48%|
|joint-low-touch-20-core-80__phase-15__slip-15bp__capital-1000000|8.55%|18.98%|0.844|6.04|570|7.48%|
|standalone-low-touch__phase-15__slip-30bp__capital-200000|14.20%|51.72%|0.655|27.36|1324|13.57%|
|joint-low-touch-20-core-80__phase-15__slip-30bp__capital-1000000|7.64%|19.14%|0.762|6.02|919|7.48%|
|standalone-low-touch__phase-15__slip-50bp__capital-200000|7.62%|56.13%|0.419|26.83|2109|13.95%|
|joint-low-touch-20-core-80__phase-15__slip-50bp__capital-1000000|6.19%|19.34%|0.633|5.98|932|7.63%|
|standalone-low-touch__phase-20__slip-15bp__capital-200000|14.49%|50.42%|0.670|26.96|1450|15.04%|
|joint-low-touch-20-core-80__phase-20__slip-15bp__capital-1000000|7.29%|16.16%|0.733|5.94|282|8.02%|
|standalone-low-touch__phase-20__slip-30bp__capital-200000|9.43%|54.96%|0.489|26.65|1684|15.07%|
|joint-low-touch-20-core-80__phase-20__slip-30bp__capital-1000000|6.38%|16.92%|0.652|5.92|327|8.06%|
|standalone-low-touch__phase-20__slip-50bp__capital-200000|3.80%|59.10%|0.275|25.98|2624|15.66%|
|joint-low-touch-20-core-80__phase-20__slip-50bp__capital-1000000|5.21%|17.88%|0.544|5.88|463|8.10%|
|standalone-low-touch__phase-25__slip-15bp__capital-200000|23.80%|39.85%|0.997|27.26|342|18.99%|
|joint-low-touch-20-core-80__phase-25__slip-15bp__capital-1000000|9.05%|17.78%|0.905|5.86|330|9.10%|
|standalone-low-touch__phase-25__slip-30bp__capital-200000|18.90%|41.68%|0.831|27.05|352|18.98%|
|joint-low-touch-20-core-80__phase-25__slip-30bp__capital-1000000|8.19%|17.89%|0.827|5.84|336|9.08%|
|standalone-low-touch__phase-25__slip-50bp__capital-200000|12.42%|44.18%|0.602|26.42|1467|19.07%|
|joint-low-touch-20-core-80__phase-25__slip-50bp__capital-1000000|7.01%|17.98%|0.719|5.79|343|9.02%|
|joint-market-20-core-80__capital-1000000|5.04%|24.68%|0.486|0.38|1110|4.76%|
|h1-core-100__capital-1000000|5.20%|18.51%|0.607|0.36|878|5.44%|
|common-low-touch-20-core-80|7.33%|13.56%|0.781|6.01|281|7.14%|
|common-market-20-core-80|5.43%|16.87%|0.586|0.37|879|4.72%|
|common-h1-core-100|5.66%|13.51%|0.736|0.37|878|5.46%|
|common-smallcap-etf-20-core-80|5.07%|17.29%|0.531|0.42|678|4.81%|

## 证据范围

年化和Sharpe按250交易日、无风险利率0；2026年为截至10月23日的部分年份。阶段表保留各账户实际覆盖日期，2017共同期不冒充2015起完整历史。

[相位分布](phase-distributions.csv)、[逐年](yearly-returns.csv)、[全部阶段](account-summary.csv)、[配对增量与2017反证](paired-account-increments.csv)及[费用](fees.csv)完整保留。12月循环块5000次区间在每个固定共同区间内共用重抽月份，见[同步月差区间](block-intervals.csv)；相位不视为独立历史，区间跨零不单独决定资金采用。

20%为月首资本目标。袖套实际权重、现金、应收、调拨不足和偏离期均保留；旧价30%/50%折价仅为单时点NAV损失，不生成清算现金、不与历史最大回撤相加。

本次重新计算实际财富指标，并保留原物理与资本审计；未重新载入全量行情核源。历史输入仍是公共历史重建，停牌旧价计量及开盘代理的局限保留。

17项股票与2项控制保留自身原运行源码窗口；其余22项使用本轮冻结源。已见历史不恢复未见身份。资金效用门通过只支持固定候选，下一步仍须冻结规则后的新证据；本报告不部署或自动批准真实资金。
