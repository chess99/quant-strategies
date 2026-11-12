# 聚宽日频兼容层三策略验收

观察日：2026-07-23。

同一 `JoinQuantCompat` 依次取得指数60日数据、四只ETF动量排序、四只股票的已公告基本面排序。三个查询类别均保留来源、质量及数据版本，财务公告日期不晚于观察日，验收通过。

本验收范围为接口迁移与点时语义，不提供策略收益结论。详细检查和公开数据摘要见 [manifest.json](manifest.json)，代码见 [run_validation.py](../../run_validation.py)。
