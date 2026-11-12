# 聚宽日频兼容层验收

以同一 `JoinQuantCompat` 运行指数均线、四只 ETF 动量、四只股票基本面排序，验证接口迁移、`count`/`history`、分区读取、公告日门禁与来源字段。观察日为 2026-07-23；这是查询与点时语义验收，不提供策略收益结论。

[有效结果](results/2026-07-27__three-strategy-migration__v4/report.md)覆盖三类逻辑；程序序列化和来源字段修复已合入同一结果，没有额外投资实验。公开清单只保留数据集、来源、版本与范围。

```bash
.venv/bin/python studies/joinquant-api-compat-validation/run_validation.py
```

默认写入忽略的数据目录，同目录可重跑。需要更新公开结果时显式指定：

```bash
.venv/bin/python studies/joinquant-api-compat-validation/run_validation.py \
  --output studies/joinquant-api-compat-validation/results/2026-07-27__three-strategy-migration__v4
```

数据准备见[研究环境](../../docs/local-research/environment.md)。代码由 Git 管理，不再逐次复制程序快照。
