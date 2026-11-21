# Quant Strategies Agent Guide

本仓库用于保存可直接运行的量化策略、同一逻辑的小变体、自动化测试和可复验的研究结果。

处理跨策略的个人量化机会挖掘时，先读 `studies/personal-active-quant/discovery/README.md` 和同目录的 `queue.md`。从队列中第一个可推进的动作接续。批次的通过、淘汰及数据阻塞只更新对应候选；总研究的状态在该队列维护。

## 事实源与边界

- `strategies/{platform}/{strategy-family}/` 是单个策略族的事实源。
- 一个投资逻辑只建一个策略族；参数微调、小型信号替换和风险覆盖层变体放在该策略族的 `variants/` 下。
- 只有投资假设、目标市场或核心数据模型发生根本变化时，才新建策略族。
- 平台可执行源码必须自包含。聚宽策略不得依赖本仓库中的运行时模块导入。
- `baseline.py` 表示当前基线；源码历史由 Git 管理，外部平台实际运行源码不同时另存快照。
- 同一实验中的程序修错、输入修复和重跑更新原结果，不创建永久的 v1/v2/v3 调试归档。投资假设或参数改变才新增实验；已公开引用的结论修正时说明影响。

## 标准策略族目录

```text
strategies/{platform}/{strategy-family}/
  README.md
  strategy.toml
  baseline.py
  variants/
    README.md
    {variant}.py
  tests/
    test_baseline.py
  backtests/
    YYYY-MM-DD__{variant}__{run-id}/
      manifest.json
      report.md
      source.py
      raw/          # 可选：净值、成交、持仓、日志
      assets/       # 可选：截图和图表
```

## 命名规范

- 目录和变体名使用小写 kebab-case，例如 `bill-miller-a-share`、`catalyst-filter`。
- Python 文件使用 snake_case；基线固定为 `baseline.py`。
- 回测目录名包含归档日期、变体名和稳定运行标识，不使用 `latest`。
- 运行标识区分投资实验，不区分修错次数；改变假设或参数时使用新标识，同参数修复重用原标识。
- `strategy.toml` 中的 `id` 必须与策略族目录名一致。

## 开发流程

处理新增策略、修改策略、创建变体或归档聚宽回测时，必须先完整阅读：

1. `.agents/skills/manage-joinquant-strategy/SKILL.md`
2. `docs/architecture/repository-layout.md`
3. 涉及聚宽时读取 `docs/platforms/joinquant/pitfalls.md`

然后：

1. 明确本次修改属于基线、变体还是独立策略族。
2. 先补测试，再修改可执行源码。
3. 聚宽文件保持单文件、自包含和旧运行环境兼容。
4. 运行相关测试、`python tools/validate_repo.py` 和 `python tools/validate_repo.py --changed`。
5. 实验完成后保存规则、输入口径、指标和必要原始结果；平台实际运行源码与仓库不同时保存精确快照。
6. 更新策略族 `README.md` 中的结果索引和已知限制。

## 回测归档规则

- 平台回测保留 `manifest.json`、`report.md` 和实际 `source.py`；普通本地研究引用仓库内源码，不逐次复制脚本、支持模块和引擎。
- 结果记录平台、策略或实验、区间、基准、成本、关键指标、公开来源和代码入口；输入摘要只保留数据集、版本、日期与覆盖等必要信息。
- 报告必须区分事实、推断和下一步实验，不只记录累计收益。
- 至少报告年化收益、最大回撤、Sharpe、换手、最长水下期和分阶段表现。
- 必要的净值、成交等结果放入 `raw/`；超过 25 MB 的单文件先压缩，仍过大则留在忽略目录，仓库保留摘要和公开数据的获取方法。
- 不根据同一全样本反复调参后只保存最好结果；真实投资实验的负结果保留。程序报错和不合格输入只记录原因，不保存错误净值及整套调试快照。
- 公开文件不写本机绝对路径、用户名、个人缓存清单、视频下载属性或媒体校验记录；视频只保留公开来源和与策略理解有关的内容。
- 本地试跑默认写入忽略的 `data/quant-research/experiments/`，入库时显式指定结果目录。使用 `quant_research.result_export` 生成来源和输入摘要，避免各脚本自行转储缓存。
- 新增或修改的结果清单必须声明 `source.kind`：本地为 `local-reference`，真实平台快照为 `platform-snapshot`。提交前的 `--changed` 检查会拒绝旧式重复快照和机器路径。

## 聚宽硬规则

- 不使用 `from __future__ import annotations`。
- `from jqdata import *` 后，`sum`、`all`、`any` 必须通过 `builtins` 调用。
- `get_current_data()` 返回惰性映射，必须用 `current_data[code]` 触发加载，不以 `.get()` 判断不存在。
- 初始化时启用真实价格和避免未来数据；所有财务与行业查询显式使用观察日期。
- 调仓观察日默认是当前交易日的前一交易日。
- 回测策略不得依赖当前成分股、当前行业或当前财务数据去解释历史日期。
- 下单前处理停牌、ST、涨跌停、A 股 100 股整数手和卖出失败。
- 详细兼容性与 API 模式见 `docs/platforms/joinquant/pitfalls.md`。

## 提交规则

- 默认直接在当前分支工作，除非用户要求切分支。
- 每个完整迭代结束后主动提交。
- 只暂存本次自己创建或修改的文件；提交前检查 `git diff --staged`。
- 不提交临时下载、浏览器缓存、密钥、Cookie 或个人环境文件。
- 同一任务尚未推送的修正优先 amend 或合并提交，不把调试过程拆成永久历史；整理时保留其他任务的内容和作者信息。

## 社区文章

写社区文章（`posts/`）前，先读 `docs/writing/community-post-style.md`。文章是判断，不是文档；诚实比漂亮重要。
