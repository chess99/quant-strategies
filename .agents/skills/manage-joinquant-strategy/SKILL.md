---
name: manage-joinquant-strategy
description: Create, modify, test, organize, and archive JoinQuant strategy families in this repository. Use when adding a new quantitative strategy, creating a small variant, changing a JoinQuant-compatible Python strategy, importing a backtest result, or reviewing whether strategy artifacts follow repository conventions.
---

# 管理聚宽量化策略

## 准备

1. 从仓库根目录开始工作。
2. 完整读取 `AGENTS.md`。
3. 完整读取 `docs/architecture/repository-layout.md`。
4. 涉及聚宽源码时完整读取 `docs/platforms/joinquant/pitfalls.md`。
5. 运行 `python tools/validate_repo.py`，确认基线状态。

## 判断落点

- 核心投资假设未变：在现有策略族中修改 `baseline.py` 或新增 `variants/{slug}.py`。
- 仅用于实验且尚未证明优于基线：新增变体，不替换基线。
- 市场、数据模型或投资假设根本变化：从 `templates/strategy-family/` 新建策略族。
- 回测使用的源码与当前工作源码不同：仍按实际运行源码归档为 `source.py`。

## 修改策略

1. 先在策略族 `README.md` 写清假设、变更点和成功标准。
2. 先添加或修改 `tests/`，覆盖纯函数、平台兼容性和关键执行路径。
3. 保持每个聚宽 `.py` 文件自包含。
4. 禁止未来数据、当前成分股倒推、无日期财务查询和未限定的 `sum/all/any`。
5. 运行策略族测试，再运行全仓测试。

## 创建变体

1. 使用可描述假设的 kebab-case 名称。
2. 从实际基线复制为完整可运行文件。
3. 只修改该实验需要的逻辑，避免同时改变多个维度。
4. 在策略族 `README.md` 的变体表记录差异和状态。
5. 不把尚未经过样本外或滚动验证的变体提升为基线。

## 保存实验结果

1. 先区分投资实验与程序调试。同一假设和参数下修复程序、输入并重跑，更新原结果，不为每次修错创建永久版本目录。
2. 平台回测将实际运行源码保存为 `source.py`；普通本地研究引用仓库代码，避免重复复制脚本、支持模块和引擎。
3. 结果记录公开来源、区间、成本、指标和必要输入摘要。平台源码快照记录 `source_sha256`；本地研究不强制逐文件哈希清单。
4. 报告记录分阶段结果、风险、限制与结论；真实投资实验的负结果保留，程序报错或输入验收失败只说明原因，不发布错误净值。
5. 必要原始结果放进 `raw/`，图表放进 `assets/`。压缩后仍超过 25 MB 的文件留在忽略目录，公开说明获取或生成方式。
6. 不写个人绝对路径、用户名、缓存清单、视频下载属性或媒体校验记录。公开文档只保留读者理解与复验需要的信息。
7. 尚未推送的同任务修正优先 amend 或合并提交；已公开引用的结论修正时说明影响，并保留其他任务的内容。
8. 使用 `quant_research.result_export`；本地默认写入忽略的数据目录，显式指定目录后再保存入库结果。新增或修改的结果声明 `source.kind`，不继续沿用旧转储格式。

## 验证和提交

依次运行：

```bash
pytest -q
python tools/validate_repo.py
python tools/validate_repo.py --changed
git diff --check
```

只暂存本次文件，检查 `git diff --staged` 后提交。
