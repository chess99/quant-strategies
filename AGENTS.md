# 量化策略研究

跨策略挖掘从 `studies/personal-active-quant/discovery/README.md` 和同目录的 `queue.md` 接续。队列记录当前候选、淘汰原因和下一项实验。单个批次结束后继续下一个可验证的假设。

## 策略与实验

- 同一投资逻辑的基线和变体放在 `strategies/{platform}/{strategy-family}/`。小改动进 `variants/`，市场、假设或核心数据模型改变才另建策略族。目录用 kebab-case，Python 文件用 snake_case，`strategy.toml` 的 id 与目录名一致。
- 新增或修改策略、变体及聚宽归档前，读 `.agents/skills/manage-joinquant-strategy/SKILL.md` 和 `docs/architecture/repository-layout.md`。聚宽另读 `docs/platforms/joinquant/pitfalls.md`。先补相关测试，再改可执行代码。
- 新线索先做能区分假设的最小检验，记录规则、数据可得时点、成本、对照和结论。账户回测报告年化收益、最大回撤、Sharpe、换手、最长水下期及分段表现。真实负结果保留。
- 修复同一规格时更新原结果，已公开的结论注明修正影响。改变投资假设或参数时另记实验。采集重试日志、候选中间表及调试输出留在本地。
- 本地默认写入 `data/quant-research/experiments/`。入库时显式指定目录，通过 `quant_research.result_export` 记录仓库代码入口、数据版本与覆盖范围。聚宽运行保留实际执行源码。结果清单的 `source.kind` 分别为 `local-reference` 或 `platform-snapshot`。
- 策略族 README 索引结果及限制。必要的净值、成交等证据放在 `raw/`。超过 25 MiB 的单文件先压缩，仍超限则保留摘要和生成方法。公开文件只用仓库相对路径及公开来源。

## 聚宽执行

- 每个策略文件自包含，兼容平台 Python。禁用 `from __future__ import annotations`。在 `from jqdata import *` 后用 `builtins` 调用 `sum/all/any`。
- 初始化启用真实价格和避免未来数据。观察日默认为前一交易日，财务、行业和成分股采用当时可见的数据。用 `current_data[code]` 读取惰性行情。
- 下单处理停牌、ST、涨跌停、整手和卖出失败。

## 验证与提交

运行相关测试、`python tools/validate_repo.py` 和 `python tools/validate_repo.py --changed`。默认在当前分支工作，每个完整迭代检查 `git diff --staged` 后提交，只暂存本次改动。未推送的同任务修正优先合并，保留其他任务的内容与作者。密钥、Cookie、个人环境及临时下载留在本机。

写 `posts/` 前先读 `docs/writing/community-post-style.md`。
