# Quant Strategies

这是一个专门保存、测试和复盘量化策略的研究仓库。

仓库以“策略族”为管理单位：一个核心投资逻辑对应一个目录；同一逻辑的小变体放在该目录的 `variants/` 下。研究保留可复验的规则、数据口径和有效结果；同一实验修错重跑更新原结果，源码历史由 Git 管理。

## 目录概览

```text
quant-strategies/
  AGENTS.md
  docs/
    architecture/
    data-sources/
    platforms/joinquant/
  strategies/
    {platform}/{strategy-family}/
      README.md
      strategy.toml
      baseline.py
      variants/
      tests/
      backtests/
  studies/
  runners/
    joinquant-research/
  src/quant_research/
  templates/
    strategy-family/
  tools/
  .agents/skills/
```

当前策略族：

- `strategies/joinquant/bill-miller-a-share/`：比尔·米勒风格的 A 股纯量化选股策略。
- `strategies/joinquant/ktv-macd-resonance/`：KTV（Stochastic RSI 透明代理）与 MACD 共振策略。
- `strategies/joinquant/oneil-canslim-a-share/`：欧奈尔 CAN SLIM 风格的 A 股成长突破策略。
- `strategies/joinquant/social-security-shareholders/`：基于全国社保基金前十大流通股东披露的 A 股策略。
- [Amihud 流动性溢价](strategies/joinquant/amihud-liquidity-premium/README.md)：独立基线与低触板、动量、行业分散、流动性权重的逐层实验。
- [股债黄金战略配置](strategies/joinquant/stock-bond-gold-allocation/README.md)：固定40/40/20投资预算、周度偏离检查与真实现金约束的低频配置。

跨策略研究：

- [个人量化机会发现](studies/personal-active-quant/discovery/README.md)：当前研究目标、候选、淘汰记录与下一项实验。既有[盈利披露与跨资产趋势](studies/personal-active-quant/README.md)和[20因子组合](studies/factor-research/README.md)保留各自的实验结论。
- [Amihud 独立研究](studies/amihud-liquidity-premium/README.md)：统一实验协议、匹配对照、输入时间契约与参考证据复算。

- `studies/joinquant-index-timing-replication/`：用本地 Qlib 日线数据独立复现聚宽
  MACD、基础 RSRS 和成交量加权 RSRS 指数择时结果。
- `studies/live-strategy-readiness/`：从 Archive 与现有正式策略中补齐因果性、发布后样本外、
  成本、容量、平台对齐和模拟盘证据，筛选适合个人资金实盘并保留未来扩容潜力的策略或策略组合。

本地研究基础设施：

- `src/quant_research/`：日频数据契约、数据源适配、聚宽兼容接口与本地撮合器。
- 研究环境使用仓库内 `.venv/`，数据默认保存在 `data/`；均不提交 Git。
- 安装与跨平台配置见 [本地研究环境](docs/local-research/environment.md)。
- 本机已预载 A 股日线、公告日财务、历史行业与交易状态；使用、更新和备份见
  [本机研究数据](docs/local-research/local-data.md)。Amihud 已完成94组本机真实行情账户实验。
- 建设范围与质量要求见
  [`docs/local-research/roadmap.md`](docs/local-research/roadmap.md)。

平台研究执行后端：

- `runners/joinquant-research/`：上传到聚宽 Research 的自包含日频回放、撮合与结果导出后端。

## 常用命令

```bash
python tools/validate_repo.py
python tools/validate_repo.py --changed
pytest -q
```

开始工作前先阅读 [AGENTS.md](AGENTS.md)。新增策略、变体或回测归档时，还应按仓库内的 `manage-joinquant-strategy` skill 执行。

本地数据源验收记录见 [docs/data-sources/qlib-community-cn-audit-2026-07-23.md](docs/data-sources/qlib-community-cn-audit-2026-07-23.md)。
