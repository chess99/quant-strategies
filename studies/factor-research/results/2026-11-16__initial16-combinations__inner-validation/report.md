# 首批16因子内层组合比较

**本轮家族等权打分验证失败。Ridge只把排序信息修复到较弱的正值，浅层树没有给出更好的证据；目前不给这组模型分配资金。**这不是模型能力上限结论，也不把换算法或反转整组分数作为补救。下一步仅按预先冻结的持仓/成本规则做可证伪的交易层比较，并补研究此前数据缺失的互补经济家族。

## 冻结方法

2018—2020训练、2021—2022验证，拟合截止2023-01-01；按实际标签终点purge跨边界目标。37个训练观察点中20日有效市场截面36个；24个验证观察点中23个可评分。实际拟合20105个股票期目标、验证15109个可评分目标，但独立市场时间仍只有36/23期；每日期总训练权相等，不将股票行当独立市场样本。

全16特征在当时共同可见截面先取原始平均百分位秩，再关联未来标签，缺失结果不改变X秩。训练方向与族内complete-link相关0.85去重固定，代表按训练自身可见覆盖、头组换手代理和名称择序，未使用验证或外层挑代表。去重后12个代表、六经济族；simple按训练方向族内等权、族间等权。

学习输入保留原始秩，Ridge的lambda为0.01/0.1/1，实际alpha=lambda×训练行数；浅树7叶、100轮、学习率0.05、l2=1，关闭随机提前停止。目标是下一20日截面结果秩；验证逐日等权IC选择学习挑战者，家族等权始终单独保留。没有额外模型、窗口或权重搜索，规则见`initial-combination-plan.json`。

| 家族 | 同一训练簇 | 保留代表 |
| --- | --- | --- |
| liquidity-price-impact | amihud_20 | amihud_20 |
| past-return | momentum_252_skip20, return_252 | momentum_252_skip20 |
| past-return | return_20 | return_20 |
| past-return | return_63 | return_63 |
| profitability | net_margin_ttm, operating_margin_ttm | operating_margin_ttm |
| profitability | gross_margin_ttm | gross_margin_ttm |
| trading-activity | amount_cv_20, turnover_cv_20 | amount_cv_20 |
| trading-activity | amount_level_20 | amount_level_20 |
| trading-activity | turnover_level_20 | turnover_level_20 |
| valuation | earnings_yield_ttm, operating_profit_yield_ttm | operating_profit_yield_ttm |
| valuation | sales_yield_ttm | sales_yield_ttm |
| volatility-tail-risk | volatility_63 | volatility_63 |

## 验证结果

以下是用于挑选学习模型的内层验证结果，不是未见测试成绩。区间为固定3观察间隔、2000次时间区块bootstrap，6间隔结果同存。模型的选择本身带来乐观偏差，这些区间不能当作采用确认。

| 模型 | 平均20日验证IC | 95%区块区间 |
| --- | ---: | ---: |
| simple | -0.0443 | [-0.0803, -0.0067] |
| ridge:0.01 | 0.0288 | [-0.0207, 0.0809] |
| ridge:0.1 | 0.0161 | [-0.0302, 0.0643] |
| ridge:1 | -0.0023 | [-0.0472, 0.0420] |
| shallow-gradient-boosting | 0.0255 | [-0.0143, 0.0689] |

按既定准则选出的学习挑战者为`ridge:0.01`；它不是已经选定的资金策略。Ridge和浅树的区间均跨零。simple在两年均为负，说明2018—2020学到的方向与等权方式未稳定延续；不能将训练IC漂亮直接转成可投资信心。

| 模型 | 2021验证IC | 2022验证IC |
| --- | ---: | ---: |
| simple | -0.0677 | -0.0188 |
| ridge:0.01 | -0.0078 | 0.0689 |
| ridge:0.1 | -0.0161 | 0.0511 |
| ridge:1 | -0.0303 | 0.0283 |
| shallow-gradient-boosting | -0.0002 | 0.0537 |

以下按模型分数从低到高分五组，数字为23期组毛持有标签的日期等权均值，不是净值、年化或交易收益；同一预测日信息完整池和可评分结果保持配对。

| 模型 | 最低组 | 第二组 | 第三组 | 第四组 | 最高组 |
| --- | ---: | ---: | ---: | ---: | ---: |
| simple | 0.66% | 0.67% | -0.07% | -0.34% | -0.85% |
| ridge:0.01 | -0.09% | 0.06% | 0.24% | -0.09% | -0.05% |
| ridge:0.1 | 0.09% | 0.06% | 0.20% | -0.07% | -0.19% |
| ridge:1 | 0.34% | 0.14% | 0.25% | -0.19% | -0.47% |
| shallow-gradient-boosting | -0.39% | -0.16% | 0.67% | 0.30% | -0.33% |

Ridge最高组均值也未体现明确收益优势，且分组不单调；正的排序IC不能代替多头期望收益和尾部风险。因此本阶段淘汰当前simple作为资金方案，Ridge只保留一次固定交易映射的验证资格，浅树不因复杂度获得升级。若交易层无净增量，保留负结果，不回头在这些年份调出赢家。

## 尚待完成

2023起外层统计仍未释放，下一步须先冻结score到持仓、风险/成本基准和组级消融，再比较净值、回撤、Sharpe、水下期、真实换手和多个资金档容量；不会根据验证最好的分组另选多头阈值。资金规模不会反向修改因子发现结果。

本批只覆盖历史800共同信息池，B级市场与财报版本并非全发行人原件认证。没有模拟盘或真实账户部署。

复验：先按训练研究流程生成并验收完整输入，再运行`.venv/bin/python studies/factor-research/run_initial_combinations.py`。raw保留全部验证请求预测（含不合格/不可评分）、逐期统计、三个Ridge系数、完整选择记录及输入摘要；源码由仓库引用。
