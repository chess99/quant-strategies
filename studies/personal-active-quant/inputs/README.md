# 研究输入与复验

## H1：版本化财务与股票账户

`h1-review.json`保存历史成员获取范围、固定原件核对、已知版本排除和输入审查状态。三个检查字段均通过且全部请求日期窗完整，运行器才继续；完整请求覆盖不代表供应商穷尽保留所有首次披露。`h1-dividend-review.json`为超过本地行数阈值的三家公司保存研究期已知除权日的32次补验，不把本地阈值宣称为供应商上限。

财务通道采用Tushare兼容的`income`原报/调整报、`forecast`、`express`和`dividend`。认证通过终端隐蔽输入或专用环境变量提供，不写入源码、缓存、日志或公开结果。原始响应保留在忽略目录，公开入库仅含最小版本证据与复验所需摘要。

```sh
.venv/bin/python studies/personal-active-quant/h1_tushare.py \
  --endpoint <Tushare兼容HTTPS地址> \
  --symbols-file studies/personal-active-quant/inputs/h1-review.json \
  --start 20140101 --end 20261112 --workers 4 --max-requests 8000

.venv/bin/python studies/personal-active-quant/h1_tushare.py \
  --endpoint <同一地址> \
  --symbols-file studies/personal-active-quant/inputs/h1-review.json \
  --start 20170101 --end 20261112 --dividends-only --workers 2 --max-requests 1500

.venv/bin/python studies/personal-active-quant/h1_sina_actions.py \
  --scope-file studies/personal-active-quant/inputs/h1-sina-scope.json \
  --output data/quant-research/experiments/personal-active-quant/h1-sina-actions \
  --workers 2

.venv/bin/python studies/personal-active-quant/h1_run.py \
  --financial-cache data/quant-research/experiments/personal-active-quant/h1-tushare \
  --review studies/personal-active-quant/inputs/h1-review.json
```

`h1-sina-scope.json`固定了收益计算前按输入差异选择的158家公司及280条行动差异；原始表每10股的税前现金、送股和转增分别归一，明确数字0与空值分开。`h1-tax-basis-review.json`保存已有原件面值证据，未知项仍未知，不默认1元。缺股息日期、原件税基、真实退出或多来源实质冲突在实际权益命中时阻断；不虚构现金结算。

`h1-original-action-review.json`恢复已核原实施公告的完整条款，同时保留原三方差异；特殊分红不按多数值投票。`h1-lifecycle-review.json`记录最终换股比例、登记和新股可卖日，只有实际执行账本通过核对才解除原证券的退出阻断。对无法恢复的假想账户个人碎股，股票送/转分别向下计整股、红股税按向上计股预留；换股同样向下计整股，压力已反映在账内并单列，不当成真实CSDC个人配发或未来投资损失上限。

缺日期旧记录可用`undated_record_dates`或`undated_ex_dates`按完整原行补单个有据日期；官方原件与双历史表分别按A/B级验收，不恢复其他字段，不移除未解候选，也不按年度标签自动忽略权益。

`third_party_capitalizations`用于有据的债权人等第三方资本化，按完整原始版本识别，保留原行和独立审计，不把发行人总增股计成普通持有人新股。移除已有错误动作另需五键精确批准；现金或股份另有计划、未批准版本及来源冲突继续阻断。普通分配若存在股份来源排除窗，使用`eligibility_no_acquisition_window`逐计划核对执行与重试上界、换股流入；不能证明取得来源时拒绝适用，不调整投资目标。

换股登记与上市日分别记录。未上市新股仅在原件review显式声明时允许按旧股最后已知价值除最终比例作非成交估值，保持锁定至可卖日；不以未来上市价或发行价填回过去。主账户与固定首控保存完整账本并在`manifest.full_account_ids`声明，独立验证器强制检查声明账户的现金、股份、登记权益及锁定。

来源表有明确每10股显示精度、单位及倍率证据时，现金半末位舍入区间最多允许每股0.0000005元，不覆盖原金额或来源；显式零、股数、税基、日期及更大金额冲突仍严格处理。这只吸收来源显示精度，原差额留在审计中。

输入审计可使用同一运行命令增加`--audit-only --output <审计目录>`，只生成`input-audit.json`，不计算目标、账户或投资收益。`--sina-actions-cache`和`--tax-basis-review`可覆盖独立来源与税基清单。输入失败只保留原因，修复后重用同一实验目录。

长时回放可增加`--checkpoint-dir data/quant-research/experiments/personal-active-quant/h1-canonical-checkpoints`。完成点覆盖全部有效行情、财务历史、日历、权益、review、运行参数和源码；每个账户通过成交、生命周期与权益审计后，才原子保存完整私有账本、成本、暴露和带日期日收益。恢复前逐文件核验，缺表、损坏、旧签名和半写包均不能复用。来源或代码变化会使用新的命名空间，不导入此前未受此合同保护的临时净值。全部168标签完成后才生成正式结果，私有完成点不等于正式投资证据。

股票市场依赖本仓库已有的Qlib原始价格重建、历史中证300/500成员、行业、状态、估值及公司行动数据，载入入口为`h1_market.py`。普通A股与创业板使用100股增量；科创板执行最低200股申报，模型保守维持100股增量，完整不足200股余额可一次卖出。存托凭证的底层股与交易份额、分红及税务口径不属于本轮普通A股模型，统一排除但保留原始记录。

## H2：固定ETF池

`h2-review.json`仅保存本轮固定14只ETF的上市、份额单位、现金分红、已核拆份和缺报价处理事实及公开来源；不是个人缓存文件清单。现金分红为双源相符的B级记录，关键拆份有基金管理人原文；供应商同时无报价的日期仍标为C级拒单代理。

`trading-calendar.csv`由已有本地交易日历及已归档聚宽官方分钟回测交易日合并，补入至2026-11-12；2014年以后3126日与沪深300ETF及国债ETF的行情日期逐日相符。2011-12-30为预热起点之前的交易日锚点。

重新获取免费行情并验收：

```sh
.venv/bin/python studies/personal-active-quant/h2_data.py \
  --start 2012-01-01 --end 2026-11-12 \
  --calendar studies/personal-active-quant/inputs/trading-calendar.csv \
  --review studies/personal-active-quant/inputs/h2-review.json \
  --sina-history --crosscheck-start 2014-01-02
```

原始行情、压缩响应和下载缓存默认进入被Git忽略的数据目录。腾讯2012—2013年历史不可用的部分使用真实新浪历史及东方财富明确缺段补齐，未生成交易价格；2014年起再做独立价格核对。上游接口变化可能造成再次下载失败或历史修订，不能把当前可达性作为永久保证。

仅当全部输入合同通过时运行冻结实验：

```sh
.venv/bin/python studies/personal-active-quant/h2_run.py \
  --inputs data/quant-research/experiments/personal-active-quant/inputs/h2
```

默认结果保存在忽略的实验目录；归档时通过`--output`明确指定正式结果目录。同一规格的程序修正重用同一目录，不另建调试版本。
