# H2可复验输入合同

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
