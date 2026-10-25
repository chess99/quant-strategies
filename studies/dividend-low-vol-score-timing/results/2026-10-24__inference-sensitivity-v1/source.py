"""事后区块长度敏感性；完整保留所有结果，不选择最显著的区块。"""
from pathlib import Path
import json,hashlib
import pandas as pd
import research as r
ROOT=Path(__file__).resolve().parent
P=ROOT/'results/2026-10-24__frozen-v1__run-02-official';OUT=ROOT/'results/2026-10-24__inference-sensitivity-v1'
if OUT.exists():raise SystemExit('拒绝覆盖推断归档')
OUT.mkdir(parents=True);result={}
for prefix in ['', 'index_close_proxy_']:
 a=pd.read_csv(P/'raw'/f'{prefix}primary_hysteresis__equity.csv',index_col=0,parse_dates=True)
 for comp in ['buy_hold','static_75']:
  b=pd.read_csv(P/'raw'/f'{prefix}{comp}__equity.csv',index_col=0,parse_dates=True)
  for block in [21,63,126]:result[f'{prefix or "etf_"}vs_{comp}_block{block}']=r.paired_bootstrap(a['return'],b['return'],a.cash_return,block=block)
(OUT/'bootstrap.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');(OUT/'source.py').write_bytes(Path(__file__).read_bytes())
(OUT/'manifest.json').write_text(json.dumps({'parent':P.name,'posthoc':True,'method':'事后追加区块长度敏感性，不改变交易规则或主结果','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},ensure_ascii=False,indent=2)+'\n')
for key,v in result.items():print(key,v['active_mean_annual_ci'],v['sharpe_difference_ci'])
