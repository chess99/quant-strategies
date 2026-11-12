"""事后区块长度敏感性；完整保留所有结果，不选择最显著的区块。"""
from pathlib import Path as _ResultPath
import sys as _result_sys
REPOSITORY_ROOT = next(p for p in _ResultPath(__file__).resolve().parents if (p / "src/quant_research").is_dir())
_result_sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
from quant_research.result_export import prepare_result_directory, write_local_result_manifest

from pathlib import Path
import json,hashlib
import pandas as pd
import research as r
ROOT=Path(__file__).resolve().parent
P=ROOT/'results/2026-10-24__frozen-v1__run-02-official';OUT=prepare_result_directory(None, experiment="dividend-low-vol-robust-inference", repo_root=REPOSITORY_ROOT)
OUT.mkdir(parents=True, exist_ok=True);result={}
for prefix in ['', 'index_close_proxy_']:
 a=pd.read_csv(P/'raw'/f'{prefix}primary_hysteresis__equity.csv',index_col=0,parse_dates=True)
 for comp in ['buy_hold','static_75']:
  b=pd.read_csv(P/'raw'/f'{prefix}{comp}__equity.csv',index_col=0,parse_dates=True)
  for block in [21,63,126]:result[f'{prefix or "etf_"}vs_{comp}_block{block}']=r.paired_bootstrap(a['return'],b['return'],a.cash_return,block=block)
(OUT/'bootstrap.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
write_local_result_manifest(OUT, {'parent': P.name, 'posthoc': True, 'method': '事后追加区块长度敏感性，不改变交易规则或主结果'}, source_paths=[Path(__file__)], repo_root=REPOSITORY_ROOT)
for key,v in result.items():print(key,v['active_mean_annual_ci'],v['sharpe_difference_ci'])
