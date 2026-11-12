"""事后实现诊断：原始账本独立重放与容量归因，不用于重选参数。"""
from pathlib import Path as _ResultPath
import sys as _result_sys
REPOSITORY_ROOT = next(p for p in _ResultPath(__file__).resolve().parents if (p / "src/quant_research").is_dir())
_result_sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
from quant_research.result_export import prepare_result_directory, write_local_result_manifest

from pathlib import Path
import json,hashlib
import pandas as pd,numpy as np
import research as r
ROOT=Path(__file__).resolve().parent
PARENT=ROOT/'results/2026-10-24__frozen-v1__run-02-official'
OUT=prepare_result_directory(None, experiment="dividend-low-vol-implementation-audit", repo_root=REPOSITORY_ROOT)

def reconcile(name,code,cash_rate=.02):
 e=pd.read_csv(PARENT/'raw'/f'{name}__equity.csv',index_col=0,parse_dates=True)
 trades=pd.read_csv(PARENT/'raw'/f'{name}__trades.csv',parse_dates=['date'])
 f=pd.read_csv(PARENT/'inputs'/f'{code}-execution.csv',index_col=0,parse_dates=True).reindex(e.index)
 actions=pd.read_csv(PARENT/'inputs'/f'{code}-actions.csv',parse_dates=['ex_date','pay_date'])
 cash=1e6;shares=0.;recv=[];prev=None;errors=[]
 for day,row in f.iterrows():
  if prev is not None:cash*=(1+cash_rate)**((day-prev).days/365.25)
  shares*=row.split_multiplier
  for a in actions[actions.ex_date==day].itertuples():recv.append((a.pay_date,shares*a.cash_per_share))
  for t in trades[trades.date==day].itertuples():
   sign=1 if t.side=='buy' else -1;shares+=sign*t.quantity;cash-=sign*t.quantity*t.fill_price+t.commission
  cash+=sum(v for date,v in recv if date<=day);recv=[(date,v) for date,v in recv if date>day]
  nav=cash+sum(v for _,v in recv)+shares*row.close
  errors.append(abs(nav-e.loc[day,'nav']));assert abs(cash-e.loc[day,'cash'])<1e-6;assert shares==e.loc[day,'shares'];prev=day
 return {'name':name,'rows':len(f),'max_nav_difference':max(errors)}

def main():
 OUT.mkdir(parents=True, exist_ok=True);idx=pd.read_csv(PARENT/'inputs/index.csv',index_col=0,parse_dates=True)
 rows=[];checks=[]
 for code,prefix in [('sh512890','matched_restart_'),('sh563020','replication_')]:
  checks.append(reconcile(prefix+'primary_hysteresis',code))
  f=pd.read_csv(PARENT/'inputs'/f'{code}-execution.csv',index_col=0,parse_dates=True).loc['2024-01-12':]
  s=r.score(idx.close).reindex(f.index);actions=pd.read_csv(PARENT/'inputs'/f'{code}-actions.csv',parse_dates=['ex_date','pay_date'])
  for capital,cap,label in [(1000000,.01,'frozen_1pct_adv'),(100000,.01,'posthoc_smaller_capital'),(1000000,0,'posthoc_unlimited_diagnostic')]:
   for rule in ['primary_hysteresis','buy_hold']:
    z=r.simulate(f,r.schedule(s,rule),actions=actions,initial_cash=capital,participation=cap)
    rows.append({'asset':code,'rule':rule,'initial_cash':capital,'capacity':label,**r.metrics(z['equity'])})
 pd.DataFrame(rows).to_csv(OUT/'capacity-diagnostic.csv',index=False)
 (OUT/'ledger-check.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
 source=Path(__file__).read_bytes()
 write_local_result_manifest(OUT, {'parent_run': PARENT.name, 'posthoc': True, 'purpose': '解释两只同指数ETF在相同区间下的执行差异，不能用诊断最佳结果代替冻结主结果', 'checks': checks}, source_paths=[Path(__file__)], repo_root=REPOSITORY_ROOT)
 print(pd.DataFrame(rows)[['asset','rule','initial_cash','capacity','cagr','max_drawdown']].to_string(index=False));print(checks)
if __name__=='__main__':main()
