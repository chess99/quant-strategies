from pathlib import Path
import importlib.util
import json
import sys
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd

ROOT = Path('/Users/zcs/code/quant-strategies')
sys.path.insert(0,str(ROOT/'src'))
STUDY = ROOT/'studies/amihud-liquidity-premium'
spec=importlib.util.spec_from_file_location('amihud_reference_local',STUDY/'local_backtest.py')
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
OUT=ROOT/'data/quant-research/experiments/amihud/reference-window-v1'
START,END='2021-01-04','2026-09-30'
MARKET=None

def run_variant(variant):
 global MARKET
 m.forbid_network()
 if MARKET is None:MARKET=m.Market(m.ResearchDataStore())
 scenario=m.Scenario(variant+'__matched-window-70000',variant,70000)
 result=m.simulate(MARKET,scenario,START,END,retain=True)
 folder=OUT/scenario.name;folder.mkdir()
 for name,value in result.items():
  if isinstance(value,pd.DataFrame):value.to_parquet(folder/(name+'.parquet'),index=False)
 (folder/'result.json').write_text(json.dumps({'scenario':result['scenario'],'metrics':result['metrics']},ensure_ascii=False,indent=2,default=float)+'\n')
 return variant,result['metrics']

if __name__=='__main__':
 OUT.mkdir(parents=True,exist_ok=False)
 policies=m.policy_module();store=m.ResearchDataStore()
 protocol={'scope':'同区间同起始资金比较，不宣称同版本平台复现','start':START,'end':END,'initial_capital':70000,'variants':policies.VARIANTS,'holdings':10,'refresh_sessions':30,'slippage_bps_each_side':15,'commission_each_side':0.0003,'minimum_commission':5,'source_commit':'5a24671','runner_sha256':m.sha256_file(STUDY/'local_backtest.py'),'engine_sha256':m.sha256_file(ROOT/'src/quant_research/backtest.py'),'policy_sha256':{v:m.sha256_file(policies.source_path(v)) for v in policies.VARIANTS},'data_manifest_sha256':{n:m.sha256_file(store.manifest_path(n)) for n in ('price_liquidity_panel','security_master','corporate_actions','benchmark_total_return')},'evidence':'全部为回溯；不变更选股规则；原聚宽佣金为0.00025，本地维持已冻结的0.0003和独立过户费','network_guard':'IP socket connections disabled in each worker'}
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n')
 shutil.copyfile(__file__,OUT/'runner.py')
 rows=[]
 with ProcessPoolExecutor(max_workers=2) as pool:
  jobs={pool.submit(run_variant,v):v for v in policies.VARIANTS}
  for future in as_completed(jobs):
   v,metrics=future.result();rows.append({'variant':v,**metrics})
   print(v,json.dumps({k:metrics[k] for k in ('calendar_cagr','maximum_drawdown','average_cash_ratio','data_error_days')},ensure_ascii=False),flush=True)
 refs=policies.read_reference_exports();refnav=refs['s5'][0]
 comparison={'protocol':protocol,'reference':policies.reference_experiment(),'local':{}}
 for v in policies.VARIANTS:
  folder=OUT/(v+'__matched-window-70000');equity=pd.read_parquet(folder/'equity.parquet')
  nav=equity.set_index('trade_date').total_value/70000
  assert nav.index.equals(refnav.index),(len(nav),len(refnav))
  result=json.loads((folder/'result.json').read_text())
  assert result['metrics']['data_error_days']==0
  metrics=policies.nav_metrics(nav)
  metrics.update({k:result['metrics'][k] for k in ('average_cash_ratio','fees_total','trade_count','blocked_sell_wait_days','annualized_one_sided_turnover','terminal_events_with_position')})
  metrics['s5_daily_return_correlation']=float(nav.pct_change().corr(refnav.pct_change()))
  metrics['2022_onward_continuous_account']=policies.nav_metrics(nav[nav.index>pd.Timestamp('2021-12-31')]/nav.loc[pd.Timestamp('2021-12-31')],anchor_date='2021-12-31')
  comparison['local'][v]=metrics
 (OUT/'comparison.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2)+'\n')
 pd.DataFrame([{k:v for k,v in row.items() if k!='yearly_returns'} for row in rows]).to_csv(OUT/'metrics.csv',index=False)
 print('COMPLETE',OUT,flush=True)
