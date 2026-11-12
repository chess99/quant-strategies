"""执行冻结协议，完整导出组合、因子与不确定性结果。"""
from pathlib import Path as _ResultPath
import sys as _result_sys
REPOSITORY_ROOT = next(p for p in _ResultPath(__file__).resolve().parents if (p / "src/quant_research").is_dir())
_result_sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
from quant_research.result_export import prepare_result_directory, write_local_result_manifest

from pathlib import Path
import argparse,hashlib,json,shutil,platform,sys
from datetime import datetime,timezone
import numpy as np,pandas as pd
import statsmodels.api as sm
import research as r

ROOT=Path(__file__).resolve().parent
RULES=['primary_hysteresis','secondary_weekly_linear','buy_hold','static_50','static_75','momentum_control']
PERIODS={'early':('2019-01-01','2023-12-31'),'late_pre_discovery':('2024-01-01','2026-06-30'),'discovery_contaminated':('2026-07-01','2026-10-23')}

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clean_json(value):
 if isinstance(value,dict):return {str(k):clean_json(v) for k,v in value.items()}
 if isinstance(value,list):return [clean_json(x) for x in value]
 if isinstance(value,(np.integer,np.floating)):value=value.item()
 if isinstance(value,float) and not np.isfinite(value):return None
 return value

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=ROOT.parents[1]/'data/dividend-low-vol-score-timing');ap.add_argument('--output',type=Path,default=None);args=ap.parse_args()
 out=prepare_result_directory(args.output, experiment="dividend-low-vol-score-timing", repo_root=REPOSITORY_ROOT)
 out.mkdir(parents=True, exist_ok=True);(out/'raw').mkdir(exist_ok=True);(out/'inputs').mkdir(exist_ok=True)
 protocol=json.loads((ROOT/'protocol.json').read_text())
 for name in ['index-total-return.csv','index.csv','sh512890-execution.csv','sh512890-qfq.csv','sh512890-actions.csv','sh563020-execution.csv','sh563020-qfq.csv','sh563020-actions.csv']:
  source_input=args.data/name; target_input=out/'inputs'/name
  if source_input.resolve()!=target_input.resolve():shutil.copy2(source_input,target_input)
 idx=pd.read_csv(args.data/'index.csv',index_col=0,parse_dates=True)
 score=r.score(idx.close);score.to_csv(out/'raw/score.csv',header=['score'])
 results={};rows=[];annual=[];period_rows=[]
 def run(name,rule,code='sh512890',slip=5,delay=1,cash=.02,lookback=120,low=3,high=7,static=None,start_override=None):
  f=pd.read_csv(args.data/(code+'-execution.csv'),index_col=0,parse_dates=True)
  s=r.score(idx.close,lookback).reindex(f.index);eligible=s.notna() & f.adv20.notna();f=f.loc[eligible[eligible].index[0]:];f=f.loc[start_override:] if start_override else f;s=s.reindex(f.index)
  sig=r.schedule(s,rule,low,high) if static is None else pd.Series(np.nan,index=f.index)
  if static is not None:
   sig.iloc[0]=static
   for _,g in sig.groupby(sig.index.to_period('M')):sig.loc[g.index[-1]]=static
  actions=pd.read_csv(args.data/(code+'-actions.csv'),parse_dates=['ex_date','pay_date'])
  result=r.simulate(f,sig,actions=actions,slippage_bps=slip,fill_delay=delay,cash_rate=cash)
  for k,v in result.items():v.to_csv(out/'raw'/f'{name}__{k}.csv',index=(k=='equity'))
  result['equity']['score']=s;result['signals']=sig
  results[name]=result;m=r.metrics(result['equity']);m.update(name=name,rule=rule,asset=code,slippage_bps=slip,fill_delay=delay,cash_rate=cash,lookback=lookback,low=low,high=high,trades=len(result['trades']),blocked=len(result['blocks']))
  rows.append(m)
  for year,g in result['equity'].groupby(result['equity'].index.year):annual.append({'name':name,'year':year,'return':float((1+g['return']).prod()-1),'mean_weight':float(g.weight.mean()),'turnover':float((g.traded_value/g.nav).sum())})
  for period,(start,end) in PERIODS.items():
   part=result['equity'].loc[start:end]
   if len(part)>=2:period_rows.append({'name':name,'period':period,**r.metrics(part)})
  print(name,'CAGR',round(m['cagr']*100,3),'MDD',round(m['max_drawdown']*100,3),'Sharpe',round(m['sharpe_excess_cash'],3),'mean_weight',round(m['mean_equity_weight'],3),'trades',m['trades'],flush=True)
  return result
 for rule in RULES:run(rule,rule)
 for slip in [15,30]:
  for rule in ['primary_hysteresis','secondary_weekly_linear','buy_hold']:run(f'{rule}__slip{slip}',rule,slip=slip)
 for rule in ['primary_hysteresis','secondary_weekly_linear']:run(f'{rule}__delay2',rule,delay=2)
 for rule in ['primary_hysteresis','buy_hold']:run(f'{rule}__cash0',rule,cash=0)
 for lookback in [100,120,140]:
  for low,high in [(2.5,6.5),(3,7),(3.5,7.5)]:
   if (lookback,low,high)==(120,3,7):continue
   run(f'neighborhood_L{lookback}_T{low}_{high}','primary_hysteresis',lookback=lookback,low=low,high=high)
 for rule in RULES:run(f'replication_{rule}',rule,code='sh563020')
 rep_start=str(results['replication_primary_hysteresis']['equity'].index.min().date())
 for rule in ['primary_hysteresis','buy_hold']:run('matched_restart_'+rule,rule,start_override=rep_start)
 mean_weight=float(results['primary_hysteresis']['equity'].weight.mean())
 run('expost_exposure_matched','static_75',static=mean_weight)
 # 统一样本起点的邻域对比，不能靠100日指标早20天进场获得表面优势。
 common_start=max(results[n]['equity'].index.min() for n in results if n.startswith('neighborhood_') or n=='primary_hysteresis')
 neighbor_common=[]
 for n in results:
  if n.startswith('neighborhood_') or n=='primary_hysteresis':neighbor_common.append({'name':n,**r.metrics(results[n]['equity'].loc[common_start:])})
 pd.DataFrame(neighbor_common).to_csv(out/'neighborhood-common-period.csv',index=False)
 pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False);pd.DataFrame(annual).to_csv(out/'yearly.csv',index=False);pd.DataFrame(period_rows).to_csv(out/'periods.csv',index=False)
 # 配对区块自助法保留同日共振与时间相关性；不把重叠收益当独立样本。
 uncertainty={};alphas=[]
 for rule in ['primary_hysteresis','secondary_weekly_linear']:
  e=results[rule]['equity'];b=results['buy_hold']['equity'];ab=r.alpha_beta(e,b);alphas.append({'name':rule,**ab})
  for comparator in ['buy_hold','static_50','static_75','expost_exposure_matched']:
   z=pd.concat([e['return'].rename('s'),results[comparator]['equity']['return'].rename('b'),e.cash_return.rename('rf')],axis=1).dropna()
   uncertainty[rule+'__vs__'+comparator]=r.paired_bootstrap(z.s,z.b,z.rf)
 correction=r.holm([a['alpha_hac_p'] for a in alphas])
 for a,p in zip(alphas,correction):a['alpha_holm_p']=p
 pd.DataFrame(alphas).to_csv(out/'alpha-beta.csv',index=False)
 (out/'paired-bootstrap.json').write_text(json.dumps(clean_json(uncertainty),ensure_ascii=False,indent=2)+'\n')
 # 同日期独立的总收益记账验证：512890只有1:2拆分，无现金分红。
 raw=pd.read_csv(args.data/'sh512890-execution.csv',index_col=0,parse_dates=True);adj=pd.read_csv(args.data/'sh512890-qfq.csv',index_col=0,parse_dates=True)
 common=raw.index.intersection(adj.index);rawret=(raw.close*raw.split_multiplier/raw.close.shift(1)-1).reindex(common);adjret=adj.close.pct_change().reindex(common);diff=(rawret-adjret).dropna()
 data_check={'raw_vs_adjusted_return_max_abs':float(diff.abs().max()),'raw_vs_adjusted_return_median_abs':float(diff.abs().median()),'split_date':'2021-10-25','paused_split_conversion_date':'2021-10-22','512890_cash_dividends':0,'563020_cash_dividend_events':len(pd.read_csv(args.data/'sh563020-actions.csv')),'signal_data_first':str(idx.index.min().date()),'score_first':str(score.first_valid_index().date()),'no_true_forward_postfreeze_period':True}
 (out/'data-check.json').write_text(json.dumps(data_check,ensure_ascii=False,indent=2)+'\n')
 # 因子收益是可交易ETF总回报代理，不是横截面IC。
 f=adj.reindex(idx.index);f=f.loc[score.first_valid_index():];s=score.reindex(f.index)
 for label,end in [('pre_discovery','2026-06-30'),('all_including_discovery','2026-10-23')]:
  ff=f.loc[:end];ss=s.reindex(ff.index);stats,forecasts=r.factor_tests(ff,ss)
  stats.to_csv(out/f'factor-{label}.csv',index=False);forecasts.to_csv(out/f'forecasts-{label}.csv',index=False)
  for row in forecasts.to_dict('records'):
   assert row['train_last_label_end']<pd.Timestamp(f"{row['date'].year}-01-01")<=row['date']
 # ETF上市前只报告官方全收益收盘代理，严格不伪造开盘或ETF报价。
 tri=pd.read_csv(args.data/'index-total-return.csv',index_col=0,parse_dates=True)['close']
 synth=pd.DataFrame({'open':tri/tri.iloc[0],'close':tri/tri.iloc[0],'high':tri/tri.iloc[0],'low':tri/tri.iloc[0],'volume':1e20,'adv20':1e20},index=tri.index)
 synth=synth.loc['2014-07-01':];ss=score.reindex(synth.index)
 long_results={};long_rows=[]
 for rule in ['primary_hysteresis','buy_hold','static_75','momentum_control']:
  z=r.simulate(synth,r.schedule(ss,rule),commission=.0003,minimum_commission=0,slippage_bps=5,lot=1e-6,participation=0,enforce_limits=False)
  long_results[rule]=z
  for key,value in z.items():value.to_csv(out/'raw'/f'index_close_proxy_{rule}__{key}.csv',index=(key=='equity'))
  long_rows.append({'name':rule,'execution':'next_close_total_return_proxy',**r.metrics(z['equity'])})
  print('INDEX CLOSE PROXY',rule,round(long_rows[-1]['cagr']*100,3),round(long_rows[-1]['max_drawdown']*100,3),flush=True)
 pd.DataFrame(long_rows).to_csv(out/'index-diagnostic-metrics.csv',index=False)
 for comparator in ['buy_hold','static_75']:
  a=long_results['primary_hysteresis']['equity'];b=long_results[comparator]['equity'];uncertainty['index_close_proxy__vs__'+comparator]=r.paired_bootstrap(a['return'],b['return'],a.cash_return)
 (out/'paired-bootstrap.json').write_text(json.dumps(clean_json(uncertainty),ensure_ascii=False,indent=2)+'\n')
 # 有效交易日期、现金、因果成交审计。
 for n,z in results.items():
  assert (z['equity'].cash>=-1e-6).all();t=z['trades']
  if len(t):assert (pd.to_datetime(t.signal_date)<pd.to_datetime(t.date)).all();assert (t.quantity%100==0).all()
 manifest={'study_id': protocol['study_id'], 'run_id': out.name, 'inputs': [{'dataset': p.stem, 'provider': 'public-source-normalized-csv'} for p in (out / 'inputs').glob('*.csv')], 'platform': 'local-cn-daily', 'trial_count': len(results), 'result_selection': '所有预先定义试验均保存，没有挑最好结果', 'primary_result': next((x for x in rows if x['name'] == 'primary_hysteresis'))}
 write_local_result_manifest(out, clean_json(manifest), source_paths=[Path(__file__)], repo_root=REPOSITORY_ROOT)
 print('FINISHED',out,flush=True)
if __name__=='__main__':main()
