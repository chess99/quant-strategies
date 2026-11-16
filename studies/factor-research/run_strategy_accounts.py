"""已冻结S5的独立原生账户；源输入/真实持仓及全账本验证后才写绩效。"""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
from quant_research.data.store import sha256_file
from quant_research.factors.execution import ScorePortfolioPolicy
from quant_research.factors.portfolio import fixed_weight_target
from quant_research.factors.strategy_contract import load_frozen_contract
from quant_research.paths import data_path
from quant_research.result_export import write_local_result_manifest

HERE=Path(__file__).resolve().parent


def module(name):
    path=ROOT/'studies/personal-active-quant'/(name+'.py')
    spec=importlib.util.spec_from_file_location('strategy_account_'+name,path)
    result=importlib.util.module_from_spec(spec);sys.modules[spec.name]=result;spec.loader.exec_module(result);return result


def plain(value):
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):return [plain(v) for v in value]
    if isinstance(value,np.generic):return plain(value.item())
    if isinstance(value,pd.Timestamp):return None if pd.isna(value) else value.isoformat()
    if value is pd.NaT or value is pd.NA:return None
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def artifact(directory,summary,key):
    item=summary['artifacts'][key];path=Path(directory)/item['path']
    if sha256_file(path)!=item['sha256']:raise ValueError('input artifact changed: '+key)
    return path


def etf_actions(frame):
    frame=frame.copy()
    if 'share_rounding_policy' in frame:
        mapping={'floor':'floor','ceil':'ceil','floor-whole-units':'floor','ceil-whole-units':'ceil'}
        declared=frame.share_rounding_policy.notna()
        if not frame.loc[declared,'share_rounding_policy'].isin(mapping).all():
            raise ValueError('unregistered ETF rounding policy')
        frame.loc[declared,'unit_rounding_policy']=frame.loc[declared,'share_rounding_policy'].map(mapping)
        frame.loc[declared,'unit_rounding_source_ref']=frame.loc[declared,'source_ref']
    return frame


def benchmark_risk_returns(bars,actions,calendar):
    """ETF毛财富风险序列，不是账户收益；缺报价保持缺口，不跨拆分估未知价。"""
    from quant_research.factors.total_return import build_total_return
    parts=[]
    for symbol,q in bars.groupby('symbol',sort=True):
        frame=q.rename(columns={'close':'raw_close'}).copy()
        frame['available_at']=pd.to_datetime(frame.trade_date).dt.tz_localize('Asia/Shanghai')+pd.Timedelta(hours=16)
        tri=build_total_return(frame,calendar,actions=actions[actions.symbol.eq(symbol)])
        series=tri.frame.set_index('trade_date').total_return_close.pct_change(fill_method=None)
        parts.append(series.rename(symbol))
    return pd.concat(parts,axis=1)


def make_case(name):
    if name=='family-simple':return dict(score_case='all',score_column='simple',asset_type='stock',use_buffer=True,use_risk_overlay=True)
    if name in ('validation-selected-learning','no-buffer','no-risk-overlay'):
        return dict(score_case='all',score_column='selected',asset_type='stock',
            use_buffer=name!='no-buffer',use_risk_overlay=name!='no-risk-overlay')
    if name.startswith('drop-'):
        return dict(score_case=name,score_column='selected',asset_type='stock',use_buffer=True,use_risk_overlay=True)
    if name in ('market-etf','three-asset-monthly-reference'):return dict(asset_type='etf')
    raise ValueError('unknown registered strategy case')


def run_case(name,*,trading_dir,scores_dir,benchmark_dir,contract_path,output,
             capital=1_000_000,delay=0,slippage=None,max_adv=.01,cash_tax=None):
    trading_dir,scores_dir,benchmark_dir,output=map(Path,(trading_dir,scores_dir,benchmark_dir,output))
    trading=json.loads((trading_dir/'summary.json').read_text())
    contract=load_frozen_contract(contract_path,repo_root=ROOT,input_signature=trading['model_input_signature'])
    versions=dict(trading_run_signature=trading['run_signature'],trading_summary_sha256=sha256_file(trading_dir/'summary.json'))
    if versions['trading_summary_sha256']!=contract['freeze_binding']['trading_summary_sha256']:
        raise ValueError('frozen trading input version changed')
    score_summary=json.loads((scores_dir/'summary.json').read_text());spec=make_case(name)
    if score_summary['strategy_contract_sha256']!=sha256_file(contract_path):raise ValueError('outer score procedure changed')
    if score_summary['input_signature']!=trading['model_input_signature']:raise ValueError('outer score model input changed')
    versions['outer_score_summary_sha256']=sha256_file(scores_dir/'summary.json')
    if capital not in contract['experiments']['capacity_capitals'] or delay not in (0,1,2) or max_adv not in (.005,.01):
        raise ValueError('unregistered capital/delay/participation')
    if name.startswith('drop-') and name not in contract['experiments']['selected_learning_family_ablations']:
        raise ValueError('unregistered family ablation')
    native,validation,market=module('account'),module('h1_validate'),module('h1_market')
    c=contract['cost'];kind=spec['asset_type']
    primary_slip=c['stock_one_way_slippage'] if kind=='stock' else c['etf_one_way_slippage']
    slip=primary_slip if slippage is None else slippage
    if slip not in {primary_slip,.003,.005}:raise ValueError('unregistered slippage')
    tax=(c['cash_dividend_tax_primary'] if kind=='stock' else 0.) if cash_tax is None else cash_tax
    if tax not in ({0.,.20} if kind=='stock' else {0.}):raise ValueError('unregistered fixed tax scenario')
    score_path=artifact(scores_dir,score_summary,spec.get('score_case','all'))
    observation_dates=pd.DatetimeIndex(pd.read_parquet(score_path,columns=['forecast_date']).forecast_date.unique()).sort_values()
    policy=None;static=[];unresolved=[];lifecycle=[];documented=[]
    if kind=='stock':
        bars=pd.read_parquet(artifact(trading_dir,trading,'native_bars'))
        returns=pd.read_parquet(artifact(trading_dir,trading,'risk_returns'))
        context=pd.read_parquet(artifact(trading_dir,trading,'context'))
        actions=pd.DataFrame(json.loads(artifact(trading_dir,trading,'actions').read_text()))
        unresolved=json.loads(artifact(trading_dir,trading,'unresolved_actions').read_text())
        lifecycle=pd.DataFrame(json.loads(artifact(trading_dir,trading,'lifecycle').read_text()))
        documented=pd.DataFrame(json.loads(artifact(trading_dir,trading,'documented_exchanges').read_text()))
        scores=pd.read_parquet(score_path)
        calendar=pd.DatetimeIndex(pd.to_datetime(returns.index))
        policy=ScorePortfolioPolicy(scores,context,returns,calendar,score_column=spec['score_column'],
            slippage=slip,delay_sessions=delay,use_buffer=spec['use_buffer'],use_risk_overlay=spec['use_risk_overlay'])
    else:
        bench=json.loads((benchmark_dir/'summary.json').read_text())
        versions['benchmark_summary_sha256']=sha256_file(benchmark_dir/'summary.json')
        if versions['benchmark_summary_sha256']!=contract['freeze_binding']['benchmark_summary_sha256']:
            raise ValueError('frozen benchmark input version changed')
        if bench.get('confirmation_ready') is not True:raise ValueError('benchmark source inputs not accepted')
        bars=pd.read_parquet(artifact(benchmark_dir,bench,'bars'))
        actions=etf_actions(pd.read_parquet(artifact(benchmark_dir,bench,'actions')))
        cal=pd.read_parquet(artifact(benchmark_dir,bench,'calendar'))
        calendar=pd.DatetimeIndex(pd.to_datetime(cal['trade_date'] if 'trade_date' in cal else cal.iloc[:,0]))
        if name=='market-etf':
            weights=contract['benchmarks']['market']['symbols'];symbols=list(weights)
            bars=bars[bars.symbol.isin(symbols)];actions=actions[actions.symbol.isin(symbols)]
            returns=benchmark_risk_returns(bars,actions,calendar)
            risk_calendar=calendar.copy()
            dummy=pd.DataFrame([dict(forecast_date=day,symbol=symbol,score=weight)
                for day in observation_dates for symbol,weight in weights.items()])
            def target(observed,view):
                return fixed_weight_target(weights,view.positions(),returns,risk_calendar,observation_date=observed)
            policy=ScorePortfolioPolicy(dummy,None,None,calendar,slippage=slip,delay_sessions=delay,target_builder=target)
        else:
            weights=contract['benchmarks']['three_asset_reference']['symbols']
            bars=bars[bars.symbol.isin(weights)];actions=actions[actions.symbol.isin(weights)]
            account_dates=calendar[(calendar>=contract['evaluation']['start'])&(calendar<=contract['evaluation']['end'])]
            firsts=pd.Series(account_dates,index=account_dates).groupby(account_dates.to_period('M')).first()
            for execution in firsts:
                previous=calendar[calendar.get_loc(execution)-1]
                static.append(dict(execution_date=execution,observation_date=previous,weights=weights))
    calendar=calendar[(calendar>=contract['evaluation']['start'])&(calendar<=contract['evaluation']['end'])]
    parameters=dict(initial_cash=float(capital),commission=c['commission'],min_commission=c['min_commission'],
        slippage=slip,max_adv=max_adv,cash_rate=c['cash_rate'],asset_type=kind,cash_dividend_tax=tax,
        stock_bonus_tax=tax if kind=='stock' else 0.,retry_days=2)
    output.mkdir(parents=True,exist_ok=True)
    for old in ('raw','manifest.json','validation.json','failure.json'):
        p=output/old
        if p.is_dir():shutil.rmtree(p)
        elif p.exists():p.unlink()
    def fail(reason,details):
        result=dict(status='input-or-execution-validation-failed',case=name,reason=reason,details=plain(details),parameters=parameters,input_versions=versions)
        (output/'failure.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        return result
    try:
        account=native.run_account(bars,calendar,static,actions=actions,lifecycle_events=documented,
            policy_step=policy,policy_symbols=policy.policy_symbols if policy else None,**parameters)
    except (native.EntitlementInputError,native.LifecycleInputError) as error:
        return fail(type(error).__name__,error.audit)
    held=market.audit_held_action_conflicts(account['holdings'],unresolved,calendar) if kind=='stock' else pd.DataFrame()
    life=market.audit_held_lifecycle_events(account['holdings'],lifecycle,calendar,executed_lifecycle=account['lifecycle']) if kind=='stock' else pd.DataFrame()
    bad_life=life[life.blocks_confirmation] if len(life) else life
    bad_quote=market.audit_executed_quote_validity(account['trades'],bars)
    if len(held) or len(bad_life) or len(bad_quote):
        return fail('actual-held-path-unresolved',dict(actions=held.to_dict('records'),lifecycle=bad_life.to_dict('records'),quotes=bad_quote.to_dict('records')))
    with tempfile.TemporaryDirectory(prefix='factor-native-ledger-') as folder:
        for table in ('equity','trades','cash','holdings','actions','receivables','lifecycle'):
            if table in account:account[table].to_csv(Path(folder)/(table+'.csv'),index=False)
        checked=validation.validate_account(folder,parameters=parameters,expected_metrics=account['metrics'],raw_bars=bars,
            require_full=True,source_actions=actions if kind=='etf' else None)
    if not checked['all_passed']:
        audit={key:checked[key] for key in ('all_passed','scope','checks','independent_price_check','not_checked') if key in checked}
        audit['issues']=[dict(code=issue.get('code'),reason=issue.get('reason')) for issue in checked.get('issues',[])]
        return fail('independent-ledger-failed',audit)
    raw=output/'raw';raw.mkdir()
    for key,frame in account.items():
        if isinstance(frame,pd.DataFrame):frame.to_csv(raw/(key+'.csv.gz'),index=False)
    if policy:
        for key,rows in policy.logs.items():pd.DataFrame(rows).to_csv(raw/('policy-'+key+'.csv.gz'),index=False)
    (output/'validation.json').write_text(json.dumps(plain(checked),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    result=dict(status='passed-independent-account',case=name,parameters=parameters,metrics=account['metrics'],
        contract_sha256=sha256_file(contract_path),outer_predictions_sha256=sha256_file(score_path),
        initial_model_input_signature=trading['model_input_signature'],input_versions=versions,adoption=False)
    write_local_result_manifest(output,result,source_paths=[Path(__file__),ROOT/'src/quant_research/factors/execution.py',
        ROOT/'src/quant_research/factors/portfolio.py',ROOT/'studies/personal-active-quant/account.py'],repo_root=ROOT)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',default='validation-selected-learning')
    p.add_argument('--trading-input',type=Path,default=data_path('quant-research/experiments/factor-research/trading-inputs'))
    p.add_argument('--scores',type=Path,default=data_path('quant-research/experiments/factor-research/outer-scores'))
    p.add_argument('--benchmark',type=Path,default=data_path('quant-research/experiments/factor-research/benchmark-inputs'))
    p.add_argument('--contract',type=Path,default=HERE/'strategy-contract.json')
    p.add_argument('--output',type=Path)
    p.add_argument('--capital',type=int,default=1000000)
    p.add_argument('--delay',type=int,default=0)
    p.add_argument('--slippage',type=float)
    p.add_argument('--participation',type=float,default=.01)
    p.add_argument('--tax',type=float)
    a=p.parse_args();out=a.output or data_path('quant-research/experiments/factor-research/strategy-accounts')/a.case
    result=run_case(a.case,trading_dir=a.trading_input,scores_dir=a.scores,benchmark_dir=a.benchmark,
        contract_path=a.contract,output=out,capital=a.capital,delay=a.delay,slippage=a.slippage,
        max_adv=a.participation,cash_tax=a.tax)
    print(json.dumps(plain(result),ensure_ascii=False,allow_nan=False))


if __name__=='__main__':main()
