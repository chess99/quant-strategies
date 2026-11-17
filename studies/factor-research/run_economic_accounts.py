"""common20上的经济组合独立账户；双输入绑定、实际持仓和完整账本通过后发布。"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
from quant_research.factors.execution import ScorePortfolioPolicy
from quant_research.factors.portfolio import fixed_weight_target
from quant_research.paths import data_path
from quant_research.result_export import local_code_source,write_local_result_manifest


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);sys.modules[name]=value;spec.loader.exec_module(value)
    return value


SCORES=imported('economic_account_score_release',HERE/'generate_economic_scores.py')
LEGACY=imported('economic_account_execution_helpers',HERE/'run_strategy_accounts.py')
sha=SCORES.sha
plain=LEGACY.plain
REQUIRED_SOURCES=tuple(dict.fromkeys((*SCORES.REQUIRED_SOURCES,
    'studies/factor-research/run_strategy_accounts.py','src/quant_research/factors/total_return.py')))


def digest(value):
    return hashlib.sha256(json.dumps(plain(value),sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def model_signature(plan):
    # 与预测入口同口径；原trading.model_input_signature单列，不覆盖或改写。
    return hashlib.sha256(json.dumps(plan['accepted_full_input'],sort_keys=True).encode()).hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(plain(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def registered_specs(plan):
    """唯一登记清单，账户参数入口与矩阵共用；不构造费用/容量交叉搜索。"""
    result=[];e=plan['experiments']
    def add(case,group,**arguments):
        identity=case+('__'+'__'.join(f'{key}-{value}' for key,value in arguments.items()) if arguments else '')
        result.append(dict(id=identity,case=case,group=group,arguments=arguments))
    for item in e['primary_signal_accounts']:add(item['id'],'primary')
    for item in e['new_family_ablations']:add(item['id'],'ablation')
    for name in e['execution_ablations']:add(name,'ablation')
    stress=e['paired_stress']
    for name in stress['cases']:
        for argument,key in [('slippage','one_way_slippage'),('delay','entry_delay_sessions'),
                             ('max_adv','participation'),('cash_tax','cash_dividend_tax')]:
            for value in stress[key]:add(name,'stress',**{argument:value})
    for name in e['capacity']['cases']:
        for capital in e['capacity']['capitals']:
            if capital!=plan['cost']['primary_capital']:add(name,'capacity',capital=capital)
    for name in e['benchmark_references']['cases']:
        for capital in e['benchmark_references']['capitals']:add(name,'reference',capital=capital)
    if (len(result)!=53 or len({row['id'] for row in result})!=53
            or sum(row['group']!='reference' for row in result)!=41
            or sum(row['group']=='reference' for row in result)!=12):
        raise ValueError('registered economic matrix must contain41 signals and12 references')
    return result


def make_case(name,plan):
    for item in plan['experiments']['primary_signal_accounts']+plan['experiments']['new_family_ablations']:
        if item['id']==name:
            return dict(score_case=item['score_case'],score_column=item['score_column'],asset_type='stock',
                use_buffer=True,use_risk_overlay=True)
    if name in plan['experiments']['execution_ablations']:
        return dict(score_case='augmented20',score_column='selected',asset_type='stock',
            use_buffer=name!='augmented20-selected-no-buffer',
            use_risk_overlay=name!='augmented20-selected-no-risk-overlay')
    if name in plan['experiments']['benchmark_references']['cases']:return dict(asset_type='etf')
    raise ValueError('unregistered economic strategy case')


def source_window(plan):
    sources=plan.get('source_freeze',{}).get('algorithm_sources',{})
    if not set(REQUIRED_SOURCES).issubset(sources):raise ValueError('economic account source freeze is incomplete')
    for name,expected in sources.items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or sha(path)!=expected:
            raise ValueError('frozen economic execution source changed: '+name)
    return dict(sources)


def prepare_inputs(*,plan_path,trading_dir,scores_dir,benchmark_dir):
    """释放门在所有预测/行情读取之前；不读取标签列或真实full目标。"""
    plan_path=Path(plan_path);plan=json.loads(plan_path.read_text())
    SCORES.load_release(plan)
    sources=source_window(plan)
    original=plan['inherited_execution']
    old=json.loads(SCORES.repo_artifact(original['path'],original['sha256']).read_text())
    directories={key:Path(value) for key,value in dict(trading=trading_dir,scores=scores_dir,benchmark=benchmark_dir).items()}
    summaries={name:json.loads((path/'summary.json').read_text()) for name,path in directories.items()}
    versions={name+'_summary_sha256':sha(path/'summary.json') for name,path in directories.items()}
    binding=plan['source_freeze'].get('execution_inputs',{})
    for name in ('trading','benchmark'):
        key=name+'_summary_sha256'
        if versions[key]!=binding.get(key) or versions[key]!=old['freeze_binding'].get(key):
            raise ValueError('original execution input version differs: '+name)
    legacy_signature=summaries['trading'].get('model_input_signature')
    if (legacy_signature!=plan['accepted_full_input']['initial']['run_signature']
            or legacy_signature!=old['freeze_binding']['initial_panel_signature']):
        raise ValueError('original execution initial model identity changed')
    scores=summaries['scores']
    if (scores.get('status')!='complete-matched-outer-predictions-unscored'
            or scores.get('strategy_contract_sha256')!=sha(plan_path)
            or scores.get('input_signature')!=model_signature(plan)
            or scores.get('accepted_input')!=plan['accepted_full_input']
            or scores.get('source_freeze')!=plan['source_freeze']
            or scores.get('outer_targets_scored') is not False or scores.get('account_returns_computed') is not False
            or set(scores.get('artifacts',{}))!=set(SCORES.CASES)):
        raise ValueError('new economic score/input procedure identity changed')
    artifacts={}
    for name,summary in summaries.items():
        artifacts[name]={key:SCORES.partition_path(directories[name],item) for key,item in summary['artifacts'].items()}
    required={'native_bars','risk_returns','context','actions','unresolved_actions','lifecycle','documented_exchanges'}
    if not required.issubset(artifacts['trading']):raise ValueError('original execution artifacts incomplete')
    if not {'bars','actions','calendar'}.issubset(artifacts['benchmark']) or summaries['benchmark'].get('confirmation_ready') is not True:
        raise ValueError('accepted benchmark artifacts incomplete')
    predictions={name:pd.read_parquet(path) for name,path in artifacts['scores'].items()}
    SCORES.check_prediction_keys(predictions)
    if any(len(frame)!=scores['artifacts'][name].get('rows') for name,frame in predictions.items()):
        raise ValueError('economic prediction artifact row count changed')
    if any({'gross_return','label_end','label_start','matured','horizon'}.intersection(frame) for frame in predictions.values()):
        raise ValueError('economic account cannot consume prediction label columns')
    trading=artifacts['trading'];benchmark=artifacts['benchmark']
    returns=pd.read_parquet(trading['risk_returns'])
    calendar=pd.DatetimeIndex(pd.to_datetime(returns.index))
    context=pd.read_parquet(trading['context'])
    keys=['forecast_date','symbol'];context['forecast_date']=pd.to_datetime(context.forecast_date)
    cohort=predictions['baseline16'][keys].copy();cohort['forecast_date']=pd.to_datetime(cohort.forecast_date)
    if context.duplicated(keys).any() or not pd.MultiIndex.from_frame(cohort).isin(pd.MultiIndex.from_frame(context[keys])).all():
        raise ValueError('common20 predictions lack original observation execution context')
    versions.update(legacy_execution_model_signature=legacy_signature,economic_model_signature=model_signature(plan),
        trading_run_signature=summaries['trading']['run_signature'],
        execution_artifacts={name:{key:item['sha256'] for key,item in summaries[name]['artifacts'].items()}
            for name in ('trading','benchmark')})
    expected={name:{key:item['sha256'] for key,item in summary['artifacts'].items()} for name,summary in summaries.items()}
    stamps={name:{key:(path.stat().st_size,path.stat().st_mtime_ns) for key,path in paths.items()} for name,paths in artifacts.items()}
    prepared=SimpleNamespace(plan=plan,plan_path=plan_path,plan_sha256=sha(plan_path),sources=sources,
        directories=directories,versions=versions,predictions=predictions,artifacts=artifacts,
        loaded_artifact_sha256=expected,artifact_stamps=stamps,
        bars=pd.read_parquet(trading['native_bars']),returns=returns,context=context,calendar=calendar,
        actions=pd.DataFrame(json.loads(trading['actions'].read_text())),
        unresolved=json.loads(trading['unresolved_actions'].read_text()),
        lifecycle=pd.DataFrame(json.loads(trading['lifecycle'].read_text())),
        documented=pd.DataFrame(json.loads(trading['documented_exchanges'].read_text())),
        benchmark_bars=pd.read_parquet(benchmark['bars']),
        benchmark_actions=LEGACY.etf_actions(pd.read_parquet(benchmark['actions'])),
        benchmark_calendar=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(benchmark['calendar']).trade_date)))
    # 数据装配后再核字节，防止校验和读取之间的变化被归到错误版本。
    for name,paths in artifacts.items():
        for key,path in paths.items():
            if sha(path)!=expected[name][key]:raise ValueError('economic artifact changed during loading')
    return prepared


def verify_prepared(prepared):
    if sha(prepared.plan_path)!=prepared.plan_sha256:raise ValueError('released economic plan changed after loading')
    source_window(prepared.plan)
    for name,path in prepared.directories.items():
        if sha(path/'summary.json')!=prepared.versions[name+'_summary_sha256']:
            raise ValueError('economic account summary changed after loading: '+name)
    for name,paths in prepared.artifacts.items():
        for key,path in paths.items():
            stat=path.stat()
            if (stat.st_size,stat.st_mtime_ns)!=prepared.artifact_stamps[name][key] and sha(path)!=prepared.loaded_artifact_sha256[name][key]:
                raise ValueError('economic artifact changed after loading: '+name+'/'+key)


def parameters_for(name,prepared,*,capital=1000000,delay=0,slippage=None,max_adv=.01,cash_tax=None):
    plan=prepared.plan;spec=make_case(name,plan);c=plan['cost'];stock=spec['asset_type']=='stock'
    defaults=dict(capital=c['primary_capital'],delay=0,slippage=c['stock_one_way_slippage'] if stock else c['etf_one_way_slippage'],
        max_adv=.01,cash_tax=c['cash_dividend_tax_primary'] if stock else 0.)
    actual=dict(capital=capital,delay=delay,slippage=defaults['slippage'] if slippage is None else slippage,
        max_adv=max_adv,cash_tax=defaults['cash_tax'] if cash_tax is None else cash_tax)
    if not any(row['case']==name and dict(defaults,**row['arguments'])==actual for row in registered_specs(plan)):
        raise ValueError('unregistered economic account parameter combination')
    parameters=dict(initial_cash=float(capital),commission=c['commission'],min_commission=c['min_commission'],
        slippage=actual['slippage'],max_adv=max_adv,cash_rate=c['cash_rate'],asset_type=spec['asset_type'],
        cash_dividend_tax=actual['cash_tax'],stock_bonus_tax=actual['cash_tax'] if stock else 0.,retry_days=2)
    return spec,parameters,actual


def native_modules():
    base=ROOT/'studies/personal-active-quant'
    return tuple(imported('economic_native_'+name,base/(name+'.py')) for name in ('account','h1_validate','h1_market'))


def account_inputs(name,prepared,spec,options):
    p=prepared;plan=p.plan;observations=pd.DatetimeIndex(pd.to_datetime(p.predictions['baseline16'].forecast_date.unique())).sort_values()
    static=[];policy=None
    if spec['asset_type']=='stock':
        bars,actions,calendar=p.bars,p.actions,p.calendar
        policy=ScorePortfolioPolicy(p.predictions[spec['score_case']],p.context,p.returns,calendar,
            score_column=spec['score_column'],slippage=options['slippage'],delay_sessions=options['delay'],
            use_buffer=spec['use_buffer'],use_risk_overlay=spec['use_risk_overlay'])
    else:
        key='market' if name=='market-etf' else 'three_asset_reference'
        weights=plan['benchmarks'][key]['symbols']
        bars=p.benchmark_bars[p.benchmark_bars.symbol.isin(weights)]
        actions=p.benchmark_actions[p.benchmark_actions.symbol.isin(weights)]
        calendar=p.benchmark_calendar
        if name=='market-etf':
            returns=LEGACY.benchmark_risk_returns(bars,actions,calendar)
            dummy=pd.DataFrame([dict(forecast_date=day,symbol=symbol,score=weight) for day in observations for symbol,weight in weights.items()])
            def target(observed,view):
                return fixed_weight_target(weights,view.positions(),returns,calendar,observation_date=observed)
            policy=ScorePortfolioPolicy(dummy,None,None,calendar,slippage=options['slippage'],target_builder=target)
        else:
            dates=calendar[(calendar>=plan['evaluation']['start'])&(calendar<=plan['evaluation']['end'])]
            for day in pd.Series(dates,index=dates).groupby(dates.to_period('M')).first():
                static.append(dict(execution_date=day,observation_date=calendar[calendar.get_loc(day)-1],weights=weights))
    dates=calendar[(calendar>=plan['evaluation']['start'])&(calendar<=plan['evaluation']['end'])]
    return bars,actions,dates,static,policy


def reference_binding(name,prepared,parameters,dates):
    plan=prepared.plan
    return dict(case=name,parameters=parameters,evaluation=dict(plan['evaluation']),calendar_sha256=digest(list(dates)),
        benchmark_summary_sha256=prepared.versions['benchmark_summary_sha256'],
        benchmark_artifacts=prepared.versions['execution_artifacts']['benchmark'],
        benchmark_rule=plan['benchmarks']['market' if name=='market-etf' else 'three_asset_reference'],
        risk=plan['risk'] if name=='market-etf' else None,
        observation_dates_sha256=digest(sorted(pd.to_datetime(prepared.predictions['baseline16'].forecast_date.unique()))) if name=='market-etf' else None)


def read_frame(raw,name):
    try:return pd.read_csv(Path(raw)/(name+'.csv.gz'),float_precision='round_trip')
    except pd.errors.EmptyDataError:return pd.DataFrame()


def safe_audit(audit):
    result={key:audit[key] for key in ('all_passed','scope','checks','independent_price_check','not_checked') if key in audit}
    result['issues']=[{key:issue[key] for key in ('code','reason') if key in issue} for issue in audit.get('issues',[])]
    return result


def run_case(name,*,prepared,output,matrix_scenario=None,**arguments):
    verify_prepared(prepared)
    spec,parameters,options=parameters_for(name,prepared,**arguments)
    if matrix_scenario is not None:
        if matrix_scenario not in registered_specs(prepared.plan) or matrix_scenario['case']!=name:
            raise ValueError('unregistered economic matrix scenario')
        expected=parameters_for(name,prepared,**matrix_scenario['arguments'])[1]
        if digest(expected)!=digest(parameters):raise ValueError('matrix scenario parameters differ from account')
    output=Path(output)
    if not output.resolve().is_relative_to(data_path('quant-research/experiments').resolve()):
        raise ValueError('private economic experiment output required')
    if any(output.resolve()==path.resolve() or output.resolve() in path.resolve().parents
            or path.resolve() in output.resolve().parents for path in prepared.directories.values()):
        raise ValueError('output overlaps immutable inputs')
    output.mkdir(parents=True,exist_ok=True)
    for name_old in ('raw','manifest.json','validation.json','failure.json'):
        path=output/name_old
        if path.is_dir():shutil.rmtree(path)
        elif path.exists():path.unlink()
    def fail(reason,details):
        if (output/'raw').exists():shutil.rmtree(output/'raw')
        result=dict(status='input-or-execution-validation-failed',case=name,reason=reason,details=plain(details),
            parameters=parameters,input_versions=prepared.versions)
        write_json(output/'failure.json',result);return result
    native,validation,market=native_modules()
    bars,actions,dates,static,policy=account_inputs(name,prepared,spec,options)
    stock=spec['asset_type']=='stock'
    try:
        account=native.run_account(bars,dates,static,actions=actions,lifecycle_events=prepared.documented if stock else None,
            policy_step=policy,policy_symbols=policy.policy_symbols if policy else None,**parameters)
    except (native.EntitlementInputError,native.LifecycleInputError,native.ShareCreditInputError) as error:
        return fail(type(error).__name__,error.audit)
    raw=output/'raw';raw.mkdir()
    for table,frame in account.items():
        if isinstance(frame,pd.DataFrame):frame.to_csv(raw/(table+'.csv.gz'),index=False)
    if policy:
        for table,rows in policy.logs.items():pd.DataFrame(rows).to_csv(raw/('policy-'+table+'.csv.gz'),index=False)
    held=read_frame(raw,'holdings');trades=read_frame(raw,'trades')
    conflicts=market.audit_held_action_conflicts(held,prepared.unresolved,dates) if stock else pd.DataFrame()
    life=market.audit_held_lifecycle_events(held,prepared.lifecycle,dates,executed_lifecycle=read_frame(raw,'lifecycle')) if stock else pd.DataFrame()
    life=life[life.blocks_confirmation] if len(life) else life
    quotes=market.audit_executed_quote_validity(trades,bars)
    if len(conflicts) or len(life) or len(quotes):
        return fail('actual-held-path-unresolved',dict(actions=conflicts.to_dict('records'),lifecycle=life.to_dict('records'),quotes=quotes.to_dict('records')))
    checked=validation.validate_account(raw,parameters=parameters,expected_metrics=account['metrics'],raw_bars=bars,
        source_actions=actions,require_full=True)
    if not checked['all_passed']:return fail('independent-ledger-failed',safe_audit(checked))
    verify_prepared(prepared)
    write_json(output/'validation.json',checked)
    result=dict(status='passed-independent-economic-account',case=name,parameters=parameters,metrics=account['metrics'],
        plan_sha256=prepared.plan_sha256,accepted_model_input=prepared.plan['accepted_full_input'],
        input_versions=prepared.versions,execution_source_window_sha256=prepared.sources,
        score_case=spec.get('score_case'),score_column=spec.get('score_column'),
        outer_predictions_sha256=prepared.loaded_artifact_sha256['scores'][spec['score_case']] if stock else None,
        loaded_artifact_sha256=prepared.loaded_artifact_sha256,
        matrix_scenario=matrix_scenario,validation_sha256=sha(output/'validation.json'),
        raw_artifact_sha256={path.name:sha(path) for path in sorted(raw.iterdir())},adoption=False)
    if not stock:result['reference_binding']=reference_binding(name,prepared,parameters,dates)
    write_local_result_manifest(output,result,source_paths=[ROOT/path for path in REQUIRED_SOURCES],repo_root=ROOT)
    return json.loads((output/'manifest.json').read_text())


def try_signal(folder,scenario,*,prepared):
    """严格续接同一已过信号账户；只重审证据，不调用原生资金执行器。"""
    verify_prepared(prepared)
    if scenario not in registered_specs(prepared.plan) or scenario['group']=='reference':
        raise ValueError('unregistered signal resume scenario')
    name=scenario['case']
    spec,parameters,options=parameters_for(name,prepared,**scenario['arguments'])
    folder=Path(folder);manifest=folder/'manifest.json';audit_path=folder/'validation.json';raw=folder/'raw'
    if not manifest.is_file() or not audit_path.is_file() or (folder/'failure.json').exists():return None
    try:
        previous=json.loads(manifest.read_text())
        expected=dict(case=name,matrix_scenario=scenario,parameters=parameters,plan_sha256=prepared.plan_sha256,
            source=local_code_source([ROOT/path for path in REQUIRED_SOURCES],repo_root=ROOT),
            execution_source_window_sha256=prepared.sources,accepted_model_input=prepared.plan['accepted_full_input'],
            input_versions=prepared.versions,loaded_artifact_sha256=prepared.loaded_artifact_sha256,
            score_case=spec['score_case'],score_column=spec['score_column'],
            outer_predictions_sha256=prepared.loaded_artifact_sha256['scores'][spec['score_case']],adoption=False)
        if previous.get('status')!='passed-independent-economic-account' or any(
                digest(previous.get(key))!=digest(value) for key,value in expected.items()):return None
        raw_hashes=previous.get('raw_artifact_sha256')
        required={name+'.csv.gz' for name in ('equity','orders','trades','cash','holdings','actions','plans',
            'receivables','lifecycle','policy-plans','policy-targets','policy-events')}
        if (not isinstance(raw_hashes,dict) or not required.issubset(raw_hashes) or not raw.is_dir()
                or {path.name for path in raw.iterdir()}!=set(raw_hashes)
                or any(sha(raw/filename)!=fingerprint for filename,fingerprint in raw_hashes.items())
                or sha(audit_path)!=previous.get('validation_sha256')):return None
        saved=json.loads(audit_path.read_text())
        if saved.get('all_passed') is not True or saved.get('scope')!='full-ledger' or saved.get('reported_metrics_checked') is not True:
            return None
        _,validation,market=native_modules()
        bars,actions,dates,_,_=account_inputs(name,prepared,spec,options)
        held=read_frame(raw,'holdings');trades=read_frame(raw,'trades')
        conflicts=market.audit_held_action_conflicts(held,prepared.unresolved,dates)
        life=market.audit_held_lifecycle_events(held,prepared.lifecycle,dates,executed_lifecycle=read_frame(raw,'lifecycle'))
        life=life[life.blocks_confirmation] if len(life) else life
        if len(conflicts) or len(life) or len(market.audit_executed_quote_validity(trades,bars)):return None
        actual=pd.DatetimeIndex(pd.to_datetime(read_frame(raw,'equity').trade_date))
        if not actual.equals(dates):return None
        checked=validation.validate_account(raw,parameters=parameters,expected_metrics=previous.get('metrics'),
            raw_bars=bars,source_actions=actions,require_full=True)
        if checked.get('all_passed') is not True or digest(checked)!=digest(saved):return None
        verify_prepared(prepared)
        return dict(previous,signal_reused=True)
    except (OSError,ValueError,KeyError,TypeError,EOFError):
        return None


def try_reference(folder,name,*,prepared,capital):
    """旧参考没有完整绑定时拒绝复用；矩阵真实重跑并另记数量。"""
    verify_prepared(prepared)
    spec,parameters,options=parameters_for(name,prepared,capital=capital)
    if spec['asset_type']!='etf':raise ValueError('reference reuse only supports registered ETFs')
    folder=Path(folder);manifest=folder/'manifest.json';raw=folder/'raw'
    if not manifest.is_file():return None
    previous=json.loads(manifest.read_text())
    bars,actions,dates,_,_=account_inputs(name,prepared,spec,options)
    if (previous.get('status')!='passed-independent-economic-account'
            or previous.get('reference_binding')!=reference_binding(name,prepared,parameters,dates)
            or previous.get('execution_source_window_sha256')!=prepared.sources
            or not previous.get('raw_artifact_sha256') or not raw.is_dir()
            or {path.name for path in raw.iterdir()}!=set(previous['raw_artifact_sha256'])):
        return None
    if any(sha(raw/filename)!=fingerprint for filename,fingerprint in previous['raw_artifact_sha256'].items()):return None
    _,validation,market=native_modules()
    checked=validation.validate_account(raw,parameters=parameters,expected_metrics=previous.get('metrics'),
        raw_bars=bars,source_actions=actions,require_full=True)
    actual=pd.DatetimeIndex(pd.to_datetime(read_frame(raw,'equity').trade_date))
    if (not checked['all_passed'] or not actual.equals(dates)
            or len(market.audit_executed_quote_validity(read_frame(raw,'trades'),bars))):return None
    return dict(previous,reference_reused=True,original_source=previous['source'],original_manifest_sha256=sha(manifest),
        reuse_independent_validation=safe_audit(checked),reuse_verifier_source_sha256=sha(Path(__file__)))


def publish_reference_reuse(result,source,output):
    """复用保留精确财富表与原来源，后续汇总不依赖机器上的隐式旧目录。"""
    source,output=Path(source),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if source.resolve()!=output.resolve():
        raw=output/'raw'
        if raw.exists():shutil.rmtree(raw)
        shutil.copytree(source/'raw',raw)
    for filename,expected in result['raw_artifact_sha256'].items():
        if sha(output/'raw'/filename)!=expected:raise ValueError('copied reference artifact changed')
    write_json(output/'validation.json',result['reuse_independent_validation'])
    result=dict(result,validation_sha256=sha(output/'validation.json'))
    write_json(output/'reuse-reference.json',dict(original_manifest_sha256=result['original_manifest_sha256'],
        original_source=result['original_source'],raw_directory='raw',raw_artifact_sha256=result['raw_artifact_sha256'],
        verifier_source_sha256=result['reuse_verifier_source_sha256']))
    write_local_result_manifest(output,result,source_paths=[ROOT/path for path in REQUIRED_SOURCES],repo_root=ROOT)
    return json.loads((output/'manifest.json').read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--case',default='augmented20-selected')
    parser.add_argument('--plan',type=Path,default=HERE/'economic-net-plan.json')
    base=data_path('quant-research/experiments/factor-research')
    parser.add_argument('--trading-input',type=Path,default=base/'trading-inputs')
    parser.add_argument('--scores',type=Path,default=base/'economic-matched-scores')
    parser.add_argument('--benchmark',type=Path,default=base/'benchmark-inputs')
    parser.add_argument('--output',type=Path,default=base/'economic-accounts')
    parser.add_argument('--capital',type=int,default=1000000)
    parser.add_argument('--delay',type=int,default=0);parser.add_argument('--slippage',type=float)
    parser.add_argument('--participation',type=float,default=.01);parser.add_argument('--tax',type=float)
    args=parser.parse_args()
    if not args.execute:
        plan=json.loads(args.plan.read_text());print(json.dumps(dict(status=plan['status'],executed_accounts=0,real_target_values_read=False)));return
    prepared=prepare_inputs(plan_path=args.plan,trading_dir=args.trading_input,scores_dir=args.scores,benchmark_dir=args.benchmark)
    result=run_case(args.case,prepared=prepared,output=args.output/args.case,capital=args.capital,
        delay=args.delay,slippage=args.slippage,max_adv=args.participation,cash_tax=args.tax)
    print(json.dumps(dict(status=result['status'],case=args.case)))


if __name__=='__main__':main()
