"""经济组合的双版本接线与真实账本门；仅使用合成行情和预测。"""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest


ROOT=Path(__file__).resolve().parents[1]


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def module():
    return imported('economic_account_test',ROOT/'studies/factor-research/run_economic_accounts.py')


def fixture(tmp_path,monkeypatch):
    tools=imported('economic_old_synthetic_fixture',ROOT/'tests/test_factor_strategy_account.py')
    _,old,args=tools.fixture(tmp_path)
    m=module()
    plan=json.loads((ROOT/'studies/factor-research/economic-net-plan.json').read_text())
    plan['evaluation']['end']=old['evaluation']['end']
    plan['accepted_full_input']={'initial':{'run_signature':'synthetic'},'economic':{'run_signature':'new-financial-model'}}
    plan['source_freeze']={'algorithm_sources':{name:m.sha(ROOT/name) for name in m.REQUIRED_SOURCES},'execution_inputs':{
        'trading_summary_sha256':m.sha(args['trading_dir']/'summary.json')}}
    # 真实合成ETF输入同样通过原生路径；不读取仓库行情或目标。
    dates=pd.bdate_range('2022-09-01',periods=100)
    symbols=['SH510300','SH510500','SH511010','SH518880']
    bars=pd.concat([pd.DataFrame(dict(symbol=s,trade_date=dates,open=10.,close=10.,volume=1000000.,
        paused=False,buy_blocked=False,sell_blocked=False)) for s in symbols])
    artifacts={}
    for key,value in {'bars':bars,'calendar':pd.DataFrame({'trade_date':dates}),
            'actions':pd.DataFrame(columns=['symbol','ex_date','cash_per_share','share_multiplier'])}.items():
        path=args['benchmark_dir']/(key+'.parquet');value.to_parquet(path)
        artifacts[key]={'path':path.name,'sha256':m.sha(path)}
    summary=args['benchmark_dir']/'summary.json'
    summary.write_text(json.dumps(dict(confirmation_ready=True,artifacts=artifacts)))
    old['freeze_binding']['benchmark_summary_sha256']=m.sha(summary)
    plan['source_freeze']['execution_inputs']['benchmark_summary_sha256']=m.sha(summary)
    old['freeze_binding']['initial_panel_signature']='synthetic'
    old_path=tmp_path/'original-contract.json';old_path.write_text(json.dumps(old))
    plan['inherited_execution']['sha256']=m.sha(old_path)
    plan_path=tmp_path/'economic-plan.json';plan_path.write_text(json.dumps(plan))
    original=pd.read_parquet(args['scores_dir']/'all.parquet')
    artifacts={}
    for name in m.SCORES.CASES:
        path=args['scores_dir']/(name+'.parquet');original.to_parquet(path,index=False)
        artifacts[name]={'path':path.name,'sha256':m.sha(path),'rows':len(original)}
    score_summary=dict(status='complete-matched-outer-predictions-unscored',artifacts=artifacts,
        strategy_contract_sha256=m.sha(plan_path),input_signature=m.model_signature(plan),
        accepted_input=plan['accepted_full_input'],source_freeze=plan['source_freeze'],
        outer_targets_scored=False,account_returns_computed=False)
    (args['scores_dir']/'summary.json').write_text(json.dumps(score_summary))
    monkeypatch.setattr(m.SCORES,'load_release',lambda _:None)
    monkeypatch.setattr(m.SCORES,'repo_artifact',lambda *a:old_path)
    monkeypatch.setattr(m,'data_path',lambda _:tmp_path)
    return m,plan,dict(plan_path=plan_path,trading_dir=args['trading_dir'],scores_dir=args['scores_dir'],
        benchmark_dir=args['benchmark_dir']),tmp_path/'result'


def test_unreleased_account_entry_stops_before_reading_execution_or_prediction_data(tmp_path,monkeypatch):
    m=module();plan=tmp_path/'unreleased-net-plan.json'
    value=json.loads((ROOT/'studies/factor-research/economic-net-plan.json').read_text())
    value['execution_authorized']=False
    plan.write_text(json.dumps(value))
    monkeypatch.setattr(m.pd,'read_parquet',lambda *a,**k:pytest.fail('must stop before data read'))
    with pytest.raises(ValueError,match='freeze'):
        m.prepare_inputs(plan_path=plan,trading_dir=tmp_path,scores_dir=tmp_path,benchmark_dir=tmp_path)


@pytest.mark.parametrize('name',['baseline16-simple','baseline16-selected','augmented20-simple',
    'augmented20-selected','drop-investment-selected','augmented20-selected-no-buffer',
    'augmented20-selected-no-risk-overlay','market-etf','three-asset-monthly-reference'])
def test_registered_economic_mapping_runs_real_native_and_published_full_ledger(tmp_path,monkeypatch,name):
    m,plan,kwargs,out=fixture(tmp_path,monkeypatch)
    prepared=m.prepare_inputs(**kwargs)
    result=m.run_case(name,prepared=prepared,output=out)
    assert result['status']=='passed-independent-economic-account'
    assert result['input_versions']['legacy_execution_model_signature']=='synthetic'
    assert result['input_versions']['economic_model_signature']==m.model_signature(plan)
    assert result['input_versions']['economic_model_signature']!='synthetic'
    assert result['accepted_model_input']==plan['accepted_full_input']
    assert result['adoption'] is False
    checked=json.loads((out/'validation.json').read_text())
    assert checked['all_passed'] and checked['scope']=='full-ledger'
    assert (out/'raw/orders.csv.gz').is_file()
    trades=pd.read_csv(out/'raw/trades.csv.gz')
    assert len(trades)>0
    assert trades.filled_shares.mod(100).eq(0).all()


@pytest.mark.parametrize('damage',['legacy-summary','new-model','case-cohort','case-eligibility','score-artifact','execution-binding'])
def test_execution_and_new_model_identity_cannot_be_substituted(tmp_path,monkeypatch,damage):
    m,_,kwargs,_=fixture(tmp_path,monkeypatch)
    path=kwargs['scores_dir']/'summary.json';value=json.loads(path.read_text())
    if damage=='legacy-summary':
        path=kwargs['trading_dir']/'summary.json';path.write_text(path.read_text()+'\n')
    elif damage=='new-model':
        value['input_signature']='synthetic';path.write_text(json.dumps(value))
    elif damage=='score-artifact':
        (kwargs['scores_dir']/'baseline16.parquet').write_bytes(b'changed')
    elif damage=='execution-binding':
        plan=json.loads(kwargs['plan_path'].read_text());plan['source_freeze']['execution_inputs']['trading_summary_sha256']='0'*64
        kwargs['plan_path'].write_text(json.dumps(plan))
    else:
        part=kwargs['scores_dir']/'baseline16.parquet'
        frame=pd.read_parquet(part)
        if damage=='case-eligibility':frame.loc[0,'feature_eligible']=False
        else:frame=frame.iloc[:1]
        frame.to_parquet(part,index=False)
        value['artifacts']['baseline16']['sha256']=m.sha(part);path.write_text(json.dumps(value))
    with pytest.raises(ValueError):m.prepare_inputs(**kwargs)


def test_failing_published_ledger_never_exports_wealth(tmp_path,monkeypatch):
    m,_,kwargs,out=fixture(tmp_path,monkeypatch);prepared=m.prepare_inputs(**kwargs)
    original=m.native_modules
    def modules():
        native,audit,market=original()
        audit.validate_account=lambda *a,**k:dict(all_passed=False,scope='full-ledger',
            checks={'cash':False},issues=[{'code':'reported-metric','metric':'sharpe','recomputed':987.,'reported':.8}],
            metrics_recomputed={'sharpe':987.})
        return native,audit,market
    monkeypatch.setattr(m,'native_modules',modules)
    result=m.run_case('augmented20-selected',prepared=prepared,output=out)
    assert result['status']=='input-or-execution-validation-failed'
    text=(out/'failure.json').read_text()
    assert 'metrics_recomputed' not in text and 'sharpe' not in text
    assert json.loads(text)['details']['checks']=={'cash':False}
    assert not (out/'manifest.json').exists() and not (out/'raw').exists()


def test_unregistered_case_and_parameter_combinations_are_rejected(tmp_path,monkeypatch):
    m,_,kwargs,out=fixture(tmp_path,monkeypatch);prepared=m.prepare_inputs(**kwargs)
    for name,options in [('all-selected',{}),('augmented20-simple',{'slippage':.003}),
                         ('augmented20-selected',{'capital':123456})]:
        with pytest.raises(ValueError,match='registered'):
            m.run_case(name,prepared=prepared,output=out,**options)


def test_reference_reuse_requires_exact_binding_raw_files_and_fresh_independent_audit(tmp_path,monkeypatch):
    m,_,kwargs,out=fixture(tmp_path,monkeypatch);prepared=m.prepare_inputs(**kwargs)
    first=m.run_case('market-etf',prepared=prepared,output=out)
    reused=m.try_reference(out,'market-etf',prepared=prepared,capital=1000000)
    assert reused['status']=='passed-independent-economic-account' and reused['reference_reused']
    assert reused['original_source']==first['source']
    path=out/'raw/equity.csv.gz'
    frame=pd.read_csv(path);frame.loc[0,'cash']+=1.;frame.to_csv(path,index=False)
    assert m.try_reference(out,'market-etf',prepared=prepared,capital=1000000) is None
    assert m.try_reference(out,'market-etf',prepared=prepared,capital=300000) is None


@pytest.mark.parametrize('group,key',[('scores','baseline16'),('trading','native_bars'),('benchmark','bars')])
def test_loaded_memory_cannot_be_mislabelled_as_a_changed_disk_artifact(tmp_path,monkeypatch,group,key):
    m,_,kwargs,out=fixture(tmp_path,monkeypatch);prepared=m.prepare_inputs(**kwargs)
    path=prepared.artifacts[group][key]
    path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='artifact changed after loading'):
        m.run_case('augmented20-selected',prepared=prepared,output=out)
    assert not (out/'manifest.json').exists()


def test_old_source_window_cannot_reuse_an_otherwise_matching_reference(tmp_path,monkeypatch):
    m,_,kwargs,out=fixture(tmp_path,monkeypatch);prepared=m.prepare_inputs(**kwargs)
    m.run_case('market-etf',prepared=prepared,output=out)
    path=out/'manifest.json';result=json.loads(path.read_text())
    result['execution_source_window_sha256']['studies/personal-active-quant/account.py']='0'*64
    path.write_text(json.dumps(result))
    assert m.try_reference(out,'market-etf',prepared=prepared,capital=1000000) is None


def test_reused_reference_is_published_with_exact_raw_and_original_source(tmp_path,monkeypatch):
    m,_,kwargs,out=fixture(tmp_path,monkeypatch);prepared=m.prepare_inputs(**kwargs)
    first=m.run_case('market-etf',prepared=prepared,output=out)
    reused=m.try_reference(out,'market-etf',prepared=prepared,capital=1000000)
    destination=tmp_path/'reference-copy'
    copied=m.publish_reference_reuse(reused,out,destination)
    assert copied['original_source']==first['source']
    assert copied['raw_artifact_sha256']==first['raw_artifact_sha256']
    for name,fingerprint in first['raw_artifact_sha256'].items():assert m.sha(destination/'raw'/name)==fingerprint
    assert json.loads((destination/'reuse-reference.json').read_text())['raw_directory']=='raw'


@pytest.mark.parametrize('arguments',[{'slippage':.003},{'delay':2},{'capital':100000}])
def test_registered_stress_and_capacity_use_their_own_native_parameters(tmp_path,monkeypatch,arguments):
    m,_,kwargs,out=fixture(tmp_path,monkeypatch);prepared=m.prepare_inputs(**kwargs)
    result=m.run_case('augmented20-selected',prepared=prepared,output=out,**arguments)
    assert result['status']=='passed-independent-economic-account'
    if 'slippage' in arguments:assert result['parameters']['slippage']==.003
    if 'capital' in arguments:assert result['parameters']['initial_cash']==100000
    if 'delay' in arguments:
        trades=pd.read_csv(out/'raw/trades.csv.gz')
        assert trades.trade_date.min()=='2023-01-11'


def test_reference_requires_fresh_physical_pass_even_with_matching_source_and_hashes(tmp_path,monkeypatch):
    m,_,kwargs,out=fixture(tmp_path,monkeypatch);prepared=m.prepare_inputs(**kwargs)
    m.run_case('market-etf',prepared=prepared,output=out)
    original=m.native_modules
    def modules():
        native,audit,market=original();audit.validate_account=lambda *a,**k:{'all_passed':False}
        return native,audit,market
    monkeypatch.setattr(m,'native_modules',modules)
    assert m.try_reference(out,'market-etf',prepared=prepared,capital=1000000) is None


def signal_scenario(m,plan):
    return next(row for row in m.registered_specs(plan) if row['case']=='augmented20-selected' and not row['arguments'])


@pytest.mark.parametrize('damage',['case','scenario','parameters','plan','source','source-window','input-version',
    'accepted-input','loaded-artifact','prediction','raw','raw-with-updated-hash','missing-raw-proof',
    'validation','validation-with-updated-hash','missing-validation','missing-validation-sha','audit-shape','metrics',
    'failed-manifest','failure-record','adoption'])
def test_signal_resume_rejects_changed_or_missing_evidence(tmp_path,monkeypatch,damage):
    m,plan,kwargs,out=fixture(tmp_path,monkeypatch);prepared=m.prepare_inputs(**kwargs)
    row=signal_scenario(m,plan)
    m.run_case(row['case'],prepared=prepared,output=out,matrix_scenario=row)
    manifest=out/'manifest.json';value=json.loads(manifest.read_text())
    if damage=='case':value['case']='baseline16-selected'
    elif damage=='scenario':value['matrix_scenario']['arguments']={'max_adv':.005}
    elif damage=='parameters':value['parameters']['cash_rate']=.01
    elif damage=='plan':value['plan_sha256']='0'*64
    elif damage=='source':value['source']['files']=value['source']['files'][1:]
    elif damage=='source-window':value['execution_source_window_sha256']['studies/personal-active-quant/account.py']='0'*64
    elif damage=='input-version':value['input_versions']['scores_summary_sha256']='0'*64
    elif damage=='accepted-input':value['accepted_model_input']['economic']['run_signature']='different'
    elif damage=='loaded-artifact':value['loaded_artifact_sha256']['scores']['augmented20']='0'*64
    elif damage=='prediction':value['outer_predictions_sha256']='0'*64
    elif damage in {'raw','raw-with-updated-hash'}:
        path=out/'raw/cash.csv.gz';frame=pd.read_csv(path);frame.loc[0,'cash_after']+=1.;frame.to_csv(path,index=False)
        if damage.endswith('updated-hash'):value['raw_artifact_sha256'][path.name]=m.sha(path)
    elif damage=='missing-raw-proof':value.pop('raw_artifact_sha256')
    elif damage in {'validation','validation-with-updated-hash','audit-shape'}:
        path=out/'validation.json';audit=json.loads(path.read_text())
        if damage=='audit-shape':audit['checks']['not-in-the-saved-physical-audit']=True
        else:audit['all_passed']=False
        path.write_text(json.dumps(audit))
        if damage!='validation':value['validation_sha256']=m.sha(path)
    elif damage=='missing-validation':(out/'validation.json').unlink()
    elif damage=='missing-validation-sha':value.pop('validation_sha256')
    elif damage=='metrics':value['metrics']['annualized_return']+=1.
    elif damage=='failed-manifest':value['status']='input-or-execution-validation-failed'
    elif damage=='adoption':value['adoption']=True
    else:(out/'failure.json').write_text('{}')
    manifest.write_text(json.dumps(value))
    assert m.try_signal(out,row,prepared=prepared) is None


def test_signal_resume_needs_fresh_full_audit_even_with_all_saved_hashes(tmp_path,monkeypatch):
    m,plan,kwargs,out=fixture(tmp_path,monkeypatch);prepared=m.prepare_inputs(**kwargs)
    row=signal_scenario(m,plan)
    m.run_case(row['case'],prepared=prepared,output=out,matrix_scenario=row)
    original=m.native_modules
    def modules():
        native,audit,market=original();audit.validate_account=lambda *a,**k:{'all_passed':False}
        return native,audit,market
    monkeypatch.setattr(m,'native_modules',modules)
    assert m.try_signal(out,row,prepared=prepared) is None
