"""原60格剩余两阶段的冻结门、严格成熟读取与固定m=60；全部Y为合成。"""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


ROOT=Path(__file__).resolve().parents[1]


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def module():return imported('full_economic_diagnostics_test',ROOT/'studies/factor-research/evaluate_economic_full_factors.py')


def development():return json.loads((ROOT/'studies/factor-research/economic-development-plan.json').read_text())


def prefix(m,plan):
    rows=m.LEGACY.trial_ledger(plan)
    for index,row in enumerate(rows[:20]):row.update(execution_status='executed-inference-defined',p_value=(index+1)/100)
    return rows


def synthetic():
    tools=imported('full_economic_old_diagnostics_fixture',ROOT/'tests/test_economic_factor_diagnostics.py')
    _,plan,old,new,context,labels=tools.synthetic(n=60)
    frames=[]
    for frame in (old,new,context,labels):
        later=frame.copy(deep=True)
        for field in ('forecast_date','available_at','decision_at','label_end'):
            if field in later:later[field]=later[field].map(lambda value:value+pd.DateOffset(years=3))
        frames.append(pd.concat([frame,later],ignore_index=True))
    return plan,*frames


def test_full_gate_rejects_before_any_model_or_target_input(tmp_path,monkeypatch):
    m=module()
    plan=json.loads((ROOT/'studies/factor-research/economic-net-plan.json').read_text())
    plan['execution_authorized']=False
    unreleased=tmp_path/'unreleased-net-plan.json'
    unreleased.write_text(json.dumps(plan))
    monkeypatch.setattr(m.pd,'read_parquet',lambda *a,**kw:pytest.fail('no input before full procedure freeze'))
    with pytest.raises(ValueError,match='freeze'):
        m.load_release(unreleased)


@pytest.mark.parametrize('damage',[None,'missing-source','changed-prefix','changed-definition-path'])
def test_diagnostic_release_binds_readonly_original_plan_prefix_and_full_source(tmp_path,monkeypatch,damage):
    m=module();monkeypatch.setattr(m.SCORES,'load_release',lambda _:None)
    sources={name:m.sha(ROOT/name) for name in m.REQUIRED_SOURCES}
    bindings={key:dict(path=name,sha256=m.sha(ROOT/name)) for key,name in m.REFERENCES.items()}
    if damage=='missing-source':sources.pop(m.REQUIRED_SOURCES[0])
    elif damage=='changed-prefix':bindings['prefix_ledger']['sha256']='0'*64
    elif damage=='changed-definition-path':bindings['development_plan']['path']='other-plan.json'
    plan=tmp_path/'synthetic-net.json'
    plan.write_text(json.dumps(dict(evaluation={'start':'2023-01-01','end':'2026-10-23'},
        source_freeze=dict(algorithm_sources=sources,diagnostic_bindings=bindings))))
    if damage:
        with pytest.raises(ValueError):m.load_release(plan)
    else:
        release=m.load_release(plan)
        assert len(release.prefix_ledger)==60
        assert sum(r['execution_status']!='not-run' for r in release.prefix_ledger)==20


def test_stage_adaptation_preserves_priors_exact_twenty_and_original_prefix_scope():
    m=module();plan=development();before=deepcopy(plan)
    training=m.stage_plan(plan,'full-training-development')
    outer=m.stage_plan(plan,'full-outer-retrospective')
    assert training['timing']==plan['timing']
    assert outer['timing']['forecast_start']=='2023-01-01' and outer['timing']['forecast_end']=='2026-10-23'
    assert outer['timing']['label_end_strictly_before']=='2026-10-23T23:59:59.999999+08:00'
    assert training['factors']==outer['factors']==plan['factors']
    assert training['trials']==outer['trials']==plan['trials'] and len(training['trials'])==20
    assert plan==before and plan['scope']['symbols']==568


def test_two_stage_pure_diagnostics_keep_common_x_and_all_twenty_cells():
    m=module();plan,old,new,context,labels=synthetic()
    new.loc[0,['value','feature_status']]=[np.nan,'missing_component']
    shared=m.LEGACY.prepare_predictors(old,new,context,plan);before=shared['context'].copy(deep=True)
    results={}
    for stage in m.STAGES:
        runtime=m.stage_plan(plan,stage);prepared=m.slice_predictors(shared,runtime)
        results[stage]=m.LEGACY.analyze(prepared,labels,runtime)
        assert len(results[stage]['estimates'])==40 and len(results[stage]['per_date'])==40
        assert sum(r['execution_status']!='not-run' for r in results[stage]['ledger'])==20
    pd.testing.assert_frame_equal(before,shared['context'])
    original=prefix(m,plan);snapshot=deepcopy(original)
    merged=m.merge_ledger(original,results,plan)
    assert original==snapshot and len(merged['ledger'])==60
    assert merged['executed_hypotheses']==60 and merged['undefined_hypotheses']==40
    assert merged['by_m']==60
    assert all(row['by_q'] is None for row in merged['ledger'] if row['execution_status']=='executed-inference-undefined')


def test_by_uses_fixed_sixty_even_with_only_three_defined_p_values():
    m=module();plan=development();rows=m.LEGACY.trial_ledger(plan)
    for row in rows:row.update(execution_status='executed-inference-undefined')
    for row,p in zip(rows,[.0001,.002,.5]):row.update(execution_status='executed-inference-defined',p_value=p)
    result=m.adjust_complete_ledger(rows,plan);harmonic=sum(1/k for k in range(1,61))
    assert result['by_m']==60 and result['defined_hypotheses']==3
    assert result['ledger'][0]['by_q']==pytest.approx(.0001*60*harmonic)
    assert result['ledger'][1]['by_q']==pytest.approx(.002*60*harmonic/2)
    assert result['ledger'][2]['by_q']==1.
    assert all(r['p_value'] is None and r['by_q'] is None for r in result['ledger'][3:])


def test_any_unrun_cell_keeps_every_q_null_and_never_imputes_missing_p():
    m=module();plan=development();rows=prefix(m,plan)
    rows[0]['by_q']=.001
    result=m.adjust_complete_ledger(rows,plan)
    assert result['executed_hypotheses']==20 and result['not_run_hypotheses']==40
    assert result['multiplicity_status']=='pending-full-sixty-ledger'
    assert all(r['by_q'] is None for r in result['ledger'])
    assert all(r['p_value'] is None for r in result['ledger'][20:])


@pytest.mark.parametrize('damage',['duplicate','missing','unknown-stage','defined-null','undefined-number'])
def test_incomplete_or_fabricated_ledger_states_are_rejected(damage):
    m=module();plan=development();rows=prefix(m,plan)
    if damage=='duplicate':rows[-1]=deepcopy(rows[0])
    elif damage=='missing':rows=rows[:-1]
    elif damage=='unknown-stage':rows[-1]['stage']='invented-stage'
    elif damage=='defined-null':rows[0]['p_value']=None
    else:rows[0].update(execution_status='executed-inference-undefined',p_value=.5)
    with pytest.raises(ValueError):m.adjust_complete_ledger(rows,plan)


@pytest.mark.parametrize('stage',['full-training-development','full-outer-retrospective'])
def test_metadata_precedes_mature_y_and_cutoff_equal_or_future_values_do_not_enter(tmp_path,monkeypatch,stage):
    m=module();runtime=m.stage_plan(development(),stage);t=runtime['timing']
    observed=pd.Timestamp('2020-12-01' if stage=='full-training-development' else '2026-09-01')
    cutoff=pd.Timestamp(t['label_end_strictly_before']).tz_convert('Asia/Shanghai')
    frame=pd.DataFrame(dict(symbol=['A','B','C'],forecast_date=observed,horizon=20,
        label_end=[cutoff-pd.Timedelta(days=1),cutoff,cutoff+pd.Timedelta(days=1)],
        status='ok',matured=True,reason_codes=[[],[],[]],gross_return=[.1,999.,888.]))
    frame['label_end']=frame.label_end.astype('datetime64[ns, Asia/Shanghai]')
    path=tmp_path/'synthetic-labels.parquet';frame.to_parquet(path,index=False)
    reader=m.pd.read_parquet;calls=[]
    def read(*args,**kwargs):calls.append(kwargs);return reader(*args,**kwargs)
    monkeypatch.setattr(m.pd,'read_parquet',read)
    result=m.read_stage_labels([(path,m.sha(path))],runtime)
    assert 'gross_return' not in calls[0]['columns'] and 'gross_return' in calls[1]['columns']
    assert len(result)==3 and result.gross_return.notna().sum()==1
    assert result.iloc[0].gross_return==.1
    assert result.iloc[1:].status.eq('not_matured').all()
    assert any(field=='label_end' and op=='<' for field,op,_ in calls[1]['filters'])


def test_outer_cross_year_labels_use_final_registered_asof_without_new_yearly_tests(tmp_path):
    m=module();runtime=m.stage_plan(development(),'full-outer-retrospective')
    frame=pd.DataFrame([dict(symbol='A',forecast_date=pd.Timestamp('2023-12-20'),horizon=20,
        label_end=pd.Timestamp('2024-01-22T09:30:00+08:00'),status='ok',matured=True,reason_codes=[],gross_return=.2)])
    path=tmp_path/'synthetic-labels.parquet';frame.to_parquet(path,index=False)
    result=m.read_stage_labels([(path,m.sha(path))],runtime)
    assert result.gross_return.iloc[0]==.2 and result.matured.iloc[0]


def test_execute_persists_all_x_before_y_keeps_old_twenty_and_exports_pending_sixty(tmp_path,monkeypatch):
    m=module();plan,old,new,context,labels=synthetic()
    shared=m.LEGACY.prepare_predictors(old,new,context,plan)
    path=tmp_path/'synthetic-labels.parquet';labels.to_parquet(path,index=False)
    net=tmp_path/'net.json';net.write_text('{}')
    release=SimpleNamespace(development=plan,prefix_ledger=prefix(m,plan),net_plan={},plan_sha256=m.sha(net),
        plan_path=net,bound_files={net:m.sha(net)},binding_identity={'synthetic':True})
    monkeypatch.setattr(m,'load_release',lambda _:release)
    monkeypatch.setattr(m,'load_predictors',lambda *args:(shared,[(path,m.sha(path))]))
    monkeypatch.setattr(m,'data_path',lambda _:tmp_path)
    reader=m.read_stage_labels
    def read(paths,runtime):
        assert (tmp_path/'out/pre-y-eligibility.parquet').is_file()
        assert json.loads((tmp_path/'out/pre-y.json').read_text())['target_values_read'] is False
        return reader(paths,runtime)
    monkeypatch.setattr(m,'read_stage_labels',read)
    result=m.run(net,initial=tmp_path/'initial',economic=tmp_path/'economic',output=tmp_path/'out',stages=['full-training-development'])
    assert result['executed_hypotheses']==40 and result['not_run_hypotheses']==20
    ledger=json.loads((tmp_path/'out/raw/trial-ledger.json').read_text())
    assert len(ledger)==60 and all(row['by_q'] is None for row in ledger)
    assert [row['p_value'] for row in ledger[:20]]==[row['p_value'] for row in release.prefix_ledger[:20]]
    assert result['computed_strategy_returns'] is False and result['computed_models'] is False
