"""固定41个经济信号账户与12个严格参考，默认不读取真实输入。"""

import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT=Path(__file__).resolve().parents[1]


def module():
    path=ROOT/'studies/factor-research/run_economic_matrix.py'
    spec=importlib.util.spec_from_file_location('economic_matrix_test',path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def test_matrix_is_exactly_41_independent_signals_and_12_matched_references():
    m=module();plan=json.loads((m.HERE/'economic-net-plan.json').read_text())
    rows=m.scenarios(plan)
    assert len(rows)==53 and len({row['id'] for row in rows})==53
    assert sum(row['group']!='reference' for row in rows)==41
    assert sum(row['group']=='reference' for row in rows)==12
    assert sum(row['group']=='stress' for row in rows)==12
    assert sum(row['group']=='capacity' for row in rows)==20
    assert len([r for r in rows if r['case']=='augmented20-selected' and not r['arguments']])==1
    for row in rows:
        assert not ('capital' in row['arguments'] and any(k in row['arguments'] for k in ('slippage','delay','max_adv','cash_tax')))


def test_default_matrix_entry_reads_no_score_or_market_input(monkeypatch,capsys):
    m=module()
    monkeypatch.setattr(m.ACCOUNTS,'prepare_inputs',lambda **kw:pytest.fail('default cannot read data'))
    monkeypatch.setattr(sys,'argv',['matrix'])
    m.main();result=json.loads(capsys.readouterr().out)
    assert result['executed_accounts']==0 and result['real_target_values_read'] is False
    assert result['registered_signal_accounts']==41 and result['registered_references']==12


def test_reference_counts_record_actual_reuse_and_reruns(tmp_path,monkeypatch):
    m=module();plan=json.loads((m.HERE/'economic-net-plan.json').read_text())
    prepared=type('Prepared',(),{'plan':plan,'versions':{},'plan_sha256':'synthetic'})()
    monkeypatch.setattr(m.ACCOUNTS,'prepare_inputs',lambda **kw:prepared)
    rows=m.scenarios(plan);selected=[row for row in rows if row['group']=='reference'][:2]
    monkeypatch.setattr(m,'scenarios',lambda _:selected)
    calls=[]
    def reuse(folder,name,**kw):
        return dict(status='passed-independent-economic-account',reference_reused=True) if kw['capital']==100000 else None
    monkeypatch.setattr(m.ACCOUNTS,'try_reference',reuse)
    monkeypatch.setattr(m.ACCOUNTS,'publish_reference_reuse',lambda result,*args:result)
    def run(name,**kw):
        calls.append(kw['capital']);return dict(status='passed-independent-economic-account')
    monkeypatch.setattr(m.ACCOUNTS,'run_case',run)
    result=m.run(tmp_path/'matrix',plan_path=tmp_path/'plan',trading_dir=tmp_path,scores_dir=tmp_path,
        benchmark_dir=tmp_path,reference_root=tmp_path/'old')
    assert result['new_reference_runs']==1 and result['reused_reference_accounts']==1
    assert result['new_signal_runs']==0 and calls==[300000]
    assert result['full_registered_matrix_complete'] is False


def synthetic_matrix(tmp_path,monkeypatch):
    path=ROOT/'tests/test_economic_accounts.py'
    spec=importlib.util.spec_from_file_location('economic_signal_resume_fixture',path)
    tools=importlib.util.module_from_spec(spec);spec.loader.exec_module(tools)
    accounts,plan,kwargs,_=tools.fixture(tmp_path,monkeypatch)
    m=module();monkeypatch.setattr(m,'ACCOUNTS',accounts)
    row=tools.signal_scenario(accounts,plan)
    monkeypatch.setattr(m,'scenarios',lambda _:[row])
    return m,accounts,kwargs,tmp_path/'matrix',row


def test_interrupted_matrix_resumes_passed_signal_without_calling_native(tmp_path,monkeypatch):
    m,accounts,kwargs,out,row=synthetic_matrix(tmp_path,monkeypatch)
    write=accounts.write_json
    def interrupt_after_account(path,value):
        if Path(path).name=='matrix-summary.json':raise RuntimeError('synthetic process interruption')
        return write(path,value)
    monkeypatch.setattr(accounts,'write_json',interrupt_after_account)
    with pytest.raises(RuntimeError,match='interruption'):m.run(out,**kwargs)
    assert json.loads((out/row['id']/'manifest.json').read_text())['matrix_scenario']==row
    monkeypatch.setattr(accounts,'write_json',write)
    original=accounts.native_modules
    def modules():
        native,audit,market=original()
        native.run_account=lambda *a,**k:pytest.fail('matching completed signal must not call native')
        return native,audit,market
    monkeypatch.setattr(accounts,'native_modules',modules)
    result=m.run(out,**kwargs)
    assert result['all_passed'] and result['new_signal_runs']==0
    assert result['reused_signal_accounts']==1
    assert result['scenarios'][0]['signal_reused'] is True


def test_changed_signal_raw_is_replayed_under_the_same_scenario(tmp_path,monkeypatch):
    m,accounts,kwargs,out,row=synthetic_matrix(tmp_path,monkeypatch)
    first=m.run(out,**kwargs)
    path=out/row['id']/'raw/cash.csv.gz';path.write_bytes(path.read_bytes()+b'changed')
    second=m.run(out,**kwargs)
    assert first['new_signal_runs']==1 and second['new_signal_runs']==1
    assert second['reused_signal_accounts']==0 and second['all_passed']
    assert first['scenarios'][0]['id']==second['scenarios'][0]['id']==row['id']
