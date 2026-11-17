"""独立经济输入验收的合成反例；标签存在但禁止读取。"""

import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from quant_research.factors.financial import build_financial_snapshots


ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'studies/factor-research/verify_economic_inputs.py'


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def module():return imported('independent_economic_inputs_test',PATH)


def fixture(m,tmp_path,*,uncollected=False,late=False,annual=False):
    build=imported('economic_verifier_fixture_builder',ROOT/'studies/factor-research/build_economic_panel.py')
    helpers=imported('economic_verifier_financial_fixture',ROOT/'tests/test_factor_financial.py')
    economic=imported('economic_verifier_statement_fixture',ROOT/'tests/test_economic_panel_materialization.py')
    initial=tmp_path/'initial';panel=tmp_path/'panel';initial.mkdir();symbol='SH600519'
    days=pd.DatetimeIndex(['2020-04-30','2020-05-29'])
    finance=build_financial_snapshots([helpers.income()] if annual else helpers.interim_records(),days,[symbol],
        [helpers.cap(str(d.date())) for d in days])
    financial=finance.for_symbol(symbol)
    lineage=finance.lineage.copy()
    for field in ('field_statuses','field_values'):lineage[field]=lineage[field].map(lambda x:json.dumps(x,sort_keys=True))
    context=economic.context(symbol,days);artifacts={}
    for name,frame in [('financial',financial),('financial_lineage',lineage),('context',context)]:
        path=initial/(name+'.parquet');frame.to_parquet(path,index=False)
        artifacts[name]=dict(path=path.name,sha256=m.sha(path),rows=len(frame))
    (initial/'labels.parquet').write_text('never open outcomes')
    artifacts['labels']=dict(path='labels.parquet',sha256='deliberately-unreadable',rows=0)
    summary=dict(run_signature='synthetic-income',requested_symbols=1,observations=2,context_rows=2,
        observation_grid=dict(first=days[0].isoformat(),last=days[-1].isoformat()),
        partitions=[dict(symbol=symbol,artifacts=artifacts)])
    m.write_json(initial/'summary.json',summary)
    acceptance=initial/'acceptance.json';m.write_json(acceptance,dict(passed=True,summary_sha256=m.sha(initial/'summary.json'),
        run_signature='synthetic-income',scope=dict(requested_symbols=1,observations=2)))
    income=financial.copy();income['source_ref']='accepted-initial-income/'+artifacts['financial']['sha256']
    rows={}
    for api in ('balancesheet','cashflow'):
        rows[api]=[]
        statements=economic.raw_rows(api)
        if annual:
            statements=[economic.source_row(api,'20181231','20190425',800 if api=='balancesheet' else -20),
                economic.source_row(api,'20191231','20200320',1200 if api=='balancesheet' else 80)]
        if late and api=='balancesheet':statements[-1]['f_ann_date']='20200601'
        if uncollected:statements=[]
        for number,r in enumerate(statements):
            q=dict(api_name=api,params=dict(ts_code='600519.SH',report_type='1'),fields='synthetic')
            request=m.identity(q)
            rows[api].append(dict(r,ts_code='600519.SH',source_record_id=request+':'+str(number),
                source_ref='cached-tushare-compatible/'+api+'/'+request))
    generated=build.build_symbol(symbol,days,rows,income,context,[])
    partition=build.write_partition(panel,symbol,generated)
    versions=dict(initial_summary_sha256=m.sha(initial/'summary.json'),initial_acceptance_sha256=m.sha(acceptance),
        initial_run_signature='synthetic-income',correction_notices_sha256=m.identity([]),research_cutoff='20200531')
    x=dict(status='complete-full-request-grid-source-diagnostic',run_signature=m.identity(versions),versions=versions,
        requested_symbols=1,observations=2,input_rows=2,factor_rows=8,lineage_rows=len(generated['lineage']),
        observation_grid=summary['observation_grid'],partitions=[partition],
        input_field_status_counts={f:generated['inputs'][f+'__status'].value_counts().to_dict() for f in m.FIELDS},
        factor_status_counts={f:g.status.value_counts().to_dict() for f,g in generated['factors'].groupby('factor_id')})
    m.write_json(panel/'summary.json',x);m.write_json(panel/'input-binding.json',dict(run_signature=x['run_signature'],versions=versions))
    corrections=tmp_path/'corrections.json';m.write_json(corrections,dict(notices=[]))
    return dict(panel=panel,initial=initial,acceptance=acceptance,corrections=corrections)


def run(m,f):return m.verify(f['panel'],initial=f['initial'],acceptance=f['acceptance'],corrections=f['corrections'])


def change_generated(m,f,name,operation,*,rehash=True):
    summary=json.loads((f['panel']/'summary.json').read_text());artifact=summary['partitions'][0]['artifacts'][name]
    path=f['panel']/artifact['path'];frame=pd.read_parquet(path);frame=operation(frame);frame.to_parquet(path,index=False)
    if rehash:
        artifact.update(sha256=m.sha(path),rows=len(frame));m.write_json(f['panel']/'summary.json',summary)


def test_independent_full_grid_all_formulas_and_sources_without_reading_labels(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path);reader=pd.read_parquet
    def guarded(path,*a,**k):
        assert 'labels' not in str(path);return reader(path,*a,**k)
    monkeypatch.setattr(m.pd,'read_parquet',guarded)
    result=run(m,f)
    assert result['passed'] and result['checked_partition_files']==7 and result['factor_cells']==8
    assert result['ok_factor_cells']==8 and result['read_label_tables'] is False
    assert result['checked_source_partition_files']==3 and result['complete_financial_versions_certified'] is False


@pytest.mark.parametrize('case',['uncollected','late','annual'])
def test_missing_sources_disclosure_barrier_and_annual_components_are_preserved(tmp_path,case):
    m=module();f=fixture(m,tmp_path,**{case:True});result=run(m,f)
    assert result['passed'] and result['input_rows']==2 and result['factor_cells']==8
    assert result['ok_factor_cells']==(0 if case=='uncollected' else 2 if case=='late' else 8)


def test_aware_microsecond_lineage_codec_does_not_change_authoritative_input_times(tmp_path):
    m=module();f=fixture(m,tmp_path,uncollected=True)
    def codec(frame):
        frame['selected_public_date']=frame.selected_public_date.astype('datetime64[us, Asia/Shanghai]');return frame
    change_generated(m,f,'lineage',codec)
    assert run(m,f)['passed']


@pytest.mark.parametrize('change',['sha','factor','derived-input','dependency-time','raw-identity','new-revision','grid','lineage'])
def test_rejects_self_consistent_value_time_identity_and_grid_failures(tmp_path,change):
    m=module();f=fixture(m,tmp_path)
    def mutate(frame):
        if change in {'sha','factor'}:frame.loc[0,'value']+=.05
        elif change=='derived-input':frame.loc[0,'average_total_assets']+=1.
        elif change=='dependency-time':frame.loc[0,'operating_cashflow_ttm__available_at']=pd.Timestamp('2020-04-24',tz='Asia/Shanghai')
        elif change=='raw-identity':frame.loc[0,'source_record_id']='0'*64+':0'
        elif change=='new-revision':
            row=frame.iloc[-1].copy();row['report_type']='4';row['ann_date']='20200429';row['f_ann_date']='20200429'
            row['total_assets']=1300.;row['source_record_id']='0'*64+':0';row['source_ref']='cached-tushare-compatible/balancesheet/'+'0'*64
            return pd.concat([frame,pd.DataFrame([row])],ignore_index=True)
        elif change=='grid':return frame.iloc[1:].copy()
        else:frame.loc[0,'source_row_ids']='["unbound-row"]'
        return frame
    name={'sha':'factors','factor':'factors','derived-input':'inputs','dependency-time':'inputs',
        'raw-identity':'raw_balancesheet','new-revision':'raw_balancesheet','grid':'factors','lineage':'lineage'}[change]
    change_generated(m,f,name,mutate,rehash=change!='sha')
    with pytest.raises(ValueError):run(m,f)


def test_future_income_component_is_rejected_even_with_updated_source_bindings(tmp_path):
    m=module();f=fixture(m,tmp_path)
    initial=json.loads((f['initial']/'summary.json').read_text());artifact=initial['partitions'][0]['artifacts']['financial_lineage']
    path=f['initial']/artifact['path'];frame=pd.read_parquet(path);frame.loc[0,'source_f_ann_dates']=['20200601']
    frame.to_parquet(path,index=False);artifact['sha256']=m.sha(path);m.write_json(f['initial']/'summary.json',initial)
    acceptance=json.loads(f['acceptance'].read_text());acceptance['summary_sha256']=m.sha(f['initial']/'summary.json');m.write_json(f['acceptance'],acceptance)
    summary=json.loads((f['panel']/'summary.json').read_text());summary['versions'].update(
        initial_summary_sha256=m.sha(f['initial']/'summary.json'),initial_acceptance_sha256=m.sha(f['acceptance']))
    summary['run_signature']=m.identity(summary['versions']);m.write_json(f['panel']/'summary.json',summary)
    m.write_json(f['panel']/'input-binding.json',dict(run_signature=summary['run_signature'],versions=summary['versions']))
    with pytest.raises(ValueError,match='income'):run(m,f)


def test_default_entry_does_not_read_any_dataset(monkeypatch,capsys):
    m=module();monkeypatch.setattr(sys,'argv',[str(PATH)])
    monkeypatch.setattr(m,'verify',lambda *a,**k:pytest.fail('default must remain offline'))
    m.main();result=json.loads(capsys.readouterr().out)
    assert result['read_label_tables'] is False and result['network_performed'] is False
