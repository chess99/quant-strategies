"""旧完整来源与新默认页的合成合并；不读取运行中的真实补集或任何收益标签。"""

import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
import pytest


ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'studies/factor-research/build_economic_full_panel.py'


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def module():return imported('economic_full_panel_test',PATH)


def fixture(m,tmp_path,*,partial=False,late_assets=False):
    tools=imported('old_economic_synthetic_fixtures',ROOT/'tests/test_economic_panel_materialization.py')
    initial=tmp_path/'initial';legacy=tmp_path/'legacy';new=tmp_path/'snapshot'
    acceptance=tools.write_initial(m.old,initial);tools.write_collection(m.old,legacy)
    symbols=['600519.SH'];publics=m.complement.make_requests(symbols)
    old_source=m.old.load_collection(legacy,['SZ000651','SH600519'])
    plan=dict(symbols=symbols,symbol_count=1,root_requests=6,max_logical_requests=6,
        symbols_sha256=m.complement.digest(symbols),requests_sha256=m.complement.digest(publics),
        helper_sha256={'synthetic-helper':'frozen'},legacy_scope=dict(request_windows_sha256=old_source['windows_sha256'],
            response_inventory_sha256=old_source['inventory_sha256'],complete_symbol_count=1,
            complete_symbols_sha256=m.complement.digest(['000651.SZ'])),
        initial_input=dict(run_signature='synthetic-accepted-inputs',summary_sha256=m.old.file_hash(initial/'summary.json'),
            acceptance_sha256=m.old.file_hash(acceptance)),downstream_observation_cutoff='20200531')
    binding=m.expected_binding(plan,'synthetic-plan','synthetic-collector')
    codes=iter([200,200,429] if partial else [200]*6)
    class Reply:
        headers={'X-Data-Source':'upstream'}
        def __init__(self,q,status):self.q=q;self.status_code=status
        def iter_content(self,**kwargs):
            q=self.q;api=q['api_name'];kind=q['params']['report_type']
            if self.status_code!=200:yield json.dumps(dict(code=429,msg='upstream scheduling capacity unavailable')).encode();return
            rows=tools.raw_rows(api) if kind=='1' else []
            rows=[dict(r,ts_code='600519.SH') for r in rows]
            if late_assets and api=='balancesheet' and rows:rows[-1].update(f_ann_date='20200601',total_assets=1300.)
            names=q['fields'].split(',');yield json.dumps(dict(code=0,data=dict(fields=names,
                items=[[r[k] for k in names] for r in rows],count=0,has_more=False))).encode()
        def close(self):pass
    def transport(*args,**kwargs):
        q={k:v for k,v in kwargs['json'].items() if k!='token'};return Reply(q,next(codes))
    client=m.complement.DefaultPageClient('synthetic-private-full-token',new/'cache',symbols,
        transport=transport,sleep=lambda seconds:None)
    m.complement.ensure_scope(new/'scope.json',dict(binding=binding,root_requests=6,max_logical_requests=6,
        full_financial_history_certified=False,default_date_range_certified=False,old_collection_modified=False))
    m.complement.collect_pages(client,publics,new,max_requests=6,binding=binding)
    return initial,legacy,new,acceptance,plan,binding


def test_full_merge_preserves_original_and_complement_grids_and_does_not_read_labels(tmp_path):
    m=module();initial,legacy,new,acceptance,plan,binding=fixture(m,tmp_path)
    before={p:p.read_bytes() for p in new.rglob('*.json')};output=tmp_path/'full'
    result=m.materialize(initial,legacy,new,output,acceptance=acceptance,
        expected_run_signature='synthetic-accepted-inputs',plan=plan,expected_scope_binding=binding,correction_notices=[])
    assert result['requested_symbols']==2 and result['observations']==2 and result['input_rows']==4 and result['factor_rows']==16
    assert result['statistics_released'] is False and result['computed_strategy_returns'] is False
    assert result['request_coverage']['legacy']['complete_six_request_symbols']==1
    assert result['request_coverage']['complement']['complete_six_request_symbols']==1
    assert result['full_financial_history_certified'] is False
    assert {p:p.read_bytes() for p in before}==before
    for symbol in ['SZ000651','SH600519']:
        f=pd.read_parquet(output/('partitions/symbol='+symbol)/'factors.parquet')
        assert len(f)==8 and f.status.eq('ok').all()
    raw=pd.read_parquet(output/'partitions/symbol=SH600519/raw-balancesheet.parquet')
    assert len(raw)==3 and raw.source_ref.str.startswith('observed-default-page/').all()


def test_partial_snapshot_separates_empty_failure_and_unattempted_without_dropping_issuer(tmp_path):
    m=module();initial,legacy,new,acceptance,plan,binding=fixture(m,tmp_path,partial=True)
    source=m.load_complement_snapshot(new,plan,['SH600519'],expected_scope_binding=binding)
    coverage=source['coverage']['by_api_report_type']
    assert coverage['balancesheet:1']['success']==1 and coverage['balancesheet:4']['empty']==1
    assert coverage['balancesheet:5']['http_error']==1 and coverage['cashflow:1']['unattempted']==1
    result=m.materialize(initial,legacy,new,tmp_path/'full',acceptance=acceptance,
        expected_run_signature='synthetic-accepted-inputs',plan=plan,expected_scope_binding=binding,correction_notices=[])
    assert result['input_rows']==4 and result['factor_rows']==16
    f=pd.read_parquet(tmp_path/'full/partitions/symbol=SH600519/factors.parquet')
    assert len(f)==8 and f.loc[f.factor_id.eq('cashflow_yield_ttm'),'value'].isna().all()


@pytest.mark.parametrize('change',['lock','controller','inflight','scope','window'])
def test_active_or_inconsistent_snapshot_is_rejected_before_projection(tmp_path,change):
    m=module();_,_,new,_,plan,binding=fixture(m,tmp_path)
    if change=='lock':(new/'run.lock').write_text('active')
    elif change=='controller':
        x=json.loads((new/'controller.json').read_text());x['status']='collecting';m.old.write_json(new/'controller.json',x)
    elif change=='scope':
        x=json.loads((new/'scope.json').read_text());x['binding']['collector_sha256']='changed';m.old.write_json(new/'scope.json',x)
    elif change=='window':
        x=json.loads((new/'request-windows.json').read_text());x[0]['public']['params']['period']='20200331';m.old.write_json(new/'request-windows.json',x)
    else:
        x=json.loads((new/'checkpoint.json').read_text());next(iter(x['nodes'].values()))['state']='in-flight';m.old.write_json(new/'checkpoint.json',x)
    with pytest.raises(ValueError):m.load_complement_snapshot(new,plan,['SH600519'],expected_scope_binding=binding)


@pytest.mark.parametrize('kind',['cache','raw'])
def test_final_cache_and_attempt_raw_hashes_are_mandatory(tmp_path,kind):
    m=module();_,_,new,_,plan,binding=fixture(m,tmp_path)
    path=next((new/('cache' if kind=='cache' else 'attempts')).rglob('*.json'));path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError,match='hash|fingerprint'):
        m.load_complement_snapshot(new,plan,['SH600519'],expected_scope_binding=binding)


def test_late_body_is_retained_and_its_original_announcement_barrier_blocks_stale_assets(tmp_path):
    m=module();initial,legacy,new,acceptance,plan,binding=fixture(m,tmp_path,late_assets=True)
    result=m.materialize(initial,legacy,new,tmp_path/'full',acceptance=acceptance,
        expected_run_signature='synthetic-accepted-inputs',plan=plan,expected_scope_binding=binding,correction_notices=[])
    raw=pd.read_parquet(tmp_path/'full/partitions/symbol=SH600519/raw-balancesheet.parquet')
    assert len(raw)==3 and raw.f_ann_date.eq('20200601').sum()==1
    inputs=pd.read_parquet(tmp_path/'full/partitions/symbol=SH600519/inputs.parquet')
    assert inputs.total_assets__status.eq('unrecoverable_disclosed_period').all() and inputs.total_assets.isna().all()
    lineage=pd.read_parquet(tmp_path/'full/partitions/symbol=SH600519/lineage.parquet')
    selected=lineage[(lineage.statement=='balancesheet')&(lineage.component=='current')]
    assert selected.selected_report_type.eq('timing-only').all() and selected.source_refs.ne('[]').all()
    assert result['request_coverage']['complement']['raw_rows_after_research_cutoff']==1


def test_self_consistent_legacy_change_still_fails_the_frozen_plan_binding(tmp_path):
    m=module();initial,legacy,new,acceptance,plan,binding=fixture(m,tmp_path)
    windows=json.loads((legacy/'request-windows.json').read_text());node=next(n for n in windows if n.get('status')=='success')
    path=legacy/'cache'/(node['request_id']+'.json');raw=json.loads(path.read_text());raw['items'][0][-1]+=1
    m.old.write_json(path,raw);node['response_sha256']=m.old.file_hash(path);m.old.write_json(legacy/'request-windows.json',windows)
    with pytest.raises(ValueError,match='frozen legacy'):
        m.materialize(initial,legacy,new,tmp_path/'full',acceptance=acceptance,
            expected_run_signature='synthetic-accepted-inputs',plan=plan,expected_scope_binding=binding,correction_notices=[])
    assert not (tmp_path/'full').exists()


def test_self_consistent_partial_raw_cannot_be_relabelled_as_success(tmp_path):
    m=module();_,_,new,_,plan,binding=fixture(m,tmp_path)
    windows=json.loads((new/'request-windows.json').read_text());node=next(n for n in windows if n['status']=='success')
    cache_path=new/'cache'/(node['request_id']+'.json');cached=json.loads(cache_path.read_text())
    raw_path=new/cached['source_response_path'];raw=json.loads(raw_path.read_text());raw['body_metadata']['meta']={'partial':True}
    raw['metadata_container_types']['meta']='dict';m.old.write_json(raw_path,raw)
    cached.update({k:v for k,v in raw.items() if k!='status'});cached['source_response_sha256']=m.old.file_hash(raw_path)
    m.old.write_json(cache_path,cached);node['response_sha256']=m.old.file_hash(cache_path)
    m.old.write_json(new/'request-windows.json',windows)
    checkpoint=json.loads((new/'checkpoint.json').read_text());checkpoint['nodes'][node['request_id']]['response_sha256']=node['response_sha256']
    m.old.write_json(new/'checkpoint.json',checkpoint)
    with pytest.raises(ValueError,match='unqualified'):
        m.load_complement_snapshot(new,plan,['SH600519'],expected_scope_binding=binding)


def test_registered_5010_queued_snapshot_retains_all_cells_and_rejects_missing_root(tmp_path):
    m=module();plan=json.loads((ROOT/'studies/factor-research/economic-complement-collection-plan.json').read_text())
    publics=m.complement.make_requests(plan['symbols']);roots=[m.complement.request_id(q) for q in publics]
    nodes={key:dict(public=q,parent=None,root=key,state='queued',children=[]) for key,q in zip(roots,publics)}
    binding=m.expected_binding(plan,'synthetic-plan','synthetic-source');snapshot=tmp_path/'snapshot';snapshot.mkdir()
    m.old.write_json(snapshot/'scope.json',dict(binding=binding,root_requests=5010,max_logical_requests=5010,
        full_financial_history_certified=False,default_date_range_certified=False,old_collection_modified=False))
    m.old.write_json(snapshot/'checkpoint.json',dict(binding=binding,roots=roots,max_requests=5010,nodes=nodes))
    m.old.write_json(snapshot/'request-windows.json',[dict(request_id=k,**v) for k,v in nodes.items()])
    terminal=dict(status='request-scope-incomplete',binding=binding,root_requests=5010,root_requests_complete=0,
        logical_requests_known=5010,terminal_windows=0,pending_windows=5010,active_workers=0,request_scope_complete=False)
    m.old.write_json(snapshot/'receipt.json',terminal);m.old.write_json(snapshot/'controller.json',terminal)
    symbols=[s[-2:]+s[:6] for s in plan['symbols']]
    source=m.load_complement_snapshot(snapshot,plan,symbols,expected_scope_binding=binding)
    assert len(source['rows'])==835 and source['coverage']['uncollected_symbols']==835
    assert all(v.get('unattempted')==835 for v in source['coverage']['by_api_report_type'].values())
    windows=json.loads((snapshot/'request-windows.json').read_text());windows.pop();m.old.write_json(snapshot/'request-windows.json',windows)
    with pytest.raises(ValueError):m.load_complement_snapshot(snapshot,plan,symbols,expected_scope_binding=binding)


def test_default_entry_does_not_open_any_collector_or_target_data(monkeypatch,capsys):
    m=module();monkeypatch.setattr(sys,'argv',[str(PATH)])
    monkeypatch.setattr(m,'load_complement_snapshot',lambda *a,**k:pytest.fail('default must stay offline'))
    m.main();x=json.loads(capsys.readouterr().out)
    assert x['network_performed'] is False and x['statistics_released'] is False
