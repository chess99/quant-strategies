"""范围输入只消费终态合成证据；不读取真实采集目录、卡或收益标签。"""

import importlib.util
import json
from collections import deque
from pathlib import Path
import sys

import pandas as pd
import pytest


ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'studies/factor-research/build_economic_range_panel.py'


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def module():return imported('economic_range_panel_test',PATH)


def fixture(m,tmp_path,*,cap=False,budget=None,late=False):
    tools=imported('range_full_synthetic',ROOT/'tests/test_economic_full_panel.py')
    full=m.full
    (tmp_path/'base').mkdir()
    initial,legacy,anchor,acceptance,plan,anchor_binding=tools.fixture(full,tmp_path/'base')
    # The original default-page graph remains evidence but supplies no usable leaf.
    checkpoint=full.read_json(anchor/'checkpoint.json')
    for node in checkpoint['nodes'].values():
        node.update(state='queued',status=None)
        for key in ('response_sha256','attempt_history'):node.pop(key,None)
    full.old.write_json(anchor/'checkpoint.json',checkpoint)
    full.old.write_json(anchor/'request-windows.json',[dict(request_id=k,**n) for k,n in checkpoint['nodes'].items()])
    for name in ('receipt.json','controller.json'):
        x=full.read_json(anchor/name);x.update(status='request-scope-incomplete',root_requests_complete=0,
            terminal_windows=0,pending_windows=6,request_scope_complete=False)
        full.old.write_json(anchor/name,x)
    for path in (anchor/'cache').glob('*.json'):path.unlink()
    (anchor/'http-attempt-history.jsonl').unlink()
    source=full.load_complement_snapshot(anchor,plan,['SH600519'],expected_scope_binding=anchor_binding)
    requests=m.core.make_requests(plan['symbols']);directory=tmp_path/'range';calls=[]
    binding={'mode':'synthetic-range'}
    class Reply:
        status_code=200;headers={'X-Data-Source':'upstream'}
        def __init__(self,q):self.q=q
        def iter_content(self,**kwargs):
            q=self.q;api=q['api_name'];kind=q['params']['report_type']
            rows=tools.imported('range_raw_rows',ROOT/'tests/test_economic_panel_materialization.py').raw_rows(api) if kind=='1' else []
            rows=[dict(r,ts_code='600519.SH') for r in rows]
            if late and api=='balancesheet' and rows:rows[-1].update(f_ann_date='20200601',total_assets=1300.)
            names=q['fields'].split(',')
            yield json.dumps(dict(code=0,data=dict(fields=names,items=[[r[k] for k in names] for r in rows],
                count=0,has_more=cap and api=='cashflow' and kind=='1'))).encode()
        def close(self):pass
    def transport(*args,**kwargs):
        q={k:v for k,v in kwargs['json'].items() if k!='token'};calls.append(q);return Reply(q)
    core=m.core
    c=core.Client('synthetic-private-adapter-token',directory/'cache',requests,transport=transport,sleep=lambda _:None)
    core.base.ensure_scope(directory/'scope.json',dict(binding=binding,root_requests=6,new_unique_requests=5,
        max_transport_attempts_per_run=4897,full_financial_history_certified=False,repair_query_budget=0))
    core.collect(c,requests,directory,max_requests=6,binding=binding)
    range_plan=dict(symbols=plan['symbols'],logical_requests=6,requests_sha256=core.base.digest(requests),
        source_anchor=dict(fingerprints=source['fingerprints'],complete_roots=0,
            complete_request_ids_sha256=core.base.digest([])),seed={'synthetic':'bounded-child'})
    mappings=[dict(canonical_request_id=m.canonical_id(q),request_id=core.base.request_id(q),request=q,
        request_contract='research-ann-window' if q['api_name']=='balancesheet' else 'default-page',
        initial_source_state='planned') for q in requests]
    core.base.annual.write_private(directory/'source-migration.json',dict(anchor=range_plan['source_anchor'],seed=range_plan['seed'],
        mappings=mappings,original_5010_graph_modified=False,parent_full_history_certified=False))
    return dict(initial=initial,legacy=legacy,anchor=anchor,acceptance=acceptance,plan=plan,
        anchor_binding=anchor_binding,directory=directory,binding=binding,requests=requests,range_plan=range_plan)


def read_source(m,f):
    return m.load_range_snapshot(f['directory'],f['requests'],expected_scope_binding=f['binding'])


def test_range_combines_by_canonical_slot_and_reuses_frozen_grid_without_labels(tmp_path):
    m=module();f=fixture(m,tmp_path);before={p:p.read_bytes() for p in f['directory'].rglob('*') if p.is_file()}
    result=m.materialize(f['initial'],f['legacy'],f['anchor'],f['directory'],tmp_path/'economic-range-panel',
        acceptance=f['acceptance'],expected_run_signature='synthetic-accepted-inputs',plan=f['plan'],
        anchor_binding=f['anchor_binding'],range_plan=f['range_plan'],range_binding=f['binding'],correction_notices=[])
    assert result['requested_symbols']==2 and result['observations']==2
    assert result['input_rows']==4 and result['factor_rows']==16 and result['computed_models'] is False
    assert result['statistics_released'] is False and result['computed_strategy_returns'] is False
    coverage=result['request_coverage']['complement']
    assert coverage['root_requests']==6 and coverage['complete_roots']==6 and coverage['qualified_default_anchor_roots']==0
    assert {p:p.read_bytes() for p in before}==before
    raw=pd.read_parquet(tmp_path/'economic-range-panel/partitions/symbol=SH600519/raw-balancesheet.parquet')
    assert len(raw)==3 and raw.source_ref.str.startswith('observed-research-ann-window/').all()
    assert result['observation_grid']==json.loads((f['initial']/'summary.json').read_text())['observation_grid']


def test_cap_stays_in_repair_register_and_grid_is_not_deleted(tmp_path):
    m=module();f=fixture(m,tmp_path,cap=True);source=read_source(m,f)
    assert source['coverage']['unresolved_cap_roots']==1 and source['coverage']['complete_roots']==5
    assert source['rows']['SH600519']['cashflow']==[]
    assert len(source['repairs'])==1 and source['repairs'][0]['repair_queries_scheduled']==0
    combined=m.load_combined_snapshot(f['anchor'],f['directory'],f['plan'],['SH600519'],
        anchor_binding=f['anchor_binding'],range_plan=f['range_plan'],range_binding=f['binding'])
    assert combined['coverage']['root_requests']==6 and combined['coverage']['unresolved_cap_roots']==1


def test_qualified_default_anchor_and_bounded_child_partition_slots_without_parent_duplication(tmp_path):
    m=module();full=m.full;helper=imported('range_page_fixture',ROOT/'tests/test_economic_research_range.py')
    symbols=['300498.SZ','600519.SH'];publics=full.complement.make_requests(symbols);anchor=tmp_path/'anchor'
    plan=dict(symbols=symbols,root_requests=12,max_logical_requests=12,symbols_sha256=m.core.base.digest(symbols),
        requests_sha256=m.core.base.digest(publics),helper_sha256={},legacy_scope={},initial_input={},
        downstream_observation_cutoff='20261023')
    anchor_binding=full.expected_binding(plan,'synthetic-original-plan','synthetic-original-collector');calls=[]
    def transport(*args,**kwargs):
        q={k:v for k,v in kwargs['json'].items() if k!='token'};calls.append(q);return helper.Reply(q,cap=len(calls)==7)
    c=full.complement.DefaultPageClient(helper.TOKEN,anchor/'cache',symbols,transport=transport,sleep=lambda _:None)
    full.complement.ensure_scope(anchor/'scope.json',dict(binding=anchor_binding,root_requests=12,max_logical_requests=12,
        full_financial_history_certified=False,default_date_range_certified=False,old_collection_modified=False))
    full.complement.collect_pages(c,publics,anchor,max_requests=12,binding=anchor_binding)
    windows=full.read_json(anchor/'request-windows.json');complete=[n for n in windows if n['state']=='complete']
    original=full.load_complement_snapshot(anchor,plan,['SZ300498','SH600519'],expected_scope_binding=anchor_binding)
    requests=m.core.make_requests(['600519.SH']);directory=tmp_path/'range';binding={'mode':'synthetic-range'}
    raw=m.core.base.annual.AnnualProbeClient(helper.TOKEN,request_validator=m.core.request_validator(requests),
        response_assessor=m.core.base.annual.assess,transport=lambda *a,**k:helper.Reply(requests[0])).fetch(requests[0])
    seed_path=tmp_path/'seed.json';m.core.base.annual.write_private(seed_path,raw);child_sha=full.old.file_hash(seed_path)
    parent_node=windows[6];parent_cache=full.read_json(anchor/'cache'/(parent_node['request_id']+'.json'))
    parent=full.read_json(anchor/parent_cache['source_response_path'])
    seed=dict(request_id=m.core.base.request_id(requests[0]),parent_request_id=parent_node['request_id'],row_count=1,
        evidence_sha256={'response.json':child_sha},parent_raw_sha256=parent_cache['source_response_sha256'],
        counter_audit=m.core.counter_audit(parent,raw))
    range_plan=dict(symbols=['600519.SH'],logical_requests=6,requests_sha256=m.core.base.digest(requests),seed=seed,
        source_anchor=dict(fingerprints=original['fingerprints'],complete_roots=6,
            complete_request_ids_sha256=m.core.base.digest(sorted(n['request_id'] for n in complete))))
    fresh=m.core.Client(helper.TOKEN,directory/'cache',requests,transport=lambda *a,**kw:helper.Reply(
        {k:v for k,v in kw['json'].items() if k!='token'}),sleep=lambda _:None)
    m.core.base.ensure_scope(directory/'scope.json',dict(binding=binding,root_requests=6,new_unique_requests=5,
        max_transport_attempts_per_run=4897,repair_query_budget=0,full_financial_history_certified=False))
    m.core.seed_cache(fresh,seed_path,expected_sha=child_sha)
    m.core.collect(fresh,requests,directory,max_requests=6,binding=binding)
    mapping=[]
    for node in complete:
        cached=full.read_json(anchor/'cache'/(node['request_id']+'.json'))
        mapping.append(dict(canonical_request_id=node['request_id'],request=node['public'],source_state='reused-qualified-default-page',
            cache_sha256=node['response_sha256'],source_response_path=cached['source_response_path'],
            source_response_sha256=cached['source_response_sha256'],scope_status='default-period-unknown'))
    for q in requests:
        key=m.core.base.request_id(q)
        mapping.append(dict(canonical_request_id=m.canonical_id(q),request_id=key,request=q,
            request_contract='research-ann-window' if q['api_name']=='balancesheet' else 'default-page',
            initial_source_state='seed-reuse' if key==seed['request_id'] else 'planned'))
    m.core.base.annual.write_private(directory/'source-migration.json',dict(anchor=range_plan['source_anchor'],seed=seed,
        mappings=mapping,original_5010_graph_modified=False,parent_full_history_certified=False))
    result=m.load_combined_snapshot(anchor,directory,plan,['SZ300498','SH600519'],anchor_binding=anchor_binding,
        range_plan=range_plan,range_binding=binding)
    assert result['coverage']['root_requests']==12 and result['coverage']['complete_roots']==12
    assert result['coverage']['qualified_default_anchor_roots']==6 and result['coverage']['complete_six_request_symbols']==2
    selected=result['rows']['SH600519']['balancesheet'];assert len(selected)==3
    assert selected[0]['source_record_id'].startswith(seed['request_id']+':')
    assert not any(r['source_record_id'].startswith(seed['parent_request_id']+':') for r in selected)
    assert full.read_json(directory/'cache'/(seed['request_id']+'.json'))['observed_status']=='page_metadata_conflict'


@pytest.mark.parametrize('change',['lock','controller','inflight','window','cache','raw','repair','mapping'])
def test_changed_or_active_evidence_is_rejected(tmp_path,change):
    m=module();f=fixture(m,tmp_path,cap=True);directory=f['directory'];old=m.full.old
    if change=='lock':(directory/'run.lock').write_text('active')
    elif change in {'cache','raw'}:
        p=next((directory/('cache' if change=='cache' else 'attempts')).rglob('*.json'));p.write_bytes(p.read_bytes()+b' ')
    elif change=='controller':
        x=m.full.read_json(directory/'controller.json');x['status']='collecting';old.write_json(directory/'controller.json',x)
    elif change=='inflight':
        x=m.full.read_json(directory/'checkpoint.json');next(iter(x['nodes'].values()))['state']='in-flight';old.write_json(directory/'checkpoint.json',x)
    elif change=='window':
        x=m.full.read_json(directory/'request-windows.json');x[0]['public']['params']['offset']=0;old.write_json(directory/'request-windows.json',x)
    elif change=='repair':old.write_json(directory/'pending-repair.json',[])
    else:
        x=m.full.read_json(directory/'source-migration.json');x['mappings'][0]['canonical_request_id']='changed';old.write_json(directory/'source-migration.json',x)
    with pytest.raises(ValueError):
        m.load_combined_snapshot(f['anchor'],directory,f['plan'],['SH600519'],anchor_binding=f['anchor_binding'],
            range_plan=f['range_plan'],range_binding=f['binding'])


def test_late_f_ann_is_retained_for_announcement_barrier(tmp_path):
    m=module();f=fixture(m,tmp_path,late=True);source=read_source(m,f)
    assert len(source['rows']['SH600519']['balancesheet'])==3
    assert source['rows']['SH600519']['balancesheet'][-1]['f_ann_date']=='20200601'
    source=m.load_combined_snapshot(f['anchor'],f['directory'],f['plan'],['SH600519'],anchor_binding=f['anchor_binding'],
        range_plan=f['range_plan'],range_binding=f['binding'])
    assert source['coverage']['raw_rows_after_research_cutoff']==1


def operator_fixture(m,tmp_path):
    helper=imported('range_operator_source_fixture',ROOT/'tests/test_economic_capacity_operator.py')
    clock=helper.Clock();requests=m.core.make_requests(['300661.SZ']);source=tmp_path/'original';output=tmp_path/'operator'
    codes=deque([429,200,429,200,429]);old_binding={'mode':'synthetic-original-core'}
    m.core.base.annual.now=lambda:clock.utc().isoformat()
    def transport(*args,**kwargs):
        q={k:v for k,v in kwargs['json'].items() if k!='token'};return helper.Reply(q,codes.popleft())
    c=m.core.Client(helper.TOKEN,source/'cache',requests,transport=transport,clock=clock,sleep=clock.sleep,cooperative=True)
    m.core.base.ensure_scope(source/'scope.json',dict(binding=old_binding,root_requests=6,new_unique_requests=5,
        max_transport_attempts_per_run=4897,repair_query_budget=0,full_financial_history_certified=False))
    m.core.collect(c,requests,source,max_requests=6,binding=old_binding)
    evidence=m.operator.source_evidence(source,requests,old_binding,expected_complete=2,expected_transports=5)
    binding=dict(operator_policy=m.operator.POLICY,operator_sha256=m.full.old.file_hash(ROOT/'studies/factor-research/operate_economic_research_range.py'),
        original_core_sha256=m.full.old.file_hash(ROOT/'studies/factor-research/collect_economic_research_range.py'),
        original_core_binding=old_binding,source_evidence=evidence,
        operator_adaptation_sha256=m.operator.backend(requests).operator_adaptation_sha256,
        operator_plan_sha256=m.full.old.file_hash(ROOT/'studies/factor-research/economic-capacity-operator-plan.json'))
    m.operator.adopt(source,output,requests,old_binding,binding,expected_complete=2,expected_transports=5)
    clock.sleep(100.)
    fresh,calls=helper.client(m.operator,output,requests,[200]*4,clock)
    m.operator.collect(fresh,requests,output,max_requests=6,binding=binding,resume=True)
    policy=dict(source_snapshot=dict(evidence_sha256=m.core.base.digest(evidence),complete_roots=2),
        operator_adaptation_sha256=binding['operator_adaptation_sha256'])
    return output,requests,binding,policy


def test_operator_source_rechecks_adoption_archive_and_preserved_complete_pages(tmp_path):
    m=module();directory,requests,binding,policy=operator_fixture(m,tmp_path)
    source=m.load_range_snapshot(directory,requests,expected_scope_binding=binding,operator_mode=True,operator_plan=policy)
    assert source['coverage']['complete_roots']==6
    assert source['fingerprints']['operator']['source_evidence_sha256']==policy['source_snapshot']['evidence_sha256']
    archive=directory/'history/original-core-metadata/checkpoint.json';archive.write_bytes(archive.read_bytes()+b' ')
    with pytest.raises(ValueError,match='archived'):
        m.load_range_snapshot(directory,requests,expected_scope_binding=binding,operator_mode=True,operator_plan=policy)


@pytest.mark.parametrize('change',['ledger-prefix','migration-policy','old-complete-cache','lease'])
def test_operator_provenance_failures_are_rejected_before_page_use(tmp_path,change):
    m=module();directory,requests,binding,policy=operator_fixture(m,tmp_path);lease=tmp_path/'lease.lock'
    if change=='ledger-prefix':
        path=directory/'http-attempt-history.jsonl';path.write_text(' '+path.read_text())
    elif change=='migration-policy':
        path=directory/'operator-migration.json';x=m.full.read_json(path);x['policy']['max_consecutive_capacity_failures']=9
        m.full.old.write_json(path,x)
    elif change=='old-complete-cache':
        path=directory/'cache'/(m.core.base.request_id(requests[0])+'.json');path.write_bytes(path.read_bytes()+b' ')
    else:lease.write_text('active')
    with pytest.raises(ValueError):
        m.load_range_snapshot(directory,requests,expected_scope_binding=binding,operator_mode=True,operator_plan=policy,operator_lease=lease)


def test_budget_queued_cache_uses_real_429_and_is_not_input_failure(tmp_path,monkeypatch):
    m=module();op=m.operator;core=op.core;requests=core.make_requests(['300661.SZ']);directory=tmp_path/'operator'
    helper=imported('adapter_operator_fixture',ROOT/'tests/test_economic_capacity_operator.py');clock=helper.Clock()
    c,calls=helper.client(op,directory,requests,[429],clock,operation_budget=1)
    binding={'mode':'synthetic-operator'}
    core.base.ensure_scope(directory/'scope.json',dict(binding=binding,root_requests=6,new_unique_requests=5,
        max_transport_attempts_per_run=4897,repair_query_budget=0,full_financial_history_certified=False))
    op.collect(c,requests,directory,max_requests=6,binding=binding)
    # Exercise the reader's queued branch without fabricating an operator adoption.
    monkeypatch.setattr(m,'audit_operator_snapshot',lambda *a,**k:{'synthetic_operator_adoption':'separately-tested'})
    source=m.load_range_snapshot(directory,requests,expected_scope_binding=binding,operator_mode=True,operator_plan={})
    assert len(calls)==1 and source['coverage']['unattempted_roots']==6 and source['coverage']['failed_roots']==0
    assert source['statuses']['SZ300661']['balancesheet:1']=='queued-operation-budget'
    assert source['rows']['SZ300661']['balancesheet']==[]
    checkpoint=m.full.read_json(directory/'checkpoint.json');node=checkpoint['nodes'][core.base.request_id(requests[0])]
    node.pop('operation_budget');core.base.annual.write_private(directory/'checkpoint.json',checkpoint)
    core.base.annual.write_private(directory/'request-windows.json',[dict(request_id=k,**n) for k,n in checkpoint['nodes'].items()])
    with pytest.raises(ValueError,match='budget'):
        m.load_range_snapshot(directory,requests,expected_scope_binding=binding,operator_mode=True,operator_plan={})


def test_no_http_ssl_failure_keeps_absent_http_status_in_raw_and_ledger(tmp_path):
    from requests.exceptions import SSLError
    m=module();core=m.core;requests=core.make_requests(['300661.SZ']);binding={'mode':'synthetic-no-http'}
    def transport(*a,**k):raise SSLError('synthetic TLS handshake failure')
    c=core.Client('synthetic-private-ssl-token',tmp_path/'cache',requests,transport=transport,sleep=lambda _:None)
    core.base.ensure_scope(tmp_path/'scope.json',dict(binding=binding,root_requests=6,new_unique_requests=5,
        max_transport_attempts_per_run=4897,repair_query_budget=0,full_financial_history_certified=False))
    core.collect(c,requests,tmp_path,max_requests=6,binding=binding)
    source=m.load_range_snapshot(tmp_path,requests,expected_scope_binding=binding)
    assert source['coverage']['failed_roots']==1 and source['coverage']['unattempted_roots']==5
    assert source['statuses']['SZ300661']['balancesheet:1']=='network_or_transport_error'
    ledger=tmp_path/'http-attempt-history.jsonl';events=[json.loads(line) for line in ledger.read_text().splitlines()]
    event=next(e for e in events if e['kind']=='transport-response');assert 'http_status' not in event
    event['http_status']=0;ledger.write_text(''.join(json.dumps(e)+'\n' for e in events))
    with pytest.raises(ValueError,match='ledger/raw'):
        m.load_range_snapshot(tmp_path,requests,expected_scope_binding=binding)


def test_default_entry_does_not_read_source_or_model_labels(monkeypatch,capsys):
    m=module();monkeypatch.setattr(sys,'argv',[str(PATH)])
    monkeypatch.setattr(m,'load_combined_snapshot',lambda *a,**k:pytest.fail('default must remain offline'))
    m.main();result=json.loads(capsys.readouterr().out)
    assert result['network_performed'] is False and result['computed_models'] is False and result['statistics_released'] is False
