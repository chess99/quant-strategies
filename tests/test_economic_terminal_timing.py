"""cap时点进入原engine、金额隔离；全程合成，不读活源或标签。"""

import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from quant_research.factors.financial import build_financial_snapshots


ROOT=Path(__file__).resolve().parents[1]


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m


def module():return imported('terminal_timing_panel_test',ROOT/'studies/factor-research/build_economic_terminal_timing_panel.py')


class Clock:
    def __init__(self):self.value=0.
    def __call__(self):return self.value
    def sleep(self,seconds):self.value+=seconds


def record(api,period,ann,value,kind='1',f_ann=None):
    r=dict(ts_code='600519.SH',ann_date=ann,f_ann_date=f_ann or ann,end_date=period,report_type=kind,comp_type='1',update_flag='0')
    if api=='balancesheet':r['total_assets']=value
    else:r.update(n_cashflow_act=value,net_profit=None)
    return r


def fixture(m,tmp_path,case='new-cf-period'):
    e=m.base;old=m.old;full=e.full;core=m.core;initial=tmp_path/'initial';initial.mkdir();legacy=tmp_path/'legacy';anchor=tmp_path/'anchor';source=tmp_path/'source'
    finance_helpers=imported('terminal_timing_finance_fixture',ROOT/'tests/test_factor_financial.py')
    context_helpers=imported('terminal_timing_context_fixture',ROOT/'tests/test_economic_panel_materialization.py')
    recovery_cases={'covered-cf-four','conflicting-cf-four','duplicated-cf-four','missing-cf-four','added-money-cf-four','covered-cf-additional','covered-bs-window'}
    q1=case in {'type5-recovery','type4-priority','type4-same-public','type5-after-four'}|recovery_cases
    days=pd.DatetimeIndex(['2020-04-24','2020-04-30']) if case in {'new-cf-period','duplicate-nonstandard'} else pd.DatetimeIndex(['2020-04-30','2020-06-05']) if case=='type5-public' else None
    else_days={'type5-recovery':['2020-04-30','2020-05-06','2020-05-11'],'type4-priority':['2020-05-06','2020-05-11'],
        'type4-same-public':['2020-04-30'],'type5-after-four':['2020-04-30'],**{name:['2020-04-30'] for name in recovery_cases}}
    if case not in {'new-cf-period','type5-public','duplicate-nonstandard'}:days=pd.DatetimeIndex(else_days[case])
    income_rows=finance_helpers.interim_records() if q1 else [finance_helpers.income()]
    finance=build_financial_snapshots(income_rows,days,['SH600519'],[finance_helpers.cap(str(d.date())) for d in days])
    financial=finance.for_symbol('SH600519');lineage=finance.lineage.copy()
    for field in ('field_statuses','field_values'):lineage[field]=lineage[field].map(lambda x:json.dumps(x,sort_keys=True))
    context=context_helpers.context('SH600519',days);artifacts={}
    for name,frame in [('financial',financial),('financial_lineage',lineage),('context',context)]:
        p=initial/(name+'.parquet');frame.to_parquet(p,index=False);artifacts[name]=dict(path=p.name,sha256=old.file_hash(p),rows=len(frame))
    (initial/'labels.parquet').write_text('forbidden outcome table')
    summary=dict(run_signature='synthetic-timing-initial',requested_symbols=1,observations=len(days),context_rows=len(days),
        observation_grid=dict(first=days[0].isoformat(),last=days[-1].isoformat(),source_end='2026-10-23T00:00:00'),
        partitions=[dict(symbol='SH600519',artifacts=artifacts)])
    old.write_json(initial/'summary.json',summary);acceptance=tmp_path/'initial-acceptance.json'
    old.write_json(acceptance,dict(passed=True,summary_sha256=old.file_hash(initial/'summary.json'),run_signature=summary['run_signature'],scope=dict(requested_symbols=1,observations=len(days))))
    public_old=[dict(api_name=api,params=dict(ts_code='600519.SH',start_date='20130101',end_date='20261023',report_type=kind),fields=','.join(fields)) for api,fields in old.FIELDS.items() for kind in old.TYPES]
    old.write_json(legacy/'request-windows.json',[dict(request_id=old.request_id(q),public=q,parent=None,root=old.request_id(q),state='queued',children=[]) for q in public_old])
    previous=old.load_collection(legacy,['SH600519']);symbols=['600519.SH'];default=core.base.make_requests(symbols)
    plan=dict(symbols=symbols,root_requests=6,max_logical_requests=6,symbols_sha256=core.base.digest(symbols),requests_sha256=core.base.digest(default),helper_sha256={},
        legacy_scope=dict(request_windows_sha256=previous['windows_sha256'],response_inventory_sha256=previous['inventory_sha256'],complete_symbol_count=0,complete_symbols_sha256=core.base.digest([])),
        initial_input=dict(run_signature=summary['run_signature'],summary_sha256=old.file_hash(initial/'summary.json'),acceptance_sha256=old.file_hash(acceptance)),downstream_observation_cutoff='20261023')
    anchor_binding=full.expected_binding(plan,'synthetic-plan','synthetic-collector');keys=[core.base.request_id(q) for q in default]
    nodes={key:dict(public=q,parent=None,root=key,state='queued',children=[]) for key,q in zip(keys,default)}
    old.write_json(anchor/'scope.json',dict(binding=anchor_binding,root_requests=6,max_logical_requests=6,full_financial_history_certified=False,default_date_range_certified=False,old_collection_modified=False))
    old.write_json(anchor/'checkpoint.json',dict(binding=anchor_binding,roots=keys,max_requests=6,nodes=nodes));old.write_json(anchor/'request-windows.json',[dict(request_id=k,**v) for k,v in nodes.items()])
    terminal=dict(status='request-scope-incomplete',binding=anchor_binding,root_requests=6,root_requests_complete=0,logical_requests_known=6,terminal_windows=0,pending_windows=6,active_workers=0,request_scope_complete=False)
    for name in ('receipt.json','controller.json'):old.write_json(anchor/name,terminal)
    original=full.load_complement_snapshot(anchor,plan,['SH600519'],expected_scope_binding=anchor_binding)
    annual_bs=[record('balancesheet','20181231','20190425',800),record('balancesheet','20191231','20200320',1200)]
    quarter_bs=[record('balancesheet','20190331','20190425',800),record('balancesheet','20200331','20200425',1200)]
    cash=[record('cashflow','20190331','20190425',-20),record('cashflow','20191231','20200320',80),record('cashflow','20200331','20200425',30)]
    supplied={('balancesheet','1'):quarter_bs if q1 else annual_bs,('cashflow','1'):cash};caps={}
    if case in {'new-cf-period','duplicate-nonstandard'}:
        caps[('cashflow','1')]=[record('cashflow','20200331','20200425',999999.,f_ann='20200601')]
        if case=='duplicate-nonstandard':caps[('cashflow','1')]+=list(caps[('cashflow','1')])+[record('cashflow','20200228','20200401',999999.)]
    elif case=='type5-recovery':
        supplied[('balancesheet','1')]=[];supplied[('balancesheet','5')]=quarter_bs[:1]+[record('balancesheet','20200331','20200425',1200,'5'),record('balancesheet','20200331','20200508',1250,'5')]
        supplied[('balancesheet','5')][0]['report_type']='5';caps[('balancesheet','1')]=[record('balancesheet','20200331','20200505',999999.,f_ann='20200601')]
    elif case in {'type4-priority','type4-same-public'}:
        ann='20200425' if case=='type4-same-public' else '20200505';fann=ann if case=='type4-same-public' else '20200508'
        caps[('balancesheet','4')]=[record('balancesheet','20200331',ann,999999.,'4',fann)]
        supplied[('balancesheet','5')]=[record('balancesheet','20200331','20200509',1300.,'5')]
    elif case=='type5-after-four':
        supplied[('balancesheet','4')]=[record('balancesheet','20200331','20200427',1250.,'4')]
        caps[('balancesheet','5')]=[record('balancesheet','20200331','20200429',999999.,'5')]
    elif case=='type5-public':caps[('cashflow','5')]=[record('cashflow','20200331','20200425',999999.,'5','20200601')];supplied[('cashflow','1')]=[record('cashflow','20191231','20200320',80.)]
    elif case in recovery_cases:
        table='balancesheet' if case=='covered-bs-window' else 'cashflow'
        value=1250. if table=='balancesheet' else 35.
        supplied[(table,'4')]=[record(table,'20200331','20200427',value,'4')]
        parent_records=[record(table,'20200331','20200427',999999. if case=='conflicting-cf-four' else value,'4')]
        if case=='duplicated-cf-four':parent_records+=list(parent_records)
        if case=='missing-cf-four':parent_records.append(record(table,'20181231','20190427',50.,'4'))
        if case=='covered-bs-window':parent_records.append(record(table,'20120331','20120425',888888.,'4'))
        if case=='added-money-cf-four':supplied[(table,'4')].append(record(table,'20200331','20200427',36.,'4'))
        if case=='covered-cf-additional':supplied[(table,'4')].append(record(table,'20190331','20190426',-18.,'4'))
        parent_q=next(q for q in default if q['api_name']==table and q['params']['report_type']=='4')
        class AnchorReply:
            status_code=200;headers={'X-Data-Source':'upstream'}
            def iter_content(self,**kwargs):
                fields=parent_q['fields'].split(',')
                yield json.dumps(dict(code=0,data=dict(fields=fields,items=[[r[f] for f in fields] for r in parent_records],count=0,has_more=True))).encode()
            def close(self):pass
        parent_client=full.complement.DefaultPageClient('synthetic-private-anchor-cap',anchor/'cache',symbols,transport=lambda *a,**k:AnchorReply(),sleep=lambda _:None)
        item=parent_client.fetch(parent_q['api_name'],parent_q['params'],parent_q['fields']);key=core.base.request_id(parent_q)
        nodes[key].update(state='failed',status=item['status'],response_sha256=old.file_hash(anchor/'cache'/(key+'.json')))
        old.write_json(anchor/'checkpoint.json',dict(binding=anchor_binding,roots=keys,max_requests=6,nodes=nodes));old.write_json(anchor/'request-windows.json',[dict(request_id=k,**v) for k,v in nodes.items()])
        terminal.update(status='stopped-on-access-or-input-failure',pending_windows=5)
        for name in ('receipt.json','controller.json'):old.write_json(anchor/name,terminal)
        original=full.load_complement_snapshot(anchor,plan,['SH600519'],expected_scope_binding=anchor_binding)
    requests=core.make_requests(symbols);binding={'mode':'synthetic-terminal-caps'};clock=Clock()
    class Reply:
        status_code=200;headers={'X-Data-Source':'upstream'}
        def __init__(self,q):self.q=q
        def iter_content(self,**kwargs):
            q=self.q;slot=(q['api_name'],q['params']['report_type']);records=caps.get(slot,supplied.get(slot,[]));fields=q['fields'].split(',')
            yield json.dumps(dict(code=0,data=dict(fields=fields,items=[[r[f] for f in fields] for r in records],count=0,has_more=slot in caps))).encode()
        def close(self):pass
    client=core.Client('synthetic-private-terminal-timing',source/'cache',requests,transport=lambda *a,**k:Reply({n:v for n,v in k['json'].items() if n!='token'}),clock=clock,sleep=clock.sleep)
    core.base.ensure_scope(source/'scope.json',dict(binding=binding,root_requests=6,new_unique_requests=5,max_transport_attempts_per_run=4897,repair_query_budget=0,full_financial_history_certified=False))
    core.collect(client,requests,source,max_requests=6,binding=binding)
    range_plan=dict(symbols=symbols,logical_requests=6,requests_sha256=core.base.digest(requests),seed={'synthetic':'no-seed'},
        source_anchor=dict(fingerprints=original['fingerprints'],complete_roots=0,complete_request_ids_sha256=core.base.digest([])))
    mappings=[dict(canonical_request_id=e.canonical_id(q),request_id=core.base.request_id(q),request=q,request_contract='research-ann-window' if q['api_name']=='balancesheet' else 'default-page',initial_source_state='planned') for q in requests]
    old.write_json(source/'source-migration.json',dict(anchor=range_plan['source_anchor'],seed=range_plan['seed'],mappings=mappings,original_5010_graph_modified=False,parent_full_history_certified=False))
    contract=dict(plan=plan,anchor_binding=anchor_binding,range_plan=range_plan,range_binding=binding,operator_mode=False)
    corrections=tmp_path/'corrections.json';old.write_json(corrections,dict(notices=[]))
    return dict(initial=initial,legacy=legacy,anchor=anchor,source=source,acceptance=acceptance,contract=contract,corrections=corrections,days=days)


def run(m,f,output):return m.materialize(f['initial'],f['legacy'],f['anchor'],f['source'],output,acceptance=f['acceptance'],
    expected_run_signature='synthetic-timing-initial',correction_notices=[],**f['contract'])


def independent(f,output):
    v=imported('terminal_timing_independent_test',ROOT/'studies/factor-research/verify_economic_terminal_timing.py')
    return v.verify(output,initial=f['initial'],acceptance=f['acceptance'],corrections=f['corrections'],
        anchor_snapshot=f['anchor'],range_snapshot=f['source'],source_contract=f['contract'])


def factors(output):return pd.read_parquet(output/'partitions/symbol=SH600519/factors.parquet').set_index(['forecast_date','factor_id'])


def test_new_cap_period_blocks_old_ag_gpa_without_using_cap_money(tmp_path):
    m=module();f=fixture(m,tmp_path);out=tmp_path/'new';before={p:p.read_bytes() for p in f['source'].rglob('*') if p.is_file()}
    ordinary=tmp_path/'old';m.base.materialize(f['initial'],f['legacy'],f['anchor'],f['source'],ordinary,acceptance=f['acceptance'],
        expected_run_signature='synthetic-timing-initial',correction_notices=[],**f['contract'])
    result=run(m,f,out);old=factors(ordinary);new=factors(out)
    for name in ('asset_growth_yoy','gross_profit_to_assets'):
        assert old.loc[(pd.Timestamp('2020-04-30'),name),'status']=='ok'
        assert new.loc[(pd.Timestamp('2020-04-30'),name),'status']=='unrecoverable_disclosed_period'
        assert new.loc[(pd.Timestamp('2020-04-24'),name),'status']=='ok'
    assert result['request_coverage']==json.loads((ordinary/'summary.json').read_text())['request_coverage']
    assert pd.read_parquet(out/'partitions/symbol=SH600519/raw-cashflow.parquet').empty
    assert {p:p.read_bytes() for p in before}==before
    proof=independent(f,out);assert proof['passed'] and proof['verifier_kind']=='terminal-cap-timing-extension'
    assert proof['verifier_sha256']!=proof['base_verifier_sha256']


@pytest.mark.parametrize('case',['type5-recovery','type4-priority','type4-same-public','type5-after-four','type5-public'])
def test_other_types_keep_availability_priority_and_legal_type5_recovery(tmp_path,case):
    m=module();f=fixture(m,tmp_path,case);out=tmp_path/'out';run(m,f,out);values=factors(out)
    status=values.loc[(slice(None),'asset_growth_yoy'),'status'].tolist()
    expected={'type5-recovery':['ok','unrecoverable_disclosed_period','ok'],
        'type4-priority':['ok','unrecoverable_disclosed_period'],'type4-same-public':['unrecoverable_disclosed_period'],
        'type5-after-four':['ok'],'type5-public':['ok','unrecoverable_disclosed_period']}
    assert status==expected[case]
    assert independent(f,out)['passed']
    for table in ('balancesheet','cashflow'):
        raw=pd.read_parquet(out/('partitions/symbol=SH600519/raw-'+table+'.parquet'))
        amount='total_assets' if table=='balancesheet' else 'n_cashflow_act'
        assert not raw[amount].eq(999999.).any()


@pytest.mark.parametrize('damage',['ordinal','raw-sha','identity','omit','amount-injected'])
def test_independent_verifier_rejects_notice_tampering_and_cap_money(tmp_path,damage):
    m=module();f=fixture(m,tmp_path);out=tmp_path/'out';run(m,f,out)
    if damage=='amount-injected':
        summary=json.loads((out/'summary.json').read_text());a=summary['partitions'][0]['artifacts']['raw_cashflow'];path=out/a['path']
        entry=json.loads((out/'cap-timing-evidence.json').read_text())['entries'][0]
        forged=dict(entry['identity'],n_cashflow_act=999999.,net_profit=None,source_record_id=entry['request_id']+':0',
            source_ref='observed-default-page/cashflow/'+entry['request_id']+'/'+entry['source_response_sha256'])
        data=pd.DataFrame([forged],columns=pd.read_parquet(path).columns)
        data.to_parquet(path,index=False);a.update(sha256=m.old.file_hash(path),rows=len(data));m.old.write_json(out/'summary.json',summary)
    else:
        path=out/'cap-timing-evidence.json';value=json.loads(path.read_text())
        if damage=='ordinal':value['entries'][0]['ordinal']+=1
        elif damage=='raw-sha':value['entries'][0]['source_response_sha256']='0'*64
        elif damage=='identity':value['entries'][0]['identity']['ann_date']='20200301'
        else:value['entries']=[]
        m.old.write_json(path,value)
        # A recomputed file hash must not turn wrong source semantics into valid evidence.
        summary=json.loads((out/'summary.json').read_text());summary['cap_timing_evidence']['sha256']=m.old.file_hash(path);m.old.write_json(out/'summary.json',summary)
    with pytest.raises(ValueError):independent(f,out)


def test_default_entry_is_offline(monkeypatch,capsys):
    m=module();monkeypatch.setattr(sys,'argv',['timing']);m.main();x=json.loads(capsys.readouterr().out)
    assert x['network_performed'] is False and x['cap_amounts_admitted'] is False


def test_duplicate_ordinals_and_nonstandard_evidence_are_preserved_without_money(tmp_path):
    m=module();f=fixture(m,tmp_path,'duplicate-nonstandard');out=tmp_path/'out';run(m,f,out)
    entries=json.loads((out/'cap-timing-evidence.json').read_text())['entries']
    assert [e['ordinal'] for e in entries]==[0,1,2] and [e['used_for_timing'] for e in entries]==[True,True,False]
    trace=pd.read_parquet(out/'partitions/symbol=SH600519/lineage.parquet')
    selected=trace[(trace.observation_date==pd.Timestamp('2020-04-30'))&(trace.statement=='cashflow')&(trace.component=='current')].iloc[0]
    assert set(json.loads(selected.source_refs))=={entries[0]['source_ref'],entries[1]['source_ref']}
    assert independent(f,out)['used_cap_timing_entries']==2


def test_later_qualified_same_request_identity_restores_body_without_using_old_cap_money(tmp_path):
    m=module();f=fixture(m,tmp_path,'covered-cf-four');out=tmp_path/'out';run(m,f,out)
    values=factors(out);assert values.iloc[0].status=='ok'
    assert values.loc[(pd.Timestamp('2020-04-30'),'cashflow_yield_ttm'),'value']==pytest.approx(135/2000)
    assert independent(f,out)['passed']
    entries=json.loads((out/'cap-timing-evidence.json').read_text())['entries'];assert len(entries)==1 and entries[0]['dataset']=='anchor'
    raw=pd.read_parquet(out/'partitions/symbol=SH600519/raw-cashflow.parquet')
    assert raw.source_record_id.str.startswith(entries[0]['request_id']+':').any() and not raw.n_cashflow_act.eq(999999.).any()


@pytest.mark.parametrize('case',['conflicting-cf-four','duplicated-cf-four','missing-cf-four','added-money-cf-four'])
def test_source_money_conflict_or_lost_parent_multiset_rejects_before_materialization(tmp_path,case):
    m=module();f=fixture(m,tmp_path,case);out=tmp_path/'out'
    before={p:p.read_bytes() for root in (f['anchor'],f['source']) for p in root.rglob('*') if p.is_file()}
    with pytest.raises(ValueError,match='cap-qualified'):run(m,f,out)
    assert not out.exists() and {p:p.read_bytes() for p in before}==before


@pytest.mark.parametrize('case',['covered-bs-window','covered-cf-additional'])
def test_true_common_query_domain_ignores_outside_parent_rows_and_allows_new_records(tmp_path,case):
    m=module();f=fixture(m,tmp_path,case);out=tmp_path/'out';run(m,f,out)
    assert independent(f,out)['passed'] and factors(out).status.eq('ok').all()


def test_independent_verifier_rechecks_raw_money_not_builder_metadata_only_entries(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path,'conflicting-cf-four');out=tmp_path/'forged'
    # Simulate the previous identity-only producer, without changing any source file.
    monkeypatch.setattr(m,'assert_cap_source_consistency',lambda *a:0)
    run(m,f,out)
    with pytest.raises(ValueError,match='cap source'):independent(f,out)


@pytest.mark.parametrize('target',['input','foreign','active'])
def test_input_foreign_output_and_active_source_are_not_modified(tmp_path,target):
    m=module();f=fixture(m,tmp_path);out=f['initial'] if target=='input' else tmp_path/'out'
    if target=='foreign':out.mkdir();(out/'summary.json').write_text('{"another-task":true}')
    if target=='active':lease=tmp_path/'run.lock';lease.write_text('active');f['contract']['operator_lease']=lease
    before={p:p.read_bytes() for p in f['initial'].rglob('*') if p.is_file()}
    old_output=(out/'summary.json').read_bytes() if (out/'summary.json').exists() else None
    with pytest.raises(ValueError):run(m,f,out)
    assert {p:p.read_bytes() for p in before}==before
    if old_output is not None:assert (out/'summary.json').read_bytes()==old_output
