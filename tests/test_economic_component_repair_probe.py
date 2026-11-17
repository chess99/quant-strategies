"""薄repair pilot仅合成：终态/X绑定、period、重复次数、一次预算与首错停。"""

import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
import pytest


ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'studies/factor-research/probe_economic_component_repair.py'


def module():
    spec=importlib.util.spec_from_file_location('component_repair_probe_test',PATH);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


class Clock:
    def __init__(self):self.value=0.;self.waits=[]
    def __call__(self):return self.value
    def sleep(self,s):self.waits.append(s);self.value+=s


def row(period,ann,value=10.):
    return dict(ts_code='600004.SH',ann_date=ann,f_ann_date=ann,end_date=period,report_type='1',comp_type='1',update_flag='0',
        n_cashflow_act=value,net_profit=None)


class Reply:
    def __init__(self,q,rows,*,cap=False,code=200,partial=False):
        self.status_code=code;self.headers={'X-Data-Source':'upstream'};fields=q['fields'].split(',')
        self.payload=dict(code=0,data=dict(fields=fields,items=[[r[f] for f in fields] for r in rows],count=0,has_more=cap)) if code==200 else dict(code=code,msg='synthetic error')
        if partial:self.payload['meta']=dict(partial=True)
    def iter_content(self,**k):yield json.dumps(self.payload).encode()
    def close(self):pass


def fixture(m,tmp_path,monkeypatch,*,duplicates=False,overlap=False,parent_snapshot=None):
    parent=tmp_path/'parent';parent.mkdir();q=m.core.base.make_requests(['600004.SH'])[3]
    rows=[row('20170930','20171031',30.),row('20161231','20170429',100.),row('20160930','20161031',-20.)]
    if duplicates:rows.insert(0,dict(rows[0]))
    if overlap:
        for r in rows:
            if r['end_date']=='20170930':r.update(ann_date='20180102',f_ann_date='20180102')
    def parent_reply(*a,**k):
        reply=Reply(q,rows,cap=True)
        if parent_snapshot:reply.headers['X-Data-Snapshot']=parent_snapshot;reply.payload['data']['count']=len(rows)
        return reply
    raw=m.annual.AnnualProbeClient('synthetic-private-parent',transport=parent_reply,
        request_validator=lambda _:None,response_assessor=m.core.assess,max_requests=1).fetch(q)
    key=m.annual.request_id(q);m.write(parent/'raw.json',raw)
    cache=dict(raw,**q,status='unresolved_cap',observed_status=raw['status'],source_response_path='raw.json',source_response_sha256=m.sha(parent/'raw.json'))
    m.write(parent/'cache.json',cache)
    node=dict(public=q,state='unresolved',status='unresolved-cap',response_sha256=m.sha(parent/'cache.json'),root=key,parent=None,children=[])
    # Cache path follows the actual selector identity.
    (parent/'cache').mkdir();(parent/'cache.json').rename(parent/'cache'/(key+'.json'))
    m.write(parent/'checkpoint.json',dict(nodes={key:node}));m.write(parent/'scope.json',dict(binding=dict(kind='economic-resilient-v1',requests_sha256='f'*64)))
    for name in ['receipt.json','controller.json']:m.write(parent/name,dict(status='request-scope-incomplete',active_workers=0))
    files=m.file_inventory(parent);inventory=tmp_path/'inventory.json';m.write(inventory,dict(files=files,inventory_sha256=m.digest(files)))
    initial=tmp_path/'initial';initial.mkdir();date=pd.Timestamp('2018-01-05');f=dict(symbol='SH600004',observation_date=date,known_disclosed_period=pd.Timestamp('2017-09-30'),decision_at=pd.Timestamp('2018-01-06',tz='Asia/Shanghai'))
    for field,value in [('net_income_ttm',100.),('gross_profit_ttm',200.),('total_market_cap',2000.)]:
        f[field]=value;f[field+'__status']='ok';f[field+'__available_at']=pd.Timestamp('2018-01-05 16:00',tz='Asia/Shanghai')
    frames=dict(financial=pd.DataFrame([f]),context=pd.DataFrame([dict(symbol='SH600004',forecast_date=date,cohort_eligible=True)]),
        financial_lineage=pd.DataFrame([dict(symbol='SH600004',observation_date=date,component='current',report_period=pd.Timestamp('2017-09-30'))]))
    artifacts={}
    for name,frame in frames.items():
        p=initial/(name+'.parquet');frame.to_parquet(p,index=False);artifacts[name]=dict(path=p.name,sha256=m.sha(p),rows=len(frame))
    (initial/'labels.parquet').write_text('never read Y')
    summary=dict(run_signature='synthetic-accepted-x',partitions=[dict(symbol='SH600004',artifacts=artifacts)]);m.write(initial/'summary.json',summary)
    acceptance=tmp_path/'acceptance.json';m.write(acceptance,dict(passed=True,summary_sha256=m.sha(initial/'summary.json'),run_signature=summary['run_signature']))
    entries=[];selectors=[]
    for i,(role,p) in enumerate([('current','20170930'),('prior_annual','20161231'),('prior_same_quarter','20160930')]):
        entries.append(dict(id='d'+str(i),symbol='SH600004',observation_date='20180105',factor_id='cashflow_yield_ttm',table='cashflow',report_type='1',
            kind='amount',component=role,current_period_seed='20170930',required_period=p))
        child=dict(q,params=dict(q['params'],period=p))
        selectors.append(dict(id='s'+str(i),parent_actual_request_id=key,parent_canonical_request_id=key,parent_raw_sha256=cache['source_response_sha256'],
            request=child,demand_ids=['d'+str(i)],owner_rank=i))
    entries.append(dict(id='d3',symbol='SH600004',observation_date='20180105',factor_id='asset_growth_yoy',table='cashflow',report_type='1',
        kind='timing',component='latest-period',current_period_seed='20170930',domain_start='20171231',domain_end='20180105'))
    selectors.append(dict(id='s3',parent_actual_request_id=key,parent_canonical_request_id=key,parent_raw_sha256=cache['source_response_sha256'],
        request=dict(q,params=dict(q['params'],start_date='20171231',end_date='20180105')),demand_ids=['d3'],owner_rank=3))
    demand=tmp_path/'demand.json';m.write(demand,dict(parent_inventory_sha256=m.digest(files),initial_summary_sha256=m.sha(initial/'summary.json'),
        initial_acceptance_sha256=m.sha(acceptance),read_label_tables=False,input_coverage_certified=False,entries=entries))
    plan=tmp_path/'plan.json';bindings=dict(parent_inventory_sha256=m.digest(files),parent_inventory_file_sha256=m.sha(inventory),
        initial_summary_sha256=m.sha(initial/'summary.json'),initial_acceptance_sha256=m.sha(acceptance),demand_sha256=m.sha(demand))
    m.write(plan,dict(schema_version=1,study_id=m.STUDY,status='frozen-approved-for-pilot',limits=m.LIMITS,bindings=bindings,
        helper_sha256=m.code_hashes(),selectors=selectors))
    monkeypatch.setattr(m,'audit_parent',lambda *a,**k:dict(rows={'SH600004':{'balancesheet':[],'cashflow':[]}},fingerprints={'synthetic':'terminal'}))
    return dict(parent=parent,inventory=inventory,initial=initial,acceptance=acceptance,demand=demand,plan=plan,rows=rows,q=q,key=key,lease=tmp_path/'lease')


def checked(m,f):return m.check_plan(f['plan'],parent=f['parent'],inventory=f['inventory'],initial=f['initial'],acceptance=f['acceptance'],demand=f['demand'],lease_directory=f['lease'])


def run(m,f,c,output,transport):return m.run_probe(c,'synthetic-private-pilot-token',output,approved_plan_sha=c.plan_sha,
    claim_directory=output.parent/'claims',transport=transport,clock=f['clock'],sleep=f['clock'].sleep)


def normal_transport(m,f,calls,*,cap_first=False,bad_period=False,missing_duplicate=False):
    def transport(*a,**k):
        assert k['verify'] is True and k['allow_redirects'] is False
        q={n:v for n,v in k['json'].items() if n!='token'};calls.append(q)
        rows=[r for r in f['rows'] if m.matches(r,q)]
        if missing_duplicate and rows:rows=rows[1:]
        if bad_period and 'period' in q['params']:rows=[row('20160630','20160830')]
        return Reply(q,rows,cap=cap_first and len(calls)==1)
    return transport


def test_four_once_selectors_keep_raw_and_x_only_without_touching_parent(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path,monkeypatch);f['clock']=Clock();c=checked(m,f);before=m.file_inventory(f['parent']);calls=[]
    r=run(m,f,c,tmp_path/'out',normal_transport(m,f,calls))
    assert len(calls)==4 and r['http_attempts']==4 and all(o['state']=='qualified-child-observation' for o in r['outcomes'])
    assert all('start_date' not in q['params'] for q in calls[:3]) and r['input_coverage_certified'] is False
    assert m.file_inventory(f['parent'])==before and r['read_label_tables'] is False and min(s for s in f['clock'].waits if s)>0


@pytest.mark.parametrize('change',['proposal','active','inventory','x','demand','duplicate','offset','period-and-dates','long-cf-window','canonical'])
def test_unapproved_unbound_or_outside_contract_plans_do_not_send(tmp_path,monkeypatch,change):
    m=module();f=fixture(m,tmp_path,monkeypatch);plan=m.read(f['plan'])
    if change=='proposal':plan['status']='proposal'
    elif change=='active':m.write(f['parent']/'receipt.json',dict(status='collecting',active_workers=1))
    elif change=='inventory':(f['parent']/'raw.json').write_text('{}')
    elif change=='x':plan['bindings']['initial_summary_sha256']='0'*64
    elif change=='demand':plan['bindings']['demand_sha256']='0'*64
    elif change=='duplicate':plan['selectors'][1]['request']=plan['selectors'][0]['request']
    elif change=='offset':plan['selectors'][0]['request']['params']['offset']=0
    elif change=='period-and-dates':plan['selectors'][0]['request']['params'].update(start_date='20170101',end_date='20171231')
    elif change=='long-cf-window':plan['selectors'][3]['request']['params']['start_date']='20160101'
    else:plan['selectors'][0]['parent_canonical_request_id']='0'*64
    m.write(f['plan'],plan);calls=[];f['clock']=Clock()
    with pytest.raises(ValueError):
        c=checked(m,f);run(m,f,c,tmp_path/'out',normal_transport(m,f,calls))
    assert calls==[]


def test_wrong_period_is_fatal_even_when_child_is_capped(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path,monkeypatch);f['clock']=Clock();c=checked(m,f);calls=[]
    r=run(m,f,c,tmp_path/'out',normal_transport(m,f,calls,cap_first=True,bad_period=True))
    assert len(calls)==1 and r['outcomes'][0]['state']=='failed-child-input' and r['outcomes'][1]['state']=='queued'


def test_cap_remains_unresolved_but_other_registered_selectors_continue(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path,monkeypatch);f['clock']=Clock();c=checked(m,f);calls=[]
    r=run(m,f,c,tmp_path/'out',normal_transport(m,f,calls,cap_first=True))
    assert len(calls)==4 and r['outcomes'][0]['state']=='unresolved-cap' and r['input_coverage_certified'] is False


def test_missing_parent_duplicate_is_not_deduplicated_away(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path,monkeypatch,duplicates=True);f['clock']=Clock();c=checked(m,f);calls=[]
    r=run(m,f,c,tmp_path/'out',normal_transport(m,f,calls,missing_duplicate=True))
    assert len(calls)==1 and r['outcomes'][0]['reason']=='parent-child-counter-conflict'


def test_overlap_has_one_owner_and_preserves_within_page_duplicate_ordinals(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path,monkeypatch,duplicates=True,overlap=True);f['clock']=Clock();c=checked(m,f);calls=[]
    r=run(m,f,c,tmp_path/'out',normal_transport(m,f,calls))
    assert len(calls)==4 and r['prospective_owner_rows']['s0']==2 and r['prospective_owner_rows'].get('s3',0)==0
    assert sum(r['prospective_owner_rows'].values())==4


def test_added_same_identity_money_change_cannot_hide_behind_full_field_keys(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path,monkeypatch);f['clock']=Clock();c=checked(m,f);calls=[]
    def transport(*a,**k):
        q={n:v for n,v in k['json'].items() if n!='token'};calls.append(q);selected=[r for r in f['rows'] if m.matches(r,q)]
        return Reply(q,selected+[dict(selected[0],n_cashflow_act=999.)])
    r=run(m,f,c,tmp_path/'out',transport)
    assert len(calls)==1 and r['outcomes'][0]['reason']=='identity-money-conflict'


def test_http_partial_and_source_drift_stop_the_whole_pilot(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path,monkeypatch);f['clock']=Clock();c=checked(m,f);calls=[]
    def transport(*a,**k):
        q={n:v for n,v in k['json'].items() if n!='token'};calls.append(q);return Reply(q,[],code=403)
    r=run(m,f,c,tmp_path/'out',transport)
    assert len(calls)==1 and all(o['state']=='queued' for o in r['outcomes'][1:])


def test_active_parent_is_rejected_before_reading_raw_inventory(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path,monkeypatch);m.write(f['parent']/'receipt.json',dict(status='collecting',active_workers=1))
    original=m.file_inventory
    monkeypatch.setattr(m,'file_inventory',lambda path:pytest.fail('must not hash active raw source') if Path(path)==f['parent'] else original(path))
    with pytest.raises(ValueError,match='not terminal'):checked(m,f)


def test_unknown_parent_snapshot_does_not_hide_known_sibling_snapshot_conflict(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path,monkeypatch);f['clock']=Clock();c=checked(m,f);calls=[]
    base=normal_transport(m,f,calls)
    def transport(*a,**k):
        reply=base(*a,**k);reply.headers['X-Data-Snapshot']='A' if len(calls)==1 else 'B'
        reply.payload['data']['count']=len(reply.payload['data']['items']);return reply
    r=run(m,f,c,tmp_path/'out',transport)
    assert len(calls)==2 and r['outcomes'][0]['state']=='qualified-child-observation'
    assert r['outcomes'][1]['reason']=='source-generation-conflict' and r['outcomes'][2]['state']=='queued'


def test_capped_child_still_checks_snapshot_against_parent_before_continuing(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path,monkeypatch,parent_snapshot='A');f['clock']=Clock();c=checked(m,f);calls=[]
    base=normal_transport(m,f,calls,cap_first=True)
    def transport(*a,**k):
        reply=base(*a,**k);reply.headers['X-Data-Snapshot']='B';reply.payload['data']['count']=len(reply.payload['data']['items']);return reply
    r=run(m,f,c,tmp_path/'out',transport)
    assert len(calls)==1 and r['outcomes'][0]['reason']=='source-generation-conflict' and r['outcomes'][1]['state']=='queued'


def test_unselected_same_issuer_cap_contributes_positive_latest_period_timing(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path,monkeypatch);q=m.core.make_requests(['600004.SH'])[0]
    entity=dict(ts_code='600004.SH',ann_date='20180102',f_ann_date='20190102',end_date='20171231',report_type='1',comp_type='1',update_flag='0',total_assets=1000.)
    raw=m.annual.AnnualProbeClient('synthetic-private-additional-cap',transport=lambda *a,**k:Reply(q,[entity],cap=True),
        request_validator=lambda _:None,response_assessor=m.core.assess,max_requests=1).fetch(q)
    key=m.annual.request_id(q);path=f['parent']/'additional-raw.json';m.write(path,raw)
    cached=dict(raw,**q,status='unresolved_cap',observed_status=raw['status'],source_response_path=path.name,source_response_sha256=m.sha(path))
    cp=f['parent']/'cache'/(key+'.json');m.write(cp,cached);checkpoint=m.read(f['parent']/'checkpoint.json')
    checkpoint['nodes'][key]=dict(public=q,state='unresolved',status='unresolved-cap',response_sha256=m.sha(cp),root=key,parent=None,children=[]);m.write(f['parent']/'checkpoint.json',checkpoint)
    files=m.file_inventory(f['parent']);m.write(f['inventory'],dict(files=files,inventory_sha256=m.digest(files)))
    report=m.read(f['demand']);report['parent_inventory_sha256']=m.digest(files);m.write(f['demand'],report)
    plan=m.read(f['plan']);plan['bindings'].update(parent_inventory_sha256=m.digest(files),parent_inventory_file_sha256=m.sha(f['inventory']),demand_sha256=m.sha(f['demand']));m.write(f['plan'],plan)
    repair=dict(request_id=key,request=q,source_response_path=path.name,source_response_sha256=m.sha(path))
    monkeypatch.setattr(m,'audit_parent',lambda *a,**k:dict(rows={'SH600004':{'balancesheet':[],'cashflow':[]}},repairs=[repair],fingerprints={'synthetic':'terminal'}))
    with pytest.raises(ValueError,match='period seed'):checked(m,f)


def test_changing_output_or_plan_comment_cannot_reset_pilot_family_budget(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path,monkeypatch);f['clock']=Clock();c=checked(m,f);calls=[]
    run(m,f,c,tmp_path/'one',normal_transport(m,f,calls));plan=m.read(f['plan']);plan['note']='format-only new comment';m.write(f['plan'],plan)
    next_c=checked(m,f)
    with pytest.raises(ValueError,match='already claimed'):run(m,f,next_c,tmp_path/'two',normal_transport(m,f,calls))
    assert len(calls)==4


def test_default_does_not_read_card_or_source(monkeypatch,capsys):
    m=module();monkeypatch.setattr(sys,'argv',[str(PATH)]);monkeypatch.setattr(m,'check_plan',lambda *a,**k:pytest.fail('offline default'))
    m.main();assert json.loads(capsys.readouterr().out)['http_budget_now']==0
