"""仅调度容量的逐请求退避；合成HTTP，不读取卡profile或真实Y。"""

from collections import deque
from datetime import datetime,timedelta,timezone
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'studies/factor-research/operate_economic_research_range.py'
TOKEN='synthetic-private-capacity-operator-token'


def module():
    spec=importlib.util.spec_from_file_location('capacity_operator_test',PATH)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


class Clock:
    def __init__(self):self.value=0.;self.waits=[]
    def __call__(self):return self.value
    def sleep(self,seconds):self.waits.append(seconds);self.value+=seconds
    def utc(self):return datetime(2026,11,17,tzinfo=timezone.utc)+timedelta(seconds=self.value)


class Reply:
    def __init__(self,q,code=200,*,message='upstream scheduling capacity temporarily unavailable',partial=False):
        self.status_code=code;self.headers={'X-Data-Source':'upstream','Retry-After':'1'}
        if code!=200:self.payload=dict(code=code,msg=message+' '+TOKEN)
        else:
            p=q['params'];names=q['fields'].split(',');row=dict(ts_code=p['ts_code'],ann_date='20180430',f_ann_date='20180430',
                end_date='20171231',report_type=p['report_type'],comp_type='1',update_flag='0',total_assets=100.,n_cashflow_act=10.,net_profit=None)
            self.payload=dict(code=0,data=dict(fields=names,items=[[row[k] for k in names]],count=0,has_more=False))
        if partial:self.payload['meta']=dict(partial=True)
    def iter_content(self,**kwargs):yield json.dumps(self.payload).encode()
    def close(self):pass


def client(m,output,requests,codes,clock,**options):
    replies=deque(codes);calls=[]
    def transport(*args,**kwargs):
        q={k:v for k,v in kwargs['json'].items() if k!='token'};calls.append(q)
        value=replies.popleft();return value(q) if callable(value) else Reply(q,value)
    m.core.base.annual.now=lambda:clock.utc().isoformat()
    c=m.Client(TOKEN,output/'cache',requests,transport=transport,clock=clock,sleep=clock.sleep,utcnow=clock.utc,**options)
    return c,calls


def test_capacity_count_is_per_request_and_success_resets_without_losing_cumulative_429(tmp_path):
    m=module();q=m.core.make_requests(['300661.SZ'])[:3];clock=Clock()
    c,calls=client(m,tmp_path,q,[429,200,429,200,429,200],clock)
    r=m.collect(c,q,tmp_path,max_requests=3)
    assert len(calls)==6 and r['root_requests_complete']==3 and r['request_scope_complete']
    assert r['rate_limit']['http_429_count']==3 and r['rate_limit']['http_429_count_all_runs']==3
    assert r['rate_limit']['request_capacity_consecutive']==0
    assert clock.waits.count(30.)==3 and 60. not in clock.waits


def test_one_request_stops_after_three_consecutive_capacity_failures_with_30_60_wait(tmp_path):
    m=module();q=m.core.make_requests(['300661.SZ'])[:1];clock=Clock()
    c,calls=client(m,tmp_path,q,[429,429,429],clock)
    r=m.collect(c,q,tmp_path,max_requests=1)
    assert len(calls)==3 and clock.waits==[30.,60.] and r['root_requests_complete']==0
    assert r['rate_limit']['stop_reason']=='request-capacity-budget-exhausted'
    assert r['rate_limit']['request_capacity_consecutive']==3
    assert next(iter(json.loads((tmp_path/'checkpoint.json').read_text())['nodes'].values()))['state']=='failed'
    fresh,_=client(m,tmp_path,q,[],clock)
    with pytest.raises(ValueError,match='consecutive'):m.collect(fresh,q,tmp_path,max_requests=1,resume=True)


@pytest.mark.parametrize('reply',[lambda q:Reply(q,429,message='rate limit'),lambda q:Reply(q,403),
    lambda q:Reply(q,429,message='账户余额不足'),lambda q:Reply(q,429,partial=True)])
def test_unknown_permission_quota_and_partial_are_not_retried(tmp_path,reply):
    m=module();q=m.core.make_requests(['300661.SZ'])[:1];clock=Clock()
    c,calls=client(m,tmp_path,q,[reply],clock);r=m.collect(c,q,tmp_path,max_requests=1)
    assert len(calls)==1 and clock.waits==[] and not r['request_scope_complete']


def test_budget_before_new_root_is_queued_not_a_fake_failed_input(tmp_path):
    m=module();q=m.core.make_requests(['300661.SZ'])[:2];clock=Clock()
    c,calls=client(m,tmp_path,q,[200],clock,operation_budget=1)
    r=m.collect(c,q,tmp_path,max_requests=2)
    nodes=list(json.loads((tmp_path/'checkpoint.json').read_text())['nodes'].values())
    assert len(calls)==1 and r['status']=='stopped-on-operation-budget'
    assert [n['state'] for n in nodes]==['complete','queued'] and r['failures']==[]
    assert nodes[1]['status']=='queued-operation-budget'
    assert not (tmp_path/'cache'/(m.core.base.request_id(q[1])+'.json')).exists()


def test_budget_after_capacity_keeps_real_http_failure_but_pauses_root_queued(tmp_path):
    m=module();q=m.core.make_requests(['300661.SZ'])[:1];clock=Clock()
    c,calls=client(m,tmp_path,q,[429],clock,operation_budget=1)
    r=m.collect(c,q,tmp_path,max_requests=1)
    node=next(iter(json.loads((tmp_path/'checkpoint.json').read_text())['nodes'].values()))
    cached=json.loads(next((tmp_path/'cache').glob('*.json')).read_text())
    assert len(calls)==1 and clock.waits==[] and r['status']=='stopped-on-operation-budget' and r['failures']==[]
    assert node['state']=='queued' and node['status']=='queued-operation-budget' and node['response_sha256']
    assert cached['http_status']==429 and cached['status']=='http_error'
    assert r['rate_limit']['transport_attempts_this_run']==1


def test_capacity_budget_and_wait_are_inherited_across_a_budget_pause(tmp_path):
    m=module();q=m.core.make_requests(['300661.SZ'])[:1];clock=Clock()
    first,_=client(m,tmp_path,q,[429],clock,operation_budget=1);m.collect(first,q,tmp_path,max_requests=1)
    clock.sleep(40.);clock.waits=[]
    second,calls=client(m,tmp_path,q,[429,200],clock,operation_budget=3)
    r=m.collect(second,q,tmp_path,max_requests=1,resume=True)
    assert len(calls)==2 and clock.waits==[60.] and r['root_requests_complete']==1
    assert r['rate_limit']['http_429_count']==1 and r['rate_limit']['http_429_count_all_runs']==2
    ledger=[json.loads(x) for x in (tmp_path/'http-attempt-history.jsonl').read_text().splitlines()]
    inherited=[x for x in ledger if x['kind']=='inherited-capacity-backoff'][-1]
    assert inherited['prior_request_capacity_failures']==1 and inherited['additional_wait_seconds']==0
    assert inherited['elapsed_since_previous_close_seconds']>=30
    retry=[x for x in ledger if x['kind']=='backoff-started'][-1]
    assert retry['request_capacity_count']==2 and retry['run_429_count']==1


def test_inherited_wait_is_actually_respected_when_old_close_is_recent(tmp_path):
    m=module();q=m.core.make_requests(['300661.SZ'])[:1];clock=Clock()
    first,_=client(m,tmp_path,q,[429],clock,operation_budget=1);m.collect(first,q,tmp_path,max_requests=1)
    second,calls=client(m,tmp_path,q,[200],clock,operation_budget=2)
    r=m.collect(second,q,tmp_path,max_requests=1,resume=True)
    assert len(calls)==1 and clock.waits==[30.] and r['root_requests_complete']==1


def test_operator_adoption_copies_old_success_and_raw_without_modifying_source(tmp_path):
    m=module();q=m.core.make_requests(['300661.SZ'])[:3];source=tmp_path/'frozen';output=tmp_path/'operator';clock=Clock()
    codes=deque([429,200,429,200,429])
    def transport(*args,**kwargs):
        public={k:v for k,v in kwargs['json'].items() if k!='token'};return Reply(public,codes.popleft())
    original_spec=importlib.util.spec_from_file_location('original_core_fixture',ROOT/'studies/factor-research/collect_economic_research_range.py')
    original_core=importlib.util.module_from_spec(original_spec);original_spec.loader.exec_module(original_core)
    original_core.base.annual.now=lambda:clock.utc().isoformat()
    old=original_core.Client(TOKEN,source/'cache',q,transport=transport,clock=clock,sleep=clock.sleep,cooperative=True)
    old_binding={'mode':'original-core'}
    original_core.base.ensure_scope(source/'scope.json',dict(binding=old_binding,root_requests=3))
    original_core.collect(old,q,source,max_requests=3,binding=old_binding)
    original={p.relative_to(source):p.read_bytes() for p in source.rglob('*') if p.is_file()}
    new_binding={'mode':'capacity-per-request','old_binding':old_binding}
    m.adopt(source,output,q,old_binding,new_binding,expected_complete=2,expected_transports=5)
    assert {p.relative_to(source):p.read_bytes() for p in source.rglob('*') if p.is_file()}==original
    for path in (source/'cache').glob('*.json'):assert (output/'cache'/path.name).read_bytes()==path.read_bytes()
    clock.sleep(100.);clock.waits=[]
    fresh,calls=client(m,output,q,[200],clock)
    result=m.collect(fresh,q,output,max_requests=3,binding=new_binding,resume=True)
    assert calls==[q[2]] and result['root_requests_complete']==3
    assert json.loads((output/'operator-migration.json').read_text())['original_binding']==old_binding
    assert json.loads((output/'checkpoint.json').read_text())['binding']==new_binding


def test_same_adoption_cannot_spawn_another_operator_output(tmp_path):
    m=module();root=tmp_path/'claims';m.core.base.claim_output(root,'same-operator-source',tmp_path/'one')
    with pytest.raises(ValueError):m.core.base.claim_output(root,'same-operator-source',tmp_path/'two')


def test_default_operator_entry_only_shows_frozen_policy_without_reading_card(monkeypatch,capsys):
    m=module();monkeypatch.setattr(sys,'argv',[str(PATH)])
    monkeypatch.setattr(m.getpass,'getpass',lambda *a:pytest.fail('default must not read card'))
    m.main();value=json.loads(capsys.readouterr().out)
    assert value['network_performed'] is False and value['policy']['max_transport_attempts_per_run']==4897
