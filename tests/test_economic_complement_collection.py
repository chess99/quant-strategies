"""固定835补集与5010默认页：不联网、不恢复旧宽请求图。"""

from collections import deque
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'studies/factor-research/collect_economic_complement.py'
TOKEN='synthetic-private-complement-token'


def module():
    spec=importlib.util.spec_from_file_location('economic_complement_test',PATH)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


class Clock:
    def __init__(self):self.value=0.;self.waits=[]
    def __call__(self):return self.value
    def advance(self,seconds):self.value+=seconds
    def sleep(self,seconds):self.waits.append(seconds);self.advance(seconds)


class Reply:
    def __init__(self,public,*,status=200,count_conflict=True,clock=None,message='',partial=False):
        self.status_code=status;self.headers={'X-Data-Source':'upstream' if status==200 else 'application',
            'Retry-After':'1'};self.clock=clock
        if status!=200:self.body=dict(code=status,msg=message)
        else:
            names=public['fields'].split(',');row=dict(ts_code=public['params']['ts_code'],ann_date='20180430',
                f_ann_date='20180430',end_date='20171231',report_type=public['params']['report_type'],comp_type='1',
                update_flag='0',total_assets=100.,n_cashflow_act=-50.,net_profit=None)
            self.body=dict(code=0,data=dict(fields=names,items=[[row[k] for k in names]]))
            if count_conflict:self.body['data'].update(count=0,has_more=False)
        if partial:self.body['meta']=dict(partial=True)
    def iter_content(self,**kwargs):
        if self.clock:self.clock.advance(3.)
        yield json.dumps(self.body).encode()
    def close(self):
        if self.clock:self.clock.advance(2.)


def test_plan_is_exact_835_complement_of_complete568_without_market_or_financial_filters():
    m=module();plan,symbols=m.load_plan(ROOT/'studies/factor-research/economic-complement-collection-plan.json')
    assert len(symbols)==835 and symbols[0]=='300395.SZ' and symbols[-1]=='689009.SH'
    assert sum(x.endswith('.SH') for x in symbols)==745 and sum(x.endswith('.SZ') for x in symbols)==90
    requests=m.make_requests(symbols);assert len(requests)==5010 and len({m.request_id(q) for q in requests})==5010
    for q in requests:
        assert set(q['params'])=={'ts_code','report_type','limit'} and q['params']['limit']==1000
        assert len(q['fields'].split(','))==(8 if q['api_name']=='balancesheet' else 9)
    assert plan['complete_history_certified'] is False


def test_complement_guards_reject_dates_aliases_fields_and_unregistered_symbols():
    m=module();q=m.make_requests(['300395.SZ'])[0];validate=m.request_validator(['300395.SZ'])
    validate(q)
    for modified in [dict(q,params=dict(q['params'],start_date='20130101')),
        dict(q,params=dict(q['params'],ts_code='000651.SZ')),dict(q,api_name='cashflow_vip'),dict(q,fields=q['fields']+',roe')]:
        with pytest.raises(ValueError):validate(modified)


def test_fresh_clients_share_a_global_gap_after_previous_response_close(tmp_path):
    m=module();clock=Clock();starts=[]
    def transport(*args,**kwargs):
        starts.append(clock());q={k:v for k,v in kwargs['json'].items() if k!='token'}
        return Reply(q,clock=clock)
    client=m.DefaultPageClient(TOKEN,tmp_path/'cache',['300395.SZ'],transport=transport,clock=clock,sleep=clock.sleep)
    requests=m.make_requests(['300395.SZ'])[:2]
    out=m.collect_pages(client,requests,tmp_path,max_requests=2)
    assert starts==[0.,13.] and out['root_requests_complete']==2 and clock.waits==[8.]
    cached=json.loads(next((tmp_path/'cache').glob('*.json')).read_text())
    assert cached['observed_status']=='observed-upstream-count-conflict'
    assert cached['full_financial_history_certified'] is False and cached['default_date_range_certified'] is False


def test_default_first_capacity_429_is_preserved_then_stops_all_dispatch(tmp_path):
    m=module();calls=[];clock=Clock()
    def transport(*args,**kwargs):
        calls.append(1);q={k:v for k,v in kwargs['json'].items() if k!='token'}
        return Reply(q,status=429,message='upstream scheduling capacity temporarily unavailable '+TOKEN)
    client=m.DefaultPageClient(TOKEN,tmp_path/'cache',['300395.SZ'],transport=transport,clock=clock,sleep=clock.sleep)
    out=m.collect_pages(client,m.make_requests(['300395.SZ']),tmp_path,max_requests=6)
    assert len(calls)==1 and out['root_requests_complete']==0 and out['pending_windows']==5
    assert out['failures'][0]['http_failure_evidence']['failure_class']=='upstream-scheduling-capacity'
    assert TOKEN not in ''.join(p.read_text() for p in tmp_path.rglob('*.json'))


def test_cooperative_mode_has_one_shared_three_429_budget_and_durable_attempts(tmp_path):
    m=module();clock=Clock();codes=deque([429,200,429,200,429]);calls=[]
    def transport(*args,**kwargs):
        calls.append(1);q={k:v for k,v in kwargs['json'].items() if k!='token'}
        return Reply(q,status=codes.popleft(),message='upstream scheduling capacity temporarily unavailable')
    client=m.DefaultPageClient(TOKEN,tmp_path/'cache',['300395.SZ'],transport=transport,clock=clock,sleep=clock.sleep,cooperative=True)
    out=m.collect_pages(client,m.make_requests(['300395.SZ']),tmp_path,max_requests=6)
    assert len(calls)==5 and 30. in clock.waits and 60. in clock.waits
    assert out['root_requests_complete']==2 and out['rate_limit']['http_429_count']==3
    assert out['rate_limit']['stop_reason']=='run-429-budget-exhausted'
    assert len(list((tmp_path/'attempts').rglob('*.json')))==5


@pytest.mark.parametrize('status,partial',[(403,False),(200,True),(429,True)])
def test_permission_and_partial_never_enter_cooperative_retry(tmp_path,status,partial):
    m=module();clock=Clock();calls=[]
    def transport(*args,**kwargs):
        calls.append(1);q={k:v for k,v in kwargs['json'].items() if k!='token'}
        return Reply(q,status=status,partial=partial)
    client=m.DefaultPageClient(TOKEN,tmp_path/'cache',['300395.SZ'],transport=transport,clock=clock,sleep=clock.sleep,cooperative=True)
    out=m.collect_pages(client,m.make_requests(['300395.SZ']),tmp_path,max_requests=6)
    assert len(calls)==1 and out['root_requests_complete']==0


def test_complete_pages_are_not_resent_and_failed_node_requires_explicit_resume(tmp_path):
    m=module();clock=Clock();codes=deque([200,429]);calls=[]
    def transport(*args,**kwargs):
        q={k:v for k,v in kwargs['json'].items() if k!='token'};calls.append(q)
        return Reply(q,status=codes.popleft())
    requests=m.make_requests(['300395.SZ'])[:2]
    client=m.DefaultPageClient(TOKEN,tmp_path/'cache',['300395.SZ'],transport=transport,clock=clock,sleep=clock.sleep)
    first=m.collect_pages(client,requests,tmp_path,max_requests=2);assert first['root_requests_complete']==1
    old_failed=next(p for p in (tmp_path/'cache').glob('*.json') if json.loads(p.read_text())['status']=='http_error')
    old_bytes=old_failed.read_bytes()
    fresh=m.DefaultPageClient(TOKEN,tmp_path/'cache',['300395.SZ'],transport=transport,clock=clock,sleep=clock.sleep)
    with pytest.raises(ValueError):m.collect_pages(fresh,requests,tmp_path,max_requests=2)
    codes.append(200)
    out=m.collect_pages(fresh,requests,tmp_path,max_requests=2,resume=True)
    assert out['root_requests_complete']==2 and calls==[requests[0],requests[1],requests[1]]
    assert any(p.read_bytes()==old_bytes for p in (tmp_path/'attempt-responses').rglob('*.json'))
    idle=m.DefaultPageClient(TOKEN,tmp_path/'cache',['300395.SZ'],transport=lambda *a,**k:pytest.fail('complete cache must stay offline'))
    assert m.collect_pages(idle,requests,tmp_path,max_requests=2)['root_requests_complete']==2


def test_changed_complete_cache_and_modified_request_graph_fail_without_http(tmp_path):
    m=module();clock=Clock();requests=m.make_requests(['300395.SZ'])[:1]
    client=m.DefaultPageClient(TOKEN,tmp_path/'cache',['300395.SZ'],transport=lambda *a,**k:Reply(requests[0]),clock=clock,sleep=clock.sleep)
    m.collect_pages(client,requests,tmp_path,max_requests=1)
    path=next((tmp_path/'cache').glob('*.json'));path.write_text(path.read_text()+' ')
    idle=m.DefaultPageClient(TOKEN,tmp_path/'cache',['300395.SZ'],transport=lambda *a,**k:pytest.fail('tampered completed input must not be re-requested'))
    with pytest.raises(ValueError,match='fingerprint'):m.collect_pages(idle,requests,tmp_path,max_requests=1)


def test_one_plan_cannot_create_another_output_and_live_lock_is_not_replaced(tmp_path):
    m=module();claim_root=tmp_path/'claims';output=tmp_path/'one'
    m.claim_output(claim_root,'registered-plan',output)
    with pytest.raises(ValueError):m.claim_output(claim_root,'registered-plan',tmp_path/'two')
    output.mkdir();backend=m.backend(['300395.SZ']);lock=backend.acquire_lock(output)
    try:
        with pytest.raises(ValueError):backend.acquire_lock(output)
    finally:lock.unlink()


def test_existing_scope_binding_is_checked_before_rewrite_and_original_bytes_survive(tmp_path):
    m=module();path=tmp_path/'scope.json';value=dict(binding=dict(plan='original'),root_requests=5010)
    m.ensure_scope(path,value);original=path.read_bytes()
    assert m.ensure_scope(path,value) is False and path.read_bytes()==original
    with pytest.raises(ValueError,match='scope.*fingerprint'):
        m.ensure_scope(path,dict(value,binding=dict(plan='changed')))
    assert path.read_bytes()==original


def test_stopped_client_refuses_new_fetch_without_an_uninitialized_result(tmp_path):
    m=module();client=m.DefaultPageClient(TOKEN,tmp_path/'cache',['300395.SZ'],
        transport=lambda *a,**k:pytest.fail('stopped client must remain offline'))
    client.stop_event.set();q=m.make_requests(['300395.SZ'])[0]
    with pytest.raises(RuntimeError,match='already stopped'):client.fetch(q['api_name'],q['params'],q['fields'])


def test_success_raw_artifact_fingerprint_and_inflight_cache_are_respected_on_resume(tmp_path):
    m=module();clock=Clock();requests=m.make_requests(['300395.SZ'])[:1]
    client=m.DefaultPageClient(TOKEN,tmp_path/'cache',['300395.SZ'],transport=lambda *a,**k:Reply(requests[0]),clock=clock,sleep=clock.sleep)
    m.collect_pages(client,requests,tmp_path,max_requests=1)
    checkpoint=tmp_path/'checkpoint.json';saved=json.loads(checkpoint.read_text())
    saved['nodes'][m.request_id(requests[0])]['state']='in-flight';checkpoint.write_text(json.dumps(saved))
    idle=m.DefaultPageClient(TOKEN,tmp_path/'cache',['300395.SZ'],transport=lambda *a,**k:pytest.fail('inflight valid success must be reused'))
    out=m.collect_pages(idle,requests,tmp_path,max_requests=1);assert out['root_requests_complete']==1
    artifact=next((tmp_path/'attempts').rglob('*.json'));artifact.write_text(artifact.read_text()+' ')
    with pytest.raises(ValueError,match='fingerprint'):m.collect_pages(idle,requests,tmp_path,max_requests=1)


def test_cli_refuses_to_mix_existing_foreign_evidence_before_credentials_or_mutation(tmp_path,monkeypatch):
    m=module();output=tmp_path/'quant-research/experiments/legacy';output.mkdir(parents=True)
    evidence=output/'old-response.json';evidence.write_text('keep original bytes')
    monkeypatch.setattr(m,'load_plan',lambda *a:({},['300395.SZ']))
    monkeypatch.setattr(m,'data_path',lambda relative:tmp_path/relative)
    monkeypatch.setattr(m.getpass,'getpass',lambda *a:pytest.fail('foreign output must fail before credential'))
    monkeypatch.setattr(sys,'argv',[str(PATH),'--execute','--output',str(output)])
    with pytest.raises(ValueError,match='non-complement'):m.main()
    assert evidence.read_text()=='keep original bytes' and not (output/'scope.json').exists()
