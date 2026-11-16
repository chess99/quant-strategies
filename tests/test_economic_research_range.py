"""研究公告窗迁移：只用合成HTTP，旧父页不改、cap不冒充成功。"""

from collections import Counter,deque
import importlib.util
import json
from pathlib import Path

import pytest


ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'studies/factor-research/collect_economic_research_range.py'
TOKEN='synthetic-private-research-range-token'


def module():
    spec=importlib.util.spec_from_file_location('research_range_test',PATH)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


class Clock:
    def __init__(self):self.value=0.;self.waits=[]
    def __call__(self):return self.value
    def sleep(self,seconds):self.waits.append(seconds);self.value+=seconds


def body(public,*,cap=False,partial=False,wrong_identity=False):
    p=public['params'];names=public['fields'].split(',')
    row=dict(ts_code='600519.SH' if wrong_identity else p['ts_code'],ann_date='20180430',f_ann_date='20180430',
        end_date='20171231',report_type=p['report_type'],comp_type='1',update_flag='0',
        total_assets=100.,n_cashflow_act=-10.,net_profit=None)
    result=dict(code=0,data=dict(fields=names,items=[[row[k] for k in names]],count=0,has_more=cap))
    if partial:result['meta']=dict(partial=True)
    return result


class Reply:
    def __init__(self,public,*,code=200,cap=False,partial=False,wrong_identity=False):
        self.status_code=code;self.headers={'X-Data-Source':'upstream','Retry-After':'1'}
        self.body=body(public,cap=cap,partial=partial,wrong_identity=wrong_identity) if code==200 else dict(
            code=code,msg='upstream scheduling capacity temporarily unavailable '+TOKEN)
    def iter_content(self,**kwargs):yield json.dumps(self.body).encode()
    def close(self):pass


def test_plan_has_816_securities_4896_logical_requests_and_only_4895_new_queries():
    m=module();plan,requests=m.load_plan(ROOT/'studies/factor-research/economic-research-range-plan.json')
    assert plan['symbols_count']==816 and len(requests)==4896 and len({m.base.request_id(q) for q in requests})==4896
    assert plan['source_anchor']['complete_roots']==114 and plan['seed']['row_count']==81
    assert plan['new_unique_requests']==4895 and plan['max_transport_attempts_per_run']==4897
    assert plan['repair_query_budget']==0 and plan['automatic_pagination'] is False
    for q in requests:
        p=q['params'];assert p['limit']==1000
        if q['api_name']=='balancesheet':assert p['start_date']=='20130101' and p['end_date']=='20261023'
        else:assert set(p)=={'ts_code','report_type','limit'}


def test_bounded_request_validator_rejects_offsets_cf_dates_and_old_default_bs():
    m=module();requests=m.make_requests(['300498.SZ']);validate=m.request_validator(requests);validate(requests[0])
    for q in [dict(requests[0],params=dict(requests[0]['params'],offset=0)),
        dict(requests[3],params=dict(requests[3]['params'],start_date='20130101',end_date='20261023')),
        m.base.make_requests(['300498.SZ'])[0]]:
        with pytest.raises(ValueError):validate(q)


def test_metadata_cap_requires_valid_identity_time_and_no_partial_or_pending():
    m=module();q=m.make_requests(['300498.SZ'])[3]
    assert m.assess(q,200,body(q,cap=True),{'x-data-source':'upstream'})[0]==m.CAP
    assert m.assess(q,200,body(q,cap=True,partial=True),{'x-data-source':'upstream'})[0]!='observed-cap-page'
    assert m.assess(q,200,body(q,cap=True,wrong_identity=True),{'x-data-source':'upstream'})[0]!=m.CAP
    bounded=m.make_requests(['300498.SZ'])[0];wrong=body(bounded,cap=True);wrong['data']['items'][0][1]='20120101'
    assert m.assess(bounded,200,wrong,{'x-data-source':'upstream'})[0]!='observed-cap-page'
    capped=body(q);capped['data']['items']*=1000
    assert m.assess(q,200,capped,{'x-data-source':'upstream'})[0]==m.CAP
    capped['data']['items'].append(capped['data']['items'][0])
    assert m.assess(q,200,capped,{'x-data-source':'upstream'})[0]!=m.CAP


def test_bounded_bs_and_date_optional_cf_caps_are_unresolved_and_do_not_stop_independent_roots(tmp_path):
    m=module();requests=m.make_requests(['300498.SZ']);calls=[];clock=Clock()
    def transport(*args,**kwargs):
        q={k:v for k,v in kwargs['json'].items() if k!='token'};calls.append(q)
        return Reply(q,cap=len(calls) in {1,4})
    client=m.Client(TOKEN,tmp_path/'cache',requests,transport=transport,clock=clock,sleep=clock.sleep)
    result=m.collect(client,requests,tmp_path,max_requests=6)
    assert calls==requests and result['root_requests_complete']==4 and result['unresolved_cap_roots']==2
    assert result['request_pages_observed']==6 and result['request_scope_complete'] is False
    checkpoint=json.loads((tmp_path/'checkpoint.json').read_text());caps=[n for n in checkpoint['nodes'].values() if n['state']=='unresolved']
    assert len(caps)==2 and all(n['status']=='unresolved-cap' and not n['children'] for n in caps)
    repair=json.loads((tmp_path/'pending-repair.json').read_text());assert len(repair)==2
    assert all(x['repair_queries_scheduled']==0 for x in repair)
    assert all(json.loads(p.read_text())['status']=='unresolved_cap' for p in (tmp_path/'cache').glob('*.json')
        if json.loads(p.read_text())['normalized_status']==m.CAP)


@pytest.mark.parametrize('kind',['partial','identity','http403','http429'])
def test_non_cap_errors_still_stop_dispatch(tmp_path,kind):
    m=module();requests=m.make_requests(['300498.SZ']);calls=[];clock=Clock()
    def transport(*args,**kwargs):
        q={k:v for k,v in kwargs['json'].items() if k!='token'};calls.append(q)
        return Reply(q,partial=kind=='partial',wrong_identity=kind=='identity',
            code=403 if kind=='http403' else 429 if kind=='http429' else 200)
    client=m.Client(TOKEN,tmp_path/'cache',requests,transport=transport,clock=clock,sleep=clock.sleep)
    result=m.collect(client,requests,tmp_path,max_requests=6)
    assert len(calls)==1 and result['root_requests_complete']==0 and result['unresolved_cap_roots']==0


def test_cooperative_429_budget_survives_a_cap_without_being_reset(tmp_path):
    m=module();requests=m.make_requests(['300498.SZ']);codes=deque([429,200,429,200,429]);calls=[];clock=Clock()
    def transport(*args,**kwargs):
        q={k:v for k,v in kwargs['json'].items() if k!='token'};calls.append(q);code=codes.popleft()
        return Reply(q,code=code,cap=len(calls)==2)
    client=m.Client(TOKEN,tmp_path/'cache',requests,transport=transport,clock=clock,sleep=clock.sleep,cooperative=True)
    result=m.collect(client,requests,tmp_path,max_requests=6)
    assert len(calls)==5 and result['unresolved_cap_roots']==1 and result['root_requests_complete']==1
    assert result['rate_limit']['http_429_count']==3 and 30. in clock.waits and 60. in clock.waits


def test_success_and_unresolved_cap_are_not_resent_even_after_checkpoint_inflight_crash(tmp_path):
    m=module();requests=m.make_requests(['300498.SZ'])[:2];clock=Clock();calls=[]
    def transport(*args,**kwargs):
        q={k:v for k,v in kwargs['json'].items() if k!='token'};calls.append(q);return Reply(q,cap=len(calls)==1)
    result=m.collect(m.Client(TOKEN,tmp_path/'cache',requests,transport=transport,clock=clock,sleep=clock.sleep),requests,tmp_path,max_requests=2)
    assert result['unresolved_cap_roots']==1 and len(calls)==2
    checkpoint=json.loads((tmp_path/'checkpoint.json').read_text())
    for n in checkpoint['nodes'].values():n['state']='in-flight'
    m.base.annual.write_private(tmp_path/'checkpoint.json',checkpoint)
    idle=m.Client(TOKEN,tmp_path/'cache',requests,transport=lambda *a,**k:pytest.fail('observed cap/success must remain offline'))
    result=m.collect(idle,requests,tmp_path,max_requests=2)
    assert result['root_requests_complete']==1 and result['unresolved_cap_roots']==1


def test_seed_reuse_keeps_original_status_request_and_bytes_and_consumes_zero_transport(tmp_path):
    m=module();requests=m.make_requests(['300498.SZ'])[:2];seed=tmp_path/'seed.json';q=requests[0]
    raw=m.base.annual.AnnualProbeClient(TOKEN,request_validator=m.request_validator(requests),
        response_assessor=m.base.annual.assess,transport=lambda *a,**k:Reply(q)).fetch(q)
    assert raw['status']=='page_metadata_conflict';m.base.annual.write_private(seed,raw);original=seed.read_bytes()
    clock=Clock();calls=[]
    def transport(*args,**kwargs):calls.append(1);return Reply(requests[1])
    client=m.Client(TOKEN,tmp_path/'out/cache',requests,transport=transport,clock=clock,sleep=clock.sleep)
    m.seed_cache(client,seed,expected_sha=m.base.sha(seed))
    result=m.collect(client,requests,tmp_path/'out',max_requests=2)
    assert result['root_requests_complete']==2 and len(calls)==1 and result['rate_limit']['transport_attempts_this_run']==1
    assert seed.read_bytes()==original
    item=json.loads((tmp_path/'out/cache'/(m.base.request_id(q)+'.json')).read_text())
    saved=json.loads((tmp_path/'out'/item['source_response_path']).read_text())
    assert saved['status']=='page_metadata_conflict' and saved['request']==q and item['normalized_status'] in m.OBSERVED


def test_cache_recovery_uses_durable_raw_without_repeating_the_http_call(tmp_path):
    m=module();requests=m.make_requests(['300498.SZ'])[:1];clock=Clock()
    client=m.Client(TOKEN,tmp_path/'cache',requests,transport=lambda *a,**k:Reply(requests[0],cap=True),clock=clock,sleep=clock.sleep)
    m.collect(client,requests,tmp_path,max_requests=1)
    checkpoint=json.loads((tmp_path/'checkpoint.json').read_text());node=next(iter(checkpoint['nodes'].values()))
    node['state']='in-flight';node.pop('response_sha256',None)
    m.base.annual.write_private(tmp_path/'checkpoint.json',checkpoint)
    next((tmp_path/'cache').glob('*.json')).unlink()
    idle=m.Client(TOKEN,tmp_path/'cache',requests,transport=lambda *a,**k:pytest.fail('durable cap raw must not be downloaded twice'))
    result=m.collect(idle,requests,tmp_path,max_requests=1)
    assert result['unresolved_cap_roots']==1 and result['rate_limit']['transport_attempts_this_run']==0


def test_seed_initialization_is_idempotent_after_raw_copy_was_already_published(tmp_path):
    m=module();requests=m.make_requests(['300498.SZ'])[:1];rawpath=tmp_path/'seed.json'
    raw=m.base.annual.AnnualProbeClient(TOKEN,request_validator=m.request_validator(requests),
        response_assessor=m.base.annual.assess,transport=lambda *a,**k:Reply(requests[0])).fetch(requests[0])
    m.base.annual.write_private(rawpath,raw);client=m.Client(TOKEN,tmp_path/'out/cache',requests)
    m.seed_cache(client,rawpath,expected_sha=m.base.sha(rawpath))
    next((tmp_path/'out/cache').glob('*.json')).unlink()
    m.seed_cache(client,rawpath,expected_sha=m.base.sha(rawpath))
    assert client.rate['transport_attempts_this_run']==0


def test_seed_row_count_cannot_turn_nonempty_rows_into_an_empty_success(tmp_path):
    m=module();requests=m.make_requests(['300498.SZ'])[:1]
    raw=m.base.annual.AnnualProbeClient(TOKEN,request_validator=m.request_validator(requests),
        response_assessor=m.base.annual.assess,transport=lambda *a,**k:Reply(requests[0])).fetch(requests[0])
    raw['row_count']=0;path=tmp_path/'bad-seed.json';m.base.annual.write_private(path,raw)
    client=m.Client(TOKEN,tmp_path/'out/cache',requests)
    with pytest.raises(ValueError,match='seed'):m.seed_cache(client,path,expected_sha=m.base.sha(path))
    assert client.rate['transport_attempts_this_run']==0


def test_seed_counter_audit_preserves_duplicates_and_does_not_promote_parent_fullness():
    m=module();q=m.make_requests(['300498.SZ'])[0];child=body(q);parent=body(q,cap=True)
    parent['data']['items']+=parent['data']['items']
    child['data']['items']+=child['data']['items']
    child_raw=dict(request=q,response_fields=child['data']['fields'],items=child['data']['items'])
    parent_raw=dict(response_fields=parent['data']['fields'],items=parent['data']['items'])
    audit=m.counter_audit(parent_raw,child_raw)
    assert audit['exact_multiset_equal'] and audit['bounded_rows']==2 and audit['parent_research_rows']==2
    assert audit['parent_full_history_certified'] is False


def test_scope_binding_and_existing_data_directory_are_never_overwritten(tmp_path):
    m=module();scope=tmp_path/'scope.json';m.base.ensure_scope(scope,{'source':'frozen'});original=scope.read_bytes()
    with pytest.raises(ValueError):m.base.ensure_scope(scope,{'source':'changed'})
    assert scope.read_bytes()==original
    with pytest.raises(ValueError,match='overlaps'):
        m.separate_output(tmp_path/'source'/'child',[tmp_path/'source'])
