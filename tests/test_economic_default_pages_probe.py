"""文档允许的固定六页查询；完整性与可用组件分别判断。"""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest


ROOT=Path(__file__).resolve().parents[1]


def module():
    spec=importlib.util.spec_from_file_location('default_page_test',ROOT/'studies/factor-research/probe_economic_default_pages.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def payload(request):
    row=dict(ts_code=request['params']['ts_code'],ann_date='20180430',f_ann_date='20180430',
        end_date='20171231',report_type=request['params']['report_type'],comp_type='1',update_flag='0',
        n_cashflow_act=-12.,net_profit=None)
    return dict(code=0,data=dict(fields=request['fields'].split(','),
        items=[[row[f] for f in request['fields'].split(',')]],count=0,has_more=False))


def test_six_registered_default_pages_have_no_dates_or_vip_or_extra_selectors():
    m=module();queries=m.fixed_requests()
    assert [(q['params']['ts_code'],q['params']['report_type']) for q in queries]==[
        (s,k) for s in ['000651.SZ','601985.SH'] for k in ['1','4','5']]
    for q in queries:
        assert q['api_name']=='cashflow' and set(q['params'])=={'ts_code','report_type','limit'}
        assert q['params']['limit']==1000 and len(q['fields'].split(','))==9
        m.validate_request(q)
    for key,value in [('start_date','20130101'),('offset',0),('ts_code','600519.SH')]:
        q=deepcopy(queries[0]);q['params'][key]=value
        with pytest.raises(ValueError):m.validate_request(q)


def test_upstream_count_conflict_is_visible_and_cannot_certify_default_history():
    m=module();q=m.fixed_requests()[0]
    status,closure=m.assess(q,200,payload(q),{'x-data-source':'upstream'})
    assert status=='observed-upstream-count-conflict' and closure=='unknown-default-period-and-page-completeness'
    body=payload(q);body['data']['items'][0][1]='20261115';body['data']['items'][0][2]='20261115'
    assert m.assess(q,200,body,{'x-data-source':'upstream'})[0]=='observed-upstream-count-conflict'


@pytest.mark.parametrize('change',['local','snapshot','identity','partial','http','has_more'])
def test_observation_never_ignores_real_errors_or_local_snapshot_conflicts(change):
    m=module();q=m.fixed_requests()[0];body=payload(q);headers={'x-data-source':'upstream'};http=200
    if change=='local':headers['x-data-source']='sqlite'
    elif change=='snapshot':headers['x-data-snapshot']='generation'
    elif change=='identity':body['data']['items'][0][0]='000001.SZ'
    elif change=='partial':body['data']['partial']=True
    elif change=='http':http=429
    elif change=='has_more':body['data']['has_more']=True
    assert m.assess(q,http,body,headers)[0] not in m.OBSERVED


def test_default_probe_is_single_claim_and_stops_at_first_error(tmp_path):
    m=module()
    class Client:
        http_attempts=0
        def fetch(self,q):
            self.http_attempts+=1
            return dict(request_id=m.annual.request_id(q),request=q,status='http_error',http_status=429,
                completeness='unknown',row_count=None)
    c=Client();out=m.run_probe(c,tmp_path/'run',claim_path=tmp_path/'claim.json')
    assert c.http_attempts==1 and out['unattempted_requests']==5
    assert not out['request_plan_finished'] and not out['full_financial_history_certified']
    with pytest.raises(ValueError,match='already claimed'):
        m.run_probe(Client(),tmp_path/'another',claim_path=tmp_path/'claim.json')
    assert len(list((tmp_path/'run'/'raw').glob('*.json')))==1


def test_default_probe_preserves_duplicates_negative_values_and_causal_boundary(tmp_path):
    m=module()
    class Client:
        http_attempts=0
        def fetch(self,q):
            self.http_attempts+=1;body=payload(q);body['data']['items']*=2
            return dict(request_id=m.annual.request_id(q),request=q,status='observed-upstream-count-conflict',
                completeness='unknown-default-period-and-page-completeness',row_count=2,
                response_fields=body['data']['fields'],items=body['data']['items'],body_metadata={'data':{'count':0,'has_more':False}})
    out=m.run_probe(Client(),tmp_path/'run',claim_path=tmp_path/'claim.json')
    assert out['request_plan_finished'] and out['http_attempts']==6
    assert not out['full_financial_history_certified'] and not out['computed_ic']
    raw=json.loads(next((tmp_path/'run'/'raw').glob('*.json')).read_text())
    assert raw['items'][0]==raw['items'][1] and raw['items'][0][-2:]==[-12.,None]


def test_real_shared_client_sends_only_default_selectors_and_applies_injected_assessment(tmp_path):
    m=module();calls=[];waits=[]
    class Reply:
        status_code=200
        headers={'X-Data-Source':'upstream'}
        def __init__(self,body):self.body=json.dumps(body).encode()
        def iter_content(self,**kwargs):yield self.body
        def close(self):pass
    def transport(url,**kwargs):
        body=kwargs['json'];q={k:v for k,v in body.items() if k!='token'}
        calls.append(q);return Reply(payload(q))
    client=m.annual.AnnualProbeClient('synthetic-default-page-token',transport=transport,
        request_validator=m.validate_request,response_assessor=m.assess,max_requests=6,
        monotonic=lambda:0.,sleep=waits.append)
    out=m.run_probe(client,tmp_path/'run',claim_path=tmp_path/'claim.json')
    assert calls==m.fixed_requests() and waits==[8.]*5 and out['request_plan_finished']
    assert all(o['status']=='observed-upstream-count-conflict' for o in out['outcomes'])
