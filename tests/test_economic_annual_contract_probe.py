"""七个公告年度样例：不联网、不复用旧宽查询、不推断全历史完整。"""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'studies/factor-research/probe_economic_annual_contract.py'
TOKEN='synthetic-private-probe-token'


def module():
    spec=importlib.util.spec_from_file_location('annual_contract_probe_test',PATH)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


class Clock:
    def __init__(self):self.value=0.;self.waits=[]
    def __call__(self):return self.value
    def advance(self,seconds):self.value+=seconds
    def sleep(self,seconds):self.waits.append(seconds);self.advance(seconds)


def payload(m,request,**changes):
    names=request['fields'].split(',');p=request['params']
    row=dict(ts_code=p['ts_code'],ann_date=p['start_date'][:4]+'0430',f_ann_date=p['start_date'][:4]+'0430',
        end_date=str(int(p['start_date'][:4])-1)+'1231',report_type=p['report_type'],comp_type='1',update_flag='0',
        total_assets=100.,n_cashflow_act=-50.,net_profit=None)
    item=dict(code=0,msg='ok',data=dict(fields=names,items=[[row[n] for n in names]]))
    item.update(changes);return item


class Reply:
    def __init__(self,body,*,status=200,headers=None,clock=None):
        self.body=body if isinstance(body,bytes) else json.dumps(body).encode()
        self.status_code=status;self.headers=headers or {};self.clock=clock;self.closed=False
    def iter_content(self,**kwargs):
        if self.clock:self.clock.advance(3.)
        yield self.body
    def close(self):
        self.closed=True
        if self.clock:self.clock.advance(2.)


def test_frozen_seven_announcement_year_requests_have_only_registered_selectors_and_8_9_fields():
    m=module();requests=m.fixed_requests()
    assert [(x['params']['ts_code'],x['api_name'],x['params']['report_type'],x['params']['start_date'][:4]) for x in requests]==[
        ('000651.SZ','balancesheet','1','2018'),('000651.SZ','cashflow','1','2018'),
        ('601985.SH','balancesheet','5','2018'),('601985.SH','cashflow','5','2018'),
        ('601985.SH','cashflow','4','2019'),('600519.SH','balancesheet','1','2018'),('600519.SH','cashflow','1','2018')]
    for request in requests:
        assert set(request)=={'api_name','params','fields'}
        assert set(request['params'])=={'ts_code','start_date','end_date','report_type','limit'}
        assert request['params']['limit']==1000 and request['params']['end_date'].endswith('1231')
        assert len(request['fields'].split(','))==(8 if request['api_name']=='balancesheet' else 9)
        m.validate_request(request)


def test_request_and_endpoint_guards_prevent_wide_queries_new_domains_and_pagination():
    m=module();original=m.fixed_requests()[0]
    for key,value in [('period','20181231'),('offset',0),('sort','ann_date'),('start_date','20130101'),('limit',1001)]:
        changed=deepcopy(original);changed['params'][key]=value
        with pytest.raises(ValueError):m.validate_request(changed)
    for endpoint in ['https://tl.kaixin8.top/tushare/sdk','https://pcd.mobcvb.cn/tushare/sdk',
        'http://datahubco.com/api/tushare','https://datahubco.com.evil.test/api/tushare',
        'https://user@datahubco.com/api/tushare','https://datahubco.com/api/tushare?token=x']:
        with pytest.raises(ValueError):m.AnnualProbeClient(TOKEN,endpoint=endpoint)


def test_serial_spacing_is_eight_seconds_after_response_read_and_close_not_after_start(tmp_path):
    m=module();clock=Clock();starts=[];replies=[]
    def transport(url,**kwargs):
        starts.append(clock());assert url==m.ENDPOINT
        assert set(kwargs['json'])=={'api_name','params','fields','token'}
        assert kwargs['allow_redirects'] is False and kwargs['verify'] is True
        request={k:v for k,v in kwargs['json'].items() if k!='token'}
        reply=Reply(payload(m,request),clock=clock);replies.append(reply);return reply
    client=m.AnnualProbeClient(TOKEN,transport=transport,monotonic=clock,sleep=clock.sleep)
    out=m.run_probe(client,tmp_path)
    assert starts==[0.,13.,26.,39.,52.,65.,78.] and clock.waits==[8.]*6
    assert all(r.closed for r in replies) and out['http_attempts']==7
    assert out['request_plan_finished'] is True and out['full_financial_history_certified'] is False


@pytest.mark.parametrize('http',[400,401,403,409,429,500,502,503,504,302,202])
def test_any_http_error_or_pending_stops_once_without_retry_or_next_selector(tmp_path,http):
    m=module();calls=[];clock=Clock()
    def transport(*args,**kwargs):calls.append(1);return Reply(dict(code=http,msg='failure'),status=http,headers={'Retry-After':'1'})
    out=m.run_probe(m.AnnualProbeClient(TOKEN,transport=transport,monotonic=clock,sleep=clock.sleep),tmp_path)
    assert len(calls)==1 and out['http_attempts']==1 and out['unattempted_requests']==6
    assert out['status']=='stopped-on-unqualified-response' and clock.waits==[]


@pytest.mark.parametrize('code',[False,'0',None,1])
def test_noninteger_or_nonzero_business_code_never_becomes_an_empty_success(tmp_path,code):
    m=module();request=m.fixed_requests()[0]
    out=m.run_probe(m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:Reply(payload(m,request,code=code))),tmp_path)
    assert out['http_attempts']==1 and not out['request_plan_finished']


@pytest.mark.parametrize('flag',['partial','pending','backfill_pending'])
def test_partial_pending_or_malformed_metadata_is_saved_but_never_accepted_as_empty(tmp_path,flag):
    m=module();request=m.fixed_requests()[0];body=payload(m,request,meta={flag:True});body['data']['items']=[]
    out=m.run_probe(m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:Reply(body)),tmp_path)
    assert out['http_attempts']==1 and out['status']=='stopped-on-unqualified-response'
    saved=json.loads(next((tmp_path/'raw').glob('*.json')).read_text())
    assert saved['body_metadata']['meta'][flag] is True


@pytest.mark.parametrize('meta',['pending',[],7])
def test_nonobject_meta_cannot_silently_hide_unknown_completion_state(tmp_path,meta):
    m=module();request=m.fixed_requests()[0]
    out=m.run_probe(m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:Reply(payload(m,request,meta=meta))),tmp_path)
    assert out['http_attempts']==1 and out['outcomes'][0]['status']=='malformed_metadata'


def test_null_meta_is_missing_evidence_and_cannot_certify_history():
    m=module();request=m.fixed_requests()[0]
    out=m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:Reply(payload(m,request,meta=None))).fetch(request)
    assert out['status']=='observed-page' and out['completeness']=='unknown-no-closed-page-proof'
    assert out['full_financial_history_certified'] is False


@pytest.mark.parametrize('changes',[dict(has_more=True),dict(count=2),dict(has_more='false')])
def test_known_open_or_malformed_page_metadata_stops_without_automatic_pagination(tmp_path,changes):
    m=module();request=m.fixed_requests()[0];body=payload(m,request);body['data'].update(changes)
    out=m.run_probe(m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:Reply(body)),tmp_path)
    assert out['http_attempts']==1 and not out['request_plan_finished']


def test_upstream_missing_pagination_is_unknown_and_legal_prior_year_end_dates_nulls_duplicates_survive():
    m=module();request=m.fixed_requests()[1];body=payload(m,request)
    body['data']['items'].append(list(body['data']['items'][0]))
    result=m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:Reply(body)).fetch(request)
    assert result['status']=='observed-page' and result['row_count']==2
    assert result['response_fields'][3]=='end_date' and result['items'][0][3]=='20171231'
    assert result['items'][0][-2:]==[-50.,None]
    assert result['body_metadata']['data']=={} and result['completeness']=='unknown-no-closed-page-proof'
    assert result['full_financial_history_certified'] is False


def test_header_whitelist_and_private_message_are_redacted_before_disk_and_stdout(tmp_path,capsys):
    m=module();request=m.fixed_requests()[0]
    headers={'x-data-source':'upstream','X-Cache':'MISS','X-Data-Fetched-At':'2026-10-09T00:00:00Z',
        'X-Data-Snapshot':'sample-'+TOKEN,'X-Datahub-Trace-Id':TOKEN,'X-RateLimit-IP-Remaining':'0',
        'Authorization':'Bearer '+TOKEN,'Set-Cookie':TOKEN,'Retry-After':'1'}
    body=dict(code=403,msg='活跃IP数量限制 '+TOKEN,error='upstream '+TOKEN)
    out=m.run_probe(m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:Reply(body,status=403,headers=headers)),tmp_path)
    all_text=''.join(p.read_text() for p in tmp_path.rglob('*.json'))
    assert TOKEN not in all_text and 'Authorization' not in all_text and 'Set-Cookie' not in all_text
    saved=json.loads(next((tmp_path/'raw').glob('*.json')).read_text())
    assert saved['response_headers']['x-data-source']=='upstream'
    assert saved['private_diagnostic']['category']=='active-ip-restriction'
    assert '[REDACTED]' in saved['private_diagnostic']['msg']
    assert TOKEN not in capsys.readouterr().out and out['http_attempts']==1


def test_snapshot_conflicts_schema_identity_or_announcement_range_mismatch_are_not_filtered_away(tmp_path):
    m=module();request=m.fixed_requests()[0]
    cases=[]
    wrong=payload(m,request);wrong['data']['items'][0][0]='600519.SH';cases.append((wrong,{}))
    wrong=payload(m,request);wrong['data']['items'][0][1]='20190101';cases.append((wrong,{}))
    wrong=payload(m,request);wrong['data']['items'][0].pop();cases.append((wrong,{}))
    wrong=payload(m,request,meta=dict(snapshot_id='body'));cases.append((wrong,{'X-Data-Snapshot':'header'}))
    for number,(body,headers) in enumerate(cases):
        out=m.run_probe(m.AnnualProbeClient(TOKEN,transport=lambda *a,body=body,response_headers=headers,**k:Reply(body,headers=response_headers)),tmp_path/str(number))
        assert out['http_attempts']==1 and not out['request_plan_finished']


def test_network_and_nonjson_failures_are_persisted_without_raw_exception_or_credentials(tmp_path):
    m=module()
    def transport(*args,**kwargs):raise OSError('connection '+TOKEN)
    out=m.run_probe(m.AnnualProbeClient(TOKEN,transport=transport),tmp_path/'network')
    assert out['http_attempts']==1 and not out['request_plan_finished']
    out=m.run_probe(m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:Reply(b'not json '+TOKEN.encode())),tmp_path/'nonjson')
    assert out['http_attempts']==1 and not out['request_plan_finished']
    assert TOKEN not in ''.join(p.read_text() for p in tmp_path.rglob('*.json'))


@pytest.mark.parametrize('body',[b'{"code":0,"code":1}',
    b'{"code":0,"data":{"fields":[],"items":[]},"meta":{"count":1e999}}'])
def test_duplicate_json_keys_and_overflowing_numbers_stop_with_durable_diagnostics(tmp_path,body):
    m=module();out=m.run_probe(m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:Reply(body)),tmp_path)
    assert out['http_attempts']==1 and not out['request_plan_finished']
    assert (tmp_path/'receipt.json').is_file()


def test_same_request_or_existing_output_is_not_implicitly_repeated(tmp_path):
    m=module();request=m.fixed_requests()[0];calls=[]
    def transport(*args,**kwargs):calls.append(1);return Reply(payload(m,request))
    client=m.AnnualProbeClient(TOKEN,transport=transport)
    client.fetch(request)
    with pytest.raises(ValueError,match='already attempted'):client.fetch(request)
    assert len(calls)==1
    (tmp_path/'old-evidence.json').write_text('{}')
    with pytest.raises(ValueError,match='existing evidence'):
        m.run_probe(m.AnnualProbeClient(TOKEN,transport=transport),tmp_path)


def test_import_and_default_plan_do_not_read_credentials_or_make_network_requests(monkeypatch,capsys):
    m=module();monkeypatch.setattr(sys,'argv',[str(PATH)])
    monkeypatch.setattr(m.getpass,'getpass',lambda *a:pytest.fail('plan must not request credentials'))
    m.main()
    printed=json.loads(capsys.readouterr().out)
    assert printed['registered_requests']==7 and printed['network_performed'] is False


def count_conflict(m,request,*,source='upstream'):
    body=payload(m,request);body['data'].update(count=0,has_more=False)
    return Reply(body,headers={'X-Data-Source':source})


def test_observation_continuation_keeps_original_failure_and_sends_only_remaining_six(tmp_path):
    m=module();old=tmp_path/'strict';new=tmp_path/'remaining';calls=[];clock=Clock()
    first=m.run_probe(m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:count_conflict(m,m.fixed_requests()[0])),old)
    original={p.relative_to(old):p.read_bytes() for p in old.rglob('*.json')}
    assert first['outcomes'][0]['status']=='page_metadata_conflict'
    def transport(*args,**kwargs):
        request={k:v for k,v in kwargs['json'].items() if k!='token'}
        calls.append(request);return count_conflict(m,request)
    out=m.run_probe(m.AnnualProbeClient(TOKEN,transport=transport,monotonic=clock,sleep=clock.sleep),new,
        continue_observation_from=old)
    assert calls==m.fixed_requests()[1:] and out['http_attempts']==6 and out['total_http_attempts']==7
    assert out['status']=='seven-fixed-selectors-observed-with-unresolved-metadata'
    assert out['request_plan_finished'] and out['unattempted_requests']==0
    assert not out['full_financial_history_certified'] and out['unresolved_metadata_pages']==7
    assert all(x['status']=='page_metadata_conflict' for x in out['outcomes'])
    assert {p.relative_to(old):p.read_bytes() for p in old.rglob('*.json')}==original
    assert len(list((new/'raw').glob('*.json')))==6
    assert clock.waits==[8.]*5


@pytest.mark.parametrize('change',['source','has_more','partial','snapshot','identity','status','count'])
def test_continuation_requires_reviewable_specific_upstream_count_conflict_before_network(tmp_path,change):
    m=module();old=tmp_path/'strict';new=tmp_path/'remaining'
    m.run_probe(m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:count_conflict(m,m.fixed_requests()[0])),old)
    file=next((old/'raw').glob('*.json'));result=json.loads(file.read_text())
    if change=='source':result['response_headers']['x-data-source']='sqlite'
    elif change=='has_more':result['body_metadata']['data']['has_more']=True
    elif change=='partial':result['body_metadata']['data']['partial']=True
    elif change=='snapshot':result['response_headers']['x-data-snapshot']='unknown-snapshot'
    elif change=='identity':result['items'][0][0]='600519.SH'
    elif change=='status':result['status']='observed-page'
    elif change=='count':result['body_metadata']['data']['count']=2
    file.write_text(json.dumps(result))
    client=m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:pytest.fail('invalid prior evidence must stop before network'))
    with pytest.raises(ValueError,match='specific first-page upstream count conflict'):
        m.run_probe(client,new,continue_observation_from=old)
    assert client.http_attempts==0 and not new.exists()


def test_observation_mode_still_stops_on_next_http_or_identity_error(tmp_path):
    m=module();old=tmp_path/'strict'
    m.run_probe(m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:count_conflict(m,m.fixed_requests()[0])),old)
    calls=[]
    def transport(*args,**kwargs):calls.append(1);return Reply(dict(code=429),status=429)
    out=m.run_probe(m.AnnualProbeClient(TOKEN,transport=transport),tmp_path/'remaining',continue_observation_from=old)
    assert len(calls)==1 and out['http_attempts']==1 and out['unattempted_requests']==5
    assert not out['request_plan_finished'] and not out['full_financial_history_certified']


def test_continuation_rejects_missing_or_extra_prior_raw_and_tampered_receipt(tmp_path):
    m=module();old=tmp_path/'strict'
    m.run_probe(m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:count_conflict(m,m.fixed_requests()[0])),old)
    receipt=old/'receipt.json';value=json.loads(receipt.read_text());value['http_attempts']=2
    receipt.write_text(json.dumps(value))
    with pytest.raises(ValueError):m.load_observation_prefix(old)


def observation_failure(m,tmp_path,*,good_before_failure=0):
    old=tmp_path/'strict';output=tmp_path/'remaining';clock=Clock();seen=[]
    m.run_probe(m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:count_conflict(m,m.fixed_requests()[0])),old)
    def transport(*args,**kwargs):
        public={k:v for k,v in kwargs['json'].items() if k!='token'};seen.append(public)
        if len(seen)<=good_before_failure:return Reply(payload(m,public))
        raise ConnectionError('synthetic offline environment')
    result=m.run_probe(m.AnnualProbeClient(TOKEN,transport=transport,monotonic=clock,sleep=clock.sleep),output,
        continue_observation_from=old)
    assert result['status']=='stopped-on-unqualified-response'
    return old,output


def test_same_ancestry_is_bound_to_one_observation_output_even_after_failure(tmp_path):
    m=module();old,output=observation_failure(m,tmp_path)
    client=m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:pytest.fail('same ancestry must not open another run directory'))
    with pytest.raises(ValueError,match='bound|existing observation'):
        m.run_probe(client,tmp_path/'other-output',continue_observation_from=old)
    assert client.http_attempts==0 and not (tmp_path/'other-output').exists()


def test_explicit_transport_resume_retries_only_failed_selector_once_and_counts_all_attempts(tmp_path):
    m=module();old,output=observation_failure(m,tmp_path,good_before_failure=1)
    original={p.relative_to(old):p.read_bytes() for p in old.rglob('*.json')}
    failed=sorted((output/'raw').glob('*.json'))[-1];failed_bytes=failed.read_bytes();calls=[];clock=Clock()
    def transport(*args,**kwargs):
        public={k:v for k,v in kwargs['json'].items() if k!='token'};calls.append(public);return Reply(payload(m,public))
    result=m.run_probe(m.AnnualProbeClient(TOKEN,transport=transport,monotonic=clock,sleep=clock.sleep),output,
        continue_observation_from=old,resume_transport_failure=True)
    assert calls==m.fixed_requests()[2:] and result['http_attempts']==5 and result['total_http_attempts']==8
    assert result['prior_observation_http_attempts']==2 and result['transport_failure_retry_used'] is True
    assert result['request_plan_finished'] and not result['full_financial_history_certified']
    assert any(p.read_bytes()==failed_bytes for p in (output/'history').rglob('*.json'))
    assert {p.relative_to(old):p.read_bytes() for p in old.rglob('*.json')}==original
    idle=m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:pytest.fail('only one explicit environment retry is allowed'))
    with pytest.raises(ValueError):m.run_probe(idle,output,continue_observation_from=old,resume_transport_failure=True)
    assert idle.http_attempts==0


def test_second_transport_failure_remains_terminal_and_cannot_be_resumed_again(tmp_path):
    m=module();old,output=observation_failure(m,tmp_path)
    def offline(*args,**kwargs):raise ConnectionError('still offline')
    result=m.run_probe(m.AnnualProbeClient(TOKEN,transport=offline),output,
        continue_observation_from=old,resume_transport_failure=True)
    assert result['http_attempts']==1 and result['total_http_attempts']==3 and not result['request_plan_finished']
    client=m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:pytest.fail('no second recovery'))
    with pytest.raises(ValueError):m.run_probe(client,output,continue_observation_from=old,resume_transport_failure=True)
    assert client.http_attempts==0


@pytest.mark.parametrize('field,value',[('http_status',429),('response_headers',{'x-cache':'MISS'}),
    ('observed_body_bytes',0),('body_metadata',{'meta':{'partial':True}}),('status','http_error')])
def test_transport_resume_refuses_any_http_or_body_evidence_before_network(tmp_path,field,value):
    m=module();old,output=observation_failure(m,tmp_path)
    path=next((output/'raw').glob('*.json'));raw=json.loads(path.read_text());raw[field]=value;path.write_text(json.dumps(raw))
    client=m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:pytest.fail('unqualified recovery evidence must stop'))
    with pytest.raises(ValueError):m.run_probe(client,output,continue_observation_from=old,resume_transport_failure=True)
    assert client.http_attempts==0


def test_legacy_failed_observation_is_adopted_as_unique_output_without_altering_strict_evidence(tmp_path):
    m=module();old,output=observation_failure(m,tmp_path)
    claim=m.ancestry_claim_path(old,m.load_observation_prefix(old)[1]);claim.unlink()
    client=m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:pytest.fail('legacy output already consumes ancestry'))
    with pytest.raises(ValueError,match='existing observation|bound'):
        m.run_probe(client,tmp_path/'duplicate',continue_observation_from=old)
    assert client.http_attempts==0


def test_observation_active_lock_blocks_concurrent_explicit_recovery(tmp_path):
    m=module();old,output=observation_failure(m,tmp_path)
    (output/'run-active.lock').write_text('other running process')
    client=m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:pytest.fail('active output may not be recovered concurrently'))
    with pytest.raises(ValueError,match='active'):
        m.run_probe(client,output,continue_observation_from=old,resume_transport_failure=True)
    assert client.http_attempts==0 and not (output/'transport-resume-claim.json').exists()


def test_reusable_client_hooks_do_not_widen_default_scope_or_allow_budget_above_seven():
    m=module();clock=Clock();seen=[]
    allowed=[dict(api_name='balancesheet',params=dict(ts_code='000651.SZ',report_type='1'),fields=','.join(m.FIELDS['balancesheet'])),
        dict(api_name='cashflow',params=dict(ts_code='000651.SZ',report_type='1'),fields=','.join(m.FIELDS['cashflow'])),
        dict(api_name='balancesheet',params=dict(ts_code='601985.SH',report_type='5'),fields=','.join(m.FIELDS['balancesheet']))]
    def validate(public):
        if public not in allowed:raise ValueError('custom fixed whitelist')
    def assess_response(public,http,body,headers):return 'observed-page','unknown-no-closed-page-proof'
    def transport(*args,**kwargs):seen.append(1);return Reply(dict(code=0,data=dict(fields=[],items=[])))
    client=m.AnnualProbeClient(TOKEN,request_validator=validate,response_assessor=assess_response,max_requests=2,
        transport=transport,monotonic=clock,sleep=clock.sleep)
    assert client.fetch(allowed[0])['status']=='observed-page'
    assert client.fetch(allowed[1])['status']=='observed-page'
    with pytest.raises(ValueError,match='budget'):client.fetch(allowed[2])
    with pytest.raises(ValueError):m.AnnualProbeClient(TOKEN,transport=transport).fetch(allowed[0])
    for budget in [0,8,True,1.5]:
        with pytest.raises(ValueError):m.AnnualProbeClient(TOKEN,max_requests=budget)
    assert len(seen)==2


def test_prefix_cannot_import_a_false_history_certification_even_if_receipt_matches(tmp_path):
    m=module();old=tmp_path/'strict'
    m.run_probe(m.AnnualProbeClient(TOKEN,transport=lambda *a,**k:count_conflict(m,m.fixed_requests()[0])),old)
    path=next((old/'raw').glob('*.json'));raw=json.loads(path.read_text());raw['completeness']='certified'
    path.write_text(json.dumps(raw));receipt=json.loads((old/'receipt.json').read_text());receipt['outcomes'][0]['completeness']='certified'
    (old/'receipt.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError):m.load_observation_prefix(old)


@pytest.mark.parametrize('status',[403,429,503])
def test_explicit_environment_recovery_still_stops_on_first_new_http_error(tmp_path,status):
    m=module();old,output=observation_failure(m,tmp_path);calls=[]
    def transport(*args,**kwargs):calls.append(1);return Reply(dict(code=status),status=status)
    out=m.run_probe(m.AnnualProbeClient(TOKEN,transport=transport),output,
        continue_observation_from=old,resume_transport_failure=True)
    assert len(calls)==1 and out['total_http_attempts']==3 and not out['request_plan_finished']
