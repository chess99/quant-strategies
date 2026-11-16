"""官方接入只用合成响应；预算、独立凭据、pilot及旧页隔离。"""
import importlib.util
import json
from copy import deepcopy
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]


def module():
    spec=importlib.util.spec_from_file_location('official_economic_test',ROOT/'studies/factor-research/collect_economic_official.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def plan(m):
    return json.loads((ROOT/'studies/factor-research/official-economic-collection-plan.json').read_text())


def approved(m):
    p=plan(m);p['status']='ready';p['budget']['approval_status']='approved';p['budget']['approved_max_cny']=200
    return p


class Clock:
    def __init__(self):self.t=0.;self.waits=[]
    def __call__(self):return self.t
    def sleep(self,n):self.waits.append(n);self.t+=n


def payload(q,code=0):
    values=dict(ts_code=q['params']['ts_code'],ann_date='20180430',f_ann_date='20180430',
        end_date='20171231',report_type=q['params']['report_type'],comp_type='1',update_flag='0',
        total_assets=100.,n_cashflow_act=-5.,net_profit=None)
    names=q['fields'].split(',')
    return dict(code=code,msg='permission' if code else '',data=dict(fields=names,items=[[values[n] for n in names]]))


class Reply:
    def __init__(self,body,*,http=200,clock=None):
        self.status_code=http;self.headers={};self.body=json.dumps(body).encode();self.clock=clock;self.closed=False
    def iter_content(self,**kwargs):
        if self.clock:self.clock.t+=3
        yield self.body
    def close(self):
        self.closed=True
        if self.clock:self.clock.t+=2


def test_pending_budget_blocks_execute_before_credentials_or_network(tmp_path,monkeypatch):
    m=module();p=plan(m);p['status']='pending-user-budget';p['budget'].update(approval_status='pending-user-budget',approved_max_cny=0,spent_cny=0)
    pending=tmp_path/'pending-plan.json';pending.write_text(json.dumps(p));out=tmp_path/'out'
    monkeypatch.setattr(m,'official_token',lambda *a,**k:pytest.fail('pending must not read credentials'))
    monkeypatch.setattr(sys,'argv',[str(m.__file__),'--execute','--plan',str(pending),'--output',str(out)])
    with pytest.raises(ValueError,match='budget'):m.main()
    assert not out.exists()


def test_default_plan_does_not_read_credentials_or_open_data(monkeypatch,capsys):
    m=module();monkeypatch.setattr(sys,'argv',[str(m.__file__)])
    monkeypatch.setattr(m,'official_token',lambda *a,**k:pytest.fail('no credentials'))
    monkeypatch.setattr(m,'load_source',lambda *a,**k:pytest.fail('no source reads'))
    m.main();d=json.loads(capsys.readouterr().out)
    assert d['network_performed'] is False and d['pilot_pages']==12 and d['bulk_pages']==4900


def test_official_token_never_falls_back_to_relay_card():
    m=module()
    with pytest.raises(ValueError,match='official'):
        m.official_token({'PERSONAL_QUANT_TUSHARE_TOKEN':'synthetic-relay-card'},interactive=False)
    assert m.official_token({'TUSHARE_OFFICIAL_TOKEN':'synthetic-official',
                            'PERSONAL_QUANT_TUSHARE_TOKEN':'do-not-use'},interactive=False)=='synthetic-official'


@pytest.mark.parametrize('endpoint',['http://api.tushare.pro','https://datahubco.com/api/tushare',
    'https://api.tushare.pro.evil.test','https://api.tushare.pro/redirect','https://api.tushare.pro?token=x'])
def test_endpoint_guard_has_no_relay_or_http_fallback(endpoint):
    m=module()
    with pytest.raises(ValueError):m.OfficialClient('synthetic-official',m.pilot_requests()[0],endpoint=endpoint)


def test_wire_is_official_tls_no_redirect_and_preserves_null_negative_duplicate_values(tmp_path):
    m=module();q=next(q for q in m.pilot_requests() if q['api_name']=='cashflow');calls=[]
    body=payload(q);body['data']['items']*=2
    def transport(url,**kwargs):
        calls.append(url);assert url=='https://api.tushare.pro'
        assert kwargs['verify'] is True and kwargs['allow_redirects'] is False
        assert kwargs['json']['token']=='synthetic-official'
        return Reply(body)
    client=m.OfficialClient('synthetic-official',q,transport=transport)
    out=client.fetch(q)
    assert out['provider']=='tushare-official' and out['row_count']==2
    assert out['items'][0][-2:]==[-5.,None] and out['full_financial_history_certified'] is False
    with pytest.raises(ValueError):client.fetch(q)
    assert len(calls)==1


@pytest.mark.parametrize('code,http',[(2002,200),(0,429),(0,403),(0,302)])
def test_first_error_stops_pilot_without_retry_or_next_request(tmp_path,code,http):
    m=module();p=approved(m);calls=[]
    def factory(q):
        def wire(*a,**k):calls.append(q);return Reply(payload(q,code),http=http)
        return m.OfficialClient('synthetic-official',q,transport=wire)
    out=m.collect_phase(p,m.pilot_requests(),tmp_path,'pilot',factory,references={},sleep=lambda s:None)
    assert out['http_attempts_this_run']==1 and not out['request_scope_complete'] and len(calls)==1
    assert out['full_financial_history_certified'] is False


def test_official_does_not_inherit_relay_count_zero_workaround():
    m=module();q=m.pilot_requests()[0];body=payload(q);body['data'].update(count=0,has_more=False)
    status,_=m.official_assess(q,200,body,{'x-data-source':'upstream'})
    assert status=='page_metadata_conflict'


def test_complete_pilot_is_cached_and_bulk_still_requires_explicit_acceptance(tmp_path):
    m=module();p=approved(m);clock=Clock();starts=[]
    def factory(q):
        def wire(*a,**k):starts.append(clock());return Reply(payload(q),clock=clock)
        return m.OfficialClient('synthetic-official',q,transport=wire,clock=clock,sleep=clock.sleep)
    out=m.collect_phase(p,m.pilot_requests(),tmp_path,'pilot',factory,references={},clock=clock,sleep=clock.sleep)
    assert out['request_scope_complete'] and out['http_attempts_this_run']==12
    assert starts==[6*i for i in range(12)]
    receipt_before=(tmp_path/'pilot-receipt.json').read_bytes();comparison_before=(tmp_path/'pilot-comparison.json').read_bytes()
    again=m.collect_phase(p,m.pilot_requests(),tmp_path,'pilot',lambda q:pytest.fail('cache must not resend'),references={})
    assert again['http_attempts_this_run']==0 and again['cache_reused']==12
    assert (tmp_path/'pilot-receipt.json').read_bytes()==receipt_before
    assert (tmp_path/'pilot-comparison.json').read_bytes()==comparison_before
    with pytest.raises(ValueError,match='pilot'):
        m.check_pilot_acceptance(tmp_path,None,plan=p)


def test_remaining_scope_excludes_all_completed_relay_pages_and_includes_failed_page():
    m=module();full=m.complement.make_requests(json.loads((ROOT/'studies/factor-research/economic-complement-collection-plan.json').read_text())['symbols'])
    nodes=[dict(request_id=m.key(q),public=q,state='complete' if i<110 else 'failed' if i==110 else 'queued',
                status='empty' if i<110 else 'http_error' if i==110 else None) for i,q in enumerate(full)]
    left=m.remaining_requests(nodes,full)
    assert len(left)==4900 and left[0]==full[110] and not set(map(m.key,left))&set(map(m.key,full[:110]))
    assert m.digest(left)==plan(m)['bulk_requests_sha256']


def test_redaction_and_source_comparison_keep_material_differences_visible(tmp_path):
    m=module();q=m.pilot_requests()[0];secret='synthetic-official-private'
    body=payload(q,2002);body['msg']='invalid '+secret
    raw=m.OfficialClient(secret,q,transport=lambda *a,**k:Reply(body)).fetch(q)
    assert secret not in json.dumps(raw) and raw['provider_code']==2002
    one=dict(zip(q['fields'].split(','),payload(q)['data']['items'][0]));other=dict(one,total_assets=120.)
    diff=m.compare_rows([one,one],[one,other],q)
    assert diff['matched_rows']==1 and diff['official_only_rows']==1 and diff['reference_only_rows']==1
    assert len(diff['conflicting_identities'])==1


def test_existing_other_evidence_is_not_modified(tmp_path):
    m=module();original=tmp_path/'old-financial.json';original.write_text('keep')
    with pytest.raises(ValueError,match='non-official'):
        m.collect_phase(approved(m),m.pilot_requests(),tmp_path,'pilot',lambda q:pytest.fail('no call'),references={})
    assert original.read_text()=='keep' and not (tmp_path/'run.lock').exists()


def test_pilot_acceptance_binds_all_official_raw_not_only_receipt_flags(tmp_path):
    m=module();p=approved(m)
    m.collect_phase(p,m.pilot_requests(),tmp_path,'pilot',
        lambda q:m.OfficialClient('synthetic-official',q,transport=lambda *a,**k:Reply(payload(q))),
        references={},sleep=lambda s:None)
    accepted=tmp_path/'acceptance.json';accepted.write_text(json.dumps(dict(accepted_for_bulk=True,
        review_status='accepted',unresolved_material_differences=0,
        pilot_receipt_sha256=m.sha(tmp_path/'pilot-receipt.json'),
        pilot_comparison_sha256=m.sha(tmp_path/'pilot-comparison.json'))))
    m.check_pilot_acceptance(tmp_path,accepted,plan=p)
    raw=next((tmp_path/'raw').glob('*.json'));raw.write_bytes(raw.read_bytes()+b' ')
    with pytest.raises(ValueError,match='hash'):m.check_pilot_acceptance(tmp_path,accepted,plan=p)


def test_self_consistent_pilot_raw_and_index_rewrite_is_rejected_but_bulk_append_is_allowed(tmp_path):
    m=module();p=approved(m)
    m.collect_phase(p,m.pilot_requests(),tmp_path,'pilot',
        lambda q:m.OfficialClient('synthetic-official',q,transport=lambda *a,**k:Reply(payload(q))),
        references={},sleep=lambda s:None)
    accepted=tmp_path/'accepted.json';accepted.write_text(json.dumps(dict(accepted_for_bulk=True,
        review_status='accepted',unresolved_material_differences=0,
        pilot_receipt_sha256=m.sha(tmp_path/'pilot-receipt.json'),
        pilot_comparison_sha256=m.sha(tmp_path/'pilot-comparison.json'))))
    index=json.loads((tmp_path/'checkpoint.json').read_text());index['bulk-cache-extension']={'path':'new.json','sha256':'later'}
    m.annual.write_private(tmp_path/'checkpoint.json',index)
    m.check_pilot_acceptance(tmp_path,accepted,plan=p)
    changed=deepcopy(p);changed['source_dependencies'][next(iter(changed['source_dependencies']))]='changed'
    with pytest.raises(ValueError,match='scope/source'):
        m.check_pilot_acceptance(tmp_path,accepted,plan=changed)
    k=m.key(m.pilot_requests()[0]);path=tmp_path/index[k]['path'];raw=json.loads(path.read_text());raw['items'][0][-1]+=1
    m.annual.write_private(path,raw);index[k]['sha256']=m.sha(path);m.annual.write_private(tmp_path/'checkpoint.json',index)
    with pytest.raises(ValueError,match='snapshot hash'):m.check_pilot_acceptance(tmp_path,accepted,plan=p)


def test_global_claim_cannot_be_bypassed_by_changing_output_parent(tmp_path,monkeypatch):
    m=module();monkeypatch.setattr(m,'CLAIM_ROOT',tmp_path/'fixed-claims')
    first=tmp_path/'parent-a'/'official';second=tmp_path/'parent-b'/'official'
    m.claim_official_output('synthetic-fixed-scope',first)
    m.claim_official_output('synthetic-fixed-scope',first)
    with pytest.raises(ValueError,match='another output'):m.claim_official_output('synthetic-fixed-scope',second)
