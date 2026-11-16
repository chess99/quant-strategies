"""独立两表收集：固定身份、日期、拆窗预算、权限停止和可续接，不计算收益。"""

from collections import deque
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import threading

import pytest


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "studies/factor-research/collect_economic_inputs.py"
SYMBOL = "600519.SH"


def module():
    spec = importlib.util.spec_from_file_location("economic_collection_test", PATH)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def response(study, *, status="success", symbol=SYMBOL, kind="1", ann="20140325", actual="20140325", period="20131231", value=None):
    names = list(study.FIELDS["balancesheet"])
    row = dict(ts_code=symbol, report_type=kind, ann_date=ann, f_ann_date=actual, end_date=period,
               comp_type="1", update_flag="0", total_assets=value)
    return dict(status=status, response_fields=names, items=[[row[name] for name in names]] if status != "empty" else [], attempts=1)


class Client:
    def __init__(self, replies):
        self.replies, self.calls, self.refreshes = deque(replies), [], []
    def fetch(self, api, params, fields, *, refresh=False):
        self.calls.append((api, dict(params), fields))
        self.refreshes.append(refresh)
        return self.replies.popleft()


def jobs(study, *, kinds=("1",)):
    return study.root_requests([SYMBOL], "20130101", "20261023", apis=("balancesheet",), report_types=kinds)


def test_registered_plan_has_exact1403_bound_scope_8418_roots_and_only_needed_fields():
    study = module()
    plan, symbols = study.load_plan(ROOT/"studies/factor-research/next-economic-collection-plan.json")
    assert len(symbols) == 1403 and len(study.root_requests(symbols, plan["start"], plan["end"])) == 8418
    assert plan["workers"] == 4 and plan["minimum_http_interval_seconds"] == 1.1
    assert plan["max_logical_requests"] == 10000 and plan["max_attempts"] == 3
    assert plan["fields"] == {name: list(fields) for name, fields in study.FIELDS.items()}


def test_request_guard_rejects_unregistered_api_dates_type_fields_and_extra_parameters():
    study = module()
    job = jobs(study)[0]
    assert study.statement_request(job["api_name"], job["params"], job["fields"]) == {key: job[key] for key in ("api_name", "params", "fields")}
    variants = [("income", job["params"], job["fields"]),
        (job["api_name"], dict(job["params"], report_type="2"), job["fields"]),
        (job["api_name"], dict(job["params"], start_date="20190230"), job["fields"]),
        (job["api_name"], dict(job["params"], period="20131231"), job["fields"]),
        (job["api_name"], job["params"], "ts_code,total_assets,roe")]
    for api, params, fields in variants:
        with pytest.raises(ValueError):study.statement_request(api, params, fields)


@pytest.mark.parametrize("changes,expected", [
    ({"symbol": "000001.SZ"}, "response-identity-mismatch"),
    ({"kind": "4"}, "response-identity-mismatch"),
    ({"ann": "20140230"}, "response-date-mismatch"),
    ({"ann": 0}, "response-date-mismatch"),
    ({"period": "20150331"}, "response-date-mismatch"),
])
def test_wrong_identity_or_impossible_dates_never_become_successful_collection_windows(changes, expected):
    study = module()
    status, warnings = study.validate_response(response(study, **changes), jobs(study)[0])
    assert status == expected


def test_nullable_dates_and_amounts_are_preserved_and_request_end_is_not_asof_certification():
    study = module()
    item = response(study, actual=None, value=None)
    status, warnings = study.validate_response(item, jobs(study)[0])
    assert status == "success" and warnings["unknown_f_ann_date_rows"] == 1
    assert item["items"][0][-1] is None
    late = response(study, actual="20261231")
    assert study.validate_response(late, jobs(study)[0])[0] == "success"
    assert study.validate_response(late, jobs(study)[0])[1]["publication_after_requested_end_rows"] == 1


def test_duplicate_conflicting_rows_and_empty_source_responses_are_not_dropped():
    study = module()
    item = response(study, value=100.)
    item["items"].append(list(item["items"][0]));item["items"][1][-1] = 101.
    assert study.validate_response(item, jobs(study)[0])[0] == "success"
    assert len(item["items"]) == 2
    client = Client([dict(status="empty", response_fields=[], items=[])])
    result = study.collect(client, jobs(study), tmp_output=None, max_requests=3, workers=1)
    assert result["status"] == "request-scope-complete" and result["root_requests_complete"] == 1


def test_truncated_parent_requires_both_nonoverlapping_children_and_persistent_unique_budget(tmp_path):
    study = module()
    truncated = response(study, status="potential_truncation")
    client = Client([truncated, response(study, status="empty"), response(study, status="empty")])
    result = study.collect(client, jobs(study), tmp_output=tmp_path, max_requests=3, workers=1)
    assert result["status"] == "request-scope-complete"
    assert result["logical_requests_known"] == 3 and result["terminal_windows"] == 2
    assert client.calls[1][1]["end_date"] < client.calls[2][1]["start_date"]
    resumed = study.collect(Client([]), jobs(study), tmp_output=tmp_path, max_requests=3, workers=1)
    assert resumed["root_requests_complete"] == 1 and resumed["logical_requests_known"] == 3


def test_permission_failure_stops_all_remaining_dispatch_and_has_no_automatic_restart(tmp_path):
    study = module()
    client = Client([dict(status="provider_error", provider_code=-2001, response_fields=[], items=[])])
    result = study.collect(client, jobs(study, kinds=("1", "4", "5")), tmp_output=tmp_path, max_requests=5, workers=1)
    assert result["status"] == "stopped-on-access-or-input-failure"
    assert len(client.calls) == 1 and result["pending_windows"] == 2
    assert result["failures"][0]["provider_code"] == -2001


def test_split_budget_exhaustion_does_not_claim_complete_request_coverage():
    study = module()
    result = study.collect(Client([response(study,status="potential_truncation")]), jobs(study),
        tmp_output=None, max_requests=1, workers=1)
    assert result["status"] == "request-budget-reached" and not result["request_scope_complete"]
    assert result["root_requests_complete"] == 0 and result["logical_requests_known"] == 1


def test_global_pacer_applies_to_all_threads_and_stop_wakes_waiters():
    study = module()
    state = [0.]
    gate = study.RequestPacer(1.1, monotonic=lambda: state[0], sleep=lambda seconds: state.__setitem__(0,state[0]+seconds))
    starts = []
    for _ in range(4):gate();starts.append(state[0])
    assert starts == pytest.approx([0.,1.1,2.2,3.3])
    gate.stop.set()
    with pytest.raises(study.CollectionStopped):gate()


def test_safe_client_extension_does_not_change_old_module_and_redacts_before_persistence(tmp_path):
    study = module()
    token = "synthetic-private-token"
    body = dict(code=0,data=dict(fields=study.FIELDS["balancesheet"],items=[
        [SYMBOL,"20140325","20140325","20131231","1","1",token,100.]]))

    class Reply:
        status_code=200
        def iter_content(self,**kwargs):yield json.dumps(body).encode()
        def close(self):pass

    client = study.make_client("https://example.test/authorized",token,tmp_path,
        limiter=lambda:None,transport=lambda *args,**kwargs:Reply(),sleep=lambda seconds:None)
    job=jobs(study)[0];row=client.fetch(job["api_name"],job["params"],job["fields"])
    assert token not in json.dumps(row)
    assert token not in next(tmp_path.glob('*.json')).read_text()
    path=ROOT/'studies/personal-active-quant/h1_tushare.py'
    spec=importlib.util.spec_from_file_location('economic_unchanged_h1',path)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    with pytest.raises(ValueError):old._request(job['api_name'],job['params'],job['fields'])


def test_corrupt_success_cache_is_invalidated_instead_of_index_error_or_success_on_resume(tmp_path):
    study=module();job=jobs(study)[0]
    cached=dict(job,status='success',response_fields=list(study.FIELDS['balancesheet']),items=[[]])
    path=tmp_path/(study.request_id(job)+'.json');path.write_text(json.dumps(cached))
    client=study.make_client('https://example.test/authorized','synthetic-private-token',tmp_path,
        limiter=lambda:None,transport=lambda *args,**kwargs:pytest.fail('corrupt cache must be diagnosed first'))
    result=client.fetch(job['api_name'],job['params'],job['fields'])
    assert result['status']=='response-schema-mismatch'
    assert json.loads(path.read_text())['status']=='response-schema-mismatch'


def test_live_lock_refuses_duplicate_start_and_dead_lock_can_be_resumed(tmp_path,monkeypatch):
    study=module();lock=study.acquire_lock(tmp_path)
    with pytest.raises(ValueError,match='already running'):study.acquire_lock(tmp_path)
    def dead(pid,signal):raise ProcessLookupError()
    monkeypatch.setattr(study.os,'kill',dead)
    assert study.acquire_lock(tmp_path)==lock


def test_permission_result_wakes_shared_pacer_before_other_http_starts(tmp_path):
    study=module();calls=[]
    class Reply:
        status_code=200
        def iter_content(self,**kwargs):yield json.dumps(dict(code=-2001,msg='permission')).encode()
        def close(self):pass
    def transport(*args,**kwargs):calls.append(1);return Reply()
    gate=study.RequestPacer(1.1)
    client=study.make_client('https://example.test/authorized','synthetic-private-token',tmp_path/'cache',
        limiter=gate,transport=transport,sleep=lambda seconds:None)
    roots=study.root_requests([SYMBOL,'000001.SZ'],'20130101','20261023',apis=('balancesheet',))
    out=study.collect(client,roots,tmp_output=tmp_path,max_requests=8,workers=4)
    assert len(calls)==1 and gate.stop.is_set()
    assert out['status']=='stopped-on-access-or-input-failure'
    assert out['root_requests_complete']==0


def test_resume_preserves_previous_failure_receipt_history(tmp_path):
    study=module()
    study.collect(Client([dict(status='provider_error',provider_code=-2001,response_fields=[],items=[])]),
        jobs(study),tmp_output=tmp_path,max_requests=3,workers=1)
    done=study.collect(Client([response(study,status='empty')]),jobs(study),tmp_output=tmp_path,max_requests=3,workers=1,
        resume_failed=True)
    assert done['request_scope_complete']
    history=[json.loads(line) for line in (tmp_path/'run-history.jsonl').read_text().splitlines()]
    assert history[1]['status']=='stopped-on-access-or-input-failure'
    assert history[-1]['status']=='request-scope-complete'


def test_operating_limits_can_only_slow_the_frozen_plan_without_changing_its_binding():
    study=module();plan=dict(workers=4,minimum_http_interval_seconds=1.1)
    original=dict(plan)
    assert study.operating_limits(plan,effective_workers=1,request_interval=4.)==dict(
        effective_workers=1,request_interval_seconds=4.,cooperative_rate_limit=False)
    assert study.operating_limits(plan)==dict(effective_workers=4,request_interval_seconds=1.1,cooperative_rate_limit=False)
    assert plan==original
    for workers,interval in [(0,4),(5,4),(True,4),(1,1.0),(1,float('nan')),(1,float('inf')),(1,True)]:
        with pytest.raises(ValueError):study.operating_limits(plan,effective_workers=workers,request_interval=interval)
    for interval in [float('nan'),float('inf'),float('-inf')]:
        with pytest.raises(ValueError):study.RequestPacer(interval)


def test_retrying_failed_checkpoint_requires_explicit_resume_and_refreshes_the_failed_node(tmp_path):
    study=module();root=jobs(study)
    study.collect(Client([dict(status='http_error',http_status=429,response_fields=[],items=[],attempts=3)]),
        root,tmp_output=tmp_path,max_requests=3,workers=1)
    untouched=Client([])
    with pytest.raises(ValueError,match='explicit.*resume'):
        study.collect(untouched,root,tmp_output=tmp_path,max_requests=3,workers=1)
    assert untouched.calls==[]
    restored=Client([response(study,status='empty')])
    result=study.collect(restored,root,tmp_output=tmp_path,max_requests=3,workers=1,resume_failed=True,
        operating=dict(effective_workers=1,request_interval_seconds=4.))
    assert result['request_scope_complete'] and restored.refreshes==[True]
    assert result['operating']['effective_workers']==1
    saved=json.loads((tmp_path/'checkpoint.json').read_text())
    history=saved['nodes'][study.request_id(root[0])]['attempt_history']
    assert [part['http_attempts'] for part in history]==[3,1]
    assert history[0]['status']=='http_error' and history[1]['status']=='empty'


def test_first_429_is_safely_persisted_and_stops_before_another_http_attempt(tmp_path):
    study=module();calls=[];token='synthetic-private-token'
    class Reply:
        status_code=429
        headers={'Retry-After':'120','Authorization':token}
        def iter_content(self,**kwargs):
            yield json.dumps(dict(code=-1,msg='too many requests '+token)).encode()
        def close(self):pass
    def transport(*args,**kwargs):calls.append(1);return Reply()
    client=study.make_client('https://example.test/authorized',token,tmp_path/'cache',
        limiter=lambda:None,transport=transport,sleep=lambda seconds:None)
    result=study.collect(client,jobs(study,kinds=('1','4')),tmp_output=tmp_path,max_requests=3,workers=1)
    assert result['status']=='stopped-on-access-or-input-failure' and len(calls)==1
    cached=json.loads(next((tmp_path/'cache').glob('*.json')).read_text())
    assert cached['status']=='http_error' and cached['http_status']==429 and cached['attempts']==1
    assert cached['http_attempt_log'][0]['failure_class']=='rate-limit'
    assert cached['http_attempt_log'][0]['retry_after_seconds']==120
    assert token not in json.dumps(cached) and 'Authorization' not in json.dumps(cached)
    assert result['failures'][0]['http_failure_evidence']['retry_after_seconds']==120
    assert json.loads((tmp_path/'receipt.json').read_text())['status']==result['status']


def test_error_diagnostics_distinguish_subscription_and_permission_from_rate_messages():
    study=module()
    examples=[('token已过期','subscription-expired'),('账户余额不足','quota-or-balance'),
        ('没有访问权限','permission-denied'),('请求频率过高','rate-limit'),('unknown reply','http-rate-limit-unclassified')]
    for message,expected in examples:
        item=study.http_failure_evidence(429,{'Retry-After':'Mon, 16 Nov 2026 10:00:00 GMT'},
            json.dumps(dict(code=-1,msg=message)).encode())
        assert item['failure_class']==expected and item['retry_after_utc']=='2026-11-16T10:00:00+00:00'
        assert 'msg' not in item and message not in json.dumps(item)
    item=study.http_failure_evidence(403,{'Retry-After':'synthetic-private-token'},b'not json')
    assert item['failure_class']=='http-forbidden' and item['retry_after_present'] is True
    assert 'synthetic-private-token' not in json.dumps(item)


def test_failed_response_bytes_and_old_attempts_survive_a_successful_explicit_resume(tmp_path):
    study=module();root=jobs(study);key=study.request_id(root[0]);cache=tmp_path/'cache';cache.mkdir()
    payload=dict(root[0],status='http_error',http_status=429,attempts=3,response_fields=[],items=[],
        fetched_at_utc='2026-11-16T08:30:30+00:00')
    old=json.dumps(payload).encode();(cache/(key+'.json')).write_bytes(old)
    study.write(tmp_path/'checkpoint.json',dict(schema_version=1,
        binding=hashlib.sha256(json.dumps(root,sort_keys=True).encode()).hexdigest(),roots=[key],max_requests=3,
        nodes={key:dict(public=root[0],parent=None,root=key,state='failed',children=[],status='http_error',
            response_sha256=hashlib.sha256(old).hexdigest())}))
    body=dict(code=0,data=dict(fields=list(study.FIELDS['balancesheet']),items=[]))
    class Reply:
        status_code=200
        def iter_content(self,**kwargs):yield json.dumps(body).encode()
        def close(self):pass
    client=study.make_client('https://example.test/authorized','synthetic-private-token',cache,
        limiter=lambda:None,transport=lambda *args,**kwargs:Reply(),sleep=lambda seconds:None)
    done=study.collect(client,root,tmp_output=tmp_path,max_requests=3,workers=1,resume_failed=True)
    node=json.loads((tmp_path/'checkpoint.json').read_text())['nodes'][key]
    assert done['request_scope_complete'] and node['attempt_history'][0]['http_attempts']==3
    archived=tmp_path/node['attempt_history'][0]['response_archive']
    assert archived.read_bytes()==old
    assert node['attempt_history'][0]['response_sha256']==hashlib.sha256(old).hexdigest()
    assert node['attempt_history'][-1]['http_attempts']==1
    unchanged=(cache/(key+'.json')).read_bytes()
    idle=study.make_client('https://example.test/authorized','synthetic-private-token',cache,
        limiter=lambda:None,transport=lambda *args,**kwargs:pytest.fail('complete cache must not be requested'))
    again=study.collect(idle,root,tmp_output=tmp_path,max_requests=3,workers=1)
    assert again['request_scope_complete'] and again['completed_this_run']==0
    assert (cache/(key+'.json')).read_bytes()==unchanged


def test_checkpoint_request_graph_cannot_change_registered_root_payload(tmp_path):
    study=module();root=jobs(study)
    study.collect(Client([response(study,status='empty')]),root,tmp_output=tmp_path,max_requests=3,workers=1)
    path=tmp_path/'checkpoint.json';saved=json.loads(path.read_text());key=study.request_id(root[0])
    saved['nodes'][key]['public']['params']['start_date']='20120101';study.write(path,saved)
    with pytest.raises(ValueError,match='checkpoint.*graph'):
        study.collect(Client([]),root,tmp_output=tmp_path,max_requests=3,workers=1)


def test_slow_429_body_cannot_allow_another_worker_to_start_http(tmp_path):
    study=module();gate=study.RequestPacer(1.1);entered=threading.Event();release=threading.Event();calls=[];results=[]
    class Reply:
        status_code=429
        headers={}
        def iter_content(self,**kwargs):
            entered.set();release.wait(3)
            yield b'{"code":-1,"msg":"rate limit"}'
        def close(self):pass
    def transport(*args,**kwargs):calls.append(1);return Reply()
    client=study.make_client('https://example.test/authorized','synthetic-private-token',tmp_path/'cache',
        limiter=gate,transport=transport,sleep=lambda seconds:None)
    def run():results.append(study.collect(client,jobs(study,kinds=('1','4','5')),
        tmp_output=tmp_path,max_requests=3,workers=3))
    thread=threading.Thread(target=run);thread.start()
    try:
        assert entered.wait(2)
        assert gate.stop.is_set() and len(calls)==1
    finally:release.set();thread.join(4)
    assert not thread.is_alive() and results[0]['failures'][0]['http_status']==429 and len(calls)==1


def test_success_cache_written_before_a_crash_is_reused_without_new_http_attempts(tmp_path):
    study=module();root=jobs(study);key=study.request_id(root[0]);cache=tmp_path/'cache';cache.mkdir()
    payload=dict(root[0],status='empty',attempts=1,response_fields=list(study.FIELDS['balancesheet']),items=[],
        received_status='empty',collection_validation={})
    study.write(cache/(key+'.json'),payload)
    study.write(tmp_path/'checkpoint.json',dict(schema_version=1,
        binding=hashlib.sha256(json.dumps(root,sort_keys=True).encode()).hexdigest(),roots=[key],max_requests=3,
        nodes={key:dict(public=root[0],parent=None,root=key,state='in-flight',children=[])}))
    old=(cache/(key+'.json')).read_bytes()
    client=study.make_client('https://example.test/authorized','synthetic-private-token',cache,
        limiter=lambda:None,transport=lambda *args,**kwargs:pytest.fail('crash-success cache must be reused'))
    result=study.collect(client,root,tmp_output=tmp_path,max_requests=3,workers=1)
    node=json.loads((tmp_path/'checkpoint.json').read_text())['nodes'][key]
    assert result['request_scope_complete'] and (cache/(key+'.json')).read_bytes()==old
    assert node['attempt_history'][0]['http_attempts']==0
    assert node['attempt_history'][0]['response_recorded_attempts']==1


@pytest.mark.parametrize('corrupt_json',[False,True])
def test_changed_complete_cache_is_refreshed_instead_of_silently_accepted(tmp_path,corrupt_json):
    study=module();root=jobs(study);key=study.request_id(root[0]);cache=tmp_path/'cache';cache.mkdir()
    payload=dict(root[0],status='empty',attempts=1,response_fields=list(study.FIELDS['balancesheet']),items=[])
    study.write(cache/(key+'.json'),payload)
    if corrupt_json:(cache/(key+'.json')).write_text('{broken')
    study.write(tmp_path/'checkpoint.json',dict(schema_version=1,
        binding=hashlib.sha256(json.dumps(root,sort_keys=True).encode()).hexdigest(),roots=[key],max_requests=3,
        nodes={key:dict(public=root[0],parent=None,root=key,state='complete',status='empty',children=[],response_sha256='old-different-hash')}))
    calls=[]
    class Reply:
        status_code=200
        def iter_content(self,**kwargs):yield json.dumps(dict(code=0,data=dict(fields=[],items=[]))).encode()
        def close(self):pass
    def transport(*args,**kwargs):calls.append(1);return Reply()
    client=study.make_client('https://example.test/authorized','synthetic-private-token',cache,
        limiter=lambda:None,transport=transport)
    assert study.collect(client,root,tmp_output=tmp_path,max_requests=3,workers=1)['request_scope_complete']
    assert len(calls)==1


def test_checkpoint_complete_state_cannot_hide_a_failed_response(tmp_path):
    study=module();root=jobs(study)
    study.collect(Client([dict(status='http_error',http_status=429,response_fields=[],items=[])]),
        root,tmp_output=tmp_path,max_requests=3,workers=1)
    path=tmp_path/'checkpoint.json';saved=json.loads(path.read_text());key=study.request_id(root[0])
    saved['nodes'][key]['state']='complete';study.write(path,saved)
    with pytest.raises(ValueError,match='checkpoint.*graph'):
        study.collect(Client([]),root,tmp_output=tmp_path,max_requests=3,workers=1)


def test_invalid_operating_parameters_fail_before_lock_credential_or_network(monkeypatch):
    study=module()
    for arguments in [('--effective-workers','5'),('--request-interval','nan'),('--request-interval','inf')]:
        monkeypatch.setattr(sys,'argv',[str(PATH),'--execute',*arguments])
        monkeypatch.setattr(study,'acquire_lock',lambda *args:pytest.fail('invalid operating limits must not acquire lock'))
        monkeypatch.setattr(study.getpass,'getpass',lambda *args:pytest.fail('invalid operating limits must not read credentials'))
        with pytest.raises(ValueError,match='operating limits'):study.main()


def wire_reply(status,*,message=None,retry_after=None):
    class Reply:
        status_code=status
        headers={} if retry_after is None else {'Retry-After':retry_after}
        def iter_content(self,**kwargs):
            payload=dict(code=0,data=dict(fields=[],items=[])) if status==200 and message is None else dict(code=429,msg=message or 'retry later')
            yield json.dumps(payload).encode()
        def close(self):pass
    return Reply()


def test_cooperative_mode_requires_one_worker_and_defaults_to_eight_seconds():
    study=module();plan=dict(workers=4,minimum_http_interval_seconds=1.1)
    assert study.operating_limits(plan,cooperative_rate_limit=True)==dict(
        effective_workers=1,request_interval_seconds=8.,cooperative_rate_limit=True)
    with pytest.raises(ValueError,match='operating limits'):
        study.operating_limits(plan,effective_workers=2,cooperative_rate_limit=True)


def test_cooperative_two_429s_then_success_keeps_http_history_and_cleans_terminal_status(tmp_path):
    study=module();replies=deque([wire_reply(429,retry_after='1'),wire_reply(429,retry_after='1'),wire_reply(200)])
    calls=[];waits=[]
    def transport(*args,**kwargs):calls.append(1);return replies.popleft()
    client=study.make_client('https://example.test/authorized','synthetic-private-token',tmp_path/'cache',
        limiter=lambda:None,transport=transport,sleep=waits.append,cooperative_rate_limit=True)
    out=study.collect(client,jobs(study),tmp_output=tmp_path,max_requests=3,workers=1)
    cached=json.loads(next((tmp_path/'cache').glob('*.json')).read_text())
    assert out['request_scope_complete'] and len(calls)==3 and waits==[30.,60.]
    assert cached['attempts']==3 and cached['status']=='empty' and cached['http_status']==200
    assert [part['http_status'] for part in cached['http_attempt_log']]==[429,429,200]
    assert 'http_failure_evidence' not in cached and out['rate_limit']['http_429_count']==2
    history=json.loads((tmp_path/'checkpoint.json').read_text())['nodes'][study.request_id(jobs(study)[0])]['attempt_history']
    assert len(history[0]['http_attempt_log'])==3 and history[0]['http_attempts']==3
    ledger=[json.loads(line) for line in (tmp_path/'http-attempt-history.jsonl').read_text().splitlines()]
    assert [x['kind'] for x in ledger].count('http-429-response')==2
    assert [x['kind'] for x in ledger].count('backoff-completed')==2
    idle=study.make_client('https://example.test/authorized','synthetic-private-token',tmp_path/'cache',
        limiter=lambda:None,transport=lambda *args,**kwargs:pytest.fail('completed response must stay cached'),
        cooperative_rate_limit=True)
    again=study.collect(idle,jobs(study),tmp_output=tmp_path,max_requests=3,workers=1)
    assert again['request_scope_complete'] and again['rate_limit']['http_429_count']==0


def test_cooperative_429_budget_is_three_for_whole_run_and_success_does_not_reset_it(tmp_path):
    study=module();replies=deque([wire_reply(429,retry_after='1'),wire_reply(200),
        wire_reply(429,retry_after='1'),wire_reply(200),wire_reply(429,retry_after='1')])
    calls=[];waits=[]
    def transport(*args,**kwargs):calls.append(1);return replies.popleft()
    client=study.make_client('https://example.test/authorized','synthetic-private-token',tmp_path/'cache',
        limiter=lambda:None,transport=transport,sleep=waits.append,cooperative_rate_limit=True)
    out=study.collect(client,jobs(study,kinds=('1','4','5')),tmp_output=tmp_path,max_requests=3,workers=1)
    assert len(calls)==5 and waits==[30.,60.]
    assert out['status']=='stopped-on-access-or-input-failure' and out['root_requests_complete']==2
    assert out['rate_limit']['http_429_count']==3 and out['rate_limit']['stop_reason']=='run-429-budget-exhausted'
    assert out['failures'][0]['http_failure_evidence']['run_429_count']==3


@pytest.mark.parametrize('status,message',[(401,'rate limit'),(403,'rate limit'),
    (429,'没有访问权限'),(429,'token已过期'),(429,'账户余额不足')])
def test_cooperative_mode_never_retries_authentication_subscription_or_quota_failures(tmp_path,status,message):
    study=module();calls=[];waits=[]
    def transport(*args,**kwargs):calls.append(1);return wire_reply(status,message=message,retry_after='1')
    client=study.make_client('https://example.test/authorized','synthetic-private-token',tmp_path/'cache',
        limiter=lambda:None,transport=transport,sleep=waits.append,cooperative_rate_limit=True)
    out=study.collect(client,jobs(study),tmp_output=tmp_path,max_requests=3,workers=1)
    assert len(calls)==1 and waits==[] and out['status']=='stopped-on-access-or-input-failure'


def test_retry_after_is_honored_and_unbounded_or_unparseable_wait_stops_instead_of_shortening(tmp_path):
    study=module()
    for retry,expected_wait in [('120',120.),('999999999',None),('invalid-delay',None)]:
        cache=tmp_path/retry/'cache';calls=[];waits=[];replies=deque([wire_reply(429,retry_after=retry),wire_reply(200)])
        def transport(*args,**kwargs):calls.append(1);return replies.popleft()
        client=study.make_client('https://example.test/authorized','synthetic-private-token',cache,
            limiter=lambda:None,transport=transport,sleep=waits.append,cooperative_rate_limit=True)
        out=study.collect(client,jobs(study),tmp_output=cache.parent,max_requests=3,workers=1)
        if expected_wait is not None:assert waits==[expected_wait] and len(calls)==2 and out['request_scope_complete']
        else:assert waits==[] and len(calls)==1 and not out['request_scope_complete']


def test_mixed_http_failures_share_the_original_three_attempts_per_fetch(tmp_path):
    study=module();calls=[];waits=[];replies=deque([wire_reply(500),wire_reply(429,retry_after='1'),wire_reply(429,retry_after='1')])
    def transport(*args,**kwargs):calls.append(1);return replies.popleft()
    client=study.make_client('https://example.test/authorized','synthetic-private-token',tmp_path/'cache',
        limiter=lambda:None,transport=transport,sleep=waits.append,cooperative_rate_limit=True)
    out=study.collect(client,jobs(study),tmp_output=tmp_path,max_requests=3,workers=1)
    assert len(calls)==3 and waits==[1,30.] and out['rate_limit']['http_429_count']==2
    assert out['rate_limit']['stop_reason']=='fetch-attempt-budget-exhausted'
    assert not out['request_scope_complete']


def test_429_and_wait_plan_are_durable_before_the_backoff_begins(tmp_path):
    study=module();replies=deque([wire_reply(429,retry_after='1'),wire_reply(200)]);observed=[]
    def pause(seconds):
        rows=[json.loads(line) for line in (tmp_path/'http-attempt-history.jsonl').read_text().splitlines()]
        assert rows[-2]['kind']=='http-429-response' and rows[-1]['kind']=='backoff-started'
        assert rows[-1]['planned_wait_seconds']==30 and rows[-1]['run_429_count']==1
        assert client.rate_limit_status()['phase']=='backoff'
        observed.append(seconds)
    client=study.make_client('https://example.test/authorized','synthetic-private-token',tmp_path/'cache',
        limiter=lambda:None,transport=lambda *args,**kwargs:replies.popleft(),sleep=pause,cooperative_rate_limit=True)
    assert study.collect(client,jobs(study),tmp_output=tmp_path,max_requests=3,workers=1)['request_scope_complete']
    assert observed==[30.]


def test_network_error_after_429_does_not_keep_an_old_terminal_http_status(tmp_path):
    study=module();calls=[];waits=[]
    def transport(*args,**kwargs):
        calls.append(1)
        if len(calls)==1:return wire_reply(429,retry_after='1')
        raise OSError('synthetic connection failure')
    client=study.make_client('https://example.test/authorized','synthetic-private-token',tmp_path/'cache',
        limiter=lambda:None,transport=transport,sleep=waits.append,cooperative_rate_limit=True)
    out=study.collect(client,jobs(study),tmp_output=tmp_path,max_requests=3,workers=1)
    cached=json.loads(next((tmp_path/'cache').glob('*.json')).read_text())
    assert len(calls)==3 and waits==[30.,2]
    assert cached['status']=='network_error' and 'http_status' not in cached and cached['attempts']==3
    assert cached['http_attempt_log'][0]['http_status']==429
    assert 'http_status' not in out['failures'][0]


def test_cooperative_backoff_can_be_interrupted_without_another_http(tmp_path):
    study=module();calls=[]
    def pause(seconds):client.stop_event.set()
    def transport(*args,**kwargs):calls.append(1);return wire_reply(429,retry_after='1')
    client=study.make_client('https://example.test/authorized','synthetic-private-token',tmp_path/'cache',
        limiter=lambda:None,transport=transport,sleep=pause,cooperative_rate_limit=True)
    out=study.collect(client,jobs(study),tmp_output=tmp_path,max_requests=3,workers=1)
    ledger=[json.loads(line) for line in (tmp_path/'http-attempt-history.jsonl').read_text().splitlines()]
    assert len(calls)==1 and out['rate_limit']['stop_reason']=='backoff-interrupted'
    assert ledger[-1]['kind']=='backoff-interrupted' and not out['request_scope_complete']
