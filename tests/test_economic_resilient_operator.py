"""通用有界运营协议：仅合成传输，历史身份、交替故障及跨run预算。"""

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import timedelta

import pytest
from requests.exceptions import ConnectTimeout,ReadTimeout,SSLError,Timeout


ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'studies/factor-research/operate_economic_resilient.py'


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def module():return imported('resilient_operator_test',PATH)


def git(repo,*args):
    return subprocess.check_output(['git','-c','core.hooksPath=/dev/null',*args],cwd=repo,text=True).strip()


def repository(m,tmp_path):
    repo=tmp_path/'execution-repo';repo.mkdir();git(repo,'init','-q')
    for name in m.RUNTIME_FILES:
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    git(repo,'add','.');git(repo,'-c','user.name=Synthetic','-c','user.email=synthetic@example.invalid','commit','-qm','fixture execution')
    return repo


def fixture(m,tmp_path):
    oldtests=imported('resilient_manual_parent_fixture',ROOT/'tests/test_economic_transport_resume.py')
    base=tmp_path/'base';base.mkdir();old=m.manual;f=oldtests.fixture(old,base)
    source=tmp_path/'parent';binding=oldtests.prepare(old,f,source)
    def fail(q):raise ReadTimeout('synthetic parent no-HTTP read timeout')
    c,_=oldtests.client(old,f,source,binding,[200,fail]);oldtests.collect(old,f,c,source,binding)
    files=m.file_inventory(source);inventory=tmp_path/'inventory.json'
    m.write(inventory,dict(files=files,inventory_sha256=m.digest(files),source_complete_roots=4))
    f.update(source=source,inventory=inventory,inventory_digest=m.digest(files),repo=repository(m,tmp_path))
    return f


def prepare(m,f,output):
    parent=m.load_parent(f['source'],f['inventory'],f['requests'],operator_plan=f['policy'],
        expected_inventory=f['inventory_digest'],repository=f['repo'])
    binding=m.protocol_binding(parent,f['requests']);m.adopt(f['source'],output,f['inventory'],binding)
    return binding


def client(m,f,output,binding,codes,*,budget=4897):
    f['clock'].sleep(100.)
    return f['helper'].client(m,output,f['requests'],codes,f['clock'],operation_budget=budget,
        protocol_binding=binding,execution_version=m.execution_version(f['repo']),execution_repository=f['repo'],historical_operator_plan=f['policy'])


def collect(m,f,c,output,binding):return m.collect(c,f['requests'],output,max_requests=len(f['requests']),binding=binding,resume=True)


def source(m,f,output,binding):
    reader=imported('resilient_input_adapter_test',ROOT/'studies/factor-research/build_economic_operating_panel.py')
    return reader.load_range_snapshot(output,f['requests'],expected_scope_binding=binding,operator_mode=True,
        operator_plan=f['policy'],execution_repository=f['repo'])


def fail(kind):
    def reply(q):raise kind('synthetic no-response failure')
    return reply


def test_manual_parent_inherits_timeout_and_preserves_manual_once_and_all_successes(tmp_path):
    m=module();f=fixture(m,tmp_path);before=m.file_inventory(f['source']);output=tmp_path/'resilient';binding=prepare(m,f,output)
    c,calls=client(m,f,output,binding,[200,200]);assert c.failure_counts(f['requests'][4])['transport']==1
    result=collect(m,f,c,output,binding);assert result['root_requests_complete']==6 and calls==f['requests'][4:]
    read=source(m,f,output,binding);assert read['coverage']['complete_roots']==6
    assert m.file_inventory(f['source'])==before
    assert m.read(output/'manual-transport-claim.json')['maximum_new_target_transports']==1
    old=m.read(f['source']/'checkpoint.json')['nodes']
    assert all(m.sha(output/'cache'/(k+'.json'))==n['response_sha256'] for k,n in old.items() if n['state']=='complete')


@pytest.mark.parametrize('kind',[ReadTimeout,ConnectTimeout,SSLError])
def test_three_no_http_types_have_one_shared_cross_run_counter(tmp_path,kind):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'resilient';binding=prepare(m,f,output)
    first,calls=client(m,f,output,binding,[fail(kind)],budget=1);r=collect(m,f,first,output,binding)
    assert len(calls)==1 and r['status']=='stopped-on-operation-budget'
    assert first.failure_counts(f['requests'][4])['transport']==2
    source(m,f,output,binding)
    second,more=client(m,f,output,binding,[fail(SSLError)]);r=collect(m,f,second,output,binding)
    assert len(more)==1 and r['status']=='stopped-on-access-or-input-failure'
    assert second.failure_counts(f['requests'][4])['transport']==3
    third,none=client(m,f,output,binding,[])
    with pytest.raises(ValueError,match='exhausted'):collect(m,f,third,output,binding)
    assert none==[]


def test_capacity_and_transport_alternation_do_not_reset_each_other(tmp_path):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'resilient';binding=prepare(m,f,output)
    c,calls=client(m,f,output,binding,[429,fail(ReadTimeout),429,fail(ConnectTimeout)])
    r=collect(m,f,c,output,binding);counts=c.failure_counts(f['requests'][4])
    assert len(calls)==4 and counts['transport']==3 and counts['capacity']==2
    assert r['root_requests_complete']==4
    source(m,f,output,binding)


def test_capacity_anchor_and_both_counts_survive_a_budget_pause(tmp_path):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'resilient';binding=prepare(m,f,output)
    first,_=client(m,f,output,binding,[429,fail(ReadTimeout)],budget=2);collect(m,f,first,output,binding)
    second,calls=client(m,f,output,binding,[429,429]);count,event=second.capacity_tail(f['requests'][4])
    assert count==1 and m.read(output/event['source_response_path'])['http_status']==429
    r=collect(m,f,second,output,binding)
    assert len(calls)==2 and second.failure_counts(f['requests'][4])['capacity']==3
    assert second.failure_counts(f['requests'][4])['transport']==2 and r['root_requests_complete']==4


def test_third_capacity_failure_wins_over_simultaneous_operation_budget(tmp_path):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'resilient';binding=prepare(m,f,output)
    c,calls=client(m,f,output,binding,[429,429,429],budget=3);r=collect(m,f,c,output,binding)
    assert len(calls)==3 and r['status']=='stopped-on-access-or-input-failure'
    node=m.read(output/'checkpoint.json')['nodes'][m.core.base.request_id(f['requests'][4])]
    assert node['state']=='failed' and c.failure_counts(f['requests'][4])['capacity']==3
    source(m,f,output,binding)


@pytest.mark.parametrize('case',['permission','quota','partial','unknown-http','unknown-transport','http-read-timeout'])
def test_unknown_http_partial_and_nonqualified_transport_stop_on_first_new_attempt(tmp_path,case):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'resilient';binding=prepare(m,f,output)
    helper=f['helper']
    def reply(q):
        if case=='unknown-transport':raise Timeout('generic Timeout is not admitted')
        if case=='http-read-timeout':
            value=helper.Reply(q)
            def body(**kwargs):raise ReadTimeout('after HTTP headers')
            value.iter_content=body;return value
        return helper.Reply(q,403 if case=='permission' else 429 if case in {'quota','partial'} else 500,
            message='账户余额不足' if case=='quota' else 'upstream scheduling capacity temporarily unavailable',partial=case=='partial')
    c,calls=client(m,f,output,binding,[reply]);r=collect(m,f,c,output,binding)
    assert len(calls)==1 and r['root_requests_complete']==4
    retry,none=client(m,f,output,binding,[])
    with pytest.raises(ValueError):collect(m,f,retry,output,binding)
    assert none==[]


def test_timeout_is_10_90_tls_is_verified_and_completion_gap_is_eight(tmp_path):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'resilient';binding=prepare(m,f,output);clock=f['clock'];clock.sleep(100.)
    calls=[]
    def transport(*a,**k):
        assert k['timeout']==(10,90) and k['verify'] is True and k['allow_redirects'] is False
        q={n:v for n,v in k['json'].items() if n!='token'};calls.append((clock.value,q));return f['helper'].Reply(q)
    m.core.base.annual.now=lambda:clock.utc().isoformat()
    c=m.Client('synthetic-private-resilient-token',output/'cache',f['requests'],protocol_binding=binding,
        execution_version=m.execution_version(f['repo']),execution_repository=f['repo'],historical_operator_plan=f['policy'],
        transport=transport,clock=clock,sleep=clock.sleep,utcnow=clock.utc)
    collect(m,f,c,output,binding);assert len(calls)==2 and calls[1][0]-calls[0][0]>=8


def test_historical_execution_uses_recorded_git_sources_and_current_dirty_bytes_are_rejected(tmp_path):
    m=module();f=fixture(m,tmp_path);version=m.execution_version(f['repo'])
    path=f['repo']/m.ENTRY;path.write_text(path.read_text()+'\n# modified current working tree\n')
    m.verify_execution_version(version,repository=f['repo'])
    with pytest.raises(ValueError,match='dirty'):m.execution_version(f['repo'])


def test_historical_dependency_manifest_survives_new_current_dependency(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path);old=m.execution_version(f['repo'])
    name='src/quant_research/new_dependency.py';(f['repo']/name).write_text('# uncommitted current dependency\n')
    monkeypatch.setattr(m,'RUNTIME_FILES',m.RUNTIME_FILES+(name,))
    m.verify_execution_version(old,repository=f['repo'])
    with pytest.raises(ValueError,match='dirty'):m.execution_version(f['repo'])


def test_current_client_requires_complete_actual_dependency_manifest(tmp_path):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'resilient';binding=prepare(m,f,output)
    version=m.execution_version(f['repo']);version['sources'].pop('src/quant_research/paths.py')
    m.verify_execution_version(version,repository=f['repo'])
    with pytest.raises(ValueError,match='incomplete current'):
        m.Client('synthetic-private-incomplete-version',output/'cache',f['requests'],protocol_binding=binding,
            execution_version=version,execution_repository=f['repo'])


def test_unknown_failure_cannot_bypass_guard_after_cache_loss_or_direct_fetch(tmp_path):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'resilient';binding=prepare(m,f,output)
    c,_=client(m,f,output,binding,[403]);collect(m,f,c,output,binding)
    q=f['requests'][4];(output/'cache'/(m.core.base.request_id(q)+'.json')).unlink()
    retry,calls=client(m,f,output,binding,[])
    with pytest.raises(ValueError,match='unknown'):collect(m,f,retry,output,binding)
    with pytest.raises(ValueError,match='unknown'):retry.fetch(q['api_name'],q['params'],q['fields'])
    next_q=f['requests'][5]
    with pytest.raises(ValueError,match='unknown'):retry.fetch(next_q['api_name'],next_q['params'],next_q['fields'])
    assert not calls


def test_unknown_ledger_failure_cannot_be_laundered_by_a_later_retry():
    m=module();q=m.core.make_requests(['300661.SZ'])[0]
    def transport(*a,**k):raise Timeout('synthetic unknown transport')
    raw=m.core.base.annual.AnnualProbeClient('synthetic-private-unknown-token',transport=transport,
        request_validator=m.core.request_validator([q])).fetch(q)
    event=dict(request_id=m.core.base.request_id(q));states={}
    assert m.apply_event(states,event,raw,enforce=True)=='unknown'
    with pytest.raises(ValueError,match='unknown'):m.apply_event(states,event,dict(raw,exception_type='ReadTimeout'),enforce=True)


def test_current_run_transport_backoff_uses_monotonic_when_utc_jumps_forward(tmp_path):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'resilient';binding=prepare(m,f,output)
    c,calls=client(m,f,output,binding,[fail(ReadTimeout),200,200]);c.utcnow=lambda:f['clock'].utc()+timedelta(hours=1)
    before=len(f['clock'].waits);collect(m,f,c,output,binding)
    assert len(calls)==3 and 60. in f['clock'].waits[before:]


def test_historical_view_rejects_escaping_checkpoint_before_read(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'resilient';binding=prepare(m,f,output)
    migration=m.read(output/'resilient-migration.json');outside=tmp_path/'outside.json';outside.write_text('{}')
    migration['archive_map']['checkpoint.json']='../outside.json';m.write(output/'resilient-migration.json',migration)
    original=m.read;opened=[]
    def reader(path):
        if Path(path).resolve()==outside.resolve():opened.append(True)
        return original(path)
    monkeypatch.setattr(m,'read',reader)
    with pytest.raises(ValueError):m.parent_proof(output,f['requests'],binding,operator_plan=f['policy'],repository=f['repo'])
    assert not opened


def test_future_resilient_parent_is_adopted_without_reclassifying_history_as_current_execution(tmp_path):
    m=module();f=fixture(m,tmp_path);one=tmp_path/'first';binding=prepare(m,f,one)
    c,_=client(m,f,one,binding,[200],budget=1);collect(m,f,c,one,binding)
    inventory=tmp_path/'resilient-inventory.json';files=m.file_inventory(one);m.write(inventory,dict(files=files,inventory_sha256=m.digest(files),source_complete_roots=5))
    parent=m.load_parent(one,inventory,f['requests'],operator_plan=f['policy'],expected_inventory=m.digest(files),repository=f['repo'])
    two=tmp_path/'second';next_binding=m.protocol_binding(parent,f['requests']);m.adopt(one,two,inventory,next_binding)
    next_client,calls=client(m,f,two,next_binding,[200]);r=collect(m,f,next_client,two,next_binding)
    assert calls==[f['requests'][5]] and r['root_requests_complete']==6
    source(m,f,two,next_binding)


@pytest.mark.parametrize('change',['old-success','old-raw','execution-version','ledger'])
def test_source_audit_rejects_rewritten_success_raw_execution_identity_and_extra_transport(tmp_path,change):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'resilient';binding=prepare(m,f,output)
    c,_=client(m,f,output,binding,[200,200]);collect(m,f,c,output,binding)
    if change=='old-success':
        p=output/'cache'/(m.core.base.request_id(f['requests'][0])+'.json');p.write_bytes(p.read_bytes()+b' ')
    elif change=='old-raw':
        p=next((output/'attempts').rglob('*.json'));p.write_bytes(p.read_bytes()+b' ')
    elif change=='execution-version':
        p=output/'resilient-executions.jsonl';events=[json.loads(line) for line in p.read_text().splitlines()]
        events[0]['execution_version']['sources'][m.ENTRY]='0'*64;p.write_text(''.join(json.dumps(e)+'\n' for e in events))
    else:
        p=output/'http-attempt-history.jsonl';events=[json.loads(line) for line in p.read_text().splitlines()]
        event=next(e for e in reversed(events) if e['kind']=='transport-response')
        with p.open('a') as handle:handle.write(json.dumps(event)+'\n')
    with pytest.raises(ValueError):source(m,f,output,binding)


def test_default_entry_stays_offline(monkeypatch,capsys):
    m=module();monkeypatch.setattr(sys,'argv',[str(PATH)]);monkeypatch.setattr(m,'load_parent',lambda *a,**k:pytest.fail('offline default'))
    m.main();x=json.loads(capsys.readouterr().out);assert x['network_performed'] is False and x['policy']['max_transport_attempts_per_run']==4897
