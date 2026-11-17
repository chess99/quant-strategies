"""只对精确无HTTP SSL失败人工恢复一次；合成传输，不读取卡或真实Y。"""

from collections import deque
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import pytest
from requests.exceptions import SSLError,Timeout


ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'studies/factor-research/resume_economic_transport.py'


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def module():return imported('single_transport_resume_test',PATH)


def fixture(m,tmp_path,*,exception=SSLError):
    helper=imported('manual_transport_clock_fixture',ROOT/'tests/test_economic_capacity_operator.py')
    clock=helper.Clock();requests=m.adapter.core.make_requests(['300661.SZ']);original=tmp_path/'original';source=tmp_path/'parent'
    core=m.adapter.core;core.base.annual.now=lambda:clock.utc().isoformat();codes=deque([429,200,429,200,429]);old={'mode':'synthetic-core'}
    def transport(*a,**k):return helper.Reply({n:v for n,v in k['json'].items() if n!='token'},codes.popleft())
    c=core.Client(helper.TOKEN,original/'cache',requests,transport=transport,clock=clock,sleep=clock.sleep,cooperative=True)
    core.base.ensure_scope(original/'scope.json',dict(binding=old,root_requests=6,new_unique_requests=5,
        max_transport_attempts_per_run=4897,repair_query_budget=0,full_financial_history_certified=False))
    core.collect(c,requests,original,max_requests=6,binding=old)
    evidence=m.op.source_evidence(original,requests,old,expected_complete=2,expected_transports=5)
    binding=dict(operator_policy=m.op.POLICY,operator_sha256=m.sha(ROOT/'studies/factor-research/operate_economic_research_range.py'),
        original_core_sha256=m.sha(ROOT/'studies/factor-research/collect_economic_research_range.py'),original_core_binding=old,
        source_evidence=evidence,operator_adaptation_sha256=m.op.backend(requests).operator_adaptation_sha256,
        operator_plan_sha256=m.sha(ROOT/'studies/factor-research/economic-capacity-operator-plan.json'))
    m.op.adopt(original,source,requests,old,binding,expected_complete=2,expected_transports=5);clock.sleep(100.)
    def fail(q):raise exception('synthetic no-response transport failure')
    next_client,_=helper.client(m.op,source,requests,[200,fail],clock)
    m.op.collect(next_client,requests,source,max_requests=6,binding=binding,resume=True)
    policy=dict(source_snapshot=dict(evidence_sha256=core.base.digest(evidence),complete_roots=2),
        operator_adaptation_sha256=binding['operator_adaptation_sha256'])
    files={p.relative_to(source).as_posix():m.sha(p) for p in source.rglob('*') if p.is_file()}
    inventory=tmp_path/'inventory.json';m.write(inventory,dict(files=files,inventory_sha256=core.base.digest(files),source_complete_roots=3))
    checkpoint=m.read(source/'checkpoint.json');key=next(k for k,n in checkpoint['nodes'].items() if n['state']=='failed')
    cached=m.read(source/'cache'/(key+'.json'))
    return dict(helper=helper,clock=clock,requests=requests,source=source,policy=policy,inventory=inventory,
        digest=core.base.digest(files),target=key,raw_sha=cached['source_response_sha256'])


def prepare(m,f,output):
    parent=m.load_parent(f['source'],f['inventory'],f['requests'],operator_plan=f['policy'],
        expected_inventory=f['digest'],expected_request_id=f['target'],expected_raw_sha=f['raw_sha'])
    binding=m.make_binding(parent);m.adopt(f['source'],output,f['inventory'],binding)
    return binding


def client(m,f,output,binding,codes,*,budget=4897,claims=None):
    f['clock'].sleep(100.)
    c,calls=f['helper'].client(m,output,f['requests'],codes,f['clock'],operation_budget=budget,
        recovery_binding=binding,claim_directory=claims or output.parent/'claims')
    return c,calls


def collect(m,f,c,output,binding):return m.collect(c,f['requests'],output,max_requests=len(f['requests']),binding=binding,resume=True)


def test_single_manual_ssl_recovery_preserves_old_success_and_parent_and_restores_normal_roots(tmp_path):
    m=module();f=fixture(m,tmp_path);before={p:p.read_bytes() for p in f['source'].rglob('*') if p.is_file()}
    output=tmp_path/'manual';binding=prepare(m,f,output);c,calls=client(m,f,output,binding,[200,429,200,200])
    result=collect(m,f,c,output,binding)
    assert result['root_requests_complete']==6 and calls==[f['requests'][3],f['requests'][4],f['requests'][4],f['requests'][5]]
    assert f['clock'].waits.count(30.)>=1 and m.read(output/'manual-transport-claim.json')['maximum_new_target_transports']==1
    source=m.adapter.load_range_snapshot(output,f['requests'],expected_scope_binding=binding,operator_mode=True,operator_plan=f['policy'])
    assert source['coverage']['complete_roots']==6 and source['fingerprints']['operator']['manual_recovery']['new_target_transports']==1
    assert {p:p.read_bytes() for p in before}==before
    old=m.read(f['source']/'checkpoint.json')['nodes']
    assert all(m.sha(output/'cache'/(k+'.json'))==n['response_sha256'] for k,n in old.items() if n['state']=='complete')


@pytest.mark.parametrize('kind',['429','ssl'])
def test_target_new_429_or_ssl_stops_after_one_transport_and_cannot_be_retried(tmp_path,kind):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'manual';binding=prepare(m,f,output)
    def fail(q):raise SSLError('synthetic second SSL failure')
    c,calls=client(m,f,output,binding,[429 if kind=='429' else fail]);result=collect(m,f,c,output,binding)
    assert len(calls)==1 and result['root_requests_complete']==3
    m.audit_terminal(output,f['requests'],binding,operator_plan=f['policy'])
    next_client,next_calls=client(m,f,output,binding,[])
    with pytest.raises(ValueError):collect(m,f,next_client,output,binding)
    assert not next_calls


def test_unknown_failure_after_successful_target_still_stops_independent_dispatch(tmp_path):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'manual';binding=prepare(m,f,output)
    c,calls=client(m,f,output,binding,[200,403]);result=collect(m,f,c,output,binding)
    assert calls==f['requests'][3:5] and result['root_requests_complete']==4
    m.audit_terminal(output,f['requests'],binding,operator_plan=f['policy'])


def test_operation_budget_queues_next_root_without_faking_input_failure(tmp_path):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'manual';binding=prepare(m,f,output)
    c,calls=client(m,f,output,binding,[200],budget=1);result=collect(m,f,c,output,binding)
    assert len(calls)==1 and result['status']=='stopped-on-operation-budget' and result['failures']==[]
    source=m.adapter.load_range_snapshot(output,f['requests'],expected_scope_binding=binding,operator_mode=True,operator_plan=f['policy'])
    assert source['coverage']['complete_roots']==4 and source['coverage']['unattempted_roots']==2


def test_only_no_response_ssl_with_exact_source_request_and_hash_can_be_adopted(tmp_path):
    m=module();f=fixture(m,tmp_path,exception=Timeout)
    with pytest.raises(ValueError,match='SSL'):
        prepare(m,f,tmp_path/'manual')


@pytest.mark.parametrize('change',['inventory','request','raw-sha','lease'])
def test_parent_acceptance_rejects_inventory_identity_and_active_source_changes(tmp_path,change):
    m=module();f=fixture(m,tmp_path);kwargs=dict(operator_plan=f['policy'],expected_inventory=f['digest'],
        expected_request_id=f['target'],expected_raw_sha=f['raw_sha'])
    if change=='inventory':(f['source']/'receipt.json').write_bytes((f['source']/'receipt.json').read_bytes()+b' ')
    elif change=='request':kwargs['expected_request_id']='0'*64
    elif change=='raw-sha':kwargs['expected_raw_sha']='0'*64
    else:
        lease=tmp_path/'lease';lease.write_text('active');kwargs['operator_lease']=lease
    with pytest.raises(ValueError):m.load_parent(f['source'],f['inventory'],f['requests'],**kwargs)


def test_same_failed_raw_cannot_spend_a_second_claim_in_another_output(tmp_path):
    m=module();f=fixture(m,tmp_path);one=tmp_path/'one';two=tmp_path/'two';binding=prepare(m,f,one);prepare(m,f,two)
    claims=tmp_path/'claims';first,_=client(m,f,one,binding,[200],budget=1,claims=claims);collect(m,f,first,one,binding)
    second,calls=client(m,f,two,binding,[],claims=claims)
    with pytest.raises(ValueError):collect(m,f,second,two,binding)
    assert calls==[]


def test_durable_success_recovery_does_not_send_the_target_again(tmp_path):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'manual';binding=prepare(m,f,output)
    first,calls=client(m,f,output,binding,[200]);first.allow_failed_resume=True
    q=next(q for q in f['requests'] if m.core.base.request_id(q)==f['target']);first.fetch(q['api_name'],q['params'],q['fields'])
    assert len(calls)==1
    migration=m.read(output/'manual-transport-migration.json');cache='cache/'+f['target']+'.json'
    shutil.copyfile(output/migration['archive_map'][cache],output/cache)
    resumed,more=client(m,f,output,binding,[200,200]);result=collect(m,f,resumed,output,binding)
    assert result['root_requests_complete']==6 and more==f['requests'][4:]
    assert m.audit_terminal(output,f['requests'],binding,operator_plan=f['policy'])['manual_recovery']['new_target_transports']==1


def test_in_place_adoption_keeps_immutable_parent_and_all_its_files_verifiable(tmp_path):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'existing';shutil.copytree(f['source'],output)
    binding=prepare(m,f,output)
    assert m.read(output/'scope.json')['binding']==binding
    assert m.verify_parent_archive(output,binding)['file_count']==len(m.read(f['inventory'])['files'])


@pytest.mark.parametrize('change',['old-success','extra-target','ledger-prefix','claim'])
def test_terminal_audit_rejects_success_rewrite_extra_target_transport_and_changed_claim(tmp_path,change):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'manual';binding=prepare(m,f,output)
    c,_=client(m,f,output,binding,[200,200,200]);collect(m,f,c,output,binding)
    if change=='old-success':
        path=output/'cache'/(m.core.base.request_id(f['requests'][0])+'.json');path.write_bytes(path.read_bytes()+b' ')
    elif change=='claim':
        path=output/'manual-transport-claim.json';x=m.read(path);x['maximum_new_target_transports']=2;m.write(path,x)
    else:
        path=output/'http-attempt-history.jsonl'
        if change=='ledger-prefix':path.write_text(' '+path.read_text())
        else:
            events=[json.loads(line) for line in path.read_text().splitlines()]
            event=next(e for e in reversed(events) if e['kind']=='transport-response' and e['request_id']==f['target'])
            with path.open('a') as handle:handle.write(json.dumps(event)+'\n')
    with pytest.raises(ValueError):m.audit_terminal(output,f['requests'],binding,operator_plan=f['policy'])


def test_unclaimed_new_target_cache_does_not_start_other_roots(tmp_path):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'manual';binding=prepare(m,f,output)
    rogue,_=f['helper'].client(m.op,output,f['requests'],[200],f['clock']);rogue.allow_failed_resume=True
    q=f['requests'][3];rogue.fetch(q['api_name'],q['params'],q['fields'])
    c,calls=client(m,f,output,binding,[])
    with pytest.raises(ValueError,match='unclaimed'):collect(m,f,c,output,binding)
    assert not calls


def test_transport_keeps_tls_and_completion_gap(tmp_path):
    m=module();f=fixture(m,tmp_path);output=tmp_path/'manual';binding=prepare(m,f,output);clock=f['clock'];clock.sleep(100.)
    calls=[]
    def transport(*a,**k):
        assert k['verify'] is True and k['allow_redirects'] is False
        q={n:v for n,v in k['json'].items() if n!='token'};calls.append((clock.value,q));return f['helper'].Reply(q)
    m.core.base.annual.now=lambda:clock.utc().isoformat()
    c=m.Client('synthetic-private-tls-token',output/'cache',f['requests'],recovery_binding=binding,claim_directory=tmp_path/'claims',
        transport=transport,clock=clock,sleep=clock.sleep,utcnow=clock.utc)
    collect(m,f,c,output,binding)
    assert len(calls)==3 and all(b[0]-a[0]>=8 for a,b in zip(calls,calls[1:]))


def test_default_is_offline_and_does_not_read_credential_or_source(monkeypatch,capsys):
    m=module();monkeypatch.setattr(sys,'argv',[str(PATH)])
    monkeypatch.setattr(m,'load_parent',lambda *a,**k:pytest.fail('default must remain offline'))
    monkeypatch.setattr(m.getpass,'getpass',lambda *a:pytest.fail('default must not read credentials'))
    m.main();x=json.loads(capsys.readouterr().out)
    assert x['network_performed'] is False and x['policy']['maximum_new_target_transports']==1


def test_binding_pins_the_parent_acceptance_adapter_source(tmp_path,monkeypatch):
    m=module();f=fixture(m,tmp_path);binding=prepare(m,f,tmp_path/'manual')
    actual=m.sha
    monkeypatch.setattr(m,'sha',lambda path:'0'*64 if Path(path).name=='build_economic_range_panel.py' else actual(path))
    with pytest.raises(ValueError,match='binding'):m.validate_binding(binding)
