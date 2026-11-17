"""固定有界运营协议：两类失败独立累计、跨run继承，不修改查询或数据评估。

原op/manual源按冻结历史view验收。协议身份与每次run的Git执行版本分开；
正常显式续跑沿原ledger继续，成功页不重发，不自动开启新run。
"""

import argparse
from contextlib import contextmanager
from datetime import datetime,timedelta,timezone
import getpass
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import uuid


ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
from quant_research.paths import data_path


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


frozen=imported('resilient_frozen_range_reader',HERE/'build_economic_range_panel.py')
manual=imported('resilient_frozen_manual_reader',HERE/'resume_economic_transport.py')
op=frozen.operator;core=op.core
sha=frozen.full.old.file_hash;digest=core.base.digest;read=frozen.full.read_json;write=core.base.annual.write_private
ENTRY='studies/factor-research/operate_economic_resilient.py'
ADAPTER='studies/factor-research/build_economic_operating_panel.py'
RUNTIME_FILES=tuple(sorted(set(frozen.SOURCE_FILES)|{ENTRY,ADAPTER,'studies/factor-research/collect_economic_inputs.py','src/quant_research/paths.py'}))
POLICY=dict(id='economic-resilient-v1',no_http_exceptions=['ConnectTimeout','ReadTimeout','SSLError'],
    maximum_transport_failures=3,maximum_capacity_failures=3,counters='independent-cumulative-until-success-or-empty',
    backoff_seconds=[30,60],minimum_completion_gap_seconds=8,max_transport_attempts_per_run=4897,
    timeout_seconds=[10,90],tls_verify=True,allow_redirects=False,automatic_new_run=False,
    financial_queries_changed=False,repair_query_budget=0)
FAILURE_GRAPH=core.backend([])


def require(value,message):
    if not value:raise ValueError(message)


def file_inventory(directory):return {p.relative_to(directory).as_posix():sha(p) for p in sorted(Path(directory).rglob('*')) if p.is_file()}


def execution_version(repository=ROOT):
    repository=Path(repository)
    try:revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repository,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError) as error:raise ValueError('committed execution revision required') from error
    result=dict(schema_version=1,revision=revision,policy_id=POLICY['id'],sources={p:sha(repository/p) for p in RUNTIME_FILES})
    try:verify_execution_version(result,repository=repository)
    except ValueError as error:raise ValueError('dirty execution sources cannot start a run') from error
    return result


def verify_execution_version(version,*,repository=ROOT):
    required={ENTRY,ADAPTER,'studies/factor-research/operate_economic_research_range.py',
        'studies/factor-research/collect_economic_research_range.py','studies/factor-research/resume_economic_transport.py'}
    paths=set(version['sources'])
    require(version.get('schema_version')==1 and version['policy_id']==POLICY['id'] and required<=paths
        and all(not Path(p).is_absolute() and '..' not in Path(p).parts and p.startswith(('studies/factor-research/','src/quant_research/')) for p in paths)
        and re.fullmatch('[0-9a-f]{40}|[0-9a-f]{64}',version['revision']) is not None,'recorded execution identity malformed')
    import hashlib
    for path,expected in version['sources'].items():
        try:raw=subprocess.check_output(['git','show',version['revision']+':'+path],cwd=repository,stderr=subprocess.DEVNULL)
        except (OSError,subprocess.CalledProcessError) as error:raise ValueError('recorded execution Git source unavailable') from error
        require(hashlib.sha256(raw).hexdigest()==expected,'recorded execution Git source SHA mismatch')


def classify(raw):
    mapped=core.mapped_status(raw)
    if mapped in {'success','empty'}:return 'success'
    if mapped==core.CAP_CACHE:return 'cap'
    if core.base.annual.no_response_transport_failure(raw) and raw.get('exception_type') in POLICY['no_http_exceptions']:return 'transport'
    groups=raw.get('body_metadata',{});shapes=raw.get('metadata_container_types',{})
    unsafe=any(values.get(flag) not in (None,False) for values in groups.values() if isinstance(values,dict)
        for flag in ('partial','pending','backfill_pending','has_more'))
    malformed=any(shapes.get(k,'dict') not in {'dict','NoneType'} for k in ('data','meta'))
    if raw.get('http_status')==429 and not unsafe and not malformed:
        evidence=core.base.DefaultPageClient.failure_evidence(SimpleNamespace(graph=FAILURE_GRAPH),raw)
        if evidence.get('failure_class')=='upstream-scheduling-capacity':return 'capacity'
    return 'unknown'


def raw_event(output,event):
    path=frozen.full.inside(output,event['source_response_path']);require(sha(path)==event['source_response_sha256'],'ledger raw SHA mismatch')
    raw=read(path);require(raw['request_id']==event['request_id'] and raw['status']==event['observed_status'],'ledger/raw identity mismatch')
    if event['kind']=='transport-response':require(('http_status' in raw)==('http_status' in event) and raw.get('http_status')==event.get('http_status'),'ledger/raw HTTP presence mismatch')
    return raw


def new_state():return dict(transport=0,capacity=0,last_transport=None,last_capacity=None,terminal=None,last_event=None,last_class=None)


def apply_event(states,event,raw,*,enforce=False):
    key=event['request_id'];state=states.setdefault(key,new_state());kind=classify(raw)
    if enforce:
        require(state['terminal'] is None,'a qualified successful/cap request was transmitted again')
        require(state['last_class']!='unknown','an unknown failure was transmitted again')
        require(state['transport']<3 and state['capacity']<3,'an exhausted failure circuit was transmitted again')
    if kind=='success':state.update(transport=0,capacity=0,last_transport=None,last_capacity=None,terminal='success')
    elif kind=='cap':state['terminal']='cap'
    elif kind in {'transport','capacity'}:
        state[kind]+=1;state['last_'+kind]=event
        if enforce:require(state[kind]<=3,'failure class exceeded three attempts')
    state.update(last_event=event,last_class=kind)
    return kind


def ledger_states(output):
    states={};events=[];path=Path(output)/'http-attempt-history.jsonl'
    if path.is_file():
        for line in path.read_text().splitlines():
            event=core.base.annual.strict_json(line);events.append(event)
            if event['kind'] in {'transport-response','seed-reuse'}:apply_event(states,event,raw_event(output,event))
    return states,events


def assert_resume_allowed(output,requests,states):
    output=Path(output);checkpoint=read(output/'checkpoint.json');expected={core.base.request_id(q):q for q in requests}
    require(checkpoint['roots']==list(expected) and set(checkpoint['nodes'])==set(expected),'resilient root registry changed')
    for key,node in checkpoint['nodes'].items():
        require(node['public']==expected[key] and node.get('parent') is None and not node.get('children'),'resilient query graph changed')
        path=output/'cache'/(key+'.json')
        if node['state'] in {'complete','unresolved'}:
            require(path.is_file() and sha(path)==node.get('response_sha256'),'successful/cap cache integrity changed; never refetch it')
        state=states.get(key,new_state())
        if node['state'] in {'failed','queued','in-flight'} and state['last_event'] is not None and state['terminal'] is None:
            require(state['last_class'] in {'transport','capacity'},'unknown/access/partial failure cannot be resumed')
            require(state['transport']<3 and state['capacity']<3,'request failure budget exhausted')


def load_snapshot(source,requests,*,operator_plan,repository=ROOT,operator_lease=None):
    binding=read(Path(source)/'scope.json')['binding']
    if binding.get('kind')==POLICY['id']:
        reader=imported('resilient_current_input_reader',HERE/'build_economic_operating_panel.py')
        return reader.load_range_snapshot(source,requests,expected_scope_binding=binding,operator_mode=True,
            operator_plan=operator_plan,operator_lease=operator_lease,execution_repository=repository)
    return frozen.load_range_snapshot(source,requests,expected_scope_binding=binding,operator_mode=True,
        operator_plan=operator_plan,operator_lease=operator_lease)


def checked_inventory(path,expected):
    value=read(path);require(value['inventory_sha256']==expected==digest(value['files']),'source inventory digest mismatch');return value


def load_parent(source,inventory_path,requests,*,operator_plan,expected_inventory,repository=ROOT,operator_lease=None):
    source=Path(source);inventory=checked_inventory(inventory_path,expected_inventory)
    require(file_inventory(source)==inventory['files'],'source inventory/file SHA mismatch')
    result=load_snapshot(source,requests,operator_plan=operator_plan,repository=repository,operator_lease=operator_lease)
    states,_=ledger_states(source);assert_resume_allowed(source,requests,states)
    require(result['coverage']['complete_roots']==inventory['source_complete_roots'],'source complete count mismatch')
    require(file_inventory(source)==inventory['files'],'source changed during acceptance')
    return dict(binding=read(source/'scope.json')['binding'],fingerprints=result['fingerprints'],complete_roots=inventory['source_complete_roots'],
        inventory_sha256=expected_inventory,inventory_file_sha256=sha(inventory_path),file_count=len(inventory['files']))


def protocol_binding(parent,requests):return dict(kind=POLICY['id'],policy=POLICY,requests_sha256=digest(requests),adoption_parent=parent)


def validate_protocol(binding,requests):
    require(binding['kind']==POLICY['id'] and binding['policy']==POLICY and binding['requests_sha256']==digest(requests),
        'resilient protocol/query binding changed')
    require(binding['adoption_parent']['binding']==binding['adoption_parent']['fingerprints']['scope_binding'],'parent binding/fingerprint mismatch')


def archive_names(files,nodes):
    changing={'cache/'+key+'.json' for key,n in nodes.items() if n['state'] not in {'complete','unresolved'}}
    return {name for name in files if '/' not in name or name in changing}


def adopt(source,output,inventory_path,binding):
    source,output=Path(source),Path(output);parent=binding['adoption_parent'];inventory=checked_inventory(inventory_path,parent['inventory_sha256'])
    require(sha(inventory_path)==parent['inventory_file_sha256'] and file_inventory(source)==inventory['files'],'adoption source changed')
    require(not output.resolve().is_relative_to(source.resolve()) and not source.resolve().is_relative_to(output.resolve()),'resilient output overlaps parent')
    if output.exists():require(file_inventory(output)==inventory['files'],'existing output differs from frozen parent')
    else:shutil.copytree(source,output)
    nodes=read(source/'checkpoint.json')['nodes'];root='history/resilient-source-parent/'+parent['inventory_sha256']
    mapping={name:root+'/'+name for name in sorted(archive_names(inventory['files'],nodes))}
    for name,relative in mapping.items():
        path=output/relative;path.parent.mkdir(parents=True,exist_ok=True);require(not path.exists(),'resilient parent archive already exists');shutil.copyfile(output/name,path)
    shutil.copyfile(inventory_path,output/root/'inventory.json')
    write(output/'resilient-migration.json',dict(binding=binding,archive_root=root,archive_map=mapping,inventory_path=root+'/inventory.json',
        original_source_modified=False,financial_queries_changed=False))
    scope=read(output/'scope.json');scope.update(binding=binding,resilient_policy=POLICY);write(output/'scope.json',scope)
    checkpoint=read(output/'checkpoint.json');checkpoint['binding']=binding;write(output/'checkpoint.json',checkpoint)
    for name in ('receipt.json','controller.json','progress.json'):write(output/name,dict(status='resilient-ready',binding=binding,active_workers=0))
    require(file_inventory(source)==inventory['files'],'parent changed during adoption')


@contextmanager
def parent_view(output,binding):
    output=Path(output);parent=binding['adoption_parent'];migration=read(output/'resilient-migration.json')
    root='history/resilient-source-parent/'+parent['inventory_sha256'];require(migration['binding']==binding and migration['archive_root']==root
        and migration['inventory_path']==root+'/inventory.json' and migration['original_source_modified'] is False
        and migration['financial_queries_changed'] is False,'resilient migration changed')
    inventory_path=frozen.full.inside(output,migration['inventory_path']);require(sha(inventory_path)==parent['inventory_file_sha256'],'historical inventory bytes changed')
    inventory=checked_inventory(inventory_path,parent['inventory_sha256']);files=inventory['files']
    checkpoint=read(frozen.full.inside(output,migration['archive_map']['checkpoint.json']));expected=archive_names(files,checkpoint['nodes'])
    require(migration['archive_map']=={name:root+'/'+name for name in sorted(expected)},'historical archive map changed')
    require(len(files)==parent['file_count'],'historical source file count changed')
    selected={name:frozen.full.inside(output,migration['archive_map'].get(name,name)) for name in files}
    require(all(sha(selected[name])==h for name,h in files.items()),'historical source artifact SHA changed')
    with tempfile.TemporaryDirectory(prefix='economic-source-view-',dir='/private/tmp') as temporary:
        view=Path(temporary)
        for name,path in selected.items():
            target=frozen.full.inside(view,name);target.parent.mkdir(parents=True,exist_ok=True)
            try:os.link(path,target)
            except OSError:shutil.copyfile(path,target)
        # Never chmod a hardlink. Only pure frozen readers see this private view.
        yield view,migration,inventory,checkpoint
        require(all(sha(selected[name])==h for name,h in files.items()),'historical source changed during read-only validation')


def parent_proof(output,requests,binding,*,operator_plan,repository=ROOT):
    validate_protocol(binding,requests)
    with parent_view(output,binding) as (view,migration,inventory,checkpoint):
        previous=load_snapshot(view,requests,operator_plan=operator_plan,repository=repository)
        require(previous['fingerprints']==binding['adoption_parent']['fingerprints'],'frozen historical source fingerprint changed')
        require(previous['coverage']['complete_roots']==binding['adoption_parent']['complete_roots'],'frozen historical success count changed')
        states,_=ledger_states(view);assert_resume_allowed(view,requests,states)
        prefix=(view/'http-attempt-history.jsonl').read_bytes();history=(view/'resilient-executions.jsonl').read_bytes() if (view/'resilient-executions.jsonl').is_file() else b''
    return dict(migration=migration,checkpoint=checkpoint,ledger_prefix=prefix,execution_prefix=history,file_count=len(inventory['files']))


def append_execution(output,value):
    path=Path(output)/'resilient-executions.jsonl';previous=None
    if path.is_file() and path.stat().st_size:previous=read_lines(path)[-1]['record_sha256']
    record=dict(value,previous_sha256=previous);record['record_sha256']=digest(record)
    with path.open('a') as handle:handle.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');handle.flush();os.fsync(handle.fileno())
    return record


def read_lines(path):return [core.base.annual.strict_json(line) for line in Path(path).read_text().splitlines()]


class ResilientTransport(core.base.CompletionTransport):
    def __call__(self,*args,**kwargs):
        require(args and args[0]==core.base.annual.ENDPOINT and kwargs.get('verify') is True and kwargs.get('allow_redirects') is False,
            'transport endpoint/TLS/redirect contract changed')
        kwargs=dict(kwargs,timeout=(10,90));return super().__call__(*args,**kwargs)


class Client(op.Client):
    def __init__(self,*args,protocol_binding,execution_version,execution_repository=ROOT,historical_operator_plan=None,**kwargs):
        self.protocol_binding=protocol_binding;self.execution_version=execution_version;self.execution_repository=Path(execution_repository)
        self.historical_operator_plan=historical_operator_plan;self.execution_id=None;self.states={}
        self.closed_monotonic={}
        verify_execution_version(execution_version,repository=self.execution_repository)
        require(set(execution_version['sources'])==set(RUNTIME_FILES)
            and all(sha(self.execution_repository/p)==h for p,h in execution_version['sources'].items()),
            'dirty or incomplete current execution sources cannot start')
        super().__init__(*args,**kwargs)
        self.states,_=ledger_states(self.output)
        original=self.wire;self.wire=ResilientTransport(self.stop_event,transport=original.transport,clock=original.clock,sleep=original.sleep,interval=original.interval)
    def record(self,value):
        value=dict(value)
        if self.execution_id is not None:value['execution_id']=self.execution_id
        super().record(value)
        if value['kind'] in {'transport-response','seed-reuse'}:
            apply_event(self.states,value,raw_event(self.output,value))
            if value['kind']=='transport-response' and self.wire.ended is not None:self.closed_monotonic[value['source_response_sha256']]=self.wire.ended
    def failure_evidence(self,raw):
        evidence=super().failure_evidence(raw)
        if raw.get('http_status')==429 and classify(raw)!='capacity':evidence['failure_class']='unqualified-429-first-stop'
        return evidence
    def failure_counts(self,q):return self.states.get(core.base.request_id(q),new_state()).copy()
    def capacity_tail(self,q):
        state=self.failure_counts(q);return state['capacity'],state['last_capacity']
    def wait_from(self,q,event,minimum,kind):
        if event is None:return
        raw=raw_event(self.output,event);closed=datetime.fromisoformat(raw['response_closed_at_utc']);current=self.utcnow()
        anchor=self.closed_monotonic.get(event['source_response_sha256'])
        elapsed=self.clock()-anchor if anchor is not None else (current-closed).total_seconds()
        require(elapsed>=0,'response close is in the future');delay=max(0.,minimum-elapsed)
        if delay:
            if self.sleep is core.base.time.sleep:
                if self.stop_event.wait(delay):raise self.graph.CollectionStopped('resilient inherited wait interrupted')
            else:self.sleep(delay)
        self.record(dict(kind=kind,request_id=core.base.request_id(q),minimum_wait_seconds=minimum,
            previous_response_sha256=event['source_response_sha256'],additional_wait_seconds=delay,resumed_at_utc=self.utcnow().isoformat()))
    def finish_item(self,q,item,before,record_start):
        used=self.rate['transport_attempts_this_run']-before
        if not used:return item
        key=core.base.request_id(q);item=core.cache_contract({k:v for k,v in item.items() if k!='_collection_fetch'})
        item.update(attempts=used,http_attempt_log=[e for e in self.records[record_start:] if e['kind']=='transport-response' and e['request_id']==key])
        write(self.cache_dir/(key+'.json'),item)
        return dict(item,_collection_fetch=dict(cache_reused=False,http_attempts=used))
    def fetch(self,api,params,fields,*,refresh=False):
        q=dict(api_name=api,params=dict(params),fields=fields);self.validate(q);state=self.failure_counts(q)
        path=self.cache_dir/(core.base.request_id(q)+'.json')
        cached=self.checked_cache(path,q) if path.is_file() else None
        if state['terminal'] is not None:
            require(cached is not None and cached['status'] in {'success','empty',core.CAP_CACHE},'qualified request cache unavailable; never refetch')
            return super().fetch(api,params,fields,refresh=refresh)
        require(state['last_class']!='unknown','unknown failure cannot be transmitted again')
        require(not any(s['terminal'] is None and (s['last_class']=='unknown' or s['transport']>=3 or s['capacity']>=3)
            for s in self.states.values()),'unknown or exhausted failure blocks further dispatch')
        require(state['transport']<3 and state['capacity']<3,'request failure budget exhausted')
        if self.rate['transport_attempts_this_run']==0:
            last=next((e for e in reversed(self.records) if e['kind']=='transport-response'),None)
            self.wait_from(q,last,8,'resilient-inherited-completion-gap')
        before=self.rate['transport_attempts_this_run'];record_start=len(self.records)
        while True:
            state=self.failure_counts(q)
            self.wait_from(q,state['last_transport'],30 if state['transport']==1 else 60,'resilient-transport-backoff')
            try:item=super().fetch(api,params,fields,refresh=refresh)
            except op.OperationBudgetStop as error:
                state=self.failure_counts(q)
                if error.last_item is not None and (state['capacity']>=3 or state['transport']>=3):
                    self.rate.update(phase='stopped',stop_reason='resilient-failure-budget-exhausted');self.stop_event.set()
                    self.record(dict(kind='resilient-circuit-before-operation-budget',request_id=core.base.request_id(q),transport=state['transport'],capacity=state['capacity']))
                    return self.finish_item(q,error.last_item,before,record_start)
                raise
            state=self.failure_counts(q)
            if state['last_class']!='transport' or state['transport']>=3 or state['capacity']>=3:
                return self.finish_item(q,item,before,record_start)
            if self.rate['transport_attempts_this_run']>=self.operation_budget:
                self.rate.update(phase='stopped',stop_reason='operation-budget-exhausted')
                error=op.OperationBudgetStop(q,item,self.rate['transport_attempts_this_run']-before)
                self.record(dict(kind='operation-budget-pause',**error.details(),operation_budget=self.operation_budget,
                    transport_attempts_this_run=self.rate['transport_attempts_this_run']));raise error
            # Only this recognized, below-limit no-HTTP class can clear the stop.
            self.stop_event.clear();self.rate.update(phase='idle',stop_reason=None);refresh=True


def collect(client,requests,output,*,max_requests,binding=None,resume=False):
    require(resume and binding==client.protocol_binding,'explicit resilient resume/binding required')
    validate_protocol(binding,requests);assert_resume_allowed(output,requests,client.states)
    policy=client.historical_operator_plan or op.load_operator_plan(HERE/'economic-capacity-operator-plan.json')
    parent_proof(output,requests,binding,operator_plan=policy,repository=client.execution_repository)
    client.execution_id=uuid.uuid4().hex
    append_execution(output,dict(kind='started',execution_id=client.execution_id,binding_id=digest(binding),
        execution_version=client.execution_version,operation_budget=client.operation_budget,started_at_utc=client.utcnow().isoformat()))
    result=core.collect(client,requests,output,max_requests=max_requests,binding=binding,resume=True)
    if client.rate.get('stop_reason')=='operation-budget-exhausted':result.update(status='stopped-on-operation-budget',operation_budget_stop=True)
    result['resilient_execution_id']=client.execution_id
    for name in ('receipt.json','controller.json','progress.json'):write(Path(output)/name,result)
    append_execution(output,dict(kind='finished',execution_id=client.execution_id,binding_id=digest(binding),
        status=result['status'],new_transport_attempts=client.rate['transport_attempts_this_run']))
    return result


def audit_source(output,requests,binding,*,operator_plan,repository=ROOT):
    output=Path(output);proof=parent_proof(output,requests,binding,operator_plan=operator_plan,repository=repository)
    ledger=(output/'http-attempt-history.jsonl').read_bytes();require(ledger.startswith(proof['ledger_prefix']),'historical ledger prefix changed')
    history_path=output/'resilient-executions.jsonl';history=history_path.read_bytes();require(history.startswith(proof['execution_prefix']),'historical execution history prefix changed')
    previous=None;headers={};ends={}
    for record in read_lines(history_path):
        body={k:v for k,v in record.items() if k!='record_sha256'}
        require(body['previous_sha256']==previous and record['record_sha256']==digest(body),'execution history chain changed');previous=record['record_sha256']
    suffix=[core.base.annual.strict_json(line) for line in history[len(proof['execution_prefix']):].splitlines()]
    for record in suffix:
        require(record['binding_id']==digest(binding),'execution is bound to another protocol source')
        key=record['execution_id']
        if record['kind']=='started':
            require(key not in headers and 1<=record['operation_budget']<=4897,'duplicate/unbounded execution')
            verify_execution_version(record['execution_version'],repository=repository);headers[key]=record
        else:require(record['kind']=='finished' and key in headers and key not in ends,'execution finish identity invalid');ends[key]=record
    require(headers and set(headers)==set(ends),'resilient terminal source has unfinished execution')
    states={};prior_events=[core.base.annual.strict_json(line) for line in proof['ledger_prefix'].splitlines()]
    for event in prior_events:
        if event['kind'] in {'transport-response','seed-reuse'}:apply_event(states,event,raw_event(output,event))
    events=[core.base.annual.strict_json(line) for line in ledger[len(proof['ledger_prefix']):].splitlines()]
    transport_by_run={key:[] for key in headers}
    expected={core.base.request_id(q):q for q in requests}
    for event in events:
        require(event.get('execution_id') in headers and event.get('request_id') in expected,'resilient event lacks registered execution/request')
        if event['kind']=='transport-response':transport_by_run[event['execution_id']].append(event)
    for key,transports in transport_by_run.items():
        require(len(transports)<=headers[key]['operation_budget'] and len(transports)==ends[key]['new_transport_attempts'],'run transport budget/count mismatch')
    last_by_run={k:(v[-1] if v else None) for k,v in transport_by_run.items()}
    fatal=False
    for event in events:
        require(event['kind']!='seed-reuse','resilient protocol has no new seed authorization')
        if event['kind']!='transport-response':continue
        require(not fatal,'dispatch resumed after an unknown error or exhausted circuit')
        raw=raw_event(output,event);require(raw['request']==expected[event['request_id']],'resilient actual query changed')
        kind=apply_event(states,event,raw,enforce=True);state=states[event['request_id']]
        if kind=='unknown' or state['transport']>=3 or state['capacity']>=3:
            fatal=True
            require(event==last_by_run[event['execution_id']],'dispatch continued after an unknown error or exhausted circuit')
    checkpoint=read(output/'checkpoint.json')
    for key,node in proof['checkpoint']['nodes'].items():
        if node['state'] in {'complete','unresolved'}:require(checkpoint['nodes'][key]['state']==node['state'] and sha(output/'cache'/(key+'.json'))==node['response_sha256'],
            'historical successful/cap request changed')
    return dict(protocol=POLICY['id'],parent_source_fingerprints=binding['adoption_parent']['fingerprints'],parent_files_checked=proof['file_count'],
        historical_parent_kind=binding['adoption_parent']['binding'].get('kind','original-capacity-operator'),
        execution_history_sha256=sha(history_path),execution_ids=list(headers),migration_sha256=sha(output/'resilient-migration.json'),
        new_transport_attempts=sum(map(len,transport_by_run.values())))


def main():
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--execute',action='store_true');mode.add_argument('--check-parent',action='store_true')
    parser.add_argument('--resume',action='store_true')
    for name in ('source-snapshot','inventory','output'):parser.add_argument('--'+name,type=Path)
    parser.add_argument('--inventory-digest');args=parser.parse_args()
    if not args.execute and not args.check_parent:
        print(json.dumps(dict(status='registered-resilient-policy',policy=POLICY,network_performed=False)));return 0
    plan,requests=frozen.core.load_plan(HERE/'economic-research-range-plan.json');operator_plan=op.load_operator_plan(HERE/'economic-capacity-operator-plan.json')
    root=data_path('quant-research/experiments/factor-research');lease=root/'.capacity-operator-leases'/plan['requests_sha256']
    require(not (lease/'run.lock').exists(),'resilient source has an active lease')
    if args.resume:
        require(args.output is not None,'explicit resume output required');binding=read(args.output/'scope.json')['binding']
        load_snapshot(args.output,requests,operator_plan=operator_plan)
        states,_=ledger_states(args.output);assert_resume_allowed(args.output,requests,states)
    else:
        require(all(v is not None for v in (args.source_snapshot,args.inventory,args.inventory_digest)),'explicit frozen parent inventory required')
        parent=load_parent(args.source_snapshot,args.inventory,requests,operator_plan=operator_plan,expected_inventory=args.inventory_digest)
        binding=protocol_binding(parent,requests)
    if args.check_parent:
        print(json.dumps(dict(status='resilient-parent-verified',binding_id=digest(binding),parent_complete_roots=binding['adoption_parent']['complete_roots'],
            network_performed=False)));return 0
    require(args.output is not None and args.output.resolve().is_relative_to(data_path('quant-research/experiments').resolve()),'private resilient output required')
    version=execution_version();lease.mkdir(parents=True,exist_ok=True);lock=core.backend(requests).acquire_lock(lease)
    try:
        if not args.resume:adopt(args.source_snapshot,args.output,args.inventory,binding)
        token=os.environ.get('PERSONAL_QUANT_TUSHARE_TOKEN')
        if not token:
            require(sys.stdin.isatty(),'existing card environment or hidden terminal required');token=getpass.getpass('既有中转卡（不回显、不保存）：')
        c=Client(token,args.output/'cache',requests,protocol_binding=binding,execution_version=version,historical_operator_plan=operator_plan)
        result=collect(c,requests,args.output,max_requests=len(requests),binding=binding,resume=True)
        load_snapshot(args.output,requests,operator_plan=operator_plan)
        print(json.dumps({k:result[k] for k in ('status','root_requests_complete','unresolved_cap_roots','request_scope_complete')}))
        return 0 if result['request_scope_complete'] else 1
    finally:
        if lock.is_file() and read(lock).get('pid')==os.getpid():lock.unlink()


if __name__=='__main__':raise SystemExit(main())
