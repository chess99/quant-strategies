"""精确无HTTP SSL失败的单次人工恢复；原operator及原查询保持冻结。

默认只展示政策。恢复父源、原件SHA和目标必须显式给定；已有成功不重发。
目标新429/SSL首停，其余根才沿既有capacity政策；不读取标签、不新增查询。
"""

import argparse
from datetime import datetime,timedelta,timezone
import getpass
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace


ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
from quant_research.paths import data_path
spec=importlib.util.spec_from_file_location('manual_transport_range_adapter',HERE/'build_economic_range_panel.py')
adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
op=adapter.operator;core=op.core
sha=adapter.full.old.file_hash;read=adapter.full.read_json;write=core.base.annual.write_private
POLICY=dict(id='manual-once-no-http-ssl',required_status='network_or_transport_error',required_exception_type='SSLError',
    maximum_new_target_transports=1,manual_target_capacity_retries=False,max_transport_attempts_per_run=4897,
    minimum_completion_gap_seconds=8,tls_verify=True,allow_redirects=False,automatic_new_run=False,financial_queries_changed=False)


def require(value,message):
    if not value:raise ValueError(message)


def file_inventory(directory):return {p.relative_to(directory).as_posix():sha(p) for p in sorted(Path(directory).rglob('*')) if p.is_file()}


def checked_inventory(path,expected):
    value=read(path);files=value['files']
    require(isinstance(files,dict) and files and value['inventory_sha256']==expected==core.base.digest(files),'parent inventory digest mismatch')
    return value


def load_parent(source,inventory_path,requests,*,operator_plan,expected_inventory,expected_request_id,expected_raw_sha,operator_lease=None):
    source=Path(source);inventory=checked_inventory(inventory_path,expected_inventory)
    require(file_inventory(source)==inventory['files'],'parent inventory/file SHA mismatch')
    binding=read(source/'scope.json')['binding']
    require('kind' not in binding,'parent must be the original frozen capacity operator')
    evidence=adapter.load_range_snapshot(source,requests,expected_scope_binding=binding,operator_mode=True,
        operator_plan=operator_plan,operator_lease=operator_lease)
    checkpoint=read(source/'checkpoint.json');failed=[(k,n) for k,n in checkpoint['nodes'].items() if n['state']=='failed']
    require(len(failed)==1 and failed[0][0]==expected_request_id,'only the exact one failed SSL request may be adopted')
    key,node=failed[0];cached=read(source/'cache'/(key+'.json'));raw=read(adapter.full.inside(source,cached['source_response_path']))
    require(cached['source_response_sha256']==expected_raw_sha and core.base.annual.no_response_transport_failure(raw)
        and raw.get('exception_type')=='SSLError' and cached['status']=='network_or_transport_error',
        'manual recovery requires the exact no-HTTP SSL original')
    complete=evidence['coverage']['complete_roots']
    require(complete==inventory['source_complete_roots'],'parent complete count mismatch')
    require(file_inventory(source)==inventory['files'],'parent changed during acceptance')
    return dict(fingerprints=evidence['fingerprints'],complete_roots=complete,inventory_sha256=expected_inventory,
        inventory_file_sha256=sha(inventory_path),acceptance_reader_sha256=sha(HERE/'build_economic_range_panel.py'),
        file_count=len(inventory['files']),failure=dict(request_id=key,request=node['public'],
            cache_sha256=node['response_sha256'],source_response_path=cached['source_response_path'],source_response_sha256=expected_raw_sha,
            response_closed_at_utc=raw['response_closed_at_utc'],exception_type='SSLError'))


def make_binding(parent):
    return dict(kind=POLICY['id'],policy=POLICY,wrapper_sha256=sha(Path(__file__)),
        adapter_sha256=sha(HERE/'build_economic_range_panel.py'),
        operator_binding=parent['fingerprints']['scope_binding'],parent=parent)


def validate_binding(binding):
    require(binding==make_binding(binding['parent']),'manual recovery policy/source binding changed')
    require(binding['parent']['acceptance_reader_sha256']==binding['adapter_sha256'],'manual parent acceptance reader changed')
    require(core.base.request_id(binding['parent']['failure']['request'])==binding['parent']['failure']['request_id'],
        'manual recovery target request changed')


def archive_names(files,target):
    # Every root metadata file can be updated by the mature graph. History and
    # raw attempts stay in place; only this previously failed cache may change.
    return {name for name in files if '/' not in name or name=='cache/'+target+'.json'}


def verify_parent_archive(output,binding):
    output=Path(output);validate_binding(binding);migration=read(output/'manual-transport-migration.json')
    require(migration['binding']==binding and migration['original_operator_source_unchanged'] is True
        and migration['financial_queries_changed'] is False,'manual migration binding mismatch')
    parent=binding['parent'];target=parent['failure']['request_id'];root='history/manual-transport-parent/'+parent['failure']['source_response_sha256']
    require(migration['archive_root']==root and migration['inventory_path']==root+'/inventory.json','manual archive path changed')
    inventory_path=adapter.full.inside(output,migration['inventory_path'])
    require(sha(inventory_path)==parent['inventory_file_sha256'],'manual parent inventory bytes changed')
    inventory=checked_inventory(inventory_path,parent['inventory_sha256']);expected=archive_names(inventory['files'],target)
    require(migration['archive_map']=={name:root+'/'+name for name in sorted(expected)},'manual parent archive map changed')
    for name,h in inventory['files'].items():
        path=adapter.full.inside(output,migration['archive_map'].get(name,name))
        require(sha(path)==h,'manual parent artifact SHA mismatch')
    require(len(inventory['files'])==parent['file_count'],'manual parent inventory size changed')
    for name,h in parent['fingerprints']['metadata_sha256'].items():
        require(inventory['files'][name]==h,'manual parent metadata fingerprint mismatch')
    require(inventory['files']['http-attempt-history.jsonl']==parent['fingerprints']['ledger_sha256'],'manual parent ledger binding changed')
    checkpoint=read(output/migration['archive_map']['checkpoint.json']);nodes=checkpoint['nodes']
    require(checkpoint['binding']==binding['operator_binding'] and sum(n['state']=='complete' for n in nodes.values())==parent['complete_roots']
        and [k for k,n in nodes.items() if n['state']=='failed']==[target],'manual parent checkpoint/state changed')
    require(core.base.digest(sorted((k,n['response_sha256']) for k,n in nodes.items() if n.get('response_sha256')))
        ==parent['fingerprints']['response_inventory_sha256'],'manual parent response inventory mismatch')
    reader=SimpleNamespace(output=output,validate=core.request_validator([n['public'] for n in nodes.values()]))
    cache=output/migration['archive_map']['cache/'+target+'.json']
    cached=core.Client.checked_cache(reader,cache,nodes[target]['public']);raw=read(output/cached['source_response_path'])
    require(core.base.annual.no_response_transport_failure(raw) and raw.get('exception_type')=='SSLError'
        and cached['source_response_sha256']==parent['failure']['source_response_sha256'],'archived manual target is not the approved SSL failure')
    return dict(file_count=len(inventory['files']),migration=migration,checkpoint=checkpoint,inventory=inventory)


def adopt(source,output,inventory_path,binding):
    source,output=Path(source),Path(output);validate_binding(binding)
    require(not output.resolve().is_relative_to(source.resolve()) and not source.resolve().is_relative_to(output.resolve()),'manual output overlaps frozen parent')
    inventory=checked_inventory(inventory_path,binding['parent']['inventory_sha256'])
    require(sha(inventory_path)==binding['parent']['inventory_file_sha256'] and file_inventory(source)==inventory['files'],'manual parent changed before adoption')
    if output.exists():require(file_inventory(output)==inventory['files'],'existing operator output differs from frozen parent')
    else:shutil.copytree(source,output)
    target=binding['parent']['failure']['request_id'];root='history/manual-transport-parent/'+binding['parent']['failure']['source_response_sha256']
    names=archive_names(inventory['files'],target);mapping={name:root+'/'+name for name in sorted(names)}
    for name,relative in mapping.items():
        destination=output/relative;destination.parent.mkdir(parents=True,exist_ok=True)
        require(not destination.exists(),'manual parent archive already exists');shutil.copyfile(output/name,destination)
    shutil.copyfile(inventory_path,output/root/'inventory.json')
    write(output/'manual-transport-migration.json',dict(binding=binding,archive_root=root,archive_map=mapping,inventory_path=root+'/inventory.json',
        operator_output_sha256=core.base.digest(str(output.resolve())),original_operator_source_unchanged=True,financial_queries_changed=False))
    verify_parent_archive(output,binding)
    scope=read(output/'scope.json');scope.update(binding=binding,manual_transport_recovery=POLICY)
    write(output/'scope.json',scope);checkpoint=read(output/'checkpoint.json');checkpoint['binding']=binding;write(output/'checkpoint.json',checkpoint)
    ready=dict(status='manual-recovery-ready',binding=binding,active_workers=0)
    for name in ('receipt.json','controller.json','progress.json'):write(output/name,ready)
    require(file_inventory(source)==inventory['files'],'frozen parent changed during adoption')


def events_after_parent(output,binding):
    migration=read(Path(output)/'manual-transport-migration.json')
    prefix=(Path(output)/migration['archive_map']['http-attempt-history.jsonl']).read_bytes()
    current=(Path(output)/'http-attempt-history.jsonl').read_bytes()
    require(current.startswith(prefix),'manual ledger no longer preserves original prefix')
    return [core.base.annual.strict_json(line) for line in current[len(prefix):].splitlines()]


def checked_claim(output,binding,*,claim_directory=None):
    output=Path(output);claim=read(output/'manual-transport-claim.json');migration=read(output/'manual-transport-migration.json')
    require(claim['authorization_id']==core.base.digest(binding) and claim['request_id']==binding['parent']['failure']['request_id']
        and claim['failed_raw_sha256']==binding['parent']['failure']['source_response_sha256']
        and claim['maximum_new_target_transports']==1 and claim['operator_output_sha256']==migration['operator_output_sha256'],
        'manual target claim binding mismatch')
    if claim_directory is not None:
        global_claim=Path(claim_directory)/(claim['failed_raw_sha256']+'.json')
        require(read(global_claim)==claim and claim['operator_output_sha256']==core.base.digest(str(output.resolve())),
            'manual target claim belongs to another operator output')
    return claim


class Client(op.Client):
    def __init__(self,*args,recovery_binding,claim_directory,**kwargs):
        validate_binding(recovery_binding);super().__init__(*args,**kwargs)
        self.recovery_binding=recovery_binding;self.claim_directory=Path(claim_directory)
        self.target=recovery_binding['parent']['failure']
    def claim(self):
        claim=dict(authorization_id=core.base.digest(self.recovery_binding),request_id=self.target['request_id'],
            failed_raw_sha256=self.target['source_response_sha256'],maximum_new_target_transports=1,
            operator_output_sha256=core.base.digest(str(self.output.resolve())),claimed_at_utc=self.utcnow().isoformat())
        path=self.claim_directory/(self.target['source_response_sha256']+'.json')
        try:core.base.annual.exclusive_record(path,claim)
        except FileExistsError as error:raise ValueError('manual target recovery claim already consumed') from error
        write(self.output/'manual-transport-claim.json',claim)
        self.record(dict(kind='manual-recovery-attempt-started',request_id=self.target['request_id'],
            authorization_id=claim['authorization_id'],claim_sha256=sha(self.output/'manual-transport-claim.json')))
    def fetch(self,api,params,fields,*,refresh=False):
        q=dict(api_name=api,params=dict(params),fields=fields)
        if core.base.request_id(q)!=self.target['request_id']:return super().fetch(api,params,fields,refresh=refresh)
        path=self.cache_dir/(self.target['request_id']+'.json');cached=self.checked_cache(path,q)
        if cached['status'] in {'success','empty',core.CAP_CACHE}:return super().fetch(api,params,fields,refresh=refresh)
        require(cached['source_response_sha256']==self.target['source_response_sha256'],'manual target has an unapproved subsequent failure')
        self.claim()
        closed=datetime.fromisoformat(self.target['response_closed_at_utc']);current=self.utcnow();elapsed=(current-closed).total_seconds()
        require(elapsed>=0,'manual parent close is in the future');delay=max(0.,8-elapsed)
        if delay:
            if self.sleep is core.base.time.sleep:
                if self.stop_event.wait(delay):raise self.graph.CollectionStopped('manual inherited gap interrupted')
            else:self.sleep(delay)
        self.record(dict(kind='manual-recovery-inherited-gap',request_id=self.target['request_id'],minimum_gap_seconds=8,
            previous_close_at_utc=closed.isoformat(),resumed_at_utc=self.utcnow().isoformat(),additional_wait_seconds=delay))
        before=self.rate['transport_attempts_this_run'];cooperative=self.cooperative;enabled=self.rate['enabled']
        self.cooperative=False;self.rate['enabled']=False
        try:return super().fetch(api,params,fields,refresh=refresh)
        finally:
            used=self.rate['transport_attempts_this_run']-before;self.cooperative=cooperative;self.rate['enabled']=enabled
            self.record(dict(kind='manual-recovery-attempt-finished',request_id=self.target['request_id'],new_target_transports=used))
            require(used<=1,'manual target exceeded its one-transport budget')


def reconcile_durable_target(client):
    """已消费claim只可用已落盘的新原件重建cache，不发第二次目标请求。"""
    output=client.output;binding=client.recovery_binding;path=output/'manual-transport-claim.json'
    global_path=client.claim_directory/(client.target['source_response_sha256']+'.json')
    if not path.exists():
        require(not global_path.exists(),'manual target claim was spent by another output')
        require(sha(client.cache_dir/(client.target['request_id']+'.json'))==client.target['cache_sha256'],
            'unclaimed manual target cache changed from its frozen failure')
        return
    checked_claim(output,binding,claim_directory=client.claim_directory)
    events=[e for e in events_after_parent(output,binding) if e['kind']=='transport-response' and e['request_id']==client.target['request_id']]
    require(len(events)==1,'spent manual claim has no unique durable new target response')
    event=events[0];raw_path=adapter.full.inside(output,event['source_response_path']);require(sha(raw_path)==event['source_response_sha256'],'durable target raw SHA changed')
    raw=read(raw_path);require(raw['request']==client.target['request'] and core.mapped_status(raw) in {'success','empty',core.CAP_CACHE},
        'manual target recovery was spent on another unqualified response')
    cache=client.cache_dir/(client.target['request_id']+'.json')
    if cache.is_file() and client.checked_cache(cache,client.target['request'])['source_response_sha256']==event['source_response_sha256']:return
    checkpoint=read(output/'checkpoint.json');node=checkpoint['nodes'][client.target['request_id']]
    require(node['state']!='complete','completed manual target cache is missing or changed')
    item=dict(raw,**raw['request'],observed_status=raw['status'],source_response_path=event['source_response_path'],
        source_response_sha256=event['source_response_sha256'],attempts=0,http_attempt_log=[],recovered_from_durable_response=True,
        default_date_range_certified=False)
    write(cache,core.cache_contract(item));node['state']='in-flight';node.pop('response_sha256',None);node.pop('status',None)
    write(output/'checkpoint.json',checkpoint);write(output/'request-windows.json',[dict(request_id=k,**n) for k,n in checkpoint['nodes'].items()])


def collect(client,requests,output,*,max_requests,binding=None,resume=False):
    require(resume and binding==client.recovery_binding,'explicit bound manual resume required')
    verify_parent_archive(output,binding);reconcile_durable_target(client)
    checkpoint=read(Path(output)/'checkpoint.json')
    for key,node in checkpoint['nodes'].items():
        path=client.cache_dir/(key+'.json')
        if node['state'] not in {'failed','queued','in-flight'} or not path.is_file():continue
        cached=client.checked_cache(path,node['public'])
        if cached['status'] in {'success','empty',core.CAP_CACHE}:continue
        if key==client.target['request_id'] and cached['source_response_sha256']==client.target['source_response_sha256']:continue
        require(cached.get('http_failure_evidence',{}).get('failure_class')=='upstream-scheduling-capacity'
            and client.capacity_tail(node['public'])[0]<3,'manual mode cannot resume a new unknown or exhausted failure')
    result=core.collect(client,requests,output,max_requests=max_requests,binding=binding,resume=True)
    if client.rate.get('stop_reason')=='operation-budget-exhausted':
        result.update(status='stopped-on-operation-budget',operation_budget_stop=True)
        for name in ('receipt.json','controller.json','progress.json'):write(Path(output)/name,result)
    return result


def audit_terminal(output,requests,binding,*,operator_plan):
    output=Path(output);parent=verify_parent_archive(output,binding)
    original=adapter.audit_operator_snapshot(output,requests,binding['operator_binding'],operator_plan=operator_plan)
    claim=checked_claim(output,binding);events=events_after_parent(output,binding);target=binding['parent']['failure']['request_id']
    starts=[e for e in events if e['kind']=='manual-recovery-attempt-started']
    require(len(starts)==1 and starts[0]['request_id']==target and starts[0]['authorization_id']==claim['authorization_id']
        and starts[0]['claim_sha256']==sha(output/'manual-transport-claim.json'),'manual target start/claim evidence changed')
    transports=[e for e in events if e['kind']=='transport-response'];target_events=[e for e in transports if e['request_id']==target]
    require(len(target_events)==1,'manual target must have exactly one new durable transport')
    old_complete={k for k,n in parent['checkpoint']['nodes'].items() if n['state']=='complete'}
    require(not any(e['request_id'] in old_complete for e in transports),'manual recovery resent an originally complete request')
    expected={core.base.request_id(q):q for q in requests};raws={}
    for event in transports:
        key=event['request_id'];path=adapter.full.inside(output,event['source_response_path'])
        require(key in expected and sha(path)==event['source_response_sha256'],'manual new transport raw SHA/request mismatch')
        value=read(path)
        require(value['request']==expected[key] and value['request_id']==key and value['status']==event['observed_status']
            and ('http_status' in value)==('http_status' in event) and value.get('http_status')==event.get('http_status'),
            'manual new ledger/raw identity mismatch')
        raws[event['source_response_path']]=value
    raw=raws[target_events[0]['source_response_path']]
    require(datetime.fromisoformat(raw['request_started_at_utc'])>=datetime.fromisoformat(binding['parent']['failure']['response_closed_at_utc'])+timedelta(seconds=8),
        'manual target did not inherit the prior close gap')
    return dict(original_operator=original,manual_recovery=dict(new_target_transports=1,parent_complete_roots=binding['parent']['complete_roots'],
        parent_files_checked=parent['file_count'],migration_sha256=sha(output/'manual-transport-migration.json'),
        claim_sha256=sha(output/'manual-transport-claim.json')))


def main():
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--execute',action='store_true');mode.add_argument('--check-parent',action='store_true')
    parser.add_argument('--recover-ssl-once',action='store_true');parser.add_argument('--resume',action='store_true')
    for name in ('source-snapshot','inventory','output'):parser.add_argument('--'+name,type=Path)
    for name in ('inventory-digest','request-id','failed-raw-sha'):parser.add_argument('--'+name)
    parser.add_argument('--completion-gap',type=float,default=8.);args=parser.parse_args()
    if not args.execute and not args.check_parent:
        print(json.dumps(dict(status='manual-single-transport-policy',policy=POLICY,network_performed=False)));return 0
    require(all(v is not None for v in (args.source_snapshot,args.inventory,args.inventory_digest,args.request_id,args.failed_raw_sha)),
        'explicit parent inventory, exact request and raw SHA required')
    require(math.isfinite(args.completion_gap) and args.completion_gap>=8,'completion gap must remain at least8 seconds')
    plan_path=HERE/'economic-research-range-plan.json';plan,requests=adapter.core.load_plan(plan_path)
    operator_plan=op.load_operator_plan(HERE/'economic-capacity-operator-plan.json')
    root=data_path('quant-research/experiments/factor-research');lease=root/'.capacity-operator-leases'/plan['requests_sha256']
    parent=load_parent(args.source_snapshot,args.inventory,requests,operator_plan=operator_plan,expected_inventory=args.inventory_digest,
        expected_request_id=args.request_id,expected_raw_sha=args.failed_raw_sha,operator_lease=lease/'run.lock')
    binding=make_binding(parent)
    if args.check_parent:
        print(json.dumps(dict(status='manual-recovery-parent-verified',complete_roots=parent['complete_roots'],
            request_id=args.request_id,failed_raw_sha256=args.failed_raw_sha,inventory_sha256=args.inventory_digest,
            proposed_binding_sha256=core.base.digest(binding),network_performed=False)));return 0
    require(args.recover_ssl_once and args.output is not None,'explicit --recover-ssl-once and output required')
    require(args.output.resolve().is_relative_to(data_path('quant-research/experiments').resolve()),'private operator output required')
    lease.mkdir(parents=True,exist_ok=True);lock=op.core.backend(requests).acquire_lock(lease)
    try:
        if args.resume:require(read(args.output/'scope.json')['binding']==binding,'manual resume binding changed')
        else:adopt(args.source_snapshot,args.output,args.inventory,binding)
        token=os.environ.get('PERSONAL_QUANT_TUSHARE_TOKEN')
        if not token:
            require(sys.stdin.isatty(),'existing card environment or hidden terminal required');token=getpass.getpass('既有中转卡（不回显、不保存）：')
        c=Client(token,args.output/'cache',requests,recovery_binding=binding,claim_directory=root/'.manual-transport-recovery-claims',interval=args.completion_gap)
        result=collect(c,requests,args.output,max_requests=len(requests),binding=binding,resume=True)
        audit_terminal(args.output,requests,binding,operator_plan=operator_plan)
        print(json.dumps({k:result[k] for k in ('status','root_requests_complete','unresolved_cap_roots','request_scope_complete')}))
        return 0 if result['request_scope_complete'] else 1
    finally:
        if lock.is_file() and read(lock).get('pid')==os.getpid():lock.unlink()


if __name__=='__main__':raise SystemExit(main())
