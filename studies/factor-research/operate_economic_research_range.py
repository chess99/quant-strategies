"""e917研究公告窗的独立运营模式：只对已识别调度容量按请求连续3次退避。

原查询、原始响应与原代码保持冻结；成功重置当前请求的容量序列，累计历史保留。
新run传输仍最多4897，预算停留queued；默认只显示政策，根TTY显式采用后运行。
"""

import argparse
from collections import Counter
from datetime import datetime,timedelta,timezone
import getpass
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import textwrap
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
from quant_research.paths import data_path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('capacity_operator_frozen_core',HERE/'collect_economic_research_range.py')
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
POLICY=dict(id='known-upstream-capacity-per-request',max_consecutive_capacity_failures=3,
    backoff_seconds=[30,60],max_transport_attempts_per_run=4897,minimum_completion_gap_seconds=8,
    retry_only_failure_class='upstream-scheduling-capacity',automatic_new_run=False,financial_queries_changed=False)


class OperationBudgetStop(RuntimeError):
    def __init__(self,request,last_item=None,attempts=0):
        self.request=request;self.last_item=last_item;self.attempts=attempts
        super().__init__('operation transport budget exhausted')
    def details(self):
        return dict(reason='operation-budget-exhausted',request_id=core.base.request_id(self.request),
            new_transport_attempts_for_request=self.attempts,last_observed_status=(self.last_item or {}).get('status'))


def replace_once(source,before,after):
    if source.count(before)!=1:raise ValueError('frozen operational adaptation marker changed')
    return source.replace(before,after)


def capacity_fetch_source():
    source=textwrap.dedent(inspect.getsource(core.base.DefaultPageClient.fetch))
    source=replace_once(source,
        "if self.rate['transport_attempts_this_run']>=5012:raise ValueError('registered per-run transport attempt budget exhausted')",
        "if self.rate['transport_attempts_this_run']>=self.operation_budget:raise OperationBudgetStop(public,locals().get('item'),attempts)")
    source=replace_once(source,
        "if count>=3:self.rate['stop_reason']='run-429-budget-exhausted';break",
        "if evidence['failure_class']!='upstream-scheduling-capacity':\n"
        "            self.rate['stop_reason']='non-capacity-429-stop';break\n"
        "        self.rate['request_capacity_consecutive']+=1;count=self.rate['request_capacity_consecutive']\n"
        "        if self.rate['transport_attempts_this_run']>=self.operation_budget:raise OperationBudgetStop(public,item,attempts)\n"
        "        if count>=3:self.rate['stop_reason']='request-capacity-budget-exhausted';break")
    if source.count('run_429_count=count')!=2:raise ValueError('frozen backoff audit markers changed')
    return source.replace('run_429_count=count',"request_capacity_count=count,run_429_count=self.rate['http_429_count']")


FETCH_SOURCE=capacity_fetch_source()
core.base.__dict__['OperationBudgetStop']=OperationBudgetStop
exec(compile(FETCH_SOURCE,'capacity-per-request-operator','exec'),core.base.__dict__)
core.base.DefaultPageClient.fetch=core.base.__dict__['fetch']


def backend(requests):
    graph=core.backend(requests)
    original=core.base.imported('capacity_budget_original_graph',HERE/'collect_economic_inputs.py')
    source=inspect.getsource(original.collect)
    source=replace_once(source,'                if found=="potential_truncation":',
        '                if found=="unresolved_cap":\n'
        '                    node["state"]="unresolved";node["status"]="unresolved-cap"\n'
        '                elif found=="potential_truncation":')
    validator=inspect.getsource(original.validate_checkpoint_graph)
    validator=replace_once(validator,"{'single-day-truncation','split-budget-exhausted'}",
        "{'single-day-truncation','split-budget-exhausted','unresolved-cap'}")
    if core.base.digest([source,validator])!=graph.adaptation_sha256:raise ValueError('original core graph adaptation differs')
    source=replace_once(source,'        except CollectionStopped:return dict(status="cancelled")',
        '        except OperationBudgetStop as error:\n'
        '            stop.set();return dict(status="operation-budget-stop",budget=error.details(),item=error.last_item)\n'
        '        except CollectionStopped:return dict(status="cancelled")')
    source=replace_once(source,'                if found=="cancelled":node["state"]="queued";continue',
        '                if found=="operation-budget-stop":\n'
        '                    node["state"]="queued";node["status"]="queued-operation-budget"\n'
        '                    node["operation_budget"]=answer["budget"]\n'
        '                    path=Path(client.cache_dir)/(key+".json")\n'
        '                    if path.is_file():node["response_sha256"]=sha256_file(path)\n'
        '                    node.setdefault("attempt_history",[]).append(dict(record_kind="operation-budget-pause",\n'
        '                        run_started_at=process_started,**answer["budget"]))\n'
        '                    continue\n'
        '                if found=="cancelled":node["state"]="queued";continue')
    graph.__dict__['OperationBudgetStop']=OperationBudgetStop
    exec(compile(source,'capacity-operator-budget-queue','exec'),graph.__dict__)
    graph.operator_adaptation_sha256=core.base.digest([FETCH_SOURCE,source])
    return graph


class Client(core.Client):
    def __init__(self,token,cache_dir,requests,*,operation_budget=4897,utcnow=None,**kwargs):
        if type(operation_budget) is not int or not 1<=operation_budget<=4897:raise ValueError('operation budget must be1..4897')
        kwargs['cooperative']=True
        super().__init__(token,cache_dir,requests,**kwargs)
        self.operation_budget=operation_budget;self.utcnow=utcnow or (lambda:datetime.now(timezone.utc))
        self.graph=backend(requests);self.rate['request_capacity_consecutive']=0
        self.historical_429=sum(r.get('kind')=='transport-response' and r.get('http_status')==429 for r in self.records)
    def rate_limit_status(self):
        return dict(super().rate_limit_status(),http_429_count_all_runs=self.historical_429+self.rate['http_429_count'],
            operation_budget=self.operation_budget,operator_policy=POLICY['id'])
    def capacity_tail(self,q):
        key=core.base.request_id(q);events=[r for r in self.records if r.get('request_id')==key and r['kind']=='transport-response']
        count=0
        for event in reversed(events):
            if event.get('http_status')==429 and event.get('failure_evidence',{}).get('failure_class')=='upstream-scheduling-capacity':count+=1
            else:break
        return count,events[-1] if events else None
    def inherited_wait(self,q,count,event):
        if not count:return
        raw_path=(self.output/event['source_response_path']).resolve()
        if not raw_path.is_relative_to(self.output.resolve()) or core.base.sha(raw_path)!=event['source_response_sha256']:
            raise ValueError('inherited capacity raw fingerprint changed')
        raw=core.base.annual.strict_json(raw_path.read_bytes());closed=datetime.fromisoformat(raw['response_closed_at_utc'])
        evidence=self.failure_evidence(raw);minimum=30.*2**(count-1)
        earliest=closed+timedelta(seconds=max(minimum,float(evidence.get('retry_after_seconds') or 0.)))
        if evidence.get('retry_after_utc'):earliest=max(earliest,datetime.fromisoformat(evidence['retry_after_utc']))
        current=self.utcnow();elapsed=(current-closed).total_seconds()
        if elapsed<0:raise ValueError('inherited response close is in the future')
        delay=max(0.,(earliest-current).total_seconds())
        if delay>900 or evidence.get('retry_after_present') and not any(k in evidence for k in ('retry_after_seconds','retry_after_utc')):
            raise ValueError('inherited Retry-After cannot be safely honored within wait budget')
        self.record(dict(kind='inherited-capacity-backoff',request_id=core.base.request_id(q),
            prior_request_capacity_failures=count,previous_response_closed_at_utc=closed.isoformat(),
            minimum_wait_seconds=minimum,elapsed_since_previous_close_seconds=elapsed,additional_wait_seconds=delay,
            source_response_sha256=event['source_response_sha256']))
        if delay:
            if self.sleep is core.base.time.sleep:
                if self.stop_event.wait(delay):raise self.graph.CollectionStopped('inherited wait interrupted')
            else:self.sleep(delay)
    def fetch(self,api,params,fields,*,refresh=False):
        q=dict(api_name=api,params=dict(params),fields=fields);self.validate(q)
        prior,event=self.capacity_tail(q);self.rate['request_capacity_consecutive']=prior
        try:
            target=self.cache_dir/(core.base.request_id(q)+'.json')
            cached=self.checked_cache(target,q) if target.is_file() else None
            offline=cached is not None and cached['status'] in {'success','empty',core.CAP_CACHE}
            if not offline:
                if prior>=3:raise ValueError('request exhausted its consecutive capacity budget')
                if self.rate['transport_attempts_this_run']>=self.operation_budget:raise OperationBudgetStop(q,None,0)
                self.inherited_wait(q,prior,event)
            try:result=super().fetch(api,params,fields,refresh=refresh)
            except ValueError as error:
                if str(error)=='research-range transport budget exhausted' and self.rate['transport_attempts_this_run']>=self.operation_budget:
                    raise OperationBudgetStop(q,None,0) from error
                raise
        except OperationBudgetStop as error:
            self.rate.update(phase='stopped',stop_reason='operation-budget-exhausted')
            self.record(dict(kind='operation-budget-pause',**error.details(),operation_budget=self.operation_budget,
                transport_attempts_this_run=self.rate['transport_attempts_this_run']))
            raise
        if result['status'] in {'success','empty',core.CAP_CACHE}:self.rate['request_capacity_consecutive']=0
        return result


def collect(client,requests,output,*,max_requests,binding=None,resume=False):
    checkpoint=Path(output)/'checkpoint.json'
    if checkpoint.is_file() and resume:
        saved=core.base.annual.strict_json(checkpoint.read_bytes())
        for node in saved['nodes'].values():
            path=client.cache_dir/(core.base.request_id(node['public'])+'.json')
            if node['state'] in {'failed','queued','in-flight'} and path.is_file():
                cached=client.checked_cache(path,node['public'])
                if cached['status'] in {'success','empty',core.CAP_CACHE}:continue
                if cached.get('http_failure_evidence',{}).get('failure_class')!='upstream-scheduling-capacity':
                    raise ValueError('operator does not resume unknown or permission failures')
                if client.capacity_tail(node['public'])[0]>=3:raise ValueError('request exhausted its consecutive capacity budget')
    result=core.collect(client,requests,output,max_requests=max_requests,binding=binding,resume=resume)
    if client.rate.get('stop_reason')=='operation-budget-exhausted':
        result['status']='stopped-on-operation-budget';result['operation_budget_stop']=True
        for name in ('receipt.json','controller.json','progress.json'):core.base.annual.write_private(Path(output)/name,result)
    return result


def source_evidence(source,requests,old_binding,*,expected_complete,expected_transports):
    source=Path(source)
    if (source/'run.lock').exists():raise ValueError('source has active runtime lock')
    names=('scope.json','checkpoint.json','request-windows.json','receipt.json','controller.json','http-attempt-history.jsonl')
    hashes={name:core.base.sha(source/name) for name in names}
    scope=core.base.annual.strict_json((source/'scope.json').read_bytes());checkpoint=core.base.annual.strict_json((source/'checkpoint.json').read_bytes())
    receipt=core.base.annual.strict_json((source/'receipt.json').read_bytes());controller=core.base.annual.strict_json((source/'controller.json').read_bytes())
    windows=core.base.annual.strict_json((source/'request-windows.json').read_bytes());keys=[core.base.request_id(q) for q in requests]
    if (scope['binding']!=old_binding or checkpoint['binding']!=old_binding or receipt['binding']!=old_binding
            or controller['binding']!=old_binding or checkpoint['roots']!=keys or set(checkpoint['nodes'])!=set(keys)
            or len(windows)!=len(keys) or receipt['status']!='stopped-on-access-or-input-failure'
            or controller['status']!=receipt['status'] or receipt['active_workers']!=0 or controller['active_workers']!=0):
        raise ValueError('source is not a compatible original-core terminal')
    graph=core.backend(requests);graph.validate_checkpoint_graph(checkpoint['nodes'],requests)
    reader=SimpleNamespace(output=source,validate=core.request_validator(requests));inventory=[];final_raw=[];completed=0;failed=0
    states=Counter(n['state'] for n in checkpoint['nodes'].values())
    for node in windows:
        key=node['request_id']
        if node!=dict(request_id=key,**checkpoint['nodes'][key]) or node['state']=='in-flight':raise ValueError('source graph views differ')
        path=source/'cache'/(key+'.json')
        if node.get('response_sha256'):
            if core.base.sha(path)!=node['response_sha256']:raise ValueError('source cache fingerprint mismatch')
            cached=core.Client.checked_cache(reader,path,node['public']);inventory.append((key,node['response_sha256']))
            final_raw.append((cached['source_response_path'],cached['source_response_sha256']))
            if node['state']=='complete':
                if cached['status'] not in {'success','empty'} or node['status']!=cached['status']:raise ValueError('invalid source success')
                completed+=1
            elif node['state']=='failed':
                raw=core.base.annual.strict_json((source/cached['source_response_path']).read_bytes())
                evidence=core.base.DefaultPageClient.failure_evidence(SimpleNamespace(graph=graph),raw)
                if cached['status']!='http_error' or raw.get('http_status')!=429 or evidence['failure_class']!='upstream-scheduling-capacity':
                    raise ValueError('source failure is not recognized capacity')
                failed+=1
            elif node['state']!='unresolved' or cached['status']!=core.CAP_CACHE:raise ValueError('invalid source bound state')
        elif path.exists() or node['state']!='queued':raise ValueError('source unbound state or cache')
    events=[core.base.annual.strict_json(line) for line in (source/'http-attempt-history.jsonl').read_text().splitlines()]
    transports=[e for e in events if e['kind']=='transport-response']
    ledger_raw=[]
    for event in events:
        if event.get('request_id') not in keys:raise ValueError('source ledger request outside query set')
        if event['kind'] in {'transport-response','seed-reuse'}:
            path=(source/event['source_response_path']).resolve()
            if not path.is_relative_to(source.resolve()) or core.base.sha(path)!=event['source_response_sha256']:
                raise ValueError('source attempt raw fingerprint mismatch')
            raw=core.base.annual.strict_json(path.read_bytes())
            if raw['request']!=requests[keys.index(event['request_id'])]:raise ValueError('source ledger/raw request differs')
            ledger_raw.append((event['source_response_path'],event['source_response_sha256']))
    if completed!=expected_complete or failed!=1 or len(transports)!=expected_transports or receipt['root_requests_complete']!=completed:
        raise ValueError('source terminal counts differ from approved adoption')
    if not set(final_raw).issubset(set(ledger_raw)):raise ValueError('source final raw is not bound in ledger')
    for metadata in (receipt,controller):
        if (metadata['root_requests']!=len(keys) or metadata['logical_requests_known']!=len(keys)
                or metadata['root_requests_complete']!=completed or metadata['terminal_windows']!=completed
                or metadata['pending_windows']!=states['queued'] or metadata['request_scope_complete']!=(completed==len(keys))):
            raise ValueError('source terminal counters do not match graph')
    if any(core.base.sha(source/name)!=h for name,h in hashes.items()):raise ValueError('source changed during adoption audit')
    return dict(metadata_sha256=hashes,response_inventory_sha256=core.base.digest(sorted(inventory)),
        complete_roots=completed,recorded_transport_attempts=len(transports),original_binding=old_binding)


def adopt(source,output,requests,old_binding,new_binding,*,expected_complete=111,expected_transports=113):
    source,output=Path(source),Path(output);core.separate_output(output,[source])
    if output.exists():raise ValueError('operator output already exists; use explicit resume')
    evidence=source_evidence(source,requests,old_binding,expected_complete=expected_complete,expected_transports=expected_transports)
    output.parent.mkdir(parents=True,exist_ok=True);temporary=Path(tempfile.mkdtemp(prefix='.capacity-adoption-',dir=output.parent))
    try:
        directories={'cache','attempts','attempt-responses','history'}
        filenames={'scope.json','checkpoint.json','request-windows.json','receipt.json','controller.json','progress.json',
            'source-migration.json','pending-repair.json','http-attempt-history.jsonl','run-history.jsonl','handle.json'}
        for item in source.iterdir():
            if item.is_dir() and item.name in directories:shutil.copytree(item,temporary/item.name)
            elif item.is_file() and item.name in filenames:shutil.copyfile(item,temporary/item.name)
        for path in temporary.rglob('*'):
            if path.is_file() and core.base.sha(path)!=core.base.sha(source/path.relative_to(temporary)):
                raise ValueError('adoption copy fingerprint mismatch')
        archive=temporary/'history/original-core-metadata';archive.mkdir(parents=True,exist_ok=True)
        for name in ('scope.json','checkpoint.json','receipt.json','controller.json','progress.json'):
            if (temporary/name).is_file():shutil.copyfile(temporary/name,archive/name)
        scope=core.base.annual.strict_json((temporary/'scope.json').read_bytes());scope.update(binding=new_binding,operator_policy=POLICY,
            original_binding=old_binding,original_core_source_unchanged=True)
        core.base.annual.write_private(temporary/'scope.json',scope)
        checkpoint=core.base.annual.strict_json((temporary/'checkpoint.json').read_bytes());checkpoint['binding']=new_binding
        core.base.annual.write_private(temporary/'checkpoint.json',checkpoint)
        ready=dict(status='operator-ready',binding=new_binding,active_workers=0,original_binding=old_binding)
        for name in ('receipt.json','controller.json','progress.json'):core.base.annual.write_private(temporary/name,ready)
        core.base.annual.write_private(temporary/'operator-migration.json',dict(policy=POLICY,source_evidence=evidence,
            original_binding=old_binding,new_binding=new_binding,original_core_source_unchanged=True,
            financial_queries_changed=False,original_source_modified=False))
        if source_evidence(source,requests,old_binding,expected_complete=expected_complete,expected_transports=expected_transports)!=evidence:
            raise ValueError('source changed while copying')
        os.chmod(temporary,0o700);temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary,ignore_errors=True);raise
    return evidence


def load_operator_plan(path):
    plan=core.base.annual.strict_json(Path(path).read_bytes())
    if (plan['policy']!=POLICY or plan['operator_sha256']!=core.base.sha(Path(__file__))
            or plan['source_core']['sha256']!=core.base.sha(HERE/'collect_economic_research_range.py')
            or plan['source_plan']['sha256']!=core.base.sha(HERE/'economic-research-range-plan.json')
            or plan['source_snapshot']['complete_roots']!=111 or plan['source_snapshot']['recorded_transport_attempts']!=113
            or plan['additional_logical_requests']!=0 or plan['repair_query_budget']!=0
            or plan['financial_queries_changed'] is not False or plan['investment_parameters_changed'] is not False):
        raise ValueError('capacity operator frozen policy/source changed')
    return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--capacity-per-request',action='store_true')
    parser.add_argument('--resume',action='store_true');parser.add_argument('--completion-gap',type=float,default=8.)
    parser.add_argument('--source-snapshot',type=Path,default=data_path('quant-research/experiments/factor-research/source-snapshots/research-range-111-terminal'))
    parser.add_argument('--output',type=Path,default=data_path('quant-research/experiments/factor-research/economic-research-range-capacity'))
    parser.add_argument('--policy-plan',type=Path,default=HERE/'economic-capacity-operator-plan.json')
    args=parser.parse_args()
    operator_plan=load_operator_plan(args.policy_plan)
    if not args.execute:
        print(json.dumps(dict(status='capacity-operator-policy',policy=POLICY,network_performed=False)));return
    if not args.capacity_per_request:raise ValueError('explicit capacity-per-request adoption required')
    if not math.isfinite(args.completion_gap) or args.completion_gap<8:raise ValueError('completion gap must be finite and at least8 seconds')
    plan_path=HERE/'economic-research-range-plan.json';plan,requests=core.load_plan(plan_path);original_graph=core.backend(requests)
    old_binding=dict(plan_sha256=core.base.sha(plan_path),collector_sha256=core.base.sha(HERE/'collect_economic_research_range.py'),
        helper_sha256=plan['helper_sha256'],graph_adaptation_sha256=original_graph.adaptation_sha256,
        requests_sha256=plan['requests_sha256'],anchor=plan['source_anchor'],seed=plan['seed'])
    root=data_path('quant-research/experiments/factor-research')
    if not args.output.resolve().is_relative_to(data_path('quant-research/experiments').resolve()):raise ValueError('private operator output required')
    core.separate_output(args.output,[args.source_snapshot,root/'source-snapshots',root/'economic-research-range'])
    lease_dir=root/'.capacity-operator-leases'/plan['requests_sha256'];lease_dir.mkdir(parents=True,exist_ok=True)
    lock=original_graph.acquire_lock(lease_dir)
    try:
        graph=backend(requests);identity=core.base.digest([plan['requests_sha256'],POLICY])
        core.base.claim_output(root/'.capacity-operator-claims',identity,args.output)
        migration_path=args.output/'operator-migration.json'
        if args.resume:
            migration=core.base.annual.strict_json(migration_path.read_bytes());old_evidence=migration['source_evidence']
        else:old_evidence=source_evidence(args.source_snapshot,requests,old_binding,expected_complete=111,expected_transports=113)
        if core.base.digest(old_evidence)!=operator_plan['source_snapshot']['evidence_sha256']:
            raise ValueError('approved111 source evidence changed')
        if graph.operator_adaptation_sha256!=operator_plan['operator_adaptation_sha256']:
            raise ValueError('capacity operator runtime adaptation changed')
        binding=dict(operator_policy=POLICY,operator_sha256=core.base.sha(Path(__file__)),original_core_sha256=core.base.sha(HERE/'collect_economic_research_range.py'),
            original_core_binding=old_binding,source_evidence=old_evidence,operator_adaptation_sha256=graph.operator_adaptation_sha256,
            operator_plan_sha256=core.base.sha(args.policy_plan))
        if args.resume:
            scope=core.base.annual.strict_json((args.output/'scope.json').read_bytes())
            if scope['binding']!=binding:raise ValueError('operator source/policy binding changed')
        else:adopt(args.source_snapshot,args.output,requests,old_binding,binding)
        token=os.environ.get('PERSONAL_QUANT_TUSHARE_TOKEN')
        if not token:
            if not sys.stdin.isatty():raise ValueError('existing card environment or hidden terminal required')
            token=getpass.getpass('既有中转卡（不回显、不保存）：')
        client=Client(token,args.output/'cache',requests,interval=args.completion_gap)
        result=collect(client,requests,args.output,max_requests=4896,binding=binding,resume=True)
        print(json.dumps({k:result[k] for k in ('status','root_requests_complete','unresolved_cap_roots','request_pages_observed','request_scope_complete')}))
        if not result['request_scope_complete']:raise SystemExit(1)
    finally:
        if lock.is_file() and json.loads(lock.read_text()).get('pid')==os.getpid():lock.unlink()


if __name__=='__main__':main()
