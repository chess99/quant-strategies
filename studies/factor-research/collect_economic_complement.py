"""835个固定未采证券的5010个默认页；独立输出，不恢复旧8418宽窗口。

HTTP与默认页检查复用冻结样例，checkpoint/历史复用隔离导入的成熟请求图。
串行且全局在关闭响应后至少8秒发起；页面已取回不代表默认期间或历史完整。
默认首429即停；显式合作模式最多承受本run三个429，不自动另起运行。
"""

import argparse
from collections import defaultdict
from datetime import datetime,timedelta,timezone
import getpass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
from quant_research.paths import data_path

HERE=Path(__file__).resolve().parent


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


pages=imported('complement_default_pages',HERE/'probe_economic_default_pages.py')
annual=pages.annual
FIELDS=annual.FIELDS
TYPES=('1','4','5')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(annual.canonical(value).encode()).hexdigest()
def request_id(public):return annual.request_id(public)


def make_requests(symbols):
    return [dict(api_name=api,params=dict(ts_code=symbol,report_type=kind,limit=1000),fields=','.join(FIELDS[api]))
        for symbol in symbols for api in FIELDS for kind in TYPES]


def request_validator(symbols):
    permitted={annual.canonical(q) for q in make_requests(symbols)}
    def validate(public):
        if annual.canonical(public) not in permitted:raise ValueError('outside fixed complement default-page scope')
    return validate


def load_plan(path,*,legacy=None,initial=None):
    plan=json.loads(Path(path).read_text());legacy=Path(legacy or data_path('quant-research/experiments/factor-research/next-economic-collection'))
    initial=Path(initial or data_path('quant-research/experiments/factor-research/initial-panel'))
    source=plan['source_universe'];registry=ROOT/source['path']
    if sha(registry)!=source['sha256']:raise ValueError('registered historical universe fingerprint changed')
    full=sorted(json.loads(registry.read_text())['symbols'])
    if len(full)!=1403 or len(set(full))!=1403 or source['symbol_count']!=1403:raise ValueError('registered1403 scope changed')
    old=plan['legacy_scope'];windows=legacy/'request-windows.json'
    if sha(windows)!=old['request_windows_sha256']:raise ValueError('legacy window fingerprint changed')
    nodes=json.loads(windows.read_text());groups=defaultdict(list);inventory=[]
    for node in nodes:
        groups[node['public']['params']['ts_code']].append(node)
        if node.get('response_sha256'):
            if sha(legacy/'cache'/(node['request_id']+'.json'))!=node['response_sha256']:
                raise ValueError('legacy data fingerprint changed')
            inventory.append((node['request_id'],node['response_sha256']))
    complete=sorted(s for s,v in groups.items() if len(v)==6 and all(n['state']=='complete' and n['status'] in {'success','empty'} for n in v))
    symbols=sorted(set(full)-set(complete))
    if (len(complete)!=568 or old['complete_symbol_count']!=568 or digest(complete)!=old['complete_symbols_sha256']
            or digest(sorted(inventory))!=old['response_inventory_sha256'] or len(symbols)!=835
            or plan['symbol_count']!=835 or symbols!=plan['symbols'] or digest(symbols)!=plan['symbols_sha256']):
        raise ValueError('835 complement differs from immutable complete568 source')
    expected=make_requests(symbols)
    if (plan['endpoint']!=annual.ENDPOINT or plan['root_requests']!=5010 or plan['max_logical_requests']!=5010
            or plan['workers']!=1 or plan['completion_gap_seconds']!=8 or plan['limit']!=1000
            or plan['max_transport_attempts_per_run']!=5012 or plan['apis']!=list(FIELDS)
            or plan['report_types']!=list(TYPES) or plan['request_parameters']!=['ts_code','report_type','limit']
            or plan['fields']!={k:list(v) for k,v in FIELDS.items()} or digest(expected)!=plan['requests_sha256']
            or any(plan[k] is not False for k in ('complete_history_certified','default_date_range_certified',
                'automatic_pagination','automatic_restart'))):
        raise ValueError('default-page plan differs from registered5010 requests')
    for name,h in plan['helper_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('frozen helper fingerprint changed')
    accepted=plan['initial_input'];accept=ROOT/'studies/factor-research/inputs/initial-panel-acceptance.json'
    if (sha(initial/'summary.json')!=accepted['summary_sha256'] or sha(accept)!=accepted['acceptance_sha256']
            or json.loads((initial/'summary.json').read_text())['run_signature']!=accepted['run_signature']):
        raise ValueError('accepted initial input fingerprint changed')
    return plan,symbols


def backend(symbols):
    graph=imported('complement_isolated_graph',HERE/'collect_economic_inputs.py')
    validate=request_validator(symbols)
    def statement(api,params,fields):
        public=dict(api_name=api,params=dict(params),fields=fields);validate(public);return public
    graph.statement_request=statement
    graph.validate_response=lambda item,public:(item['status'],{})
    original=graph.validate_checkpoint_graph
    def validate_graph(nodes,requests):
        if any(n.get('parent') is not None or n.get('children') or n['state'] in {'split','unresolved'} for n in nodes.values()):
            raise ValueError('default-page complement cannot split or add request nodes')
        original(nodes,requests)
    graph.validate_checkpoint_graph=validate_graph;graph.write=annual.write_private
    return graph


class CompletionTransport:
    """所有一次性HTTP客户端共享前一响应关闭时点。"""
    def __init__(self,stop,*,transport=None,clock=time.monotonic,sleep=time.sleep,interval=8.):
        if not math.isfinite(interval) or interval<8:raise ValueError('finite completion gap must be at least8 seconds')
        self.stop=stop;self.transport=transport;self.clock=clock;self.sleep=sleep;self.interval=interval;self.ended=None
    def __call__(self,*args,**kwargs):
        if self.stop.is_set():raise RuntimeError('collection stopped')
        if self.ended is not None:
            delay=max(0.,self.interval-(self.clock()-self.ended))
            if delay:
                if self.sleep is time.sleep:
                    if self.stop.wait(delay):raise RuntimeError('collection stopped')
                else:self.sleep(delay)
        if self.stop.is_set():raise RuntimeError('collection stopped')
        session=None
        try:
            if self.transport is None:
                import requests
                session=requests.Session();session.trust_env=False;transport=session.post
            else:transport=self.transport
            response=transport(*args,**kwargs)
        except Exception:
            if session is not None:session.close()
            self.ended=self.clock();raise
        owner=self
        class Reply:
            status_code=response.status_code
            headers=getattr(response,'headers',{})
            closed=False
            def iter_content(self,**kwargs):yield from response.iter_content(**kwargs)
            def close(self):
                if self.closed:return
                self.closed=True
                try:response.close()
                finally:
                    if session is not None:session.close()
                    owner.ended=owner.clock()
        return Reply()


class DefaultPageClient:
    def __init__(self,token,cache_dir,symbols,*,transport=None,clock=time.monotonic,sleep=time.sleep,cooperative=False,interval=8.):
        self.token=token;self.cache_dir=Path(cache_dir);self.output=self.cache_dir.parent;self.symbols=list(symbols)
        self.validate=request_validator(symbols);self.stop_event=threading.Event();self.graph=backend(symbols)
        self.clock=clock;self.sleep=sleep;self.cooperative=cooperative;self.allow_failed_resume=False
        self.wire=CompletionTransport(self.stop_event,transport=transport,clock=clock,sleep=sleep,interval=interval)
        self.rate=dict(enabled=cooperative,http_429_count=0,phase='idle',stop_reason=None,transport_attempts_this_run=0)
        self.ledger=self.output/'http-attempt-history.jsonl';self.records=[]
        if self.ledger.is_file():
            self.records=[annual.strict_json(line) for line in self.ledger.read_text().splitlines()]
        self.total=sum(r['kind']=='transport-response' for r in self.records)
    def rate_limit_status(self):return dict(self.rate,transport_attempts_total=self.total)
    def record(self,value):
        self.output.mkdir(parents=True,exist_ok=True)
        with self.ledger.open('a') as handle:
            handle.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n');handle.flush();os.fsync(handle.fileno())
        self.records.append(value)
    def checked_cache(self,path,public):
        item=annual.strict_json(Path(path).read_bytes())
        if any(item.get(k)!=v for k,v in public.items()):raise ValueError('cache request fingerprint mismatch')
        raw_path=(self.output/item['source_response_path']).resolve()
        if not raw_path.is_relative_to(self.output.resolve()) or sha(raw_path)!=item['source_response_sha256']:
            raise ValueError('raw response fingerprint mismatch')
        raw=annual.strict_json(raw_path.read_bytes())
        if raw['request']!=public or raw['status']!=item['observed_status']:
            raise ValueError('raw request/observed status fingerprint mismatch')
        if any(item.get(k)!=v for k,v in raw.items() if k!='status'):
            raise ValueError('cached observed data fingerprint mismatch')
        expected=('success' if raw['row_count'] else 'empty') if raw['status'] in pages.OBSERVED else raw['status']
        if item['status']!=expected:raise ValueError('cache status fingerprint mismatch')
        return item
    def failure_evidence(self,raw):
        body=json.dumps(dict(code=raw.get('provider_code'),msg=raw.get('private_diagnostic',{}).get('msg',''))).encode()
        evidence=self.graph.http_failure_evidence(raw.get('http_status',0),raw.get('response_headers',{}),body)
        if 'http_status' not in raw:evidence['failure_class']='transport-no-response'
        message=raw.get('private_diagnostic',{}).get('msg','').lower()
        if evidence['failure_class'] not in self.graph.ACCESS_FAILURES and re.search(r'upstream.{0,40}scheduling.{0,30}capacity|上游.{0,20}调度.{0,20}容量',message):
            evidence['failure_class']='upstream-scheduling-capacity'
        return evidence
    def fetch(self,api,params,fields,*,refresh=False):
        if self.stop_event.is_set():raise self.graph.CollectionStopped('collector already stopped')
        public=dict(api_name=api,params=dict(params),fields=fields);self.validate(public);key=request_id(public)
        target=self.cache_dir/(key+'.json')
        if target.is_file() and not refresh:
            cached=self.checked_cache(target,public)
            if cached['status'] in {'success','empty'}:
                return dict(cached,_collection_fetch=dict(cache_reused=True,http_attempts=0))
            if not self.allow_failed_resume:raise ValueError('failed cached page requires explicit resume')
        logs=[];attempts=0
        while not self.stop_event.is_set():
            if self.rate['transport_attempts_this_run']>=5012:raise ValueError('registered per-run transport attempt budget exhausted')
            raw=annual.AnnualProbeClient(self.token,transport=self.wire,request_validator=self.validate,
                response_assessor=pages.assess,max_requests=1,monotonic=self.clock,sleep=self.sleep).fetch(public)
            attempts+=1;self.total+=1;self.rate['transport_attempts_this_run']+=1
            fingerprint=digest(raw);relative=Path('attempts')/key/('{:06d}__{}.json'.format(self.total,fingerprint))
            annual.write_private(self.output/relative,raw)
            evidence=self.failure_evidence(raw) if raw['status'] not in pages.OBSERVED else None
            event=dict(kind='transport-response',request_id=key,recorded_at_utc=annual.now(),
                observed_status=raw['status'],source_response_path=relative.as_posix(),source_response_sha256=sha(self.output/relative))
            if 'http_status' in raw:event['http_status']=raw['http_status']
            if evidence:event['failure_evidence']=evidence
            self.record(event);logs.append(event)
            status=('success' if raw['row_count'] else 'empty') if raw['status'] in pages.OBSERVED else raw['status']
            item=dict(raw,**public,status=status,observed_status=raw['status'],source_response_path=relative.as_posix(),
                source_response_sha256=event['source_response_sha256'],attempts=attempts,http_attempt_log=list(logs),
                fetched_at_utc=raw['response_closed_at_utc'],default_date_range_certified=False)
            if evidence:item['http_failure_evidence']=evidence
            annual.write_private(target,item)  # 先保存失败，退避中断也不会丢失本次响应。
            if raw['status'] in pages.OBSERVED:break
            if raw.get('http_status')!=429:break
            self.rate['http_429_count']+=1;count=self.rate['http_429_count']
            if any(values.get(flag) is True for values in raw.get('body_metadata',{}).values()
                    for flag in ('partial','pending','backfill_pending','has_more')):
                self.rate['stop_reason']='partial-pending-or-open-response';break
            if evidence['failure_class'] in self.graph.ACCESS_FAILURES:
                self.rate['stop_reason']='access-or-subscription-failure';break
            if not self.cooperative:self.rate['stop_reason']='first-429-default-stop';break
            if count>=3:self.rate['stop_reason']='run-429-budget-exhausted';break
            if attempts>=3:self.rate['stop_reason']='fetch-attempt-budget-exhausted';break
            delay=evidence.get('retry_after_seconds')
            if delay is None and evidence.get('retry_after_utc'):
                delay=max(0.,(datetime.fromisoformat(evidence['retry_after_utc'])-datetime.now(timezone.utc)).total_seconds())
            if evidence.get('retry_after_present') and delay is None:self.rate['stop_reason']='unparseable-retry-after';break
            delay=max(float(delay or 0.),30.*2**(count-1))
            if delay>900:self.rate['stop_reason']='retry-after-exceeds-operating-wait-budget';break
            self.rate.update(phase='backoff',next_retry_at_utc=(datetime.now(timezone.utc)+timedelta(seconds=delay)).isoformat())
            self.record(dict(kind='backoff-started',request_id=key,planned_wait_seconds=delay,run_429_count=count))
            started=self.clock()
            if self.sleep is time.sleep:interrupted=self.stop_event.wait(delay)
            else:self.sleep(delay);interrupted=self.stop_event.is_set()
            self.record(dict(kind='backoff-interrupted' if interrupted else 'backoff-completed',request_id=key,
                actual_wait_seconds=self.clock()-started,run_429_count=count))
            self.rate['phase']='idle';self.rate.pop('next_retry_at_utc',None)
        if item['status'] not in {'success','empty'}:
            self.rate['phase']='stopped';self.stop_event.set()
        return dict(item,_collection_fetch=dict(cache_reused=False,http_attempts=attempts))


def collect_pages(client,requests,output,*,max_requests,resume=False,binding=None):
    graph=client.graph;output=Path(output);client.allow_failed_resume=resume
    checkpoint=output/'checkpoint.json'
    if checkpoint.is_file():
        saved=annual.strict_json(checkpoint.read_bytes())
        for node in saved['nodes'].values():
            target=client.cache_dir/(request_id(node['public'])+'.json')
            if node['state'] in {'complete','failed'}:
                if not target.is_file() or sha(target)!=node.get('response_sha256'):
                    raise ValueError('checkpoint data fingerprint changed; do not re-request completed pages')
            if target.is_file():
                cached=client.checked_cache(target,node['public'])
                if cached['status'] not in {'success','empty'} and not resume:
                    raise ValueError('failed response requires explicit resume')
    return graph.collect(client,requests,tmp_output=output,max_requests=max_requests,workers=1,
        binding=binding,resume_failed=resume,operating=dict(workers=1,completion_gap_seconds=client.wire.interval,
            cooperative_rate_limit=client.cooperative,default_date_range_certified=False))


def claim_output(root,request_set_hash,output):
    path=Path(root)/(request_set_hash+'.json');value=dict(request_set_sha256=request_set_hash,output=str(Path(output).resolve()))
    try:annual.exclusive_record(path,value)
    except FileExistsError:
        if annual.strict_json(path.read_bytes())!=value:raise ValueError('plan is already bound to another output')


def ensure_scope(path,value):
    """只首建完整scope；拒绝源码或计划漂移，不先覆盖旧运行来源。"""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file():
        if annual.strict_json(path.read_bytes())!=value:raise ValueError('scope source/input fingerprint changed')
        return False
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix='.scope-',delete=False) as handle:
        temporary=Path(handle.name);os.chmod(temporary,0o600)
        json.dump(value,handle,ensure_ascii=False,allow_nan=False);handle.write('\n');handle.flush();os.fsync(handle.fileno())
    try:
        try:os.link(temporary,path);return True
        except FileExistsError:
            if annual.strict_json(path.read_bytes())!=value:raise ValueError('scope source/input fingerprint changed')
            return False
    finally:temporary.unlink()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--resume',action='store_true')
    parser.add_argument('--cooperative-rate-limit',action='store_true');parser.add_argument('--completion-gap',type=float,default=8.)
    parser.add_argument('--plan',type=Path,default=HERE/'economic-complement-collection-plan.json')
    parser.add_argument('--output',type=Path,default=data_path('quant-research/experiments/factor-research/economic-default-complement'))
    args=parser.parse_args();plan,symbols=load_plan(args.plan)
    if not math.isfinite(args.completion_gap) or args.completion_gap<8:raise ValueError('completion gap must be finite and at least8 seconds')
    requests=make_requests(symbols)
    if not args.execute:
        print(json.dumps(dict(status='registered-complement-plan',symbols=len(symbols),root_requests=len(requests),network_performed=False)));return
    if not args.output.resolve().is_relative_to(data_path('quant-research/experiments').resolve()):raise ValueError('private output required')
    if args.output.exists() and any(args.output.iterdir()) and not (args.output/'scope.json').is_file():
        raise ValueError('existing non-complement evidence directory must not be modified')
    args.output.mkdir(parents=True,exist_ok=True);os.chmod(args.output,0o700);graph=backend(symbols);lock=graph.acquire_lock(args.output)
    try:
        plan_hash=sha(args.plan)
        binding=dict(plan_sha256=plan_hash,collector_sha256=sha(Path(__file__)),helpers=plan['helper_sha256'],
            symbols_sha256=plan['symbols_sha256'],requests_sha256=plan['requests_sha256'],legacy_scope=plan['legacy_scope'],
            initial_input=plan['initial_input'])
        ensure_scope(args.output/'scope.json',dict(binding=binding,root_requests=5010,max_logical_requests=5010,
            full_financial_history_certified=False,default_date_range_certified=False,old_collection_modified=False))
        token=os.environ.get('PERSONAL_QUANT_TUSHARE_TOKEN')
        if not token:
            if not sys.stdin.isatty():raise ValueError('hidden terminal or existing credential environment required')
            token=getpass.getpass('既有Datahubco凭据（不回显、不保存）：')
        claim_output(data_path('quant-research/experiments/factor-research/.economic-complement-claims'),
            plan['requests_sha256'],args.output)
        client=DefaultPageClient(token,args.output/'cache',symbols,cooperative=args.cooperative_rate_limit,interval=args.completion_gap)
        result=collect_pages(client,requests,args.output,max_requests=5010,resume=args.resume,binding=binding)
        print(json.dumps({k:result[k] for k in ('status','root_requests_complete','root_requests','request_scope_complete')}))
        if not result['request_scope_complete']:raise SystemExit(1)
    finally:
        if lock.is_file() and json.loads(lock.read_text()).get('pid')==os.getpid():lock.unlink()


if __name__=='__main__':main()
