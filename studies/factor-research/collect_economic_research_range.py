"""研究公告窗采集合同迁移：复用114旧页与已核81行子页，只调度剩余请求。

BS限定20130101—20261023公告窗，CF保留合法默认页。已核未闭合页进入成熟
请求图的unresolved状态，继续独立根；其它错误仍停。没有offset或补窗预算。
"""

import argparse
from collections import Counter
import copy
import getpass
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
from quant_research.paths import data_path

HERE=Path(__file__).resolve().parent
loader=importlib.util.spec_from_file_location('research_range_frozen_base',HERE/'collect_economic_complement.py')
base=importlib.util.module_from_spec(loader);loader.loader.exec_module(base)
DEFAULT_ASSESS=base.pages.assess
OBSERVED=set(base.pages.OBSERVED)
CAP='observed-cap-page'
CAP_CACHE='unresolved_cap'
ANN_START='20130101'
ANN_END='20261023'


def make_requests(symbols):
    requests=base.make_requests(symbols)
    for q in requests:
        if q['api_name']=='balancesheet':q['params'].update(start_date=ANN_START,end_date=ANN_END)
    return requests


def request_validator(requests):
    allowed={base.annual.canonical(q) for q in requests}
    def validate(q):
        if base.annual.canonical(q) not in allowed:raise ValueError('outside fixed research-range requests')
    return validate


def assess(public,http,payload,headers):
    check=public if 'start_date' in public['params'] else dict(public,params=dict(public['params'],
        start_date='19000101',end_date='99991231'))
    status,scope=base.annual.assess(check,http,payload,headers)
    if status=='page_metadata_conflict':
        normalized,_=DEFAULT_ASSESS(public,http,payload,headers)
        if normalized in OBSERVED:return normalized,'observed-page-completeness-unknown'
    if status not in {'page_metadata_conflict','open_or_capped_page'}:return status,scope
    # Only completeness markers are removed for this check; identity, dates, pending,
    # partial, snapshot and schema errors must still fail before a cap can continue.
    stripped=copy.deepcopy(payload)
    for block in [stripped,stripped.get('data'),stripped.get('meta')]:
        if isinstance(block,dict):
            block.pop('count',None);block.pop('has_more',None)
    groups=base.annual.body_metadata(payload);items=payload.get('data',{}).get('items',[])
    if len(items)>public['params']['limit']:return 'response-limit-violation',scope
    clean,_=base.annual.assess(check,http,stripped,headers)
    marker=any(values.get('has_more') is True for values in groups.values()) or len(items)>=public['params']['limit']
    clean_cap=clean=='open_or_capped_page' and len(items)==public['params']['limit']
    if (clean in base.annual.OBSERVED or clean_cap) and marker:return CAP,'unresolved-cap-no-repair-query-budget'
    return status,scope


def normalized_status(raw):
    if raw.get('status') in {'network_or_transport_error','transport_close_error','response_too_large','nonjson_or_invalid_json'}:
        return raw['status']
    try:
        if raw.get('metadata_container_types',{}).get('meta','dict') not in {'dict','NoneType'}:return 'malformed_metadata'
        groups=raw['body_metadata'];data=dict(groups.get('data',{}),fields=raw['response_fields'],items=raw['items'])
        payload=dict(groups.get('top',{}),code=raw['provider_code'],data=data)
        if 'meta' in groups:payload['meta']=groups['meta']
        status=assess(raw['request'],raw['http_status'],payload,raw['response_headers'])[0]
        if status in OBSERVED|{CAP} and (type(raw.get('row_count')) is not int
                or raw['row_count']!=len(raw['items']) or raw.get('body_read_complete') is not True
                or type(raw.get('http_attempts')) is not int or raw['http_attempts']!=1
                or raw.get('full_financial_history_certified') is not False):
            return 'unresolved-response-metadata'
        return status
    except (ValueError,KeyError,TypeError,AttributeError):return 'unresolved-response-metadata'


def mapped_status(raw):
    status=normalized_status(raw)
    if status in OBSERVED:return 'success' if raw['row_count'] else 'empty'
    return CAP_CACHE if status==CAP else status


def cache_contract(value):
    normalized=normalized_status(value);status=mapped_status(value);api=value['request']['api_name']
    scope=('unresolved-cap' if normalized==CAP else 'observed-research-ann-window'
        if status in {'success','empty'} and api=='balancesheet' else 'default-period-unknown'
        if status in {'success','empty'} else 'unqualified-response')
    return dict(value,status=status,normalized_status=normalized,scope_status=scope)


ORIGINAL_WRITE=base.annual.write_private
def write_contract(path,value):
    # Publish the final classification atomically, including the narrow cap branch.
    # Raw responses have no observed_status and are written unchanged.
    if isinstance(value,dict) and 'observed_status' in value and 'source_response_path' in value:
        value=cache_contract(value)
    ORIGINAL_WRITE(path,value)
base.annual.write_private=write_contract


def backend(requests):
    """有限适配冻结请求图：只新增cap的unresolved分支，不复制执行引擎。"""
    graph=base.imported('research_range_isolated_graph',HERE/'collect_economic_inputs.py')
    validate=request_validator(requests)
    def statement(api,params,fields):
        q=dict(api_name=api,params=dict(params),fields=fields);validate(q);return q
    graph.statement_request=statement
    graph.validate_response=lambda item,public:(item['status'],{})
    source=inspect.getsource(graph.collect)
    marker='                if found=="potential_truncation":'
    if source.count(marker)!=1:raise ValueError('frozen graph cap insertion point changed')
    source=source.replace(marker,'                if found=="unresolved_cap":\n'
        '                    node["state"]="unresolved";node["status"]="unresolved-cap"\n'
        '                elif found=="potential_truncation":')
    validator=inspect.getsource(graph.validate_checkpoint_graph)
    marker="{'single-day-truncation','split-budget-exhausted'}"
    if validator.count(marker)!=1:raise ValueError('frozen graph unresolved validation changed')
    validator=validator.replace(marker,"{'single-day-truncation','split-budget-exhausted','unresolved-cap'}")
    graph.adaptation_sha256=base.digest([source,validator])
    exec(compile(source,'research-range-unresolved-collect','exec'),graph.__dict__)
    exec(compile(validator,'research-range-unresolved-validation','exec'),graph.__dict__)
    original=graph.validate_checkpoint_graph
    def check(nodes,qs):
        if any(n.get('parent') is not None or n.get('children') or n['state']=='split' for n in nodes.values()):
            raise ValueError('research-range contract has no child-query or split budget')
        original(nodes,qs)
    graph.validate_checkpoint_graph=check
    graph.SUCCESS=set(graph.SUCCESS)|{CAP_CACHE};graph.write=base.annual.write_private
    return graph


# This is a private module object. The on-disk frozen helper and its other callers
# retain their original default-page assessment.
base.pages.assess=assess


class Client(base.DefaultPageClient):
    def __init__(self,token,cache_dir,requests,**kwargs):
        symbols=sorted({q['params']['ts_code'] for q in requests})
        super().__init__(token,cache_dir,symbols,**kwargs)
        self.validate=request_validator(requests);self.graph=backend(requests)
    def failure_evidence(self,raw):
        if normalized_status(raw)==CAP:return dict(http_status=raw['http_status'],failure_class='known-incomplete-page')
        return super().failure_evidence(raw)
    def checked_cache(self,path,public):
        item=base.annual.strict_json(Path(path).read_bytes());self.validate(public)
        if any(item.get(k)!=v for k,v in public.items()):raise ValueError('research cache request fingerprint mismatch')
        raw_path=(self.output/item['source_response_path']).resolve()
        if not raw_path.is_relative_to(self.output.resolve()) or base.sha(raw_path)!=item['source_response_sha256']:
            raise ValueError('research raw fingerprint mismatch')
        raw=base.annual.strict_json(raw_path.read_bytes())
        if raw['request']!=public or raw['status']!=item['observed_status']:
            raise ValueError('research raw/observed identity mismatch')
        if any(item.get(k)!=v for k,v in raw.items() if k!='status'):
            raise ValueError('research cache/raw copied values differ')
        if item['normalized_status']!=normalized_status(raw) or item['status']!=mapped_status(raw):
            raise ValueError('research cache classification fingerprint mismatch')
        return item
    def fetch(self,api,params,fields,*,refresh=False):
        if self.stop_event.is_set():raise self.graph.CollectionStopped('collector already stopped')
        q=dict(api_name=api,params=dict(params),fields=fields);self.validate(q);path=self.cache_dir/(base.request_id(q)+'.json')
        if not path.is_file():
            recorded=[r for r in self.records if r.get('request_id')==base.request_id(q)
                and r['kind'] in {'transport-response','seed-reuse'}]
            if recorded:
                prior=recorded[-1];source=(self.output/prior['source_response_path']).resolve()
                if not source.is_relative_to(self.output.resolve()) or base.sha(source)!=prior['source_response_sha256']:
                    raise ValueError('durable response fingerprint changed before cache recovery')
                raw=base.annual.strict_json(source.read_bytes())
                if raw['request']!=q:raise ValueError('durable response request changed')
                item=dict(raw,**q,observed_status=raw['status'],source_response_path=prior['source_response_path'],
                    source_response_sha256=prior['source_response_sha256'],attempts=0,http_attempt_log=[],
                    recovered_from_durable_response=True,default_date_range_certified=False)
                base.annual.write_private(path,cache_contract(item))
        if path.is_file():
            cached=self.checked_cache(path,q)
            if cached['status'] in {'success','empty',CAP_CACHE}:
                return dict(cached,_collection_fetch=dict(cache_reused=True,http_attempts=0))
        if self.rate['transport_attempts_this_run']>=4897:raise ValueError('research-range transport budget exhausted')
        result=super().fetch(api,params,fields,refresh=refresh)
        raw_path=self.output/result['source_response_path'];raw=base.annual.strict_json(raw_path.read_bytes())
        normalized=normalized_status(raw);result=cache_contract(result)
        if normalized==CAP:
            # The frozen client stops after any unqualified page. This exact,
            # reassessed cap is a pending repair, so independent roots may proceed.
            self.stop_event.clear();self.rate['phase']='idle';self.rate['stop_reason']=None
        base.annual.write_private(path,{k:v for k,v in result.items() if k!='_collection_fetch'})
        return result


def seed_cache(client,path,*,expected_sha):
    path=Path(path)
    if base.sha(path)!=expected_sha:raise ValueError('approved seed raw fingerprint changed')
    raw=base.annual.strict_json(path.read_bytes());q=raw['request'];client.validate(q)
    if normalized_status(raw) not in OBSERVED:raise ValueError('seed is not a qualified bounded observation')
    key=base.request_id(q);target=client.cache_dir/(key+'.json')
    if target.is_file():
        cached=client.checked_cache(target,q)
        if cached['source_response_sha256']!=expected_sha:raise ValueError('seed cache does not reference approved original bytes')
        return
    relative=Path('attempts')/key/('seed__'+expected_sha+'.json');destination=client.output/relative
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.is_file():
        if base.sha(destination)!=expected_sha:raise ValueError('existing seed copy fingerprint changed')
    else:
        descriptor=os.open(destination,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        with os.fdopen(descriptor,'wb') as handle:handle.write(path.read_bytes());handle.flush();os.fsync(handle.fileno())
    item=dict(raw,**q,status=mapped_status(raw),observed_status=raw['status'],normalized_status=normalized_status(raw),
        source_response_path=relative.as_posix(),source_response_sha256=expected_sha,attempts=0,http_attempt_log=[],
        seed_reused=True,scope_status='observed-research-ann-window',default_date_range_certified=False)
    base.annual.write_private(target,item)
    client.record(dict(kind='seed-reuse',request_id=key,source_response_path=relative.as_posix(),
        source_response_sha256=expected_sha,observed_status=raw['status'],new_transport_attempts=0))


def counter_audit(parent,child):
    q=child['request'];fields=q['fields'].split(',');low=q['params']['start_date'];high=q['params']['end_date']
    def projected(raw):
        rows=[dict(zip(raw['response_fields'],r)) for r in raw['items']]
        return Counter(base.annual.canonical([r[f] for f in fields]) for r in rows if low<=str(r['ann_date'])<=high)
    a,b=projected(parent),projected(child)
    return dict(exact_multiset_equal=a==b,bounded_rows=sum(b.values()),parent_research_rows=sum(a.values()),
        parent_only=sum((a-b).values()),bounded_only=sum((b-a).values()),
        counter_sha256=base.digest(sorted(b.items())),parent_full_history_certified=False)


def collect(client,requests,output,*,max_requests,binding=None,resume=False):
    output=Path(output);client.allow_failed_resume=resume
    checkpoint=output/'checkpoint.json'
    if checkpoint.is_file():
        saved=base.annual.strict_json(checkpoint.read_bytes())
        for node in saved['nodes'].values():
            path=client.cache_dir/(base.request_id(node['public'])+'.json')
            if node['state'] in {'complete','failed','unresolved'} and (not path.is_file() or base.sha(path)!=node.get('response_sha256')):
                raise ValueError('research checkpoint data fingerprint changed')
            if path.is_file():
                cached=client.checked_cache(path,node['public'])
                if node['state']=='complete' and cached['status'] not in {'success','empty'}:raise ValueError('cap cannot be complete')
                if node['state']=='unresolved' and cached['status']!=CAP_CACHE:raise ValueError('unresolved raw is not a cap')
                if node['state']=='failed' and cached['status'] in {'success','empty',CAP_CACHE}:raise ValueError('observed page cannot be failed')
                if cached['status'] not in {'success','empty',CAP_CACHE} and not resume:raise ValueError('failed research page requires explicit resume')
    result=client.graph.collect(client,requests,tmp_output=output,max_requests=max_requests,workers=1,
        binding=binding,resume_failed=resume,operating=dict(completion_gap_seconds=client.wire.interval,
            cooperative_rate_limit=client.cooperative,repair_query_budget=0))
    saved=base.annual.strict_json(checkpoint.read_bytes());repair=[]
    for key,node in saved['nodes'].items():
        if node['state']=='unresolved':
            item=client.checked_cache(client.cache_dir/(key+'.json'),node['public'])
            repair.append(dict(request_id=key,request=node['public'],state='pending-repair',
                canonical_request_id=base.request_id(dict(node['public'],params={k:v for k,v in node['public']['params'].items()
                    if k not in {'start_date','end_date'}})),
                source_response_path=item['source_response_path'],source_response_sha256=item['source_response_sha256'],
                repair_queries_scheduled=0,full_financial_history_certified=False))
    result.update(unresolved_cap_roots=len(repair),request_pages_observed=result['root_requests_complete']+len(repair),
        research_ann_windows_observed=sum(n['state']=='complete' and n['public']['api_name']=='balancesheet' for n in saved['nodes'].values()),
        default_pages_observed=sum(n['state']=='complete' and n['public']['api_name']=='cashflow' for n in saved['nodes'].values()),
        full_financial_history_certified=False,repair_query_budget=0)
    base.annual.write_private(output/'pending-repair.json',repair)
    base.annual.write_private(output/'receipt.json',result);base.annual.write_private(output/'controller.json',result)
    base.annual.write_private(output/'progress.json',result)
    return result


def load_plan(path):
    plan=base.annual.strict_json(Path(path).read_bytes());requests=make_requests(plan['symbols'])
    if (len(plan['symbols'])!=816 or len(set(plan['symbols']))!=816 or len(requests)!=4896
            or plan['symbols_count']!=816 or base.digest(plan['symbols'])!=plan['symbols_sha256']
            or base.digest(requests)!=plan['requests_sha256'] or plan['new_unique_requests']!=4895
            or plan['max_transport_attempts_per_run']!=4897 or plan['repair_query_budget']!=0
            or plan['source_anchor']['complete_roots']!=114 or plan['seed']['row_count']!=81
            or plan['logical_requests']!=4896 or plan['ann_start']!=ANN_START or plan['ann_end']!=ANN_END
            or plan['endpoint']!=base.annual.ENDPOINT or plan['workers']!=1 or plan['completion_gap_seconds']!=8
            or plan['limit']!=1000 or plan['fields']!={k:list(v) for k,v in base.FIELDS.items()}
            or plan['apis']!=list(base.FIELDS) or plan['report_types']!=list(base.TYPES)
            or plan['seed']['request_id']!=base.request_id(requests[0])
            or plan['seed']['request_id']==plan['seed']['parent_request_id']
            or plan['seed']['counter_audit']['exact_multiset_equal'] is not True
            or plan['seed']['counter_audit']['bounded_rows']!=81 or plan['seed']['counter_audit']['parent_research_rows']!=81
            or plan['seed']['counter_audit']['parent_only']!=0 or plan['seed']['counter_audit']['bounded_only']!=0
            or any(plan[k] is not False for k in ('automatic_pagination','automatic_restart','full_financial_history_certified',
                'investment_parameters_changed','computed_ic','computed_strategy_returns','official_budget_approved'))):
        raise ValueError('research-range frozen scope changed')
    for name,h in plan['helper_sha256'].items():
        if base.sha(ROOT/name)!=h:raise ValueError('research-range frozen helper changed')
    if backend(requests).adaptation_sha256!=plan['graph_adaptation_sha256']:raise ValueError('graph adaptation changed')
    return plan,requests


def load_sources(plan,source_dir,seed_dir):
    full=base.imported('research_range_frozen_full_reader',HERE/'build_economic_full_panel.py')
    old_plan_path=ROOT/plan['source_anchor']['plan_path'];old_plan=base.annual.strict_json(old_plan_path.read_bytes())
    if base.sha(old_plan_path)!=plan['source_anchor']['plan_sha256']:raise ValueError('original complement plan changed')
    binding=full.expected_binding(old_plan,base.sha(old_plan_path),base.sha(HERE/'collect_economic_complement.py'))
    symbols=[s[-2:]+s[:6] for s in old_plan['symbols']]
    source=full.load_complement_snapshot(source_dir,old_plan,symbols,expected_scope_binding=binding)
    if source['fingerprints']!=plan['source_anchor']['fingerprints'] or source['coverage']['complete_roots']!=114:
        raise ValueError('114 terminal snapshot changed')
    windows=base.annual.strict_json((Path(source_dir)/'request-windows.json').read_bytes())
    old_success=[n for n in windows if n['state']=='complete'];remaining=[n for n in windows if n['state']!='complete']
    pending_symbols=sorted({n['public']['params']['ts_code'] for n in remaining})
    if (len(remaining)!=4896 or pending_symbols!=plan['symbols'] or len(old_success)!=114
            or base.digest(sorted(n['request_id'] for n in old_success))!=plan['source_anchor']['complete_request_ids_sha256']):
        raise ValueError('remaining canonical scope differs from114 anchor')
    seed_dir=Path(seed_dir);raw_path=seed_dir/'response.json'
    for name,h in plan['seed']['evidence_sha256'].items():
        if base.sha(seed_dir/name)!=h:raise ValueError('bounded seed evidence changed')
    child=base.annual.strict_json(raw_path.read_bytes());seed=plan['seed'];old_nodes={n['request_id']:n for n in windows}
    node=old_nodes[seed['parent_request_id']]
    cache=base.annual.strict_json((Path(source_dir)/'cache'/(node['request_id']+'.json')).read_bytes())
    parent_path=Path(source_dir)/cache['source_response_path'];parent=base.annual.strict_json(parent_path.read_bytes())
    if (node['state']!='failed' or normalized_status(parent)!=CAP or base.sha(parent_path)!=seed['parent_raw_sha256']
            or child['request_id']!=seed['request_id'] or child['request']!=make_requests(plan['symbols'])[0]
            or child['row_count']!=81 or normalized_status(child) not in OBSERVED
            or counter_audit(parent,child)!=seed['counter_audit']):
        raise ValueError('bounded seed/parent Counter lineage is unqualified')
    return dict(source=source,old_success=old_success,remaining=remaining,seed_raw=raw_path)


def separate_output(output,sources):
    if any(Path(output).resolve().is_relative_to(Path(p).resolve()) for p in sources):
        raise ValueError('research output overlaps immutable source evidence')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--resume',action='store_true')
    parser.add_argument('--cooperative-rate-limit',action='store_true');parser.add_argument('--completion-gap',type=float,default=8.)
    parser.add_argument('--plan',type=Path,default=HERE/'economic-research-range-plan.json')
    parser.add_argument('--source-snapshot',type=Path);parser.add_argument('--seed-directory',type=Path)
    parser.add_argument('--output',type=Path,default=data_path('quant-research/experiments/factor-research/economic-research-range'))
    args=parser.parse_args();plan,requests=load_plan(args.plan)
    if not math.isfinite(args.completion_gap) or args.completion_gap<8:raise ValueError('completion gap must be finite and at least8 seconds')
    if not args.execute:
        print(json.dumps(dict(status='registered-research-range-plan',logical_requests=4896,new_unique_requests=4895,
            max_transport_attempts_per_run=4897,network_performed=False)));return
    root=data_path('quant-research/experiments/factor-research')
    source_dir=args.source_snapshot or root/plan['source_anchor']['dataset']
    seed_dir=args.seed_directory or root/plan['seed']['dataset']
    sources=load_sources(plan,source_dir,seed_dir)
    if not args.output.resolve().is_relative_to(data_path('quant-research/experiments').resolve()):raise ValueError('private research output required')
    separate_output(args.output,[source_dir,seed_dir,root/'source-snapshots',root/'economic-default-complement',root/'next-economic-collection'])
    if args.output.exists() and any(args.output.iterdir()) and not (args.output/'scope.json').is_file():raise ValueError('existing foreign evidence must not be modified')
    args.output.mkdir(parents=True,exist_ok=True);os.chmod(args.output,0o700)
    graph=backend(requests);lock=graph.acquire_lock(args.output)
    try:
        binding=dict(plan_sha256=base.sha(args.plan),collector_sha256=base.sha(Path(__file__)),
            helper_sha256=plan['helper_sha256'],graph_adaptation_sha256=graph.adaptation_sha256,
            requests_sha256=plan['requests_sha256'],anchor=plan['source_anchor'],seed=plan['seed'])
        base.ensure_scope(args.output/'scope.json',dict(binding=binding,root_requests=4896,new_unique_requests=4895,
            max_transport_attempts_per_run=4897,full_financial_history_certified=False,repair_query_budget=0))
        token=os.environ.get('PERSONAL_QUANT_TUSHARE_TOKEN')
        if not token:
            if not sys.stdin.isatty():raise ValueError('hidden terminal or existing credential environment required')
            token=getpass.getpass('既有Datahubco凭据（不回显、不保存）：')
        base.claim_output(root/'.economic-research-range-claims',plan['requests_sha256'],args.output)
        client=Client(token,args.output/'cache',requests,cooperative=args.cooperative_rate_limit,interval=args.completion_gap)
        seed_cache(client,sources['seed_raw'],expected_sha=plan['seed']['evidence_sha256']['response.json'])
        mapping=[]
        for node in sources['old_success']:
            cached=base.annual.strict_json((Path(source_dir)/'cache'/(node['request_id']+'.json')).read_bytes())
            mapping.append(dict(canonical_request_id=node['request_id'],request=node['public'],source_state='reused-qualified-default-page',
                cache_sha256=node['response_sha256'],source_response_path=cached['source_response_path'],
                source_response_sha256=cached['source_response_sha256'],scope_status='default-period-unknown'))
        for q in requests:
            canonical=dict(q,params={k:v for k,v in q['params'].items() if k not in {'start_date','end_date'}})
            mapping.append(dict(canonical_request_id=base.request_id(canonical),request_id=base.request_id(q),
                request=q,request_contract='research-ann-window' if q['api_name']=='balancesheet' else 'default-page',
                initial_source_state='seed-reuse' if base.request_id(q)==plan['seed']['request_id'] else 'planned'))
        original_ids={n['request_id'] for n in sources['old_success']+sources['remaining']}
        if len(mapping)!=5010 or {m['canonical_request_id'] for m in mapping}!=original_ids:
            raise ValueError('migration does not account for every original canonical requirement')
        base.ensure_scope(args.output/'source-migration.json',dict(anchor=plan['source_anchor'],seed=plan['seed'],
            mappings=mapping,original_5010_graph_modified=False,parent_full_history_certified=False))
        result=collect(client,requests,args.output,max_requests=4896,binding=binding,resume=args.resume)
        print(json.dumps({k:result[k] for k in ('status','root_requests_complete','unresolved_cap_roots','request_pages_observed','request_scope_complete')}))
        if not result['request_scope_complete']:raise SystemExit(1)
    finally:
        if lock.is_file() and json.loads(lock.read_text()).get('pid')==os.getpid():lock.unlink()


if __name__=='__main__':main()
