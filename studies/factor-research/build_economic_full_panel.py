"""从终态来源构建独立full经济输入；默认只显示计划，不读取运行中的补集。

旧568明确响应与新835默认页按原1403身份组合，缺采格保留。原始财报行不按
公告年份或研究截止预删；复用冻结经济引擎处理ann/f_ann、披露屏障及观察时点。
不覆盖prefix面板，不读标签或释放收益统计。
"""

import argparse
from collections import Counter,defaultdict
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
from quant_research.paths import data_path

HERE=Path(__file__).resolve().parent


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


old=imported('full_panel_frozen_builder',HERE/'build_economic_panel.py')
complement=imported('full_panel_complement_contract',HERE/'collect_economic_complement.py')
SOURCE_FILES=('studies/factor-research/build_economic_full_panel.py',)+old.SOURCE_FILES+(
    'studies/factor-research/collect_economic_complement.py',
    'studies/factor-research/probe_economic_annual_contract.py',
    'studies/factor-research/probe_economic_default_pages.py')
TERMINAL={'request-scope-complete','stopped-on-access-or-input-failure','request-scope-incomplete'}


def expected_binding(plan,plan_sha,collector_sha):
    return dict(plan_sha256=plan_sha,collector_sha256=collector_sha,helpers=plan['helper_sha256'],
        symbols_sha256=plan['symbols_sha256'],requests_sha256=plan['requests_sha256'],
        legacy_scope=plan['legacy_scope'],initial_input=plan['initial_input'])


def read_json(path):return complement.annual.strict_json(Path(path).read_bytes())


def inside(directory,relative):
    path=(Path(directory)/relative).resolve()
    if not path.is_relative_to(Path(directory).resolve()):raise ValueError('snapshot artifact path escapes source')
    return path


def raw_observed_status(raw,public):
    """重新解释已有原件元数据；没有HTTP，也不改变供应商行或状态。"""
    try:
        groups=raw['body_metadata'];shapes=raw.get('metadata_container_types',{})
        if shapes.get('meta','dict') not in {'dict','NoneType'}:return 'malformed_metadata'
        data=dict(groups.get('data',{}),fields=raw['response_fields'],items=raw['items'])
        payload=dict(groups.get('top',{}),code=raw['provider_code'],data=data)
        if 'meta' in groups:payload['meta']=groups['meta']
        status,_=complement.pages.assess(public,raw['http_status'],payload,raw['response_headers'])
        return status
    except (KeyError,TypeError,ValueError,AttributeError):return 'unresolved_response_metadata'


def load_complement_snapshot(directory,plan,symbols,*,expected_scope_binding):
    directory=Path(directory)
    if (directory/'run.lock').exists():raise ValueError('complement source still has runtime lock; require terminal snapshot')
    names=('scope.json','checkpoint.json','request-windows.json','receipt.json','controller.json')
    hashes={name:old.file_hash(directory/name) for name in names}
    scope,checkpoint,windows,receipt,controller=[read_json(directory/name) for name in names]
    public_requests=complement.make_requests(plan['symbols']);keys=[complement.request_id(q) for q in public_requests]
    expected={key:q for key,q in zip(keys,public_requests)}
    requested=set(symbols);registered={old._symbol(s) for s in plan['symbols']}
    if (requested!=registered or len(keys)!=len(set(keys)) or len(keys)!=plan['root_requests']
            or plan['max_logical_requests']!=len(keys) or len(keys)!=6*len(symbols)
            or complement.digest(public_requests)!=plan['requests_sha256']
            or complement.digest(plan['symbols'])!=plan['symbols_sha256']):
        raise ValueError('complement plan/request set is not exact')
    if (scope['binding']!=expected_scope_binding or scope['root_requests']!=len(keys)
            or scope['max_logical_requests']!=len(keys)
            or any(scope.get(k) is not False for k in ('full_financial_history_certified',
                'default_date_range_certified','old_collection_modified'))):
        raise ValueError('complement scope/source binding mismatch')
    if (checkpoint['binding']!=expected_scope_binding or checkpoint['roots']!=keys
            or checkpoint['max_requests']!=len(keys) or set(checkpoint['nodes'])!=set(keys)
            or len(windows)!=len(keys) or {n['request_id'] for n in windows}!=set(keys)):
        raise ValueError('complement checkpoint/root set mismatch')
    if (receipt['status'] not in TERMINAL or controller['status']!=receipt['status']
            or receipt['binding']!=expected_scope_binding or controller['binding']!=expected_scope_binding
            or receipt['active_workers']!=0 or controller['active_workers']!=0):
        raise ValueError('complement source is not a consistent terminal snapshot')
    rows={s:{api:[] for api in old.FIELDS} for s in symbols};statuses=defaultdict(dict)
    coverage={api+':'+kind:Counter() for api in old.FIELDS for kind in old.TYPES}
    inventory=[];state_counts=Counter();final_raw=[];returned_after_cutoff=0;failed_returned=0
    reader=SimpleNamespace(output=directory)
    for node in windows:
        key=node['request_id'];public=expected[key];state=node['state'];state_counts[state]+=1
        if (node['public']!=public or node!=dict(request_id=key,**checkpoint['nodes'][key])
                or node.get('parent') is not None or node.get('root')!=key or node.get('children')
                or state not in {'complete','failed','queued'}):
            raise ValueError('complement graph is changed, split or still in flight')
        symbol=old._symbol(public['params']['ts_code']);api=public['api_name'];kind=public['params']['report_type']
        path=directory/'cache'/(key+'.json');status='unattempted'
        if node.get('response_sha256'):
            if not path.is_file() or old.file_hash(path)!=node['response_sha256']:
                raise ValueError('complement cache hash mismatch')
            cached=complement.DefaultPageClient.checked_cache(reader,path,public)
            status=cached['status']
            if status!=node.get('status'):raise ValueError('complement node/cache status mismatch')
            inventory.append((key,node['response_sha256']))
            raw_path=inside(directory,cached['source_response_path']);raw=read_json(raw_path)
            final_raw.append((cached['source_response_path'],cached['source_response_sha256']))
            if status in {'success','empty'}:
                if (state!='complete' or raw['status'] not in complement.pages.OBSERVED
                        or raw_observed_status(raw,public)!=raw['status'] or raw.get('body_read_complete') is not True
                        or raw.get('full_financial_history_certified') is not False
                        or cached.get('default_date_range_certified') is not False
                        or type(raw.get('row_count')) is not int or raw['row_count']!=len(raw['items'])
                        or (status=='empty')!=(raw['row_count']==0)):
                    raise ValueError('complement successful/empty page is unqualified')
                projected=old.project_response(cached,public,key)
                for row in projected:
                    row['source_ref']='observed-default-page/'+api+'/'+key+'/'+cached['source_response_sha256']
                    cutoff=pd.Timestamp(plan['downstream_observation_cutoff'])
                    dates=[pd.Timestamp(str(row[k])) for k in ('ann_date','f_ann_date') if row.get(k) not in (None,'')]
                    returned_after_cutoff+=bool(dates and max(dates)>cutoff)
                rows[symbol][api].extend(projected);coverage[api+':'+kind]['returned_rows']+=len(projected)
            elif state!='failed':raise ValueError('failed complement response lacks failed request state')
            else:failed_returned+=int(raw.get('row_count') or 0)
            if old.file_hash(path)!=node['response_sha256']:raise ValueError('complement cache changed while reading')
        elif path.exists() or state!='queued':raise ValueError('unbound complement cache or state')
        statuses[symbol][api+':'+kind]=status;coverage[api+':'+kind][status]+=1
    complete=state_counts['complete'];pending=state_counts['queued']
    for metadata in (receipt,controller):
        if (metadata['root_requests']!=len(keys) or metadata['logical_requests_known']!=len(keys)
                or metadata['root_requests_complete']!=complete or metadata['terminal_windows']!=complete
                or metadata['pending_windows']!=pending or metadata['request_scope_complete']!=(complete==len(keys))):
            raise ValueError('complement terminal coverage does not match graph')
    ledger=directory/'http-attempt-history.jsonl';attempt_inventory=[]
    ledger_sha=old.file_hash(ledger) if ledger.is_file() else None
    if ledger.is_file():
        for line in ledger.read_text().splitlines():
            event=complement.annual.strict_json(line)
            if event.get('request_id') not in expected:raise ValueError('attempt ledger outside registered root set')
            if event['kind']=='transport-response':
                path=inside(directory,event['source_response_path'])
                if old.file_hash(path)!=event['source_response_sha256']:raise ValueError('attempt raw hash mismatch')
                raw=read_json(path)
                if raw['request']!=expected[event['request_id']] or raw['status']!=event['observed_status']:
                    raise ValueError('attempt ledger/raw identity mismatch')
                attempt_inventory.append((event['source_response_path'],event['source_response_sha256']))
        if not set(final_raw).issubset(set(attempt_inventory)):raise ValueError('final raw missing from attempt ledger')
        if old.file_hash(ledger)!=ledger_sha:raise ValueError('attempt ledger changed while reading')
    elif inventory:raise ValueError('response inventory lacks attempt ledger')
    for name,h in hashes.items():
        if old.file_hash(directory/name)!=h:raise ValueError('complement snapshot metadata changed while reading')
    fingerprints=dict(metadata_sha256=hashes,response_inventory_sha256=old.digest(sorted(inventory)),
        attempt_inventory_sha256=old.digest(attempt_inventory),
        ledger_sha256=ledger_sha,scope_binding=expected_scope_binding)
    six=[s for s in symbols if all(v in {'success','empty'} for v in statuses[s].values())]
    absent=[s for s in symbols if not any(v in {'success','empty'} for v in statuses[s].values())]
    return dict(rows=rows,statuses=dict(statuses),fingerprints=fingerprints,
        coverage=dict(root_requests=len(keys),complete_roots=complete,failed_roots=state_counts['failed'],
            unattempted_roots=pending,complete_six_request_symbols=len(six),uncollected_symbols=len(absent),
            by_api_report_type={k:dict(v) for k,v in coverage.items()},raw_rows_after_research_cutoff=returned_after_cutoff,
            unqualified_response_rows_retained_only_in_source=failed_returned,
            default_date_range_certified=False,full_financial_history_certified=False))


def materialize(initial,legacy,complement_snapshot,output,*,acceptance,expected_run_signature,
                plan,expected_scope_binding,correction_notices):
    initial,legacy,complement_snapshot,output=map(Path,(initial,legacy,complement_snapshot,output))
    protected=(initial,legacy,complement_snapshot,data_path('quant-research/experiments/factor-research/economic-panel'))
    if any(output.resolve().is_relative_to(p.resolve()) for p in protected):raise ValueError('full output overlaps frozen input/prefix')
    if output.exists() and any(output.iterdir()):raise ValueError('existing full input evidence must not be overwritten')
    accepted=old.load_initial(initial,acceptance,expected_run_signature=expected_run_signature)
    frozen_initial=plan['initial_input']
    if (old.file_hash(initial/'summary.json')!=frozen_initial['summary_sha256']
            or old.file_hash(acceptance)!=frozen_initial['acceptance_sha256']
            or expected_run_signature!=frozen_initial['run_signature']):
        raise ValueError('frozen initial input fingerprint changed')
    symbols=[p['symbol'] for p in accepted['partitions']]
    previous=old.load_collection(legacy,symbols)
    old_complete={s for s,v in previous['statuses'].items() if all(x in {'success','empty'} for x in v.values())}
    frozen_legacy=plan['legacy_scope']
    if (previous['windows_sha256']!=frozen_legacy['request_windows_sha256']
            or previous['inventory_sha256']!=frozen_legacy['response_inventory_sha256']
            or len(old_complete)!=frozen_legacy['complete_symbol_count']
            or complement.digest(sorted(old.ts_code(s) for s in old_complete))!=frozen_legacy['complete_symbols_sha256']):
        raise ValueError('frozen legacy input fingerprint changed')
    new_symbols=[s for s in symbols if s not in old_complete]
    if {old.ts_code(s) for s in new_symbols}!=set(plan['symbols']):raise ValueError('old/complement source partition mismatch')
    current=load_complement_snapshot(complement_snapshot,plan,new_symbols,expected_scope_binding=expected_scope_binding)
    versions=dict(source_sha256={p:old.file_hash(ROOT/p) for p in SOURCE_FILES},
        initial_summary_sha256=old.file_hash(initial/'summary.json'),initial_acceptance_sha256=old.file_hash(acceptance),
        initial_run_signature=expected_run_signature,legacy_windows_sha256=previous['windows_sha256'],
        legacy_response_inventory_sha256=previous['inventory_sha256'],complement=current['fingerprints'],
        correction_notices_sha256=old.digest(correction_notices),research_cutoff=plan['downstream_observation_cutoff'])
    signature=old.digest(versions);output.mkdir(parents=True,exist_ok=True)
    old.write_json(output/'input-binding.json',dict(run_signature=signature,versions=versions))
    partitions=[];days=None;totals=Counter();factor_status=defaultdict(Counter);field_status=defaultdict(Counter)
    try:
        for number,partition in enumerate(accepted['partitions'],1):
            symbol=partition['symbol'];income,context,observations=old.read_initial_partition(initial,partition,days)
            if days is None:
                days=observations
                if len(days)!=accepted['observations'] or days.max()>pd.Timestamp(plan['downstream_observation_cutoff']):
                    raise ValueError('accepted observation grid exceeds fixed research cutoff')
            source=previous if symbol in old_complete else current
            panel=old.build_symbol(symbol,days,source['rows'][symbol],income,context,correction_notices)
            partitions.append(old.write_partition(output,symbol,panel))
            totals.update(input_rows=len(panel['inputs']),factor_rows=len(panel['factors']),lineage_rows=len(panel['lineage']))
            for field in old.ECONOMIC_FIELDS:field_status[field].update(panel['inputs'][field+'__status'])
            for factor,rows in panel['factors'].groupby('factor_id'):factor_status[factor].update(rows.status)
            if number%25==0 or number==len(symbols):
                old.write_json(output/'progress.json',dict(status='materializing-full-inputs',completed_symbols=number,
                    requested_symbols=len(symbols),run_signature=signature,computed_ic=False,computed_strategy_returns=False))
        final=load_complement_snapshot(complement_snapshot,plan,new_symbols,expected_scope_binding=expected_scope_binding)
        old_final=old.load_collection(legacy,symbols)
        if (final['fingerprints']!=current['fingerprints'] or old_final['windows_sha256']!=previous['windows_sha256']
                or old_final['inventory_sha256']!=previous['inventory_sha256']
                or old.file_hash(initial/'summary.json')!=versions['initial_summary_sha256']
                or old.file_hash(acceptance)!=versions['initial_acceptance_sha256']
                or any(old.file_hash(ROOT/p)!=h for p,h in versions['source_sha256'].items())):
            raise ValueError('full input/source binding changed during materialization')
        if totals['input_rows']!=len(symbols)*len(days) or totals['factor_rows']!=len(symbols)*len(days)*4:
            raise ValueError('full requested grid lost cells')
        result=dict(schema_version=1,status='complete-full-request-grid-source-diagnostic',run_signature=signature,
            finished_at_utc=old.now(),requested_symbols=len(symbols),observations=len(days),**totals,
            observation_grid=accepted['observation_grid'],versions=versions,
            request_coverage=dict(legacy=previous['coverage'],complement=current['coverage']),
            input_field_status_counts={k:dict(v) for k,v in field_status.items()},
            factor_status_counts={k:dict(v) for k,v in factor_status.items()},partitions=partitions,
            full_financial_history_certified=False,default_date_range_certified=False,statistics_released=False,
            computed_ic=False,computed_models=False,computed_strategy_returns=False,old_prefix_panel_modified=False,
            source=dict(kind='local-reference',files=list(SOURCE_FILES)))
        old.write_json(output/'summary.json',result)
        old.write_json(output/'progress.json',dict(status=result['status'],completed_symbols=len(symbols),
            requested_symbols=len(symbols),run_signature=signature,computed_ic=False,computed_strategy_returns=False))
        return result
    except BaseException as error:
        old.write_json(output/'progress.json',dict(status='failed-full-input-materialization',completed_symbols=len(partitions),
            requested_symbols=len(symbols),exception_type=type(error).__name__,computed_ic=False,computed_strategy_returns=False))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--complement-snapshot',type=Path)
    parser.add_argument('--initial',type=Path,default=data_path('quant-research/experiments/factor-research/initial-panel'))
    parser.add_argument('--legacy',type=Path,default=data_path('quant-research/experiments/factor-research/next-economic-collection'))
    parser.add_argument('--output',type=Path,default=data_path('quant-research/experiments/factor-research/economic-full-panel'))
    parser.add_argument('--plan',type=Path,default=HERE/'economic-complement-collection-plan.json')
    args=parser.parse_args()
    if not args.execute:
        print(json.dumps(dict(status='full-input-builder-plan',symbols=1403,observations=107,
            complement_requests=5010,network_performed=False,statistics_released=False)));return
    if args.complement_snapshot is None:raise ValueError('explicit terminal complement snapshot required')
    if not args.output.resolve().is_relative_to(data_path('quant-research/experiments').resolve()):raise ValueError('private full output required')
    plan,_=complement.load_plan(args.plan,legacy=args.legacy,initial=args.initial)
    binding=expected_binding(plan,old.file_hash(args.plan),old.file_hash(HERE/'collect_economic_complement.py'))
    notices=read_json(HERE/'inputs/economic-correction-notices.json')['notices']
    result=materialize(args.initial,args.legacy,args.complement_snapshot,args.output,
        acceptance=HERE/'inputs/initial-panel-acceptance.json',expected_run_signature=plan['initial_input']['run_signature'],
        plan=plan,expected_scope_binding=binding,correction_notices=notices)
    print(json.dumps({k:result[k] for k in ('status','requested_symbols','observations','input_rows','factor_rows','statistics_released')}))


if __name__=='__main__':main()
