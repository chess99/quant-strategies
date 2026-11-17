"""将114默认页与显式终态研究范围来源接入独立full输入，不读取标签。

只复用合格叶页；cap、失败及运营预算queued保留缺格与离线维修登记。旧full
builder和原默认页合同不变，实际范围请求与原5010 canonical槽位分别留存。
"""

import argparse
from collections import Counter,defaultdict
import hashlib
import importlib.util
import json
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
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


full=imported('range_panel_isolated_full',HERE/'build_economic_full_panel.py')
operator=imported('range_panel_isolated_operator',HERE/'operate_economic_research_range.py')
core=imported('range_panel_original_core',HERE/'collect_economic_research_range.py')
SOURCE_FILES=tuple(dict.fromkeys(full.SOURCE_FILES+(
    'studies/factor-research/build_economic_range_panel.py',
    'studies/factor-research/collect_economic_research_range.py',
    'studies/factor-research/economic-research-range-plan.json',
    'studies/factor-research/operate_economic_research_range.py',
    'studies/factor-research/resume_economic_transport.py',
    'studies/factor-research/economic-capacity-operator-plan.json')))
TERMINAL=full.TERMINAL|{'stopped-on-operation-budget'}


def canonical_id(public):
    return core.base.request_id(dict(public,params={k:v for k,v in public['params'].items()
        if k not in {'start_date','end_date'}}))


def core_binding(plan,plan_sha):
    graph=core.backend(core.make_requests(plan['symbols']))
    return dict(plan_sha256=plan_sha,collector_sha256=full.old.file_hash(HERE/'collect_economic_research_range.py'),
        helper_sha256=plan['helper_sha256'],graph_adaptation_sha256=graph.adaptation_sha256,
        requests_sha256=plan['requests_sha256'],anchor=plan['source_anchor'],seed=plan['seed'])


def _prefix_sha(path,expected):
    """原ledger必须完整保持为新ledger字节前缀，而非仅重建同值事件。"""
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for line in handle:
            digest.update(line)
            if digest.hexdigest()==expected:return
    raise ValueError('original operator ledger prefix fingerprint changed')


def audit_operator_snapshot(directory,requests,binding,*,operator_plan):
    directory=Path(directory);plan=operator_plan
    migration_path=directory/'operator-migration.json';migration=full.read_json(migration_path)
    evidence=migration['source_evidence'];old_binding=binding['original_core_binding']
    if (core.base.digest(evidence)!=plan['source_snapshot']['evidence_sha256']
            or evidence['original_binding']!=old_binding or migration['policy']!=operator.POLICY
            or migration['original_binding']!=old_binding or migration['new_binding']!=binding
            or any(migration.get(k) is not value for k,value in dict(original_core_source_unchanged=True,
                financial_queries_changed=False,original_source_modified=False).items())):
        raise ValueError('operator migration/source evidence mismatch')
    graph=operator.backend(requests)
    expected=dict(operator_policy=operator.POLICY,operator_sha256=full.old.file_hash(HERE/'operate_economic_research_range.py'),
        original_core_sha256=full.old.file_hash(HERE/'collect_economic_research_range.py'),original_core_binding=old_binding,
        source_evidence=evidence,operator_adaptation_sha256=graph.operator_adaptation_sha256,
        operator_plan_sha256=full.old.file_hash(HERE/'economic-capacity-operator-plan.json'))
    if binding!=expected or graph.operator_adaptation_sha256!=plan['operator_adaptation_sha256']:
        raise ValueError('operator runtime policy/source binding mismatch')
    scope=full.read_json(directory/'scope.json')
    if (scope.get('operator_policy')!=operator.POLICY or scope.get('original_binding')!=old_binding
            or scope.get('original_core_source_unchanged') is not True):
        raise ValueError('operator scope migration markers changed')
    archive=directory/'history/original-core-metadata';archive_hashes={}
    for name in ('scope.json','checkpoint.json','receipt.json','controller.json'):
        archive_hashes[name]=full.old.file_hash(archive/name)
        if archive_hashes[name]!=evidence['metadata_sha256'][name]:
            raise ValueError('archived original-core metadata fingerprint changed')
        if full.read_json(archive/name)['binding']!=old_binding:
            raise ValueError('archived original-core binding changed')
    original=full.read_json(archive/'checkpoint.json')
    roots=[core.base.request_id(q) for q in requests]
    if original['roots']!=roots or set(original['nodes'])!=set(roots):
        raise ValueError('operator original root registry changed')
    original_inventory=sorted((k,n['response_sha256']) for k,n in original['nodes'].items() if n.get('response_sha256'))
    if core.base.digest(original_inventory)!=evidence['response_inventory_sha256']:
        raise ValueError('operator original response inventory changed')
    if sum(n['state']=='complete' for n in original['nodes'].values())!=plan['source_snapshot']['complete_roots']:
        raise ValueError('operator original complete count changed')
    for key,node in original['nodes'].items():
        if node['state']=='complete' and full.old.file_hash(directory/'cache'/(key+'.json'))!=node['response_sha256']:
            raise ValueError('operator changed an originally complete cache')
    _prefix_sha(directory/'http-attempt-history.jsonl',evidence['metadata_sha256']['http-attempt-history.jsonl'])
    return dict(migration_sha256=full.old.file_hash(migration_path),original_metadata_sha256=archive_hashes,
        source_evidence_sha256=core.base.digest(evidence),operator_plan_sha256=expected['operator_plan_sha256'])


def _budget_queued(node,cached,raw,key):
    marker=node.get('operation_budget',{})
    if (node.get('status')!='queued-operation-budget' or marker.get('reason')!='operation-budget-exhausted'
            or marker.get('request_id')!=key or type(marker.get('new_transport_attempts_for_request')) is not int
            or marker['new_transport_attempts_for_request']<0):
        raise ValueError('queued response lacks operation budget pause evidence')
    if cached is not None:
        evidence=core.base.DefaultPageClient.failure_evidence(SimpleNamespace(graph=core.backend([node['public']])),raw)
        if (cached['status']!='http_error' or raw.get('http_status')!=429
                or evidence.get('failure_class')!='upstream-scheduling-capacity'
                or marker.get('last_observed_status') not in {None,cached['status']}):
            raise ValueError('budget queued cache is not a real recognized capacity response')
    elif marker.get('last_observed_status') is not None:
        raise ValueError('budget pause claims an absent final response')


def load_range_snapshot(directory,requests,*,expected_scope_binding,operator_mode=False,operator_plan=None,operator_lease=None,
        observation_cutoff=core.ANN_END):
    """只验收显式终态；不启动client、不下载、不补查询。"""
    directory=Path(directory)
    if (directory/'run.lock').exists() or operator_lease is not None and Path(operator_lease).exists():
        raise ValueError('range source still has runtime lock; require terminal snapshot')
    symbols=sorted({q['params']['ts_code'] for q in requests});expected_requests=core.make_requests(symbols)
    if requests!=expected_requests:raise ValueError('range request set differs from exact six-root contract')
    keys=[core.base.request_id(q) for q in requests];expected=dict(zip(keys,requests))
    if len(keys)!=len(set(keys)):raise ValueError('duplicate range request')
    names=('scope.json','checkpoint.json','request-windows.json','receipt.json','controller.json','pending-repair.json')
    hashes={name:full.old.file_hash(directory/name) for name in names}
    scope,checkpoint,windows,receipt,controller,repairs=[full.read_json(directory/name) for name in names]
    if (scope['binding']!=expected_scope_binding or scope['root_requests']!=len(keys)
            or scope['new_unique_requests']!=len(keys)-1
            or scope['max_transport_attempts_per_run']!=4897 or scope['repair_query_budget']!=0
            or scope['full_financial_history_certified'] is not False
            or checkpoint['binding']!=expected_scope_binding or checkpoint['roots']!=keys
            or checkpoint['max_requests']!=len(keys) or set(checkpoint['nodes'])!=set(keys)
            or len(windows)!=len(keys) or {n['request_id'] for n in windows}!=set(keys)):
        raise ValueError('range source scope/root binding mismatch')
    if (receipt['status'] not in TERMINAL or controller['status']!=receipt['status']
            or not operator_mode and receipt['status']=='stopped-on-operation-budget'
            or any(m['binding']!=expected_scope_binding or m['active_workers']!=0 for m in (receipt,controller))):
        raise ValueError('range source is not a consistent terminal snapshot')
    operator_fingerprint=None
    if operator_mode:
        if operator_plan is None:raise ValueError('operator policy plan required')
        if expected_scope_binding.get('kind')=='manual-once-no-http-ssl':
            manual=imported('range_panel_manual_transport_auditor',HERE/'resume_economic_transport.py')
            operator_fingerprint=manual.audit_terminal(directory,requests,expected_scope_binding,operator_plan=operator_plan)
        else:operator_fingerprint=audit_operator_snapshot(directory,requests,expected_scope_binding,operator_plan=operator_plan)
    rows={full.old._symbol(s):{api:[] for api in full.old.FIELDS} for s in symbols}
    statuses=defaultdict(dict);slot_rows={};slot_statuses={};inventory=[];final_raw=[];expected_repairs=[]
    states=Counter();coverage={api+':'+kind:Counter() for api in full.old.FIELDS for kind in full.old.TYPES}
    after_cutoff=0;unqualified_rows=0
    reader=SimpleNamespace(output=directory,validate=core.request_validator(requests))
    for node in windows:
        key=node['request_id'];q=expected[key];state=node['state'];states[state]+=1
        if (node!=dict(request_id=key,**checkpoint['nodes'][key]) or node['public']!=q
                or node.get('parent') is not None or node.get('root')!=key or node.get('children')
                or state not in {'complete','failed','unresolved','queued'}):
            raise ValueError('range graph is split, changed or still in flight')
        api=q['api_name'];kind=q['params']['report_type'];symbol=full.old._symbol(q['params']['ts_code'])
        path=directory/'cache'/(key+'.json');cached=None;raw=None;status='unattempted';projected=[]
        if node.get('response_sha256'):
            if not path.is_file() or full.old.file_hash(path)!=node['response_sha256']:
                raise ValueError('range cache fingerprint mismatch')
            cached=core.Client.checked_cache(reader,path,q);status=cached['status']
            raw_path=full.inside(directory,cached['source_response_path']);raw=full.read_json(raw_path)
            if raw.get('request_id')!=key:raise ValueError('range raw request ID mismatch')
            inventory.append((key,node['response_sha256']));final_raw.append((cached['source_response_path'],cached['source_response_sha256']))
            if state=='complete':
                if status not in {'success','empty'} or node.get('status')!=status:
                    raise ValueError('range complete leaf is unqualified')
                projected=full.old.project_response(cached,q,key)
                for row in projected:
                    contract='observed-research-ann-window' if api=='balancesheet' else 'observed-default-page'
                    row['source_ref']=contract+'/'+api+'/'+key+'/'+cached['source_response_sha256']
                    dates=[pd.Timestamp(str(row[k])) for k in ('ann_date','f_ann_date') if row.get(k) not in (None,'')]
                    after_cutoff+=bool(dates and max(dates)>pd.Timestamp(observation_cutoff))
                rows[symbol][api].extend(projected)
            elif state=='unresolved':
                if status!=core.CAP_CACHE or node.get('status')!='unresolved-cap':
                    raise ValueError('unresolved leaf is not an observed cap')
                expected_repairs.append(dict(request_id=key,request=q,state='pending-repair',canonical_request_id=canonical_id(q),
                    source_response_path=cached['source_response_path'],source_response_sha256=cached['source_response_sha256'],
                    repair_queries_scheduled=0,full_financial_history_certified=False))
            elif state=='queued':
                if not operator_mode:raise ValueError('original core queued node has bound response')
                _budget_queued(node,cached,raw,key);status='queued-operation-budget'
            elif status in {'success','empty',core.CAP_CACHE} or node.get('status')!=status:
                raise ValueError('failed range leaf has inconsistent status')
            unqualified_rows+=int(raw.get('row_count') or 0) if state!='complete' else 0
            if full.old.file_hash(path)!=node['response_sha256']:raise ValueError('range cache changed while reading')
        else:
            if path.exists() or state!='queued':raise ValueError('range unbound cache or state')
            if node.get('status')=='queued-operation-budget':
                if not operator_mode:raise ValueError('original core has operator budget marker')
                _budget_queued(node,None,None,key);status='queued-operation-budget'
        canonical=canonical_id(q)
        if canonical in slot_statuses:raise ValueError('duplicate canonical range slot')
        slot_rows[canonical]=projected;slot_statuses[canonical]=status
        statuses[symbol][api+':'+kind]=status;coverage[api+':'+kind][status]+=1
        coverage[api+':'+kind]['returned_rows']+=len(projected)
    if repairs!=expected_repairs:raise ValueError('pending repair register differs from exact unresolved roots')
    for metadata in (receipt,controller):
        if (metadata['root_requests']!=len(keys) or metadata['logical_requests_known']!=len(keys)
                or metadata['root_requests_complete']!=states['complete'] or metadata['terminal_windows']!=states['complete']
                or metadata['pending_windows']!=states['queued'] or metadata['request_scope_complete']!=(states['complete']==len(keys))
                or metadata.get('unresolved_cap_roots')!=states['unresolved'] or metadata.get('repair_query_budget')!=0
                or metadata.get('request_pages_observed')!=states['complete']+states['unresolved']):
            raise ValueError('range terminal counters differ from graph')
    ledger=directory/'http-attempt-history.jsonl';ledger_sha=full.old.file_hash(ledger);attempts=[]
    for line in ledger.read_text().splitlines():
        event=core.base.annual.strict_json(line);key=event.get('request_id')
        if key not in expected:raise ValueError('range ledger request outside exact registered scope')
        if event['kind'] in {'transport-response','seed-reuse'}:
            path=full.inside(directory,event['source_response_path'])
            if full.old.file_hash(path)!=event['source_response_sha256']:raise ValueError('range attempt raw fingerprint mismatch')
            raw=full.read_json(path)
            if (raw['request']!=expected[key] or raw.get('request_id')!=key or raw['status']!=event['observed_status']
                    or event['kind']=='transport-response' and (('http_status' in raw)!=('http_status' in event)
                        or raw.get('http_status')!=event.get('http_status'))):
                raise ValueError('range ledger/raw identity mismatch')
            attempts.append((event['source_response_path'],event['source_response_sha256']))
    if not set(final_raw).issubset(set(attempts)):raise ValueError('range final response missing from attempt ledger')
    if full.old.file_hash(ledger)!=ledger_sha or any(full.old.file_hash(directory/n)!=h for n,h in hashes.items()):
        raise ValueError('range source changed while reading')
    return dict(rows=rows,statuses=dict(statuses),slot_rows=slot_rows,slot_statuses=slot_statuses,repairs=expected_repairs,
        fingerprints=dict(metadata_sha256=hashes,response_inventory_sha256=full.old.digest(sorted(inventory)),
            attempt_inventory_sha256=full.old.digest(attempts),ledger_sha256=ledger_sha,scope_binding=expected_scope_binding,
            operator=operator_fingerprint),coverage=dict(root_requests=len(keys),complete_roots=states['complete'],
            failed_roots=states['failed'],unattempted_roots=states['queued'],unresolved_cap_roots=states['unresolved'],
            by_api_report_type={k:dict(v) for k,v in coverage.items()},raw_rows_after_research_cutoff=after_cutoff,
            unqualified_response_rows_retained_only_in_source=unqualified_rows))


def load_combined_snapshot(anchor,directory,plan,symbols,*,anchor_binding,range_plan,range_binding,
        operator_mode=False,operator_plan=None,operator_lease=None):
    anchor,directory=map(Path,(anchor,directory))
    original=full.load_complement_snapshot(anchor,plan,symbols,expected_scope_binding=anchor_binding)
    if (original['fingerprints']!=range_plan['source_anchor']['fingerprints']
            or original['coverage']['complete_roots']!=range_plan['source_anchor']['complete_roots']):
        raise ValueError('frozen default anchor fingerprint changed')
    requests=core.make_requests(range_plan['symbols'])
    if core.base.digest(requests)!=range_plan['requests_sha256'] or len(requests)!=range_plan['logical_requests']:
        raise ValueError('registered range request set changed')
    windows=full.read_json(anchor/'request-windows.json');complete=[n for n in windows if n['state']=='complete']
    complete_ids={n['request_id'] for n in complete}
    if core.base.digest(sorted(complete_ids))!=range_plan['source_anchor']['complete_request_ids_sha256']:
        raise ValueError('anchor complete request registry changed')
    expected=core.base.make_requests(plan['symbols']);canonical={core.base.request_id(q):q for q in expected}
    mapped={canonical_id(q) for q in requests}
    if (len(mapped)!=len(requests) or complete_ids&mapped or complete_ids|mapped!=set(canonical)
            or {full.old.ts_code(s) for s in symbols}!=set(plan['symbols'])):
        raise ValueError('anchor/range does not exactly partition original canonical requirements')
    current=load_range_snapshot(directory,requests,expected_scope_binding=range_binding,operator_mode=operator_mode,
        operator_plan=operator_plan,operator_lease=operator_lease,observation_cutoff=plan['downstream_observation_cutoff'])
    migration_path=directory/'source-migration.json';migration_sha=full.old.file_hash(migration_path)
    migration=full.read_json(migration_path);expected_mappings=[]
    for node in complete:
        cached=full.read_json(anchor/'cache'/(node['request_id']+'.json'))
        expected_mappings.append(dict(canonical_request_id=node['request_id'],request=node['public'],source_state='reused-qualified-default-page',
            cache_sha256=node['response_sha256'],source_response_path=cached['source_response_path'],
            source_response_sha256=cached['source_response_sha256'],scope_status='default-period-unknown'))
    for q in requests:
        key=core.base.request_id(q)
        expected_mappings.append(dict(canonical_request_id=canonical_id(q),request_id=key,request=q,
            request_contract='research-ann-window' if q['api_name']=='balancesheet' else 'default-page',
            initial_source_state='seed-reuse' if key==range_plan['seed'].get('request_id') else 'planned'))
    if (migration!=dict(anchor=range_plan['source_anchor'],seed=range_plan['seed'],mappings=expected_mappings,
            original_5010_graph_modified=False,parent_full_history_certified=False)
            or full.old.file_hash(migration_path)!=migration_sha):
        raise ValueError('canonical source migration differs from frozen request map')
    seed=range_plan['seed']
    if seed.get('request_id'):
        child_cache=full.read_json(directory/'cache'/(seed['request_id']+'.json'))
        child_path=full.inside(directory,child_cache['source_response_path']);child=full.read_json(child_path)
        parent_node=next((n for n in windows if n['request_id']==seed['parent_request_id']),None)
        if parent_node is None or parent_node['state']!='failed':raise ValueError('seed parent is absent or qualified')
        parent_cache=full.read_json(anchor/'cache'/(seed['parent_request_id']+'.json'))
        parent_path=full.inside(anchor,parent_cache['source_response_path']);parent=full.read_json(parent_path)
        if (child_cache['source_response_sha256']!=seed['evidence_sha256']['response.json']
                or full.old.file_hash(child_path)!=seed['evidence_sha256']['response.json']
                or full.old.file_hash(parent_path)!=seed['parent_raw_sha256']
                or child['request']!=requests[0] or child['row_count']!=seed['row_count']
                or core.normalized_status(child) not in core.OBSERVED or core.normalized_status(parent)!=core.CAP
                or core.counter_audit(parent,child)!=seed['counter_audit']):
            raise ValueError('qualified child/failed parent Counter lineage changed')
    rows={s:{api:[] for api in full.old.FIELDS} for s in symbols};statuses=defaultdict(dict)
    coverage={api+':'+kind:Counter() for api in full.old.FIELDS for kind in full.old.TYPES}
    for q in expected:
        key=core.base.request_id(q);symbol=full.old._symbol(q['params']['ts_code']);api=q['api_name'];kind=q['params']['report_type']
        if key in complete_ids:
            status=original['statuses'][symbol][api+':'+kind]
            selected=[r for r in original['rows'][symbol][api] if r['source_record_id'].startswith(key+':')]
        else:status=current['slot_statuses'][key];selected=current['slot_rows'][key]
        statuses[symbol][api+':'+kind]=status;rows[symbol][api].extend(selected)
        coverage[api+':'+kind][status]+=1;coverage[api+':'+kind]['returned_rows']+=len(selected)
    six=sum(all(v in {'success','empty'} for v in statuses[s].values()) for s in symbols)
    absent=sum(not any(v in {'success','empty'} for v in statuses[s].values()) for s in symbols)
    return dict(rows=rows,statuses=dict(statuses),repairs=current['repairs'],fingerprints=dict(
        contract='canonical-default-anchor-plus-research-range',anchor=original['fingerprints'],range=current['fingerprints'],
        source_migration_sha256=migration_sha,canonical_mapping_sha256=full.old.digest(expected_mappings)),coverage=dict(
        root_requests=len(expected),complete_roots=len(complete)+current['coverage']['complete_roots'],
        qualified_default_anchor_roots=len(complete),research_range_roots=len(requests),
        failed_roots=current['coverage']['failed_roots'],unattempted_roots=current['coverage']['unattempted_roots'],
        unresolved_cap_roots=current['coverage']['unresolved_cap_roots'],complete_six_request_symbols=six,uncollected_symbols=absent,
        by_api_report_type={k:dict(v) for k,v in coverage.items()},
        raw_rows_after_research_cutoff=current['coverage']['raw_rows_after_research_cutoff']+original['coverage']['raw_rows_after_research_cutoff'],
        unqualified_response_rows_retained_only_in_source=current['coverage']['unqualified_response_rows_retained_only_in_source'],
        default_date_range_certified=False,full_financial_history_certified=False,repair_queries_scheduled=0))


def materialize(initial,legacy,anchor,directory,output,*,acceptance,expected_run_signature,plan,anchor_binding,
        range_plan,range_binding,correction_notices,operator_mode=False,operator_plan=None,operator_lease=None):
    protected=(initial,legacy,anchor,directory,data_path('quant-research/experiments/factor-research/economic-panel'),
        data_path('quant-research/experiments/factor-research/economic-full-panel'))
    if any(Path(output).resolve().is_relative_to(Path(p).resolve()) or Path(p).resolve().is_relative_to(Path(output).resolve()) for p in protected):
        raise ValueError('range panel output overlaps a frozen input or prior panel')
    # A fresh isolated module object keeps every other caller of frozen full unchanged.
    engine=imported('range_panel_materialization_engine',HERE/'build_economic_full_panel.py')
    loaded={}
    def read(source,p,selected,*,expected_scope_binding):
        if Path(source)!=Path(directory) or p!=plan or expected_scope_binding!=range_binding:
            raise ValueError('range materializer source binding changed')
        loaded['source']=load_combined_snapshot(anchor,directory,p,selected,anchor_binding=anchor_binding,range_plan=range_plan,
            range_binding=range_binding,operator_mode=operator_mode,operator_plan=operator_plan,operator_lease=operator_lease)
        return loaded['source']
    engine.load_complement_snapshot=read;engine.SOURCE_FILES=SOURCE_FILES
    result=engine.materialize(initial,legacy,directory,output,acceptance=acceptance,
        expected_run_signature=expected_run_signature,plan=plan,expected_scope_binding=range_binding,correction_notices=correction_notices)
    source=loaded['source']
    if source['fingerprints']!=result['versions']['complement']:raise ValueError('range source changed before repair export')
    repairs=dict(schema_version=1,source_signature=full.old.digest(source['fingerprints']),repair_queries_scheduled=0,
        entries=source['repairs'],computed_ic=False,computed_models=False,computed_strategy_returns=False)
    full.old.write_json(Path(output)/'pending-repair-inputs.json',repairs)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--operator-source',action='store_true')
    parser.add_argument('--anchor-snapshot',type=Path);parser.add_argument('--range-snapshot',type=Path)
    parser.add_argument('--initial',type=Path,default=data_path('quant-research/experiments/factor-research/initial-panel'))
    parser.add_argument('--legacy',type=Path,default=data_path('quant-research/experiments/factor-research/next-economic-collection'))
    parser.add_argument('--output',type=Path,default=data_path('quant-research/experiments/factor-research/economic-range-panel'))
    args=parser.parse_args()
    if not args.execute:
        print(json.dumps(dict(status='range-input-builder-plan',symbols=1403,observations=107,canonical_requests=5010,
            network_performed=False,statistics_released=False,computed_models=False)));return
    if args.anchor_snapshot is None or args.range_snapshot is None:raise ValueError('explicit terminal anchor and range snapshots required')
    if not args.output.resolve().is_relative_to(data_path('quant-research/experiments').resolve()):raise ValueError('private range output required')
    path=HERE/'economic-complement-collection-plan.json';plan,_=full.complement.load_plan(path,legacy=args.legacy,initial=args.initial)
    anchor_binding=full.expected_binding(plan,full.old.file_hash(path),full.old.file_hash(HERE/'collect_economic_complement.py'))
    path=HERE/'economic-research-range-plan.json';range_plan,requests=core.load_plan(path);binding=core_binding(range_plan,full.old.file_hash(path))
    policy=None;lease=None
    if args.operator_source:
        policy=operator.load_operator_plan(HERE/'economic-capacity-operator-plan.json')
        migration=full.read_json(args.range_snapshot/'operator-migration.json')
        graph=operator.backend(requests)
        binding=dict(operator_policy=operator.POLICY,operator_sha256=full.old.file_hash(HERE/'operate_economic_research_range.py'),
            original_core_sha256=full.old.file_hash(HERE/'collect_economic_research_range.py'),original_core_binding=binding,
            source_evidence=migration['source_evidence'],operator_adaptation_sha256=graph.operator_adaptation_sha256,
            operator_plan_sha256=full.old.file_hash(HERE/'economic-capacity-operator-plan.json'))
        lease=data_path('quant-research/experiments/factor-research/.capacity-operator-leases')/range_plan['requests_sha256']/'run.lock'
    notices=full.read_json(HERE/'inputs/economic-correction-notices.json')['notices']
    result=materialize(args.initial,args.legacy,args.anchor_snapshot,args.range_snapshot,args.output,
        acceptance=HERE/'inputs/initial-panel-acceptance.json',expected_run_signature=plan['initial_input']['run_signature'],
        plan=plan,anchor_binding=anchor_binding,range_plan=range_plan,range_binding=binding,correction_notices=notices,
        operator_mode=args.operator_source,operator_plan=policy,operator_lease=lease)
    print(json.dumps({k:result[k] for k in ('status','requested_symbols','observations','input_rows','factor_rows','statistics_released')}))


if __name__=='__main__':main()
