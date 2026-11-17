"""最多四次HTTP的组件repair pilot；绑定终态父源和X需求，不构建面板。

复用AnnProbe单次调用及既有8秒/TLS传输。proposal或未绑定计划不能执行；
period只在远端单选，宽公告界仅供本地实体校验，不注入远端请求。
"""

import argparse
from collections import Counter,defaultdict
import getpass
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import threading

import pandas as pd


ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('repair_probe_frozen_resilient',HERE/'operate_economic_resilient.py')
resilient=importlib.util.module_from_spec(spec);spec.loader.exec_module(resilient)
core=resilient.frozen.core;annual=core.base.annual
sha=resilient.sha;digest=resilient.digest;read=resilient.read;write=annual.write_private;file_inventory=resilient.file_inventory
STUDY='economic-component-repair-initial-pilot'
LIMITS=dict(max_selectors=4,max_http_attempts=4,automatic_retries=False,automatic_pagination=False,automatic_split=False,automatic_new_run=False)
ENTRY='studies/factor-research/probe_economic_component_repair.py'
CODE_FILES=tuple(sorted(set(resilient.RUNTIME_FILES)|{ENTRY,'studies/factor-research/economic-repair-protocol.md'}))
FACTORS={'asset_growth_yoy','gross_profit_to_assets','cashflow_yield_ttm','accruals_to_assets'}
TERMINAL=core.base.imported('repair_probe_terminal_contract',HERE/'build_economic_full_panel.py').TERMINAL|{'stopped-on-operation-budget'}
_HELD=object()


def require(value,message):
    if not value:raise ValueError(message)


def code_hashes():return {name:sha(ROOT/name) for name in CODE_FILES}
def day(value):return pd.Timestamp(str(value)).normalize()
def symbol(ts_code):return ts_code[-2:]+ts_code[:6]
def canonical_parent(q):return annual.request_id(dict(q,params={k:v for k,v in q['params'].items() if k not in {'start_date','end_date'}}))
def rows(raw):return [dict(zip(raw['response_fields'],r)) for r in raw['items']]


def matches(row,q):
    p=q['params']
    return (str(row['end_date'])==str(p['period']) if 'period' in p else
        p['start_date']<=str(row['ann_date'])<=p['end_date'] if 'start_date' in p else True)


def assess(q,http,payload,headers):
    check=dict(q,params={k:v for k,v in q['params'].items() if k!='period'})
    status,scope=core.assess(check,http,payload,headers)
    if http==200 and isinstance(payload,dict) and payload.get('code')==0 and 'period' in q['params']:
        data=payload.get('data',{});names=data.get('fields',[]);items=data.get('items',[])
        if isinstance(names,list) and 'end_date' in names and isinstance(items,list):
            for item in items:
                if not isinstance(item,list) or len(item)!=len(names) or str(item[names.index('end_date')])!=q['params']['period']:
                    return 'period-filter-mismatch','unknown-period-filter-efficacy'
    return status,scope


def audit_parent(parent,requests_sha256):
    plan,requests=core.load_plan(HERE/'economic-research-range-plan.json')
    require(plan['requests_sha256']==requests_sha256,'parent request registry changed')
    policy=resilient.op.load_operator_plan(HERE/'economic-capacity-operator-plan.json')
    return resilient.load_snapshot(parent,requests,operator_plan=policy)


def artifact(initial,part,name):
    a=part['artifacts'][name];path=resilient.frozen.full.inside(initial,a['path'])
    require(sha(path)==a['sha256'],'accepted X artifact SHA mismatch');frame=pd.read_parquet(path)
    require(len(frame)==a['rows'] and sha(path)==a['sha256'],'accepted X artifact changed');return frame


def validate_demand(entry,initial,parts,source,parents,cache):
    s=entry['symbol'];observed=day(entry['observation_date']);factor=entry['factor_id'];require(factor in FACTORS,'unknown factor demand')
    if s not in cache:cache[s]={name:artifact(initial,parts[s],name) for name in ('financial','context','financial_lineage')}
    frames=cache[s];f=frames['financial'];c=frames['context'];lineage=frames['financial_lineage']
    f=f.loc[pd.to_datetime(f.observation_date).eq(observed)];c=c.loc[pd.to_datetime(c.forecast_date).eq(observed)]
    require(len(f)==len(c)==1 and bool(c.iloc[0].cohort_eligible) and f.iloc[0].symbol==s,'demand outside factor-own X base')
    require(lineage.symbol.eq(s).all() and pd.to_datetime(lineage.observation_date).eq(observed).any(),'accepted income lineage missing')
    f=f.iloc[0];known=[day(f.known_disclosed_period)] if pd.notna(f.known_disclosed_period) else []
    supplied=[r for values in source['rows'].get(s,{}).values() for r in values]
    supplied += [r for p in parents.values() if symbol(p['request']['params']['ts_code'])==s for r in rows(p['raw'])]
    for r in supplied:
        p=day(r['end_date']);ann=day(r['ann_date']);actual=day(r['f_ann_date']) if r.get('f_ann_date') not in (None,'') else ann
        if p.strftime('%m%d') in {'0331','0630','0930','1231'} and (ann<=observed if str(r['report_type'])=='1' else max(ann,actual)<=observed):known.append(p)
    require(known and day(entry['current_period_seed'])==max(known),'demand period seed differs from supplied X/timing lower bound')
    p=max(known);require(p<=observed,'future demand period')
    if entry['kind']=='timing':
        next_period=(p.to_period('Q')+1).end_time.normalize()
        require(entry['component']=='latest-period' and next_period<=observed and day(entry['domain_start'])==next_period
            and day(entry['domain_end'])==observed,'timing frontier is not justified by X');return
    require(entry['kind']=='amount','unrecognized demand type')
    table=entry['table'];required=day(entry['required_period']);role=entry['component']
    allowed=({'current':p,'lag4q':p-pd.DateOffset(years=1)} if table=='balancesheet' else
        {'current':p} if p.month==12 else {'current':p,'prior_annual':pd.Timestamp(p.year-1,12,31),'prior_same_quarter':p-pd.DateOffset(years=1)})
    require(role in allowed and required==allowed[role],'amount role/report period mismatch')
    require((factor=='asset_growth_yoy' and table=='balancesheet') or (factor=='gross_profit_to_assets' and table=='balancesheet' and role=='current')
        or (factor=='cashflow_yield_ttm' and table=='cashflow') or factor=='accruals_to_assets','factor/table dependency mismatch')
    dependency={'gross_profit_to_assets':'gross_profit_ttm','cashflow_yield_ttm':'total_market_cap','accruals_to_assets':'net_income_ttm'}.get(factor)
    if dependency:
        at=pd.Timestamp(f[dependency+'__available_at']);decision=pd.Timestamp(f.decision_at);value=float(f[dependency])
        require(f[dependency+'__status']=='ok' and math.isfinite(value) and pd.notna(at) and at<=decision,'other X dependency is blocked')
        if dependency=='total_market_cap':require(value>0 and at>=observed.tz_localize('Asia/Shanghai')+pd.Timedelta(hours=15),'dated market cap is invalid')
        else:require(day(f.known_disclosed_period)==p,'income/current period alignment is blocked')


def check_plan(plan_path,*,parent,inventory,initial,acceptance,demand,lease_directory=None,_held=None):
    plan_path,parent,inventory,initial,acceptance,demand=map(Path,(plan_path,parent,inventory,initial,acceptance,demand))
    plan=read(plan_path);b=plan['bindings'];require(plan['schema_version']==1 and plan['study_id']==STUDY and plan['limits']==LIMITS,'pilot scope/budget changed')
    require(plan['status'] in {'proposal','frozen-approved-for-pilot'} and plan['helper_sha256']==code_hashes(),'pilot code/status binding mismatch')
    for name in ('receipt.json','controller.json'):
        value=read(parent/name);require(value['status'] in TERMINAL and value['active_workers']==0,'parent is not terminal')
    binding=read(parent/'scope.json')['binding'];request_sha=binding.get('requests_sha256')
    require(isinstance(request_sha,str) and len(request_sha)==64 and all(c in '0123456789abcdef' for c in request_sha),'parent registry SHA unavailable')
    lease=Path(lease_directory) if lease_directory is not None else resilient.data_path('quant-research/experiments/factor-research/.capacity-operator-leases')/request_sha
    if (lease/'run.lock').exists():require(_held is _HELD and read(lease/'run.lock').get('pid')==os.getpid(),'parent family has active collection lease')
    inv=read(inventory);require(inv['inventory_sha256']==b['parent_inventory_sha256']==digest(inv['files'])
        and sha(inventory)==b['parent_inventory_file_sha256'] and file_inventory(parent)==inv['files'],'terminal parent inventory mismatch')
    source=audit_parent(parent,request_sha)
    require(sha(initial/'summary.json')==b['initial_summary_sha256'] and sha(acceptance)==b['initial_acceptance_sha256'] and sha(demand)==b['demand_sha256'],'X/demand binding mismatch')
    initial_summary=read(initial/'summary.json');accepted=read(acceptance);report=read(demand)
    require(accepted['passed'] is True and accepted['summary_sha256']==b['initial_summary_sha256']
        and accepted['run_signature']==initial_summary['run_signature'],'accepted X source mismatch')
    require(report['parent_inventory_sha256']==b['parent_inventory_sha256'] and report['initial_summary_sha256']==b['initial_summary_sha256']
        and report['initial_acceptance_sha256']==b['initial_acceptance_sha256'] and report['read_label_tables'] is False
        and report['input_coverage_certified'] is False,'demand report source/authority mismatch')
    selectors=plan['selectors'];require(1<=len(selectors)<=4,'pilot requires at most four selectors')
    require(len({s['id'] for s in selectors})==len(selectors) and len({annual.request_id(s['request']) for s in selectors})==len(selectors),'duplicate selector')
    checkpoint=read(parent/'checkpoint.json');parents={}
    for s in selectors:
        key=s['parent_actual_request_id'];node=checkpoint['nodes'][key];q=node['public']
        require(node['state']=='unresolved' and node['status']=='unresolved-cap' and annual.request_id(q)==key
            and canonical_parent(q)==s['parent_canonical_request_id'],'parent actual/canonical cap identity mismatch')
        path=parent/'cache'/(key+'.json');require(sha(path)==node['response_sha256'],'parent cache SHA mismatch');cached=read(path)
        raw_path=resilient.frozen.full.inside(parent,cached['source_response_path']);raw=read(raw_path)
        require(sha(raw_path)==cached['source_response_sha256']==s['parent_raw_sha256'] and core.normalized_status(raw)==core.CAP,'parent cap raw mismatch')
        parents[key]=dict(request=q,raw=raw)
    target_symbols={s['request']['params']['ts_code'] for s in selectors}
    for repair in source.get('repairs',[]):
        q=repair['request'];key=repair['request_id']
        if q['params']['ts_code'] not in target_symbols or key in parents:continue
        node=checkpoint['nodes'][key];path=parent/'cache'/(key+'.json')
        require(node['state']=='unresolved' and node['status']=='unresolved-cap' and node['public']==q
            and annual.request_id(q)==key and sha(path)==node['response_sha256'],'additional timing cap identity mismatch')
        cached=read(path);raw_path=resilient.frozen.full.inside(parent,repair['source_response_path']);raw=read(raw_path)
        require(cached['source_response_path']==repair['source_response_path'] and sha(raw_path)==cached['source_response_sha256']==repair['source_response_sha256']
            and raw['request']==q and core.normalized_status(raw)==core.CAP,'additional timing cap raw mismatch')
        # Amounts stay unqualified. validate_demand consumes only period/publication metadata.
        parents[key]=dict(request=q,raw=raw)
    entries={e['id']:e for e in report['entries']};require(len(entries)==len(report['entries']),'duplicate demand identity')
    parts={p['symbol']:p for p in initial_summary['partitions']};xcache={};ranks=defaultdict(set)
    for s in selectors:
        q=s['request'];p=q['params'];parent_q=parents[s['parent_actual_request_id']]['request'];api=q['api_name']
        require(set(q)=={'api_name','params','fields'} and api in core.base.FIELDS and q['fields']==','.join(core.base.FIELDS[api])
            and q['fields']==parent_q['fields'] and api==parent_q['api_name'],'child table/fields changed')
        common={'ts_code','report_type','limit'}
        require(set(p) in (common|{'period'},common|{'start_date','end_date'}) and p['ts_code']==parent_q['params']['ts_code']
            and p['report_type']==parent_q['params']['report_type'] and p['report_type'] in {'1','4','5'} and p['limit']==1000,'unsupported child selector')
        if 'period' in p:annual.explicit_day(p['period'])
        else:
            low,high=map(annual.explicit_day,(p['start_date'],p['end_date']));require(low<=high,'child announcement range inverted')
            if api=='cashflow':require((high-low).days+1<=370,'cashflow child exceeds 370 days')
            if 'start_date' in parent_q['params']:require(parent_q['params']['start_date']<=p['start_date']<=p['end_date']<=parent_q['params']['end_date'],'BS child exceeds parent research range')
        require(type(s['owner_rank']) is int and 0<=s['owner_rank']<4 and s['owner_rank'] not in ranks[s['parent_canonical_request_id']],'ownership order is ambiguous')
        ranks[s['parent_canonical_request_id']].add(s['owner_rank']);require(s['demand_ids'],'selector has no X demand')
        linked=[entries[k] for k in s['demand_ids']]
        for e in linked:
            require(e['symbol']==symbol(p['ts_code']) and e['table']==api and e['report_type']==p['report_type'],'selector/demand identity differs')
            validate_demand(e,initial,parts,source,parents,xcache)
        if 'period' in p:require(any(e['kind']=='amount' and e['required_period']==p['period'] for e in linked),'period selector has no required component')
        else:require(any((e['kind']=='timing' and p['start_date']==e['domain_start'] and p['end_date']==e['domain_end'])
            or (e['kind']=='amount' and e['required_period']<=p['end_date']<=e['observation_date'] and e['required_period']<=p['start_date']) for e in linked),'announcement selector is outside required X domain')
    require(file_inventory(parent)==inv['files'],'parent changed during plan check')
    return SimpleNamespace(plan=plan,plan_sha=sha(plan_path),parents=parents,source_fingerprints=source['fingerprints'],initial_run_signature=initial_summary['run_signature'],
        lease=lease,kwargs=dict(plan_path=plan_path,parent=parent,inventory=inventory,initial=initial,acceptance=acceptance,demand=demand,lease_directory=lease))


def counter(raw,predicate=lambda _:True):return Counter(annual.canonical([r[f] for f in raw['request']['fields'].split(',')]) for r in rows(raw) if predicate(r))


def money_by_identity(raw,predicate=lambda _:True):
    fields=raw['request']['fields'].split(',');groups=defaultdict(set)
    for r in rows(raw):
        if predicate(r):groups[annual.canonical([r[f] for f in fields[:7]])].add(annual.canonical([r[f] for f in fields[7:]]))
    return groups


def compare(parent,child):
    domain=lambda r:matches(r,parent['request']) and matches(r,child['request'])
    a,b=counter(parent,domain),counter(child,domain)
    if a-b:return False,'parent-child-counter-conflict'
    left,right=money_by_identity(parent,domain),money_by_identity(child,domain)
    if any(left[k]!=right[k] for k in left.keys()&right.keys()):return False,'identity-money-conflict'
    return True,dict(parent_rows=sum(a.values()),child_rows=sum(b.values()),cross_evidence='vacuous-no-parent-row' if not a else 'parent-multiset-contained')


def generation(raw):
    snapshots={v.get('snapshot_id') for v in raw.get('body_metadata',{}).values() if v.get('snapshot_id')}
    if raw.get('response_headers',{}).get('x-data-snapshot'):snapshots.add(raw['response_headers']['x-data-snapshot'])
    return snapshots,raw.get('response_headers',{}).get('x-data-source')


def generation_conflict(left,right):
    a,sa=generation(left);b,sb=generation(right)
    return bool((a and b and a!=b) or (sa and sb and sa!=sb))


def run_probe(checked,token,output,*,approved_plan_sha,claim_directory=None,transport=None,clock=None,sleep=None):
    require(checked.plan['status']=='frozen-approved-for-pilot' and checked.plan_sha==approved_plan_sha,'pilot is not approved with the exact plan SHA')
    output=Path(output);require(not output.exists() or not any(output.iterdir()),'pilot output already exists')
    require(not any(output.resolve().is_relative_to(Path(checked.kwargs[name]).resolve()) or Path(checked.kwargs[name]).resolve().is_relative_to(output.resolve())
        for name in ('parent','initial')),'pilot output overlaps immutable input')
    checked.lease.mkdir(parents=True,exist_ok=True);lock=core.backend([]).acquire_lock(checked.lease)
    try:
        fresh=check_plan(**checked.kwargs,_held=_HELD);require(fresh.plan_sha==approved_plan_sha,'approved plan changed before execution');checked=fresh
        claims=Path(claim_directory) if claim_directory is not None else resilient.data_path('quant-research/experiments/factor-research/.component-repair-pilot-claims')
        key=digest([STUDY,checked.initial_run_signature,'first-four-http'])
        try:annual.exclusive_record(claims/(key+'.json'),dict(plan_sha256=approved_plan_sha,max_http_attempts=4,source_binding=checked.plan['bindings']))
        except FileExistsError as error:raise ValueError('pilot family already claimed') from error
        output.mkdir(parents=True,exist_ok=True);os.chmod(output,0o700)
        requests=[s['request'] for s in checked.plan['selectors']];allowed={annual.canonical(q) for q in requests}
        def validate(q):require(annual.canonical(q) in allowed,'outside four-selector repair plan')
        kwargs={}
        if clock is not None:kwargs['clock']=clock
        if sleep is not None:kwargs['sleep']=sleep
        wire=resilient.ResilientTransport(threading.Event(),transport=transport,**kwargs)
        client=annual.AnnualProbeClient(token,transport=wire,request_validator=validate,response_assessor=assess,max_requests=4,
            monotonic=clock or core.base.time.monotonic,sleep=sleep or core.base.time.sleep)
        outcomes=[dict(selector_id=s['id'],state='queued') for s in checked.plan['selectors']];qualified=[];observed=[];stopped=False
        write(output/'plan-binding.json',dict(plan_sha256=approved_plan_sha,bindings=checked.plan['bindings'],source_fingerprints=checked.source_fingerprints))
        for index,s in enumerate(checked.plan['selectors']):
            raw=client.fetch(s['request']);relative='raw/'+str(index+1).zfill(2)+'__'+raw['request_id']+'.json';write(output/relative,raw)
            outcome=dict(selector_id=s['id'],request_id=raw['request_id'],parent_canonical_request_id=s['parent_canonical_request_id'],
                raw_path=relative,raw_sha256=sha(output/relative),observed_status=raw['status'],state='failed-child-input')
            if raw['status'] in core.OBSERVED|{core.CAP}:
                parent=checked.parents[s['parent_actual_request_id']]['raw']
                witnesses=[parent]+[prior for previous,prior in observed if previous['parent_canonical_request_id']==s['parent_canonical_request_id']]
                a,_=generation(parent);b,_=generation(raw)
                if any(generation_conflict(w,raw) for w in witnesses):
                    outcome['reason']='source-generation-conflict';stopped=True
                elif raw['status']==core.CAP:
                    outcome.update(state='unresolved-cap',generation='matching-snapshot' if a and b else 'unproven-no-common-snapshot')
                    observed.append((s,raw))
                else:
                    ok,detail=compare(parent,raw)
                    if ok:
                        for previous,prior in qualified:
                            if previous['parent_canonical_request_id']!=s['parent_canonical_request_id']:continue
                            domain=lambda r:matches(r,prior['request']) and matches(r,raw['request'])
                            if counter(prior,domain)!=counter(raw,domain):ok=False;detail='child-overlap-counter-conflict';break
                    if ok:
                        outcome.update(state='qualified-child-observation',counter_audit=detail,
                            period_filter_evidence='nonempty-rows-match' if 'period' in s['request']['params'] and raw['row_count'] else 'not-proven-by-empty-page' if 'period' in s['request']['params'] else 'announcement-filter',
                            generation='matching-snapshot' if a and b else 'unproven-no-common-snapshot')
                        qualified.append((s,raw));observed.append((s,raw))
                    else:outcome['reason']=detail;stopped=True
            else:outcome['reason']=raw['status'];stopped=True
            outcomes[index]=outcome
            if stopped:break
        owners={}
        for s,raw in qualified:
            for entity,count in counter(raw).items():
                key=(s['parent_canonical_request_id'],entity);candidate=(s['owner_rank'],s['id'],count)
                if key not in owners or candidate[0]<owners[key][0]:owners[key]=candidate
        owned=Counter()
        for _,owner,count in owners.values():owned[owner]+=count
        result=dict(schema_version=1,status='stopped-on-child-input-conflict' if stopped else 'registered-pilot-attempts-finished',
            plan_sha256=approved_plan_sha,http_attempts=client.http_attempts,outcomes=outcomes,prospective_owner_rows=dict(owned),
            read_label_tables=False,input_coverage_certified=False,full_financial_history_certified=False,computed_ic=False,computed_models=False,computed_strategy_returns=False,
            source=dict(kind='local-reference',files=list(CODE_FILES)))
        require(file_inventory(checked.kwargs['parent'])==read(checked.kwargs['inventory'])['files'],'immutable parent changed during pilot')
        write(output/'receipt.json',result);return result
    finally:
        if lock.is_file() and read(lock).get('pid')==os.getpid():lock.unlink()


def main():
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--execute',action='store_true');mode.add_argument('--check-plan',action='store_true')
    for name in ('plan','parent','inventory','initial','acceptance','demand','output'):parser.add_argument('--'+name,type=Path)
    parser.add_argument('--approved-plan-sha');args=parser.parse_args()
    if not args.execute and not args.check_plan:
        print(json.dumps(dict(status='component-repair-pilot-interface',limits=LIMITS,http_budget_now=0,proposal_executable=False)));return 0
    require(all(getattr(args,k) is not None for k in ('plan','parent','inventory','initial','acceptance','demand')),'explicit terminal source/X/demand bindings required')
    checked=check_plan(args.plan,parent=args.parent,inventory=args.inventory,initial=args.initial,acceptance=args.acceptance,demand=args.demand)
    if args.check_plan:
        print(json.dumps(dict(status='bound-pilot-plan-checked',plan_sha256=checked.plan_sha,selectors=len(checked.plan['selectors']),network_performed=False)));return 0
    require(args.output is not None and args.approved_plan_sha is not None,'explicit output and approved plan SHA required')
    require(args.output.resolve().is_relative_to(resilient.data_path('quant-research/experiments').resolve()),'private pilot output required')
    require(checked.plan['status']=='frozen-approved-for-pilot' and checked.plan_sha==args.approved_plan_sha,'proposal is not executable')
    token=os.environ.get('PERSONAL_QUANT_TUSHARE_TOKEN')
    if not token:require(sys.stdin.isatty(),'existing credential environment or hidden terminal required');token=getpass.getpass('既有中转卡（不回显、不保存）：')
    result=run_probe(checked,token,args.output,approved_plan_sha=args.approved_plan_sha)
    print(json.dumps({k:result[k] for k in ('status','http_attempts','input_coverage_certified')},ensure_ascii=False));return 0


if __name__=='__main__':raise SystemExit(main())
