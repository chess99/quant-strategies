"""官方Tushare两表接入准备；预算与pilot接受前不读取凭据或发送请求。

官方输出独立保存，旧中转成功页不重发。只复用安全fetch实现，独立验证官方
HTTPS端点；不继承中转的元数据占位例外，不认证完整历史或原始vintage。
"""
import argparse
from collections import Counter,defaultdict
from decimal import Decimal
import getpass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
from quant_research.paths import data_path

HERE=Path(__file__).resolve().parent


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


annual=imported('official_safe_fetch_implementation',HERE/'probe_economic_annual_contract.py')
complement=imported('official_frozen_relay_scope',HERE/'collect_economic_complement.py')
full=imported('official_terminal_source_reader',HERE/'build_economic_full_panel.py')
ENDPOINT='https://api.tushare.pro'
CLAIM_ROOT=data_path('quant-research/experiments/.official-economic-claims')
OBSERVED={'observed-page','observed-empty-page'}
FIELDS=annual.FIELDS


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(annual.canonical(value).encode()).hexdigest()
def key(public):return annual.request_id(public)


def pilot_requests():
    return [dict(api_name=api,params=dict(ts_code=s,report_type=t,limit=1000),fields=','.join(FIELDS[api]))
        for s in ('000651.SZ','601985.SH') for api in FIELDS for t in ('1','4','5')]


def official_assess(public,http,payload,headers):
    check=dict(public,params=dict(public['params'],start_date='19000101',end_date='99991231'))
    status,_=annual.assess(check,http,payload,headers)
    return status,'unknown-official-default-period-and-history-completeness'


class OfficialClient(annual.AnnualProbeClient):
    """一次性官方请求；复用安全读取/脱敏，不调用中转构造器或改其全局URL。"""
    def __init__(self,token,public,*,endpoint=ENDPOINT,transport=None,clock=time.monotonic,sleep=time.sleep):
        if endpoint!=ENDPOINT:raise ValueError('only the official Tushare HTTPS endpoint is permitted')
        if not isinstance(token,str) or not token or re.search(r'\s',token):raise ValueError('invalid official credential')
        if (public['api_name'] not in FIELDS or set(public['params'])!={'ts_code','report_type','limit'}
                or public['params']['report_type'] not in {'1','4','5'} or public['params']['limit']!=1000
                or not re.fullmatch(r'\d{6}\.(SH|SZ|BJ)',public['params']['ts_code'])
                or public['fields']!=','.join(FIELDS[public['api_name']])):raise ValueError('invalid official fixed statement selector')
        expected=annual.canonical(public)
        def validate(q):
            if annual.canonical(q)!=expected:raise ValueError('official one-shot selector changed')
        self._token=token;self.endpoint=endpoint;self.transport=transport;self.clock=clock;self.sleep=sleep
        self.request_validator=validate;self.response_assessor=official_assess;self.max_requests=1
        self._last_end=None;self._seen=set();self._lock=threading.Lock();self.http_attempts=0
    def fetch(self,public):
        result=super().fetch(public)
        return dict(result,provider='tushare-official',endpoint=ENDPOINT)


def official_token(environment=None,*,interactive=None):
    environment=os.environ if environment is None else environment
    token=environment.get('TUSHARE_OFFICIAL_TOKEN')
    if token:return token
    interactive=sys.stdin.isatty() if interactive is None else interactive
    if not interactive:raise ValueError('separate official token or hidden terminal required')
    return getpass.getpass('Tushare官方Token（不回显、不保存）：')


def check_budget(plan):
    budget=plan['budget']
    if (plan['status']!='ready' or budget['approval_status']!='approved'
            or budget['approved_max_cny']!=200):raise ValueError('official subscription budget is not approved')


def validate_plan(plan):
    if (plan['endpoint']!=ENDPOINT or plan['pilot_pages']!=12 or plan['bulk_pages']!=4900
            or plan['maximum_authorized_logical_pages']!=4912 or plan['pilot_requests']!=pilot_requests()
            or plan['minimum_completion_gap_seconds']!=1 or plan['automatic_retries'] is not False
            or plan['default_history_certified'] is not False):raise ValueError('official fixed request contract changed')
    required={'studies/factor-research/collect_economic_official.py',
        'studies/factor-research/probe_economic_annual_contract.py',
        'studies/factor-research/probe_economic_default_pages.py',
        'studies/factor-research/collect_economic_complement.py',
        'studies/factor-research/build_economic_full_panel.py',
        'studies/factor-research/build_economic_panel.py','studies/factor-research/collect_economic_inputs.py'}
    if set(plan['source_dependencies'])!=required:raise ValueError('official source dependency set incomplete')


def remaining_requests(nodes,registered):
    expected={key(q):q for q in registered}
    if len(nodes)!=len(expected) or {n['request_id'] for n in nodes}!=set(expected):raise ValueError('relay root set changed')
    states={n['request_id']:n for n in nodes}
    for k,n in states.items():
        if n['public']!=expected[k] or n['state'] not in {'complete','failed','queued'}:raise ValueError('relay root identity/state changed')
        if n['state']=='complete' and n.get('status') not in {'success','empty'}:raise ValueError('relay completed status invalid')
    return [q for q in registered if states[key(q)]['state']!='complete']


def terminal_source(directory):
    relay_plan,symbols=complement.load_plan(HERE/'economic-complement-collection-plan.json')
    binding=full.expected_binding(relay_plan,sha(HERE/'economic-complement-collection-plan.json'),sha(HERE/'collect_economic_complement.py'))
    source=full.load_complement_snapshot(directory,relay_plan,[s[-2:]+s[:6] for s in symbols],expected_scope_binding=binding)
    nodes=annual.strict_json((Path(directory)/'request-windows.json').read_bytes())
    remaining=remaining_requests(nodes,complement.make_requests(symbols))
    return source,remaining


def load_source(plan,directory):
    for name,h in plan['source_dependencies'].items():
        if sha(ROOT/name)!=h:raise ValueError('official source dependency changed')
    source,remaining=terminal_source(directory)
    if (source['fingerprints']!=plan['relay_snapshot_fingerprints'] or len(remaining)!=4900
            or source['coverage']['complete_roots']!=110 or digest(remaining)!=plan['bulk_requests_sha256']):
        raise ValueError('frozen relay terminal source changed')
    return remaining


def reference_sources():
    """固定已有资料的同表同类型参考；只读原值，不把不同报表类型互替。"""
    base=data_path('quant-research/experiments/factor-research')
    groups={
        'legacy-wide-prefix':base/'next-economic-collection/cache',
        'existing-default-cashflow':base/'economic-default-pages-probe/raw',
        'existing-financial-probe':base/'next-economic-inputs-probe'}
    refs=defaultdict(list);inventory=defaultdict(list)
    for dataset,directory in groups.items():
        for path in directory.glob('*.json'):
            item=annual.strict_json(path.read_bytes());q=item.get('request',item)
            if q.get('api_name') not in FIELDS or 'params' not in q:continue
            params=q['params'];symbol=params.get('ts_code');kind=params.get('report_type','1')
            if dataset=='legacy-wide-prefix' and symbol!='000651.SZ':continue
            if dataset=='existing-financial-probe' and not (symbol=='601985.SH' and q['api_name']=='balancesheet' and kind in {'4','5'}):continue
            if symbol not in {'000651.SZ','601985.SH'} or kind not in {'1','4','5'}:continue
            names=item.get('response_fields') or [];items=item.get('items') or []
            if items and set(FIELDS[q['api_name']])-set(names):raise ValueError('reference field projection incomplete')
            target=next(q0 for q0 in pilot_requests() if q0['api_name']==q['api_name'] and q0['params']['ts_code']==symbol and q0['params']['report_type']==kind)
            rows=[dict(zip(names,row)) for row in items]
            projected=[{f:row[f] for f in FIELDS[q['api_name']]} for row in rows]
            fingerprint=sha(path);inventory[dataset].append((path.name,fingerprint))
            refs[key(target)].append(dict(dataset=dataset,source_sha256=fingerprint,rows=projected,
                ann_start=params.get('start_date'),ann_end=params.get('end_date')))
    return dict(refs),{k:digest(sorted(v)) for k,v in inventory.items()}


def compare_rows(official,reference,q):
    names=FIELDS[q['api_name']]
    def normalized(row):
        output=[]
        for field in names:
            value=row[field]
            if value is None or value=='':value=None
            elif field in {'report_type','comp_type','update_flag','total_assets','n_cashflow_act','net_profit'}:
                value=str(Decimal(str(value)).normalize())
            output.append(value)
        return tuple(output)
    a,b=Counter(map(normalized,official)),Counter(map(normalized,reference));am=defaultdict(set);bm=defaultdict(set)
    for row in a:am[row[:7]].add(row[7:])
    for row in b:bm[row[:7]].add(row[7:])
    return dict(matched_rows=sum((a&b).values()),official_only_rows=sum((a-b).values()),
        reference_only_rows=sum((b-a).values()),official_only_records=[list(r) for r in (a-b).elements()],
        reference_only_records=[list(r) for r in (b-a).elements()],
        conflicting_identities=[dict(identity=list(k),official_values=[list(v) for v in sorted(am[k],key=str)],
            reference_values=[list(v) for v in sorted(bm[k],key=str)]) for k in sorted(set(am)&set(bm),key=str) if am[k]!=bm[k]])


def official_scope(plan):
    return dict(provider='tushare-official',endpoint=ENDPOINT,bulk_requests_sha256=plan['bulk_requests_sha256'],
        relay_snapshot_fingerprints=plan['relay_snapshot_fingerprints'],maximum_authorized_logical_pages=4912,
        source_dependencies=plan['source_dependencies'])


def claim_official_output(request_set_hash,output):
    claim=CLAIM_ROOT/(request_set_hash+'.json')
    value=dict(provider='tushare-official',output=str(Path(output).resolve()),bulk_requests_sha256=request_set_hash)
    try:annual.exclusive_record(claim,value)
    except FileExistsError:
        if annual.strict_json(claim.read_bytes())!=value:raise ValueError('official scope already bound to another output')


def check_pilot_acceptance(output,acceptance_path,*,plan):
    if acceptance_path is None or not Path(acceptance_path).is_file():raise ValueError('official pilot acceptance required before bulk')
    value=annual.strict_json(Path(acceptance_path).read_bytes());output=Path(output)
    receipt=annual.strict_json((output/'pilot-receipt.json').read_bytes())
    if (value.get('accepted_for_bulk') is not True or value.get('review_status')!='accepted'
            or value.get('unresolved_material_differences')!=0 or receipt['request_scope_complete'] is not True
            or value.get('pilot_receipt_sha256')!=sha(output/'pilot-receipt.json')
            or value.get('pilot_comparison_sha256')!=sha(output/'pilot-comparison.json')):
        raise ValueError('official pilot evidence/review is not accepted')
    if receipt['registered_requests']!=12 or receipt['completed_requests']!=12:
        raise ValueError('official pilot is not the complete fixed12')
    scope=annual.strict_json((output/'scope.json').read_bytes())
    if (scope!=official_scope(plan) or sha(output/'scope.json')!=receipt['scope_sha256']
            or receipt['source_dependencies']!=plan['source_dependencies']):
        raise ValueError('official pilot scope/source changed')
    index=annual.strict_json((output/'checkpoint.json').read_bytes())
    expected={key(q) for q in pilot_requests()}
    if set(receipt.get('raw_snapshot',{}))!=expected:raise ValueError('official pilot raw snapshot incomplete')
    for q in pilot_requests():
        if index.get(key(q))!=receipt['raw_snapshot'][key(q)]:raise ValueError('official pilot index/raw snapshot hash changed')
        if cached_raw(output,receipt['raw_snapshot'][key(q)],q)['status'] not in OBSERVED:
            raise ValueError('official pilot raw evidence is incomplete')


def cached_raw(output,entry,q):
    path=(Path(output)/entry['path']).resolve()
    if not path.is_relative_to(Path(output).resolve()) or sha(path)!=entry['sha256']:raise ValueError('official raw hash/path mismatch')
    raw=annual.strict_json(path.read_bytes())
    if raw.get('provider')!='tushare-official' or raw.get('endpoint')!=ENDPOINT or raw.get('request')!=q:
        raise ValueError('official provider/request identity mismatch')
    if raw['status'] in OBSERVED:
        groups=raw['body_metadata'];payload=dict(groups.get('top',{}),code=raw['provider_code'],
            data=dict(groups.get('data',{}),fields=raw['response_fields'],items=raw['items']))
        if 'meta' in groups:payload['meta']=groups['meta']
        if (official_assess(q,raw['http_status'],payload,raw['response_headers'])[0]!=raw['status']
                or raw['row_count']!=len(raw['items']) or raw['body_read_complete'] is not True):
            raise ValueError('official observed cache is unqualified')
    return raw


def collect_phase(plan,requests,output,phase,client_factory,*,references,pilot_acceptance=None,
                  clock=time.monotonic,sleep=time.sleep):
    check_budget(plan);validate_plan(plan);output=Path(output)
    if phase=='pilot':
        if requests!=pilot_requests():raise ValueError('official pilot selectors changed')
    elif phase=='bulk':
        check_pilot_acceptance(output,pilot_acceptance,plan=plan)
        if len(requests)!=4900 or digest(requests)!=plan['bulk_requests_sha256']:raise ValueError('official bulk selectors changed')
    else:raise ValueError('unknown official phase')
    if output.exists() and any(output.iterdir()) and not (output/'scope.json').is_file():
        raise ValueError('existing non-official evidence must not be modified')
    output.mkdir(parents=True,exist_ok=True);os.chmod(output,0o700)
    lock=output/'run.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except FileExistsError as error:raise ValueError('official collector already locked') from error
    with os.fdopen(fd,'w') as f:json.dump(dict(pid=os.getpid()),f)
    try:
        scope=official_scope(plan)
        scope_path=output/'scope.json'
        if scope_path.exists() and annual.strict_json(scope_path.read_bytes())!=scope:raise ValueError('official output scope changed')
        annual.write_private(scope_path,scope)
        index_path=output/'checkpoint.json';index=annual.strict_json(index_path.read_bytes()) if index_path.exists() else {}
        attempts=reused=0;outcomes=[];comparisons=[];last_end=None
        for q in requests:
            identity=key(q)
            if identity in index:
                raw=cached_raw(output,index[identity],q)
                if raw['status'] not in OBSERVED:raise ValueError('failed official request retained; explicit review required, no retry')
                reused+=1
            else:
                if len(index)>=4912:raise ValueError('official logical request budget exhausted')
                if last_end is not None:sleep(max(0.,1.-(clock()-last_end)))
                raw=client_factory(q).fetch(q);last_end=clock();attempts+=1
                path=output/'raw'/(identity+'.json');annual.write_private(path,raw)
                index[identity]=dict(path=str(path.relative_to(output)),sha256=sha(path))
                annual.write_private(index_path,index)
            outcomes.append(dict(request_id=identity,status=raw['status'],row_count=raw.get('row_count'),
                                 provider_code=raw.get('provider_code'),http_status=raw.get('http_status')))
            if raw['status'] not in OBSERVED:break
            if phase=='pilot':
                rows=[dict(zip(raw['response_fields'],r)) for r in raw['items']]
                sources=references.get(identity,[])
                if not sources:comparisons.append(dict(request_id=identity,status='no-prior-same-type-reference'))
                for ref in sources:
                    selected=[r for r in rows if (ref.get('ann_start') is None or r['ann_date']>=ref['ann_start'])
                        and (ref.get('ann_end') is None or r['ann_date']<=ref['ann_end'])]
                    comparisons.append(dict(request_id=identity,dataset=ref['dataset'],source_sha256=ref['source_sha256'],
                        comparison_ann_range=[ref.get('ann_start'),ref.get('ann_end')],**compare_rows(selected,ref['rows'],q)))
        complete=len(outcomes)==len(requests) and all(r['status'] in OBSERVED for r in outcomes)
        receipt=dict(provider='tushare-official',phase=phase,registered_requests=len(requests),
            completed_requests=sum(r['status'] in OBSERVED for r in outcomes),http_attempts_this_run=attempts,
            cache_reused=reused,request_scope_complete=complete,outcomes=outcomes,
            full_financial_history_certified=False,default_date_range_certified=False,automatic_retries=False,
            old_relay_modified=False,computed_ic=False,computed_strategy_returns=False)
        receipt.update(scope_sha256=sha(scope_path),phase_requests_sha256=digest(requests),
            checkpoint_sha256=sha(index_path),source_dependencies=plan['source_dependencies'])
        if phase=='pilot':receipt['raw_snapshot']={key(q):dict(index[key(q)]) for q in requests if key(q) in index}
        if phase=='pilot' and complete and attempts==0 and (output/'pilot-receipt.json').is_file():
            previous=annual.strict_json((output/'pilot-receipt.json').read_bytes())
            if previous['request_scope_complete'] is True:
                return dict(receipt,canonical_pilot_evidence_unchanged=True)
        if phase=='pilot':annual.write_private(output/'pilot-comparison.json',dict(comparisons=comparisons,
            requires_manual_acceptance=True,complete_history_certified=False))
        annual.write_private(output/(phase+'-receipt.json'),receipt);return receipt
    finally:
        if lock.exists():lock.unlink()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--phase',choices=['pilot','bulk'],default='pilot')
    parser.add_argument('--plan',type=Path,default=HERE/'official-economic-collection-plan.json')
    parser.add_argument('--relay-snapshot',type=Path,default=data_path('quant-research/experiments/factor-research/economic-default-complement'))
    parser.add_argument('--output',type=Path,default=data_path('quant-research/experiments/factor-research/economic-official'))
    parser.add_argument('--pilot-acceptance',type=Path)
    args=parser.parse_args();plan=annual.strict_json(args.plan.read_bytes());validate_plan(plan)
    if not args.execute:
        print(json.dumps(dict(status=plan['status'],pilot_pages=12,bulk_pages=4900,
            maximum_logical_pages=4912,network_performed=False,credentials_read=False,spent_cny=plan['budget']['spent_cny'])));return
    check_budget(plan)
    if not args.output.resolve().is_relative_to(data_path('quant-research/experiments').resolve()):raise ValueError('private official output required')
    if args.phase=='bulk':check_pilot_acceptance(args.output,args.pilot_acceptance,plan=plan)
    remaining=load_source(plan,args.relay_snapshot)
    references,fingerprints=reference_sources()
    if fingerprints!=plan['pilot_reference_fingerprints']:raise ValueError('official pilot reference source changed')
    claim_official_output(plan['bulk_requests_sha256'],args.output)
    token=official_token()
    requests=pilot_requests() if args.phase=='pilot' else remaining
    result=collect_phase(plan,requests,args.output,args.phase,lambda q:OfficialClient(token,q),
        references=references,pilot_acceptance=args.pilot_acceptance)
    print(json.dumps({k:result[k] for k in ('phase','registered_requests','completed_requests',
        'http_attempts_this_run','cache_reused','request_scope_complete')}))
    if not result['request_scope_complete']:raise SystemExit(1)


if __name__=='__main__':main()
