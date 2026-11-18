"""独立terminal输入包装：cap金额隔离，正面披露时点进入原经济引擎。

冻结collector/operating builder/经济公式均不改。type1使用原披露屏障；
其它cap类型仅以原kind/public/priority的无金额元数据版本参与选择。
"""

import argparse
from collections import Counter,defaultdict
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import uuid


ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m


operating=imported('terminal_timing_frozen_operating',HERE/'build_economic_operating_panel.py')
base=operating.engine();old=base.full.old;core=base.core
ENTRY='studies/factor-research/build_economic_terminal_timing_panel.py'
IDENTITY=('ts_code','ann_date','f_ann_date','end_date','report_type','comp_type','update_flag')


def require(value,message):
    if not value:raise ValueError(message)


def collect_entries(anchor_snapshot,range_snapshot):
    entries=[]
    for dataset,directory in [('anchor',Path(anchor_snapshot)),('range',Path(range_snapshot))]:
        for node in base.full.read_json(directory/'request-windows.json'):
            candidate=(node['state']=='failed' if dataset=='anchor' else node['state']=='unresolved' and node.get('status')=='unresolved-cap')
            if not candidate or not node.get('response_sha256'):continue
            key=node['request_id'];path=directory/'cache'/(key+'.json')
            require(old.file_hash(path)==node['response_sha256'],'cap cache SHA changed')
            cached=base.full.read_json(path);raw_path=base.full.inside(directory,cached['source_response_path'])
            require(old.file_hash(raw_path)==cached['source_response_sha256'],'cap raw SHA changed');raw=base.full.read_json(raw_path)
            if core.normalized_status(raw)!=core.CAP:
                require(dataset=='anchor','unresolved source is not an accepted cap');continue
            require(raw['request']==node['public'] and raw['request_id']==key and raw['body_read_complete'] is True,'cap source identity/close mismatch')
            for ordinal,values in enumerate(raw['items']):
                row=dict(zip(raw['response_fields'],values));identity={k:row[k] for k in IDENTITY}
                period=old.pd.Timestamp(str(identity['end_date']));kind=str(int(old.Decimal(str(identity['report_type']))))
                standard=period.strftime('%m%d') in {'0331','0630','0930','1231'}
                evidence_id='/'.join([dataset,node['public']['api_name'],key,cached['source_response_sha256'],str(ordinal)])
                entries.append(dict(dataset=dataset,statement=node['public']['api_name'],request_id=key,canonical_request_id=base.canonical_id(node['public']),
                    source_response_path=cached['source_response_path'],source_response_sha256=cached['source_response_sha256'],ordinal=ordinal,
                    identity=identity,normalized_report_type=kind,evidence_id=evidence_id,source_ref='cap-timing/'+evidence_id,
                    used_for_timing=standard,reason='standard-period' if standard else 'non-standard-fiscal-period'))
            require(old.file_hash(path)==node['response_sha256'] and old.file_hash(raw_path)==cached['source_response_sha256'],'cap changed while reading')
    return sorted(entries,key=lambda e:(e['dataset'],e['request_id'],e['ordinal']))


def identity_key(row):return old.digest({k:row[k] for k in IDENTITY})


def assert_cap_source_consistency(anchor_snapshot,range_snapshot):
    """cap钱只作源一致性证据；正文恢复不得静默丢旧记录或择新金额。"""
    caps=[];qualified=defaultdict(list)
    for dataset,directory in [('anchor',Path(anchor_snapshot)),('range',Path(range_snapshot))]:
        for node in base.full.read_json(directory/'request-windows.json'):
            candidate=node['state']=='complete' or (node['state']=='failed' if dataset=='anchor' else node['state']=='unresolved' and node.get('status')=='unresolved-cap')
            if not candidate or not node.get('response_sha256'):continue
            path=directory/'cache'/(node['request_id']+'.json');require(old.file_hash(path)==node['response_sha256'],'consistency cache SHA changed')
            cached=base.full.read_json(path);raw_path=base.full.inside(directory,cached['source_response_path'])
            require(old.file_hash(raw_path)==cached['source_response_sha256'],'consistency raw SHA changed');raw=base.full.read_json(raw_path)
            require(raw['request']==node['public'] and raw['request_id']==node['request_id'],'consistency request identity changed')
            item=(node['public'],[dict(zip(raw['response_fields'],values)) for values in raw['items']])
            normalized=core.normalized_status(raw)
            if node['state']=='complete':
                require(cached['status'] in {'success','empty'} and normalized in core.OBSERVED,'qualified source is not an observed page')
                qualified[base.canonical_id(node['public'])].append(item)
            elif normalized==core.CAP:caps.append(item)
            require(old.file_hash(path)==node['response_sha256'] and old.file_hash(raw_path)==cached['source_response_sha256'],'consistency source changed while reading')
    checks=0
    def within(row,q):
        params=q['params'];return ('start_date' not in params or params['start_date']<=str(row['ann_date'])<=params['end_date'])
    for parent,parent_rows in caps:
        for child,child_rows in qualified.get(base.canonical_id(parent),[]):
            common=lambda row:within(row,parent) and within(row,child)
            left=[r for r in parent_rows if common(r)];right=[r for r in child_rows if common(r)];fields=old.FIELDS[parent['api_name']]
            a=Counter(old.digest([r[f] for f in fields]) for r in left);b=Counter(old.digest([r[f] for f in fields]) for r in right)
            require(not a-b,'cap-qualified common-domain entity Counter conflict')
            monetary=[]
            for records in (left,right):
                grouped=defaultdict(set)
                for row in records:grouped[identity_key(row)].add(old.digest([row[f] for f in fields[7:]]))
                monetary.append(grouped)
            require(all(monetary[0][key]==monetary[1][key] for key in monetary[0].keys()&monetary[1].keys()),'cap-qualified identity monetary conflict')
            checks+=1
    return checks


def private_economic(entries):
    name='quant_research.factors._terminal_cap_timing_'+uuid.uuid4().hex
    econ=imported(name,ROOT/'src/quant_research/factors/economic.py')
    original=econ.statement_versions;by_symbol=defaultdict(lambda:defaultdict(list));barriers=defaultdict(list)
    for e in entries:
        if not e['used_for_timing']:continue
        identity=e['identity'];symbol=econ.fin._symbol(identity['ts_code'])
        if e['normalized_report_type']=='1':
            barriers[e['statement']].append(dict(ts_code=identity['ts_code'],end_date=identity['end_date'],ann_date=identity['ann_date'],
                report_type='1',comp_type=identity['comp_type'],source_ref=e['source_ref']))
        else:
            stub=dict(identity,**{f:None for f in old.FIELDS[e['statement']][7:]},source_record_id='cap-timing/'+e['evidence_id'],source_ref=e['source_ref'])
            by_symbol[e['statement']][symbol].append(stub)
    def versions(records,table,symbols):
        records=econ.fin._records(records);covered={identity_key(r) for r in records}
        stubs=[r for s in symbols for r in by_symbol[table].get(s,[]) if identity_key(r) not in covered]
        ids={econ.fin._row_id(r) for r in stubs}
        result,ignored,outside=original(records+stubs,table,symbols)
        for symbol,values in result.items():
            result[symbol]=[replace(v,value=None,status='unrecoverable_disclosed_period') if ids.intersection(v.row_ids) else v for v in values]
        return result,ignored,outside
    econ.statement_versions=versions
    return econ,dict(barriers)


def source_view(anchor_snapshot,range_snapshot,contract):
    e=operating.engine();symbols=[old._symbol(s) for s in contract['plan']['symbols']]
    source=e.load_combined_snapshot(anchor_snapshot,range_snapshot,contract['plan'],symbols,
        **{k:v for k,v in contract.items() if k!='plan'})
    assert_cap_source_consistency(anchor_snapshot,range_snapshot)
    return source


def materialize(initial,legacy,anchor_snapshot,range_snapshot,output,*,acceptance,expected_run_signature,plan,anchor_binding,
        range_plan,range_binding,correction_notices,operator_mode=False,operator_plan=None,operator_lease=None):
    output=Path(output)
    protected=(initial,legacy,anchor_snapshot,range_snapshot,
        operating.operating.data_path('quant-research/experiments/factor-research/economic-panel'),
        operating.operating.data_path('quant-research/experiments/factor-research/economic-full-panel'))
    require(not any(output.resolve().is_relative_to(Path(p).resolve()) or Path(p).resolve().is_relative_to(output.resolve()) for p in protected),
        'terminal timing output overlaps immutable input')
    require(not output.exists() or output.is_dir() and not any(output.iterdir()),'existing timing input evidence must not be overwritten')
    contract=dict(plan=plan,anchor_binding=anchor_binding,range_plan=range_plan,range_binding=range_binding,
        operator_mode=operator_mode,operator_plan=operator_plan,operator_lease=operator_lease)
    initial_source=source_view(anchor_snapshot,range_snapshot,contract)
    entries=collect_entries(anchor_snapshot,range_snapshot);entry_digest=old.digest(entries)
    package=dict(schema_version=1,scope='terminal-cap-positive-timing-only',baseline_source_fingerprints=initial_source['fingerprints'],entries=entries)
    tag=dict(schema_version=1,entries_sha256=entry_digest,entry_count=len(entries),builder_sha256=old.file_hash(Path(__file__)))
    e=operating.engine();e.SOURCE_FILES=tuple(dict.fromkeys(e.SOURCE_FILES+(ENTRY,)))
    load=e.load_combined_snapshot
    def with_fingerprint(*args,**kwargs):
        value=load(*args,**kwargs);fresh=collect_entries(anchor_snapshot,range_snapshot)
        require(value['fingerprints']==initial_source['fingerprints'] and fresh==entries,'terminal timing source changed')
        value['fingerprints']=dict(value['fingerprints'],terminal_cap_timing=tag);return value
    e.load_combined_snapshot=with_fingerprint
    factory=e.imported
    def wrapped_import(name,path):
        module=factory(name,path)
        if Path(path).name=='build_economic_full_panel.py':
            econ,barriers=private_economic(entries)
            def snapshots(bs,cf,observations,symbols,**kwargs):
                supplied=kwargs.pop('disclosure_barriers',None) or {}
                merged={table:list(supplied.get(table,[]))+[r for r in barriers.get(table,[]) if econ.fin._symbol(r['ts_code']) in symbols]
                    for table in ('balancesheet','cashflow')}
                return econ.build_economic_snapshots(bs,cf,observations,symbols,disclosure_barriers=merged,**kwargs)
            module.old.build_economic_snapshots=snapshots
        return module
    e.imported=wrapped_import
    try:
        result=e.materialize(initial,legacy,anchor_snapshot,range_snapshot,output,acceptance=acceptance,
            expected_run_signature=expected_run_signature,plan=plan,anchor_binding=anchor_binding,range_plan=range_plan,
            range_binding=range_binding,correction_notices=correction_notices,operator_mode=operator_mode,
            operator_plan=operator_plan,operator_lease=operator_lease)
        old.write_json(output/'cap-timing-evidence.json',package)
        result['cap_timing_evidence']=dict(path='cap-timing-evidence.json',schema_version=1,sha256=old.file_hash(output/'cap-timing-evidence.json'),entries_sha256=entry_digest)
        result['timing_scope']='positive terminal-cap metadata only; all cap amounts excluded; source coverage unchanged'
        require(collect_entries(anchor_snapshot,range_snapshot)==entries,'cap source changed before terminal input publication')
        old.write_json(output/'summary.json',result);return result
    except BaseException:
        if output.exists():
            (output/'summary.json').unlink(missing_ok=True)
            old.write_json(output/'progress.json',dict(status='failed-terminal-timing-materialization',computed_models=False,computed_strategy_returns=False))
        raise


def default_contract(initial,legacy,range_snapshot):
    plan_path=HERE/'economic-complement-collection-plan.json';plan,_=base.full.complement.load_plan(plan_path,legacy=legacy,initial=initial)
    binding=base.full.expected_binding(plan,old.file_hash(plan_path),old.file_hash(HERE/'collect_economic_complement.py'))
    range_plan,_=core.load_plan(HERE/'economic-research-range-plan.json')
    lease=operating.operating.data_path('quant-research/experiments/factor-research/.capacity-operator-leases')/range_plan['requests_sha256']/'run.lock'
    return dict(plan=plan,anchor_binding=binding,range_plan=range_plan,range_binding=base.full.read_json(Path(range_snapshot)/'scope.json')['binding'],
        operator_mode=True,operator_plan=base.operator.load_operator_plan(HERE/'economic-capacity-operator-plan.json'),operator_lease=lease)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true')
    for name in ('initial','legacy','anchor-snapshot','range-snapshot','output'):parser.add_argument('--'+name,type=Path)
    args=parser.parse_args()
    if not args.execute:
        print(json.dumps(dict(status='terminal-positive-timing-input-plan',cap_amounts_admitted=False,network_performed=False,computed_models=False)));return
    require(all(v is not None for v in vars(args).values()),'explicit immutable inputs and independent output required')
    require(args.output.resolve().is_relative_to(operating.operating.data_path('quant-research/experiments').resolve()),'private timing input output required')
    contract=default_contract(args.initial,args.legacy,args.range_snapshot)
    result=materialize(args.initial,args.legacy,args.anchor_snapshot,args.range_snapshot,args.output,
        acceptance=HERE/'inputs/initial-panel-acceptance.json',expected_run_signature=contract['plan']['initial_input']['run_signature'],
        correction_notices=base.full.read_json(HERE/'inputs/economic-correction-notices.json')['notices'],**contract)
    print(json.dumps({k:result[k] for k in ('status','run_signature','requested_symbols','observations','input_rows','factor_rows')}))


if __name__=='__main__':main()
