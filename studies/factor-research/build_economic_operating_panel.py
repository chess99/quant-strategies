"""通用resilient来源的独立输入入口；复用冻结range/full网格与经济引擎。

历史manual/op不改写规则；新协议只增加来源审计及明确no-HTTP预算queued分支。
不读取labels、不释放IC或收益统计，输出仍供同一独立输入verifier验收。
"""

import argparse
from pathlib import Path
import importlib.util
import json


HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


operating=imported('operating_panel_resilient_contract',HERE/'operate_economic_resilient.py')


def engine(repository=ROOT):
    result=imported('operating_panel_private_frozen_range',HERE/'build_economic_range_panel.py')
    original_audit=result.audit_operator_snapshot;original_budget=result._budget_queued
    def audit(directory,requests,binding,*,operator_plan):
        if binding.get('kind')==operating.POLICY['id']:
            return operating.audit_source(directory,requests,binding,operator_plan=operator_plan,repository=repository)
        return original_audit(directory,requests,binding,operator_plan=operator_plan)
    def budget(node,cached,raw,key):
        if cached is not None and operating.classify(raw)=='transport':
            marker=node.get('operation_budget',{})
            operating.require(node.get('status')=='queued-operation-budget' and marker.get('reason')=='operation-budget-exhausted'
                and marker.get('request_id')==key and type(marker.get('new_transport_attempts_for_request')) is int
                and marker['new_transport_attempts_for_request']>=0 and marker.get('last_observed_status') in {None,cached['status']},
                'transport queued node lacks explicit operation budget evidence')
            return
        if cached is not None:operating.require(operating.classify(raw)=='capacity','unknown response cannot be operation-budget queued')
        return original_budget(node,cached,raw,key)
    result.audit_operator_snapshot=audit;result._budget_queued=budget
    result.SOURCE_FILES=tuple(dict.fromkeys(result.SOURCE_FILES+operating.RUNTIME_FILES))
    return result


def load_range_snapshot(directory,requests,*,execution_repository=ROOT,**kwargs):
    return engine(execution_repository).load_range_snapshot(directory,requests,**kwargs)


def materialize(*args,execution_repository=ROOT,**kwargs):return engine(execution_repository).materialize(*args,**kwargs)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true')
    parser.add_argument('--anchor-snapshot',type=Path);parser.add_argument('--range-snapshot',type=Path)
    for name in ('initial','legacy','output'):parser.add_argument('--'+name,type=Path)
    args=parser.parse_args()
    if not args.execute:
        print(json.dumps(dict(status='operating-economic-input-plan',symbols=1403,observations=107,
            computed_models=False,statistics_released=False,network_performed=False)));return
    operating.require(all(p is not None for p in (args.anchor_snapshot,args.range_snapshot,args.initial,args.legacy,args.output)),
        'explicit frozen source and independent output paths required')
    operating.require(args.output.resolve().is_relative_to(operating.data_path('quant-research/experiments').resolve()),'private operating panel output required')
    e=engine();plan_path=HERE/'economic-complement-collection-plan.json'
    plan,_=e.full.complement.load_plan(plan_path,legacy=args.legacy,initial=args.initial)
    anchor_binding=e.full.expected_binding(plan,e.full.old.file_hash(plan_path),e.full.old.file_hash(HERE/'collect_economic_complement.py'))
    range_plan,_=e.core.load_plan(HERE/'economic-research-range-plan.json')
    lease=operating.data_path('quant-research/experiments/factor-research/.capacity-operator-leases')/range_plan['requests_sha256']/'run.lock'
    binding=e.full.read_json(args.range_snapshot/'scope.json')['binding']
    operating.require(binding.get('kind')==operating.POLICY['id'],'resilient terminal source required')
    policy=e.operator.load_operator_plan(HERE/'economic-capacity-operator-plan.json')
    notices=e.full.read_json(HERE/'inputs/economic-correction-notices.json')['notices']
    result=e.materialize(args.initial,args.legacy,args.anchor_snapshot,args.range_snapshot,args.output,
        acceptance=HERE/'inputs/initial-panel-acceptance.json',expected_run_signature=plan['initial_input']['run_signature'],
        plan=plan,anchor_binding=anchor_binding,range_plan=range_plan,range_binding=binding,correction_notices=notices,
        operator_mode=True,operator_plan=policy,operator_lease=lease)
    print(json.dumps({k:result[k] for k in ('status','requested_symbols','observations','input_rows','factor_rows','statistics_released')}))


if __name__=='__main__':main()
