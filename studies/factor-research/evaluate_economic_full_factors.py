"""执行原60格中剩余40格；先冻结完整模型/净映射，再构造X、读取严格成熟Y。

原prefix20及其公开文件只读保留。完整训练与外层各沿原20定义；原始own样本、
四先验与3/6观察块不变。全部60格终态后以固定m=60、H_60校正有限p，未定义不补值。
"""

import argparse
from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
from quant_research.paths import data_path
from quant_research.result_export import write_local_result_manifest


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);sys.modules[name]=result;spec.loader.exec_module(result)
    return result


LEGACY=imported('economic_full_original_diagnostics',HERE/'evaluate_economic_factors.py')
SCORES=imported('economic_full_complete_release',HERE/'generate_economic_scores.py')
sha=LEGACY.sha
write_json=LEGACY.write_json
STAGES=('full-training-development','full-outer-retrospective')
ASOF='2026-10-23T23:59:59.999999+08:00'
REFERENCES={
    'development_plan':'studies/factor-research/economic-development-plan.json',
    'prefix_manifest':'studies/factor-research/results/2026-11-16__economic-four-prefix__training-development/manifest.json',
    'prefix_ledger':'studies/factor-research/results/2026-11-16__economic-four-prefix__training-development/raw/trial-ledger.json',
    'evaluation_contract':'studies/factor-research/evaluation-contract.json',
}
REQUIRED_SOURCES=tuple(dict.fromkeys((*SCORES.REQUIRED_SOURCES,*LEGACY.SOURCE_FILES,
    'studies/factor-research/evaluate_economic_full_factors.py')))


def require(condition,message):
    if not condition:raise ValueError(message)


def source_unchanged(release):
    for path,expected in release.bound_files.items():require(sha(path)==expected,'full diagnostic frozen artifact changed')


def load_release(plan_path):
    """此门覆盖完整训练Y；不因训练标签较早而绕过本轮模型和交易流程冻结。"""
    plan_path=Path(plan_path);net=json.loads(plan_path.read_text());SCORES.load_release(net)
    sources=net['source_freeze']['algorithm_sources']
    require(set(REQUIRED_SOURCES).issubset(sources),'complete diagnostic/model/account source freeze required')
    bindings=net['source_freeze'].get('diagnostic_bindings',{})
    require(set(bindings)==set(REFERENCES),'complete diagnostic definition and prefix bindings required')
    files={plan_path:sha(plan_path)};paths={}
    for key,relative in REFERENCES.items():
        item=bindings[key];require(item['path']==relative,'registered diagnostic reference path changed')
        paths[key]=SCORES.repo_artifact(relative,item['sha256']);files[paths[key]]=item['sha256']
    for relative,expected in sources.items():files[SCORES.repo_artifact(relative,expected)]=expected
    development,_=LEGACY.load_frozen_plan(paths['development_plan'])
    evaluation=json.loads(paths['evaluation_contract'].read_text())
    require(evaluation['timing']['data_as_of']==ASOF,'registered final diagnostic asof changed')
    require(net['evaluation']['start']=='2023-01-01' and net['evaluation']['end']=='2026-10-23','outer diagnostic range changed')
    manifest=json.loads(paths['prefix_manifest'].read_text());prefix=json.loads(paths['prefix_ledger'].read_text())
    require(manifest['experiment_id']==development['experiment_id'] and manifest['registered_hypotheses']==60
        and manifest['executed_hypotheses']==20 and manifest['plan_sha256']==bindings['development_plan']['sha256'],
        'original prefix result identity changed')
    adjusted=adjust_complete_ledger(prefix,development)
    require(adjusted['executed_hypotheses']==20 and all(row['stage']=='prefix-training-development'
        for row in prefix if row['execution_status']!='not-run'),'original prefix terminal ledger changed')
    require(all(row.get('by_q') is None for row in prefix),'original prefix ledger was retroactively adjusted')
    return SimpleNamespace(development=development,prefix_ledger=prefix,net_plan=net,plan_path=plan_path,
        plan_sha256=sha(plan_path),bound_files=files,binding_identity=bindings)


class DiagnosticPrepare:
    """复用评分入口的完整输入装配；保留原值和own样本，不取模型common秩代替。"""
    def __init__(self,development):self.development=development
    def prepare(self,features,context):
        return LEGACY.prepare_predictors(features[features.factor_id.isin(LEGACY.OLD_FACTORS)],
            features[features.factor_id.isin(LEGACY.PRIORS)],context,self.development)


def load_predictors(initial,economic,release):
    prepared,paths=SCORES.load_predictors(initial,economic,release.net_plan['accepted_full_input'],
        DiagnosticPrepare(release.development))
    for name,directory in [('initial',initial),('economic',economic)]:
        accepted=release.net_plan['accepted_full_input'][name]
        release.bound_files[Path(directory)/'summary.json']=accepted['summary_sha256']
        proof=SCORES.repo_artifact(accepted['acceptance_path'],accepted['acceptance_sha256'])
        release.bound_files[proof]=accepted['acceptance_sha256']
    source_unchanged(release)
    summary=json.loads((Path(initial)/'summary.json').read_text())
    labels={SCORES.partition_path(initial,part['artifacts']['labels']):part['artifacts']['labels']['sha256']
        for part in summary['partitions']}
    require(len(paths)==len(labels) and set(paths)==set(labels),'accepted complete label path grid changed')
    return prepared,[(path,labels[path]) for path in paths]


def stage_plan(development,stage):
    require(stage in STAGES,'unregistered full diagnostic stage')
    result=deepcopy(development);result['active_stage']=stage
    if stage=='full-outer-retrospective':
        result['timing'].update(forecast_start='2023-01-01',forecast_end='2026-10-23',label_end_strictly_before=ASOF)
    return result


def slice_predictors(shared,runtime):
    timing=runtime['timing'];start,end=pd.Timestamp(timing['forecast_start']),pd.Timestamp(timing['forecast_end'])
    context=shared['context'].loc[shared['context'].forecast_date.between(start,end)].copy()
    require(not context.empty,'registered diagnostic stage has no requested observations')
    features=shared['features'].loc[shared['features'].forecast_date.between(start,end)].copy()
    dates=shared['wide'].index.get_level_values('forecast_date')
    return dict(features=features,context=context,wide=shared['wide'].loc[(dates>=start)&(dates<=end)].copy(),
        dates=pd.DatetimeIndex(sorted(context.forecast_date.unique())))


def read_stage_labels(paths,runtime):
    """元数据和成熟值分开逻辑读取；不以缺失Y重新定义X/common20。"""
    timing=runtime['timing'];cutoff=pd.Timestamp(timing['label_end_strictly_before']).tz_convert('Asia/Shanghai').as_unit('ns')
    filters=[('forecast_date','>=',pd.Timestamp(timing['forecast_start'])),
        ('forecast_date','<=',pd.Timestamp(timing['forecast_end'])),('horizon','=',20)]
    result=[];metadata=LEGACY.KEYS+['horizon','label_end','status','matured','reason_codes']
    for path,expected in paths:
        require(sha(path)==expected,'accepted label artifact changed before diagnostic read')
        frame=pd.read_parquet(path,filters=filters,columns=metadata)
        typ=pq.read_schema(path).field('label_end').type
        require(pa.types.is_timestamp(typ) and typ.tz is not None,'accepted labels require timezone-aware maturity')
        values=pd.read_parquet(path,filters=filters+[('label_end','<',pa.scalar(cutoff,type=typ))],
            columns=LEGACY.KEYS+['gross_return'])
        frame=frame.merge(values,on=LEGACY.KEYS,how='left',validate='one_to_one')
        result.append(LEGACY.mature_prefix_labels(frame,runtime))
        require(sha(path)==expected,'accepted label artifact changed during diagnostic read')
    require(bool(result),'complete requested label grid is missing')
    return pd.concat(result,ignore_index=True)


def adjust_complete_ledger(rows,development):
    """完整60格保留空状态；有限p按固定m=60、H60调整，不填入假设的p。"""
    expected=LEGACY.trial_ledger(development)
    require(len(rows)==60 and len({row['trial_id'] for row in rows})==60,'registered sixty ledger incomplete/duplicate')
    lookup={row['trial_id']:row for row in rows};ordered=[]
    for spec in expected:
        require(spec['trial_id'] in lookup,'unregistered or missing diagnostic hypothesis')
        row=deepcopy(lookup[spec['trial_id']])
        require(all(row.get(key)==value for key,value in spec.items() if key not in {'execution_status','p_value','by_q'}),
            'registered hypothesis definition changed')
        state=row['execution_status'];p=row.get('p_value')
        require(state in {'not-run','executed-inference-defined','executed-inference-undefined'},'unknown hypothesis state')
        if state=='executed-inference-defined':
            require(p is not None and not isinstance(p,bool) and math.isfinite(float(p)) and 0<=p<=1,'defined hypothesis has no valid p')
        else:require(p is None,'undefined/unrun p must remain null')
        row['by_q']=None;ordered.append(row)
    finite=[i for i,row in enumerate(ordered) if row['execution_status']=='executed-inference-defined']
    not_run=sum(row['execution_status']=='not-run' for row in ordered)
    if not not_run:
        order=sorted(finite,key=lambda i:(ordered[i]['p_value'],ordered[i]['trial_id']))
        harmonic=math.fsum(1/k for k in range(1,61));bound=1.
        for rank in range(len(order),0,-1):
            index=order[rank-1];bound=min(bound,ordered[index]['p_value']*60*harmonic/rank)
            ordered[index]['by_q']=float(min(1.,bound))
    return dict(ledger=ordered,registered_hypotheses=60,executed_hypotheses=60-not_run,
        defined_hypotheses=len(finite),undefined_hypotheses=60-not_run-len(finite),not_run_hypotheses=not_run,
        by_m=60,by_harmonic=math.fsum(1/k for k in range(1,61)),pending_p_values_imputed=False,
        multiplicity_status='pending-full-sixty-ledger' if not_run else
            'complete-sixty-ledger-BY-fixed60' if finite else 'complete-sixty-ledger-no-defined-p-values')


def merge_ledger(prefix,results,development):
    merged=deepcopy(prefix);lookup={row['trial_id']:row for row in merged}
    adjust_complete_ledger(merged,development)
    for stage,result in results.items():
        require(stage in STAGES,'unregistered diagnostic result stage')
        checked=adjust_complete_ledger(result['ledger'],development)
        selected=[row for row in checked['ledger'] if row['stage']==stage]
        require(len(selected)==20 and all(row['execution_status']!='not-run' for row in selected),'stage lacks all20 terminal cells')
        require(all(row['stage']==stage for row in checked['ledger'] if row['execution_status']!='not-run'),
            'stage result overwrote another registered stage')
        for row in selected:lookup[row['trial_id']].update(row)
    return adjust_complete_ledger(merged,development)


def run(plan_path,*,initial,economic,output,stages=None):
    release=load_release(plan_path)
    selected=list(STAGES) if stages is None else list(stages)
    require(selected and len(set(selected))==len(selected) and set(selected).issubset(STAGES),'unregistered/duplicate diagnostic stage')
    shared,label_paths=load_predictors(initial,economic,release)
    output=Path(output)
    require(output.resolve().is_relative_to(data_path('quant-research/experiments').resolve()),'private full diagnostic output required')
    require(not any(output.resolve()==Path(p).resolve() or output.resolve() in Path(p).resolve().parents
        or Path(p).resolve() in output.resolve().parents for p in (initial,economic)),'diagnostic output overlaps immutable input')
    if (output/'manifest.json').exists():
        previous=json.loads((output/'manifest.json').read_text())
        require(previous.get('plan_sha256')!=release.plan_sha256 or
            set(previous.get('stages_executed_this_run',[])).issubset(selected),
            'cannot discard an executed diagnostic stage; rerun both registered stages')
    output.mkdir(parents=True,exist_ok=True);raw=output/'raw';raw.mkdir(exist_ok=True)
    eligibility=shared['context'][LEGACY.KEYS+['cohort_eligible','common20']]
    eligibility.to_parquet(output/'pre-y-eligibility.parquet',index=False)
    write_json(output/'pre-y.json',dict(target_values_read=False,requested_cells=len(eligibility),
        common20_cells=int(LEGACY.true(eligibility.common20).sum()),eligibility_sha256=sha(output/'pre-y-eligibility.parquet'),
        plan_sha256=release.plan_sha256))
    results={}
    for stage in selected:
        runtime=stage_plan(release.development,stage);prepared=slice_predictors(shared,runtime)
        labels=read_stage_labels(label_paths,runtime)
        result=LEGACY.analyze(prepared,labels,runtime);results[stage]=result
        stage_dir=raw/stage;stage_dir.mkdir(exist_ok=True)
        result['per_date'].to_csv(stage_dir/'per-date.csv',index=False)
        pd.DataFrame(result['estimates']).to_csv(stage_dir/'estimates.csv',index=False)
        write_json(stage_dir/'coverage.json',result['coverage'])
        print(json.dumps(dict(stage=stage,executed_hypotheses=20,computed_models=False)),flush=True)
    merged=merge_ledger(release.prefix_ledger,results,release.development)
    write_json(raw/'trial-ledger.json',merged['ledger'])
    source_unchanged(release)
    metadata={key:value for key,value in merged.items() if key!='ledger'}
    metadata.update(experiment_id=release.development['experiment_id'],platform='local-research',
        stages_executed_this_run=selected,full_population_claim=False,plan_sha256=release.plan_sha256,
        accepted_model_input=release.net_plan.get('accepted_full_input'),
        execution_source_window_sha256=release.net_plan.get('source_freeze',{}).get('algorithm_sources',{}),
        pre_y_eligibility_sha256=sha(output/'pre-y-eligibility.parquet'),
        fixed_prefix_provenance=release.binding_identity,computed_models=False,computed_strategy_returns=False,
        capital_decision=False,statistics_are_retrospective=True,
        by_q_artifact='raw/trial-ledger.json',primary_block_observations=3,sensitivity_block_observations=6,
        software=dict(pandas=pd.__version__,numpy=np.__version__),
        stage_coverage={stage:{key:result[key] for key in ('requested_predictor_cells','common20_cells',
            'historical_ordinary_cells')} for stage,result in results.items()},
        stage_timing={stage:stage_plan(release.development,stage)['timing'] for stage in selected},
        limitations=['保留原prefix20及两阶段完整状态；BY仅对本登记60格，不是全部历史搜索的全局校正。',
            '未执行或未定义p不补值；终态齐备后有限p的BY使用固定m=60、H60，未定义q仍为空。',
            '这是给定可见来源的毛标签诊断，不认证完整财务vintage或可投资收益。'])
    write_local_result_manifest(output,metadata,source_paths=[ROOT/path for path in REQUIRED_SOURCES],repo_root=ROOT)
    return metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true')
    parser.add_argument('--plan',type=Path,default=HERE/'economic-net-plan.json')
    base=data_path('quant-research/experiments/factor-research')
    parser.add_argument('--initial',type=Path,default=base/'initial-panel')
    parser.add_argument('--economic',type=Path,default=base/'economic-range-panel')
    parser.add_argument('--output',type=Path,default=base/'economic-full-diagnostics')
    parser.add_argument('--stage',action='append',choices=STAGES)
    args=parser.parse_args()
    if not args.execute:
        print(json.dumps(dict(status='plan-only-no-execution',planned_full_stage_hypotheses=40,
            registered_hypotheses=60,real_target_values_read=False,by_q=None)));return
    run(args.plan,initial=args.initial,economic=args.economic,output=args.output,stages=args.stage)


if __name__=='__main__':main()
