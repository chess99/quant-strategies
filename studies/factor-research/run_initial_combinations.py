"""首批16因子的内层组合学习比较；仅训练2018—2020、验证2021—2022。"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
from quant_research.data.store import sha256_file
from quant_research.factors.combinations import prepare_features,fit_combinations,predict_combinations
from quant_research.factors.diagnostics import diagnose_frame,summarize_ic
from quant_research.factors.experiment import load_experiment
from quant_research.paths import data_path

HERE=Path(__file__).resolve().parent


def load_plan():
    return json.loads((HERE/'initial-combination-plan.json').read_text())


def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [plain(v) for v in x]
    if isinstance(x,np.generic):return plain(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    if isinstance(x,pd.Timestamp):return x.isoformat()
    return x


def mature_before(labels,cutoff):
    result=labels.copy();ends=pd.to_datetime(result.label_end,utc=True)
    cutoff=pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:cutoff=cutoff.tz_localize('Asia/Shanghai')
    known=ends.lt(cutoff);result['matured']=result.matured & known
    result.loc[~known,'status']='not_matured';result.loc[~known,'gross_return']=np.nan
    return result


def run(input_dir,output):
    plan=load_plan();output=Path(output);output.mkdir(parents=True,exist_ok=True)
    input_dir=Path(input_dir);summary=json.loads((input_dir/'summary.json').read_text())
    acceptance=json.loads((input_dir/'acceptance.json').read_text())
    experiment=load_experiment(HERE/'evaluation-contract.json')
    if (summary.get('requested_symbols')!=1403 or summary.get('observations')!=107
            or acceptance.get('passed') is not True
            or acceptance.get('summary_sha256')!=sha256_file(input_dir/'summary.json')
            or acceptance.get('verifier_sha256')!=sha256_file(HERE/'verify_initial_panel.py')
            or summary['versions']['evaluation_contract_sha256']!=experiment.contract_sha256):
        raise ValueError('accepted full initial panel and frozen contract required')
    if plan['outer_statistics_allowed'] is not False:
        raise ValueError('inner comparison cannot release outer statistics')
    first=pd.Timestamp(plan['train_start']);cutoff=pd.Timestamp(plan['fit_cutoff'])
    last=cutoff.tz_localize(None).normalize()-pd.Timedelta(days=1)
    feature_frames,label_frames,context_frames=[],[],[]
    for partition in summary['partitions']:
        frames={}
        for name in ('features','labels','context'):
            item=partition['artifacts'][name];path=input_dir/item['path']
            if sha256_file(path)!=item['sha256']:raise ValueError('input partition changed')
            frames[name]=pd.read_parquet(path,filters=[('forecast_date','>=',first),('forecast_date','<=',last)])
        feature_frames.append(frames['features']);label_frames.append(frames['labels'].query('horizon==20'))
        context_frames.append(frames['context'])
    features=pd.concat(feature_frames,ignore_index=True);labels=pd.concat(label_frames,ignore_index=True)
    context=pd.concat(context_frames,ignore_index=True)
    if features.forecast_date.max()>=cutoff.tz_localize(None):raise ValueError('outer forecast leaked')
    # X截面先构造，标签随后才用于成熟目标，不让未来缺失结果决定特征秩。
    ranked=prepare_features(features,context,experiment.factors)
    validation_start=pd.Timestamp(plan['validation_start'])
    train_dates=sorted(context.loc[context.forecast_date.lt(validation_start),'forecast_date'].unique())
    valid_dates=sorted(context.loc[context.forecast_date.ge(validation_start),'forecast_date'].unique())
    train=ranked.subset(train_dates);valid=ranked.subset(valid_dates)
    train_labels=mature_before(labels.loc[labels.forecast_date.lt(validation_start)],plan['validation_start'])
    valid_labels=mature_before(labels.loc[labels.forecast_date.ge(validation_start)],plan['fit_cutoff'])
    fitted=fit_combinations(train,train_labels,valid,valid_labels,experiment.factors)
    predictions=predict_combinations(fitted,valid)
    predictions.to_parquet(output/'validation-predictions.parquet',index=False)
    metrics,by_date=[],[]
    for model in plan['models']:
        frame=predictions[['forecast_date','symbol','feature_eligible',model]].rename(columns={model:'value'})
        frame=frame.merge(valid_labels,on=['forecast_date','symbol'],how='left',validate='one_to_one')
        daily=diagnose_frame(frame,model);daily['model_id']=model;by_date.append(daily)
        for block in (3,6):metrics.append(dict(model_id=model,**summarize_ic(daily.ic_raw,block=block)))
    pd.concat(by_date,ignore_index=True).to_csv(output/'validation-per-date.csv',index=False)
    coefficients=[]
    for name,model in fitted.models.items():
        if hasattr(model,'coef_'):
            for factor,coefficient in zip(fitted.representatives,model.coef_):
                coefficients.append(dict(model_id=name,factor_id=factor,coefficient=float(coefficient),
                                         intercept=float(model.intercept_)))
    pd.DataFrame(coefficients).to_csv(output/'ridge-coefficients.csv',index=False)
    result=dict(status='completed-inner-validation-comparison',plan=plan,
        selected_learning_model=fitted.selected_model,selection_status=fitted.selection_status,
        metrics=metrics,fit_audit=fitted.audit,representatives=fitted.representatives,signs=fitted.signs,
        temporal=dict(train_forecast_dates=len(train_dates),valid_forecast_dates=len(valid_dates),
            train_targets=int(fitted.audit['training_rows']),
            valid_targets=int(fitted.validation_by_date.groupby('forecast_date').n_pairs.max().sum()),
            all_requested_train_label_ok=int(train_labels.status.eq('ok').sum()),
            all_requested_valid_label_ok=int(valid_labels.status.eq('ok').sum()),
            historical_fit_cutoff=plan['fit_cutoff'],outer_statistics_released=False),
        input_summary_sha256=sha256_file(input_dir/'summary.json'),acceptance_sha256=sha256_file(input_dir/'acceptance.json'),
        plan_sha256=sha256_file(HERE/'initial-combination-plan.json'),
        evaluation_contract_sha256=experiment.contract_sha256,
        software=dict(sklearn=sklearn.__version__,pandas=pd.__version__,numpy=np.__version__),
        source=dict(kind='local-reference',files=['studies/factor-research/run_initial_combinations.py',
            'src/quant_research/factors/combinations.py','src/quant_research/factors/diagnostics.py']),
        limitations=['Inner validation is used for model choice and is not untouched test performance.',
            'Only about24 validation market cross-sections; stock rows do not create independent market history.',
            'IC and gross groups are not executable portfolio returns. No net strategy or capacity result.',
            'Simple baseline is retained separately; selected_learning_model is only the chosen learned challenger.'])
    (output/'comparison.json').write_text(json.dumps(plain(result),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=result['status'],selected_learning_model=fitted.selected_model,
                         representatives=len(fitted.representatives),outer_statistics_released=False)))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=data_path('quant-research/experiments/factor-research/initial-panel'))
    parser.add_argument('--output',type=Path,default=data_path('quant-research/experiments/factor-research/initial-combination-validation'))
    args=parser.parse_args();run(args.input,args.output)


if __name__=='__main__':main()
