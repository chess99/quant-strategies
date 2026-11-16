"""历史800首批16因子的训练诊断；不释放2021以后的验证或外层统计。"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0,str(ROOT/"src"))

from quant_research.data.store import sha256_file
from quant_research.factors.diagnostics import diagnose_frame,summarize_ic
from quant_research.factors.experiment import load_experiment
from quant_research.paths import data_path

HERE = Path(__file__).resolve().parent
START, END = pd.Timestamp("2018-01-02"),pd.Timestamp("2020-12-31")
FIT_CUTOFF = pd.Timestamp("2021-01-01T00:00:00+08:00")


def plain(value):
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):return [plain(v) for v in value]
    if isinstance(value,np.generic):return plain(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    if isinstance(value,pd.Timestamp):return value.isoformat()
    return value


def training_labels(labels):
    f=labels.loc[labels.forecast_date.between(START,END)].copy()
    known=pd.to_datetime(f.label_end,utc=True).lt(FIT_CUTOFF)
    f['matured']=f.matured & known
    f.loc[~known,'status']='not_matured'
    f.loc[~known,'gross_return']=np.nan
    return f


def by_adjust(values):
    indices=[i for i,p in enumerate(values) if p is not None and np.isfinite(p)]
    output=[None]*len(values)
    order=sorted(indices,key=lambda i:values[i]);m=len(order)
    harmonic=sum(1/i for i in range(1,m+1));bound=1.
    for rank in range(m,0,-1):
        i=order[rank-1];bound=min(bound,values[i]*m*harmonic/rank)
        output[i]=float(min(1.,bound))
    return output


def join_context(features,context,cohort):
    columns=['symbol','forecast_date','cohort_eligible','common16_feature_eligible','industry','total_market_cap','is_st']
    c=context[columns].copy()
    selected=c.cohort_eligible
    if cohort=='common16':selected &= c.common16_feature_eligible
    elif cohort!='own':raise ValueError('unknown training cohort')
    return features.merge(c.loc[selected],on=['symbol','forecast_date'],how='inner',validate='many_to_one')


def load_training(input_dir):
    input_dir=Path(input_dir)
    summary=json.loads((input_dir/'summary.json').read_text())
    acceptance=json.loads((input_dir/'acceptance.json').read_text())
    experiment=load_experiment(HERE/'evaluation-contract.json')
    if (summary.get('status')!='complete-input-materialization-pending-independent-acceptance'
            or acceptance.get('passed') is not True
            or acceptance.get('summary_sha256')!=sha256_file(input_dir/'summary.json')
            or acceptance.get('verifier_sha256')!=sha256_file(HERE/'verify_initial_panel.py')
            or summary['versions']['evaluation_contract_sha256']!=experiment.contract_sha256):
        raise ValueError('initial panel is not independently accepted under the current contract')
    if summary['requested_symbols']!=1403 or summary['observations']!=107:
        raise ValueError('training study requires complete registered source grid, not a pilot')
    features,labels,contexts=[],[],[]
    for part in summary['partitions']:
        frames={}
        for name in ('features','labels','context'):
            item=part['artifacts'][name];path=input_dir/item['path']
            if sha256_file(path)!=item['sha256']:
                raise ValueError('accepted partition changed before diagnostics')
            frames[name]=pd.read_parquet(path,filters=[('forecast_date','>=',START),('forecast_date','<=',END)])
        features.append(frames['features']);labels.append(training_labels(frames['labels']));contexts.append(frames['context'])
    return summary,experiment,pd.concat(features,ignore_index=True),pd.concat(labels,ignore_index=True),pd.concat(contexts,ignore_index=True)


def run(input_dir,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    summary,experiment,features,labels,contexts=load_training(input_dir)
    estimates,per_dates,coverage=[],[],[]
    for cohort in ('own','common16'):
        f=join_context(features,contexts,cohort)
        for horizon in (5,20,60):
            y=labels.loc[labels.horizon.eq(horizon)]
            joined=f.merge(y,on=['symbol','forecast_date','decision_at'],how='left',validate='many_to_one')
            if len(joined)!=len(f):raise ValueError('label join lost requested predictions')
            for factor in experiment.contract['catalog']['factor_ids']:
                cell=joined.loc[joined.factor_id.eq(factor)]
                daily=diagnose_frame(cell,factor)
                daily['cohort'],daily['horizon']=cohort,horizon
                per_dates.append(daily)
                coverage.append(dict(cohort=cohort,horizon=horizon,factor_id=factor,
                    requested=len(cell),feature_eligible=int(cell.feature_eligible.sum()),
                    label_status=cell.status.value_counts(dropna=False).to_dict()))
                for style,metric in (('raw','ic_raw'),('industry-size-adjusted','ic_adjusted')):
                    for block in (3,6):
                        result=summarize_ic(daily[metric],block=block)
                        estimates.append(dict(trial_id=f'{factor}__h{horizon}__{style}__{cohort}__train-2018-2020',
                            factor_id=factor,horizon=horizon,style=style,cohort=cohort,
                            primary_for_selection=horizon==20 and style=='raw' and cohort=='common16',**result))
    primary=[i for i,row in enumerate(estimates) if row['block_observations']==3]
    adjusted=by_adjust([estimates[i]['p_value'] for i in primary])
    for i,q in zip(primary,adjusted):estimates[i]['by_q_within_training_matrix']=q
    daily=pd.concat(per_dates,ignore_index=True)
    daily.to_csv(output/'per-date.csv',index=False)
    result=dict(status='completed-training-diagnostics-only',source_scope='historical800 development cohort; not full-A primary track',
        period=dict(start=str(START.date()),end=str(END.date()),fit_cutoff=FIT_CUTOFF.isoformat()),
        estimates=estimates,coverage=coverage,primary_matrix_tests=len(primary),
        finite_primary_pvalues=sum(q is not None for q in adjusted),
        multiplicity='Benjamini-Yekutieli across192 predeclared factor/horizon/style/cohort primary-block tests in this training matrix. Earlier four-factor staged results remain exploratory; this is not global search-adjusted or unseen confirmation.',
        raw_primary_rule='Only raw20 inner-training diagnostics may inform registered sign selection. Other horizons/styles/cohorts are diagnostic, not a post-hoc winner menu.',
        outer_test_access=False,validation_statistics_released=False,
        input_summary_sha256=sha256_file(Path(input_dir)/'summary.json'),
        acceptance_sha256=sha256_file(Path(input_dir)/'acceptance.json'),
        evaluation_contract_sha256=experiment.contract_sha256,
        source=dict(kind='local-reference',files=['studies/factor-research/evaluate_initial_factors.py',
            'src/quant_research/factors/diagnostics.py','studies/factor-research/build_initial_panel.py']),
        limitations=['B-grade historical market/financial inputs are not exhaustive issuer-vintage certification.',
            'Price-wide2019/2020 dates overlap development history and are not untouched outer evidence.',
            'No portfolio, fees, capacity or adoption conclusion follows from IC/group diagnostics.'])
    (output/'diagnostics.json').write_text(json.dumps(plain(result),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=result['status'],tests=len(primary),finite_p=result['finite_primary_pvalues'],outer_test_access=False)))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=data_path('quant-research/experiments/factor-research/initial-panel'))
    parser.add_argument('--output',type=Path,default=data_path('quant-research/experiments/factor-research/initial-training-diagnostics'))
    args=parser.parse_args();run(args.input,args.output)


if __name__=='__main__':main()
