"""固定年度过程产生2023起预测；完整S5源码冻结后才允许运行，不评分外层。"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
from quant_research.data.store import sha256_file
from quant_research.factors.combinations import prepare_features
from quant_research.factors.experiment import load_experiment
from quant_research.factors.rolling import fold_schedule,fit_predict_fold
from quant_research.factors.strategy_contract import load_frozen_contract
from quant_research.paths import data_path

HERE=Path(__file__).resolve().parent


def plain(value):
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list,np.ndarray)):return [plain(v) for v in value]
    if isinstance(value,np.generic):return plain(value.item())
    if isinstance(value,pd.Timestamp):return value.isoformat()
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def generate(input_dir,output,contract_path):
    input_dir,output=Path(input_dir),Path(output)
    summary=json.loads((input_dir/'summary.json').read_text())
    strategy=load_frozen_contract(contract_path,repo_root=ROOT,input_signature=summary['run_signature'])
    acceptance=json.loads((input_dir/'acceptance.json').read_text())
    experiment=load_experiment(HERE/'evaluation-contract.json')
    if (acceptance.get('passed') is not True or acceptance['summary_sha256']!=sha256_file(input_dir/'summary.json')
            or acceptance['verifier_sha256']!=sha256_file(HERE/'verify_initial_panel.py')
            or summary['versions']['evaluation_contract_sha256']!=experiment.contract_sha256
            or summary['requested_symbols']!=1403):
        raise ValueError('accepted original model input grid changed')
    frames={name:[] for name in ('features','labels','context')}
    for part in summary['partitions']:
        for name in frames:
            item=part['artifacts'][name];path=input_dir/item['path']
            if sha256_file(path)!=item['sha256']:raise ValueError('model partition changed')
            filters=[('horizon','=',20),('forecast_date','<',pd.Timestamp('2026-01-01'))] if name=='labels' else None
            frames[name].append(pd.read_parquet(path,filters=filters))
    features,labels,context=(pd.concat(frames[name],ignore_index=True) for name in ('features','labels','context'))
    ranked=prepare_features(features,context,experiment.factors)
    output.mkdir(parents=True,exist_ok=True)
    cases=[('all',[])]+[('drop-'+family,[family]) for family in strategy['model']['families']]
    audit=[];artifacts={}
    for case,excluded in cases:
        predictions=[]
        for fold in fold_schedule(strategy['evaluation']['end']):
            result=fit_predict_fold(ranked,labels,experiment.factors,fold,excluded_families=excluded)
            predictions.append(result['predictions']);audit.append(dict(case=case,**result['audit']))
            print(json.dumps(dict(case=case,year=fold['year'],prediction_rows=len(result['predictions']),outer_targets_scored=False)),flush=True)
        path=output/(case+'.parquet');pd.concat(predictions,ignore_index=True).to_parquet(path,index=False)
        artifacts[case]=dict(path=path.name,sha256=sha256_file(path))
    report=dict(status='complete-frozen-outer-predictions-unscored',input_signature=summary['run_signature'],
        strategy_contract_sha256=sha256_file(contract_path),evaluation_contract_sha256=experiment.contract_sha256,
        artifacts=artifacts,folds=audit,outer_targets_scored=False,
        source=dict(kind='local-reference',files=['studies/factor-research/generate_outer_scores.py',
            'src/quant_research/factors/rolling.py','src/quant_research/factors/combinations.py']))
    (output/'summary.json').write_text(json.dumps(plain(report),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=data_path('quant-research/experiments/factor-research/initial-panel'))
    p.add_argument('--output',type=Path,default=data_path('quant-research/experiments/factor-research/outer-scores'))
    p.add_argument('--contract',type=Path,default=HERE/'strategy-contract.json')
    a=p.parse_args();generate(a.input,a.output,a.contract)


if __name__=='__main__':main()
