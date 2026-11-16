"""顺序运行冻结协议内账户矩阵；每个资金档独立回放，可按有效清单续接。"""

import argparse
import json
from pathlib import Path

from run_strategy_accounts import HERE,ROOT,artifact,make_case,plain,run_case
from quant_research.data.store import sha256_file
from quant_research.factors.strategy_contract import load_frozen_contract
from quant_research.paths import data_path
from quant_research.result_export import write_local_result_manifest


def scenarios(contract):
    result=[]
    def add(case,group,**kwargs):
        result.append(dict(id=case if not kwargs else case+'__'+'__'.join(f'{k}-{v}' for k,v in kwargs.items()),
                           case=case,group=group,arguments=kwargs))
    for case in contract['experiments']['primary']:add(case,'primary')
    for case in (contract['experiments']['selected_learning_family_ablations']+
                 contract['experiments']['other_selected_learning_ablations']):add(case,'ablation')
    case='validation-selected-learning'
    for key,values in [('slippage',[.003,.005]),('delay',[1,2]),('max_adv',[.005]),('cash_tax',[0.])]:
        for value in values:add(case,'stress',**{key:value})
    for case in contract['experiments']['primary']:
        for capital in contract['experiments']['capacity_capitals']:
            if capital!=contract['cost']['primary_capital']:add(case,'capacity',capital=capital)
    return result


def verify_bound_inputs(fixed,contract,contract_path):
    summaries={};versions={}
    for key,label in [('trading_dir','trading'),('scores_dir','outer_score'),('benchmark_dir','benchmark')]:
        directory=fixed[key];s=json.loads((directory/'summary.json').read_text());summaries[key]=s
        versions[label+'_summary_sha256']=sha256_file(directory/'summary.json')
        if label!='outer_score' and versions[label+'_summary_sha256']!=contract['freeze_binding'][label+'_summary_sha256']:
            raise ValueError('frozen '+label+' input version changed before resume')
        for name in s['artifacts']:artifact(directory,s,name)
    if (summaries['scores_dir']['strategy_contract_sha256']!=sha256_file(contract_path)
            or summaries['trading_dir']['model_input_signature']!=contract['freeze_binding']['initial_panel_signature']
            or summaries['scores_dir']['input_signature']!=contract['freeze_binding']['initial_panel_signature']):
        raise ValueError('frozen score/model identity changed before resume')
    return versions


def run(output,*,groups=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    contract_path=HERE/'strategy-contract.json';contract=load_frozen_contract(contract_path,repo_root=ROOT)
    base=data_path('quant-research/experiments/factor-research')
    fixed=dict(trading_dir=base/'trading-inputs',scores_dir=base/'outer-scores',
               benchmark_dir=base/'benchmark-inputs',contract_path=contract_path)
    versions=verify_bound_inputs(fixed,contract,contract_path)
    rows=[]
    for item in scenarios(contract):
        if groups and item['group'] not in groups:continue
        folder=output/item['id'];manifest=folder/'manifest.json';checked=folder/'validation.json'
        previous=json.loads(manifest.read_text()) if manifest.exists() and checked.exists() else {}
        valid=(previous.get('status')=='passed-independent-account'
            and previous.get('case')==item['case'] and previous.get('matrix_scenario')==item
            and previous.get('contract_sha256')==sha256_file(contract_path)
            and all(previous.get('input_versions',{}).get(k)==v for k,v in versions.items()
                    if k!='benchmark_summary_sha256' or make_case(item['case'])['asset_type']=='etf')
            and json.loads(checked.read_text())['all_passed'])
        if valid:result=previous
        else:
            result=run_case(item['case'],output=folder,**fixed,**item['arguments'])
            if result['status']=='passed-independent-account':
                result['matrix_scenario']=item
                write_local_result_manifest(folder,result,source_paths=[Path(__file__),HERE/'run_strategy_accounts.py',
                    ROOT/'src/quant_research/factors/execution.py',ROOT/'src/quant_research/factors/portfolio.py',
                    ROOT/'studies/personal-active-quant/account.py'],repo_root=ROOT)
        row=dict(**item,status=result['status'],skipped_valid=valid)
        if result['status']=='passed-independent-account':row['metrics']=result['metrics']
        else:row['reason']=result.get('reason')
        rows.append(row)
        (output/'matrix-summary.json').write_text(json.dumps(plain(dict(
            status='running',contract_sha256=sha256_file(contract_path),scenarios=rows)),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(id=item['id'],status=result['status'],skipped_valid=valid)),flush=True)
    summary=dict(status='complete',contract_sha256=sha256_file(contract_path),scenarios=rows,
        all_passed=all(row['status']=='passed-independent-account' for row in rows),adoption=False)
    (output/'matrix-summary.json').write_text(json.dumps(plain(summary),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=data_path('quant-research/experiments/factor-research/strategy-accounts'))
    p.add_argument('--group',action='append',choices=['primary','ablation','stress','capacity'])
    a=p.parse_args();run(a.output,groups=a.group)
