"""固定41个经济信号账户及12个匹配参考；默认不读取行情或预测。"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('economic_matrix_accounts',HERE/'run_economic_accounts.py')
ACCOUNTS=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ACCOUNTS;spec.loader.exec_module(ACCOUNTS)
data_path=ACCOUNTS.data_path


def scenarios(plan):return ACCOUNTS.registered_specs(plan)


def run(output,*,plan_path,trading_dir,scores_dir,benchmark_dir,reference_root=None,groups=None):
    prepared=ACCOUNTS.prepare_inputs(plan_path=plan_path,trading_dir=trading_dir,scores_dir=scores_dir,benchmark_dir=benchmark_dir)
    rows=scenarios(prepared.plan)
    if groups and set(groups)-{row['group'] for row in rows}:raise ValueError('unregistered economic matrix group')
    rows=[row for row in rows if not groups or row['group'] in groups]
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    summary=dict(status='running',plan_sha256=prepared.plan_sha256,scenarios=[],new_signal_runs=0,
        reused_signal_accounts=0,new_reference_runs=0,reused_reference_accounts=0,adoption=False)
    for row in rows:
        folder=output/row['id'];result=None;reused=False;signal_reused=False
        if row['group']=='reference':
            candidates=[folder]
            if reference_root is not None:
                capital=row['arguments']['capital']
                identity=row['case'] if capital==prepared.plan['cost']['primary_capital'] else row['case']+'__capital-'+str(capital)
                candidates.append(Path(reference_root)/identity)
            for candidate in candidates:
                result=ACCOUNTS.try_reference(candidate,row['case'],prepared=prepared,capital=row['arguments']['capital'])
                if result is not None:
                    result=ACCOUNTS.publish_reference_reuse(result,candidate,folder)
                    reused=True;break
        else:
            result=ACCOUNTS.try_signal(folder,row,prepared=prepared)
            signal_reused=result is not None
        if result is None:
            result=ACCOUNTS.run_case(row['case'],prepared=prepared,output=folder,matrix_scenario=row,**row['arguments'])
            summary['new_reference_runs' if row['group']=='reference' else 'new_signal_runs']+=1
        elif reused:summary['reused_reference_accounts']+=1
        else:summary['reused_signal_accounts']+=1
        record=dict(row,status=result['status'],reference_reused=reused,signal_reused=signal_reused)
        if result.get('reason'):record['reason']=result['reason']
        if reused:
            record['original_manifest_sha256']=result.get('original_manifest_sha256')
            record['original_source']=result.get('original_source')
        summary['scenarios'].append(record)
        ACCOUNTS.write_json(output/'matrix-summary.json',summary)
        print(json.dumps(dict(id=row['id'],status=result['status'],reference_reused=reused)),flush=True)
        if result['status']!='passed-independent-economic-account':
            summary['status']='stopped-on-input-or-ledger-failure';break
    else:summary['status']='completed-selected-registered-accounts'
    summary['all_passed']=len(summary['scenarios'])==len(rows) and all(row['status']=='passed-independent-economic-account' for row in summary['scenarios'])
    summary['full_registered_matrix_complete']=len(summary['scenarios'])==53 and summary['all_passed']
    ACCOUNTS.write_json(output/'matrix-summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--plan',type=Path,default=HERE/'economic-net-plan.json')
    base=data_path('quant-research/experiments/factor-research')
    parser.add_argument('--trading-input',type=Path,default=base/'trading-inputs')
    parser.add_argument('--scores',type=Path,default=base/'economic-matched-scores')
    parser.add_argument('--benchmark',type=Path,default=base/'benchmark-inputs')
    parser.add_argument('--reference-root',type=Path,default=base/'strategy-accounts')
    parser.add_argument('--output',type=Path,default=base/'economic-accounts')
    parser.add_argument('--group',action='append',choices=['primary','ablation','stress','capacity','reference'])
    args=parser.parse_args()
    if not args.execute:
        plan=json.loads(args.plan.read_text());rows=scenarios(plan)
        print(json.dumps(dict(status=plan['status'],registered_signal_accounts=41,registered_references=12,
            registered_entries=len(rows),executed_accounts=0,real_target_values_read=False)));return
    run(args.output,plan_path=args.plan,trading_dir=args.trading_input,scores_dir=args.scores,
        benchmark_dir=args.benchmark,reference_root=args.reference_root,groups=args.group)


if __name__=='__main__':main()
