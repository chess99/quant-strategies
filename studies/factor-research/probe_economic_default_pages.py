"""六个固定单证券现金流默认页面；不承诺默认期间或历史完整性。

基础手册§23把日期及period列为可选，§4客户端只在给出日期范围时核370天。
本程序不传日期、分页或开关；只检验实际返回是否含研究需要的组件。
两个固定发行人各1/4/5类，串行8秒、无重试，无新服务或新增权限探测。
"""

import argparse
import getpass
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
from quant_research.paths import data_path

spec=importlib.util.spec_from_file_location('economic_default_annual_helpers',Path(__file__).with_name('probe_economic_annual_contract.py'))
annual=importlib.util.module_from_spec(spec);spec.loader.exec_module(annual)
OBSERVED={'observed-page','observed-empty-page','observed-upstream-count-conflict'}


def fixed_requests():
    return [dict(api_name='cashflow',params=dict(ts_code=symbol,report_type=kind,limit=1000),
        fields=','.join(annual.FIELDS['cashflow']))
        for symbol in ('000651.SZ','601985.SH') for kind in ('1','4','5')]


def validate_request(public):
    if annual.canonical(public) not in {annual.canonical(q) for q in fixed_requests()}:
        raise ValueError('only six fixed date-optional cashflow pages are registered')


def assess(public,http,payload,headers):
    # 仅复用日期/身份/元数据校验：这里的宽上下界不进入远端请求或数据覆盖声明。
    # 默认页面不能套2018公告窗，晚于研究截止的原始公告也必须完整保留。
    check=dict(public,params=dict(public['params'],start_date='19000101',end_date='99991231'))
    status,_=annual.assess(check,http,payload,headers)
    if status=='page_metadata_conflict' and isinstance(payload,dict):
        data=payload.get('data',{});groups=annual.body_metadata(payload)
        upstream=(headers.get('x-data-source')=='upstream' and not headers.get('x-data-snapshot')
            and all('snapshot_id' not in values for values in groups.values()))
        count_zero=(data.get('count')==0 and data.get('has_more') is False
            and all(values.get('count',0)==0 and values.get('has_more',False) is False for values in groups.values()))
        if upstream and count_zero and 0<len(data['items'])<public['params']['limit']:
            status='observed-upstream-count-conflict'
    return status,'unknown-default-period-and-page-completeness'


def run_probe(client,output,*,claim_path=None):
    output=Path(output)
    claim=Path(claim_path) if claim_path is not None else output.parent/'economic-default-pages-claim.json'
    if output.exists() and any(output.iterdir()):raise ValueError('existing evidence must not be overwritten')
    claim.parent.mkdir(parents=True,exist_ok=True)
    try:descriptor=os.open(claim,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except FileExistsError as error:raise ValueError('fixed six-page observation already claimed') from error
    with os.fdopen(descriptor,'w') as handle:
        json.dump(dict(pid=os.getpid(),started_at_utc=annual.now(),output_directory=output.name),handle)
    output.mkdir(parents=True,exist_ok=True);os.chmod(output,0o700)
    annual.write_private(output/'plan.json',dict(endpoint=annual.ENDPOINT,requests=fixed_requests(),
        registered_requests=6,mode='bounded-default-pages-component-observation',
        default_date_range_certified=False,full_financial_history_certified=False,
        timing='at least8 seconds after response read/close completion',automatic_retries=False,
        automatic_pagination=False,projection_cutoff='20261023',
        projection_rule='raw retained; downstream uses max(ann,f_ann)<=each observation and cutoff',
        manual_basis='15000-point manual sections23 and4: date selectors optional; no universal default-coverage promise'))
    outcomes=[]
    for number,q in enumerate(fixed_requests(),1):
        annual.write_private(output/'controller.json',dict(status='probing',pid=os.getpid(),
            attempted_requests=len(outcomes),registered_requests=6,current_request_id=annual.request_id(q)))
        result=client.fetch(q)
        annual.write_private(output/'raw'/('{:02d}__{}.json'.format(number,annual.request_id(q))),result)
        outcomes.append({k:result.get(k) for k in ('request_id','status','row_count','completeness','http_status')})
        if result['status'] not in OBSERVED:break
    finished=len(outcomes)==6 and all(o['status'] in OBSERVED for o in outcomes)
    receipt=dict(status='six-fixed-default-pages-observed' if finished else 'stopped-on-unqualified-response',
        updated_at_utc=annual.now(),registered_requests=6,http_attempts=client.http_attempts,
        unattempted_requests=6-len(outcomes),request_plan_finished=finished,outcomes=outcomes,
        full_financial_history_certified=False,default_date_range_certified=False,
        automatic_retries=False,automatic_pagination=False,computed_ic=False,computed_strategy_returns=False,
        old_collection_modified=False)
    annual.write_private(output/'receipt.json',receipt)
    annual.write_private(output/'controller.json',dict(receipt,pid=os.getpid()))
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--output',type=Path,default=data_path('quant-research/experiments/factor-research/economic-default-pages-probe'))
    args=parser.parse_args()
    if not args.execute:
        print(json.dumps(dict(status='six-default-pages-plan',network_performed=False,requests=fixed_requests()),ensure_ascii=False));return
    if not args.output.resolve().is_relative_to(data_path('quant-research/experiments').resolve()):
        raise ValueError('diagnostics must stay in private research experiments')
    token=os.environ.get('PERSONAL_QUANT_TUSHARE_TOKEN')
    if not token:
        if not sys.stdin.isatty():raise ValueError('existing credential environment or hidden terminal required')
        token=getpass.getpass('既有Datahubco凭据（不回显、不保存）：')
    client=annual.AnnualProbeClient(token,request_validator=validate_request,response_assessor=assess,max_requests=6)
    result=run_probe(client,args.output)
    print(json.dumps({k:result[k] for k in ('status','registered_requests','http_attempts',
        'unattempted_requests','request_plan_finished','full_financial_history_certified')},ensure_ascii=False))
    if not result['request_plan_finished']:raise SystemExit(1)


if __name__=='__main__':main()
