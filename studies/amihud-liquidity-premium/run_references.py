"""Amihud同期间的可交易ETF参考；明报实际风险，不择优调整股票规则。"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from quant_research.data.store import sha256_file
from quant_research.paths import data_path
from quant_research.result_export import write_local_result_manifest

spec=importlib.util.spec_from_file_location('amihud_etf_reference_support',ROOT/'studies/factor-research/run_strategy_accounts.py')
support=importlib.util.module_from_spec(spec);spec.loader.exec_module(support)
WEIGHTS={'market-etf-monthly':{'SH510300':.693,'SH510500':.297},
         'three-asset-monthly-reference':{'SH510300':.38,'SH511010':.38,'SH518880':.19}}


def run(output,benchmark):
    output,benchmark=Path(output),Path(benchmark)
    summary=json.loads((benchmark/'summary.json').read_text())
    if summary.get('confirmation_ready') is not True:raise ValueError('ETF source inputs not accepted')
    bars=pd.read_parquet(support.artifact(benchmark,summary,'bars'))
    actions=support.etf_actions(pd.read_parquet(support.artifact(benchmark,summary,'actions')))
    calendar=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(support.artifact(benchmark,summary,'calendar')).trade_date))
    dates=calendar[(calendar>='2015-01-05')&(calendar<='2026-10-23')]
    firsts=pd.Series(dates,index=dates).groupby(dates.to_period('M')).first()
    native,validation=support.module('account'),support.module('h1_validate')
    cases={}
    for name,weights in WEIGHTS.items():
        q=bars[bars.symbol.isin(weights)];a=actions[actions.symbol.isin(weights)]
        schedule=[dict(execution_date=day,observation_date=calendar[calendar.get_loc(day)-1],weights=weights) for day in firsts]
        parameters=dict(initial_cash=1_000_000.,asset_type='etf',commission=.0003,min_commission=5.,
            slippage=.001,max_adv=.01,cash_rate=0.,cash_dividend_tax=0.,stock_bonus_tax=0.,retry_days=2)
        account=native.run_account(q,dates,schedule,actions=a,**parameters)
        with tempfile.TemporaryDirectory(prefix='amihud-reference-check-') as folder:
            for table,frame in account.items():
                if isinstance(frame,pd.DataFrame):frame.to_csv(Path(folder)/(table+'.csv'),index=False)
            checked=validation.validate_account(folder,parameters=parameters,expected_metrics=account['metrics'],
                raw_bars=q,require_full=True,source_actions=a)
        target=output/name;target.mkdir(parents=True,exist_ok=True)
        if not checked['all_passed']:
            raise ValueError('ETF independent ledger failed: '+name)
        raw=target/'raw';raw.mkdir(exist_ok=True)
        for table,frame in account.items():
            if isinstance(frame,pd.DataFrame):frame.to_csv(raw/(table+'.csv.gz'),index=False)
        (target/'validation.json').write_text(json.dumps(checked,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        payload=dict(status='passed-independent-account',case=name,weights=weights,parameters=parameters,
            period={'start':str(dates[0].date()),'end':str(dates[-1].date())},metrics=account['metrics'],
            benchmark_summary_sha256=sha256_file(benchmark/'summary.json'),
            rules='monthly first-session open; two retries; fixed weights; no leverage or volatility rescaling',adoption=False)
        write_local_result_manifest(target,payload,source_paths=[Path(__file__),ROOT/'studies/factor-research/run_strategy_accounts.py',
            ROOT/'studies/personal-active-quant/account.py',ROOT/'studies/personal-active-quant/h1_validate.py'],repo_root=ROOT)
        cases[name]=payload
        print(json.dumps(support.plain(payload),ensure_ascii=False,allow_nan=False),flush=True)
    result=dict(status='complete-two-independent-references',cases=cases,not_exact_csi800_replica=True,
        risk_comparison='Report realized risk;99% market gross vs95% three-asset gross; no retrospective risk matching.')
    write_local_result_manifest(output,result,source_paths=[Path(__file__)],repo_root=ROOT)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=data_path('quant-research/experiments/amihud-strict-cases/references'))
    p.add_argument('--benchmark',type=Path,default=data_path('quant-research/experiments/factor-research/benchmark-inputs'))
    a=p.parse_args();run(a.output,a.benchmark)
