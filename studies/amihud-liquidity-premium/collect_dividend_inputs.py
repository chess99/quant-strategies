"""补齐原历史主板池分红请求，复用已有缓存；不筛策略、不计算收益。"""

import argparse
from collections import Counter
import getpass
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
from quant_research.data.store import ResearchDataStore,sha256_file
from quant_research.paths import data_path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--endpoint')
    parser.add_argument('--output',type=Path,default=data_path('quant-research/experiments/amihud-strict-cases/dividend-collection'))
    args=parser.parse_args()
    store=ResearchDataStore();manifest=store.read_manifest('price_liquidity_panel')
    symbols=sorted({part[7:] for item in manifest['data_files'] for part in Path(item['path']).parts if part.startswith('symbol=')})
    if not symbols:
        import pyarrow.parquet as pq
        found=set()
        for item in manifest['data_files']:
            found.update(pq.ParquetFile(store.root/item['path']).read(columns=['symbol']).column(0).unique().to_pylist())
        symbols=sorted(found)
    if len(symbols)!=3409:raise ValueError('original3409-symbol signal scope differs')
    scope=dict(dataset='price_liquidity_panel',manifest_sha256=sha256_file(store.manifest_path('price_liquidity_panel')),
        symbol_count=len(symbols),api='dividend',request='one full-history request per original historical symbol; cached successes reused',
        minimum_http_interval_seconds=1.1,max_attempts=3,max_logical_requests=3409,
        audit_period=['2014-01-02','2026-10-23'],capital_filter=False,source_completeness_proven=False)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'scope.json').write_text(json.dumps(scope,ensure_ascii=False,indent=2)+'\n')
    if not args.execute:print(json.dumps(scope,ensure_ascii=False));return
    token=os.environ.get('PERSONAL_QUANT_TUSHARE_TOKEN')
    if not token:
        if not sys.stdin.isatty():raise ValueError('existing private credential or hidden terminal required')
        token=getpass.getpass('既有订阅访问凭据（不回显）：')
    path=ROOT/'studies/personal-active-quant/h1_tushare.py'
    spec=importlib.util.spec_from_file_location('amihud_dividend_existing_client',path)
    client_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(client_module)
    next_request=[0.]
    def pace():
        time.sleep(max(0.,next_request[0]-time.monotonic()))
        next_request[0]=time.monotonic()+1.1
    client=client_module.TushareClient(args.endpoint,token,
        cache_dir=data_path('quant-research/experiments/personal-active-quant/h1-tushare'),
        limiter=pace,max_attempts=3)
    def progress(row):
        (args.output/'progress.json').write_text(json.dumps(dict(row,source_scope=scope),ensure_ascii=False,indent=2)+'\n')
        if row['completed']%100==0:print(json.dumps(row),flush=True)
    codes=[symbol[2:]+'.'+symbol[:2] for symbol in symbols]
    results=client.collect_dividends(codes,workers=1,max_requests=3409,progress=progress)
    counts=dict(Counter(row['status'] for row in results))
    report=dict(scope=scope,status_counts=counts,logical_requests=len(results),
        failures=[dict(ts_code=row['params']['ts_code'],status=row['status'])
                  for row in results if row['status'] not in client_module.SUCCESS],
        potential_truncation_issuers=[row['params']['ts_code'] for row in results if row['status']=='potential_truncation'],
        complete_issuer_history_proven=False,no_strategy_or_wealth_computed=True)
    (args.output/'receipt.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(status_counts=counts,failures=len(report['failures']))))
    if report['failures']:raise SystemExit(1)


if __name__=='__main__':main()
