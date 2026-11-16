"""共同控制器的100%H1旧规格校准；不运行股票/小盘新投资矩阵。"""

import argparse
import gzip
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import tempfile

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/"src"))
from quant_research.paths import data_path
from quant_research.result_export import local_code_source


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


CONTROLLER=load("satellite_old_core_controller",HERE/"satellite_controller.py")
SUPPORT=load("satellite_old_core_inputs",ROOT/"studies/factor-research/run_strategy_accounts.py")
REFERENCE=HERE/"results/2026-11-16__tradable-etf-references/three-asset-monthly-reference"
SOURCES=[HERE/"satellite_controller.py",HERE/"satellite_book.py",HERE/"verify_satellite_core.py",
         ROOT/"studies/personal-active-quant/account.py",ROOT/"studies/personal-active-quant/h1_validate.py"]


def fingerprints():
    return {path.relative_to(ROOT).as_posix():hashlib.sha256(path.read_bytes()).hexdigest() for path in SOURCES}


def run(benchmark,output,proof):
    before=fingerprints();benchmark,output,proof=Path(benchmark),Path(output),Path(proof)
    summary=json.loads((benchmark/"summary.json").read_text())
    if summary.get("confirmation_ready") is not True:
        raise ValueError("original H1 input source is not accepted")
    bars=pd.read_parquet(SUPPORT.artifact(benchmark,summary,"bars"))
    actions=SUPPORT.etf_actions(pd.read_parquet(SUPPORT.artifact(benchmark,summary,"actions")))
    full=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(SUPPORT.artifact(benchmark,summary,"calendar")).trade_date))
    dates=full[(full>="2015-01-05")&(full<="2026-10-23")]
    reference=json.loads((REFERENCE/"manifest.json").read_text())
    if reference["benchmark_summary_sha256"]!=hashlib.sha256((benchmark/"summary.json").read_bytes()).hexdigest():
        raise ValueError("golden H1 input version differs")
    original=CONTROLLER.STRICT.ACCOUNT.run_account
    captured={}
    def record_call(*args,**kwargs):
        bound=inspect.signature(original).bind_partial(*args,**kwargs);bound.apply_defaults()
        captured.update({key:bound.arguments[key] for key in reference["parameters"]})
        return original(*args,**kwargs)
    CONTROLLER.STRICT.ACCOUNT.run_account=record_call
    try:
        account=CONTROLLER.run_joint_account(bars,dates,full_calendar=full,actions=actions,mode="core")
    finally:
        CONTROLLER.STRICT.ACCOUNT.run_account=original
    if captured!=reference["parameters"]:
        raise ValueError("old pure H1 economic parameters changed")
    if account["metrics"]!=reference["metrics"]:
        raise ValueError("old pure H1 metrics changed")
    output.mkdir(parents=True,exist_ok=True)
    tables=[]
    for path in sorted((REFERENCE/"raw").glob("*.csv.gz")):
        name=path.name.removesuffix(".csv.gz")
        actual=account[name].to_csv(index=False).encode()
        with gzip.open(path,"rb") as stream:expected=stream.read()
        if actual!=expected:
            raise ValueError("old pure H1 uncompressed table changed: "+name)
        tables.append(dict(table=path.name,bytes=len(actual),sha256=hashlib.sha256(actual).hexdigest(),exact_equal=True))
        (output/path.name).write_bytes(gzip.compress(actual,mtime=0))
    selected=bars[bars.symbol.isin(CONTROLLER.CORE_WEIGHTS)]
    selected_actions=actions[actions.symbol.isin(CONTROLLER.CORE_WEIGHTS)]
    with tempfile.TemporaryDirectory(prefix="satellite-old-h1-check-") as temporary:
        for name,frame in account.items():
            if isinstance(frame,pd.DataFrame):frame.to_csv(Path(temporary)/(name+".csv"),index=False)
        audit=CONTROLLER.STRICT.VALIDATE.validate_account(temporary,parameters=reference["parameters"],
            expected_metrics=account["metrics"],raw_bars=selected,source_actions=selected_actions,require_full=True)
    if not audit["all_passed"]:
        raise ValueError("old H1 independent physical audit failed")
    if fingerprints()!=before:
        raise ValueError("controller source window changed during old H1 calibration")
    result=dict(study_id="amihud-satellite-pure-h1-old-reference-calibration",status="passed",
        new_investment_accounts_added=0,new_combination_performance_published=False,
        period=reference["period"],economic_parameters=captured,parameters_exact_equal=True,metrics_exact_equal=True,
        compared_csv_tables=len(tables),tables=tables,independent_physical_full_audit_passed=True,
        reference="results/2026-11-16__tradable-etf-references/three-asset-monthly-reference",
        execution_source_window_sha256=before,source=local_code_source(SOURCES,repo_root=ROOT))
    proof.parent.mkdir(parents=True,exist_ok=True);proof.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(dict(status="passed",tables=len(tables),metrics_exact=True,new_investment_accounts_added=0)),flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark",type=Path,default=data_path("quant-research/experiments/factor-research/benchmark-inputs"))
    parser.add_argument("--output",type=Path,default=ROOT/"data/quant-research/experiments/amihud-satellite/pure-h1-calibration")
    parser.add_argument("--proof",type=Path,default=HERE/"satellite-core-reference-equivalence.json")
    args=parser.parse_args();run(args.benchmark,args.output,args.proof)
