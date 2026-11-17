"""共同控制器的100%H1旧规格校准；不运行股票/小盘新投资矩阵。"""

import argparse
import gzip
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import shutil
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
INPUTS=load("satellite_old_core_mixed_inputs",HERE/"satellite_inputs.py")
PRODUCTION=load("satellite_old_core_production",HERE/"run_satellite_matrix.py")
REFERENCE=HERE/"results/2026-11-16__tradable-etf-references/three-asset-monthly-reference"
SOURCES=[HERE/"satellite_controller.py",HERE/"satellite_book.py",HERE/"verify_satellite_core.py",
         HERE/"satellite_inputs.py",HERE/"run_satellite_matrix.py",
         HERE/"satellite_validate.py",
         ROOT/"studies/personal-active-quant/account.py",ROOT/"studies/personal-active-quant/h1_validate.py"]


def fingerprints():
    return {path.relative_to(ROOT).as_posix():hashlib.sha256(path.read_bytes()).hexdigest() for path in SOURCES}


def run(benchmark,output,proof):
    before=fingerprints();benchmark,output,proof=Path(benchmark),Path(output),Path(proof)
    summary=json.loads((benchmark/"summary.json").read_text())
    if summary.get("confirmation_ready") is not True:
        raise ValueError("original H1 input source is not accepted")
    prepared=INPUTS.prepare(benchmark=benchmark,include_smallcap=True)
    bars,actions,full=prepared.bars,prepared.actions,prepared.full_calendar
    reference=json.loads((REFERENCE/"manifest.json").read_text())
    dates=full[(full>=reference["period"]["start"])&(full<=reference["period"]["end"])]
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
        raw=Path(temporary)
        published_hashes=PRODUCTION.publish_bundle(account,raw)
        published,events=PRODUCTION.read_published_bundle(raw,published_hashes)
        audit=CONTROLLER.STRICT.VALIDATE.validate_account(raw,parameters=reference["parameters"],
            expected_metrics=account["metrics"],raw_bars=selected,source_actions=selected_actions,require_full=True)
        capital=PRODUCTION.AUDIT.validate_satellite(raw,raw,events,initial_weights={"core":1.,"satellite":0.},
            stock_symbols=set(bars.symbol)-set(CONTROLLER.KNOWN_ETFS),raw_bars=bars,
            mode="core",parameters=reference["parameters"],physical_audit=audit,source_actions=actions,
            full_calendar=full,phase=0,require_intents=True)
        audit,capital,bundle=PRODUCTION.seal_published_audits(raw,published_hashes,audit,capital)
    if not audit["all_passed"]:
        raise ValueError("old H1 independent physical audit failed")
    if not capital["all_passed"]:
        raise ValueError("old H1 production full-intent capital audit failed: "+str(capital["issues"]))
    production=output/"production"
    if production.exists():shutil.rmtree(production)
    production.mkdir()
    actual_sources={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in PRODUCTION.FREEZE.code_files()}
    case=dict(id="h1-core-100__capital-1000000",group="joint-controls",mode="core",initial_cash=1000000,
              period=dict(reference["period"]),run_required=True)
    published_case=PRODUCTION.joint_case(prepared,case,production,frozen_sources=actual_sources)
    if published_case["status"]!="passed-independent-joint-account":raise ValueError("old H1 production success bundle failed")
    manifest=json.loads((production/"manifest.json").read_text())
    if manifest["parameters"]!=reference["parameters"] or manifest["metrics"]!=reference["metrics"]:
        raise ValueError("old H1 actual producer parameters or metrics changed")
    if manifest["published_bundle"]!=bundle:raise ValueError("old H1 actual producer bundle differs from calibrated account")
    for name in ("physical-validation.json","capital-validation.json"):
        if hashlib.sha256((production/name).read_bytes()).hexdigest()!=manifest["audit_artifact_sha256"][name]:
            raise ValueError("old H1 actual producer audit binding changed")
        if json.loads((production/name).read_text())["published_bundle"]!=bundle:
            raise ValueError("old H1 actual producer audit covers another bundle")
    for row in tables:
        with gzip.open(production/"raw"/row["table"],"rb") as stream:content=stream.read()
        if hashlib.sha256(content).hexdigest()!=row["sha256"]:raise ValueError("old H1 actual producer table differs")
    if fingerprints()!=before:
        raise ValueError("controller source window changed during old H1 calibration")
    result=dict(study_id="amihud-satellite-pure-h1-old-reference-calibration",status="passed",
        new_investment_accounts_added=0,new_combination_performance_published=False,
        period=reference["period"],economic_parameters=captured,parameters_exact_equal=True,metrics_exact_equal=True,
        compared_csv_tables=len(tables),tables=tables,independent_physical_full_audit_passed=True,
        full_mixed_input_used=True,input_binding_sha256=INPUTS.canonical_digest(prepared.binding),
        assembly_scope=dict(stock_and_all_five_etfs=True,core_selection_by_original_controller=True),
        production_publish_reread_verified=True,production_full_intent_capital_audit_passed=True,
        production_audits_bind_same_published_bundle=True,production_bundle_binding=bundle,
        production_success_manifest_sha256=hashlib.sha256((production/"manifest.json").read_bytes()).hexdigest(),
        production_success_audit_sha256=manifest["audit_artifact_sha256"],
        production_published_artifact_sha256=published_hashes,
        reference="results/2026-11-16__tradable-etf-references/three-asset-monthly-reference",
        execution_source_window_sha256=before,source=local_code_source(SOURCES,repo_root=ROOT))
    proof.parent.mkdir(parents=True,exist_ok=True);proof.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    PRODUCTION.write_json(output/"production-physical-validation.json",audit)
    PRODUCTION.write_json(output/"production-capital-validation.json",capital)
    print(json.dumps(dict(status="passed",tables=len(tables),metrics_exact=True,new_investment_accounts_added=0)),flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark",type=Path,default=data_path("quant-research/experiments/factor-research/benchmark-inputs"))
    parser.add_argument("--output",type=Path,default=ROOT/"data/quant-research/experiments/amihud-satellite/pure-h1-calibration")
    parser.add_argument("--proof",type=Path,default=HERE/"satellite-core-reference-equivalence.json")
    args=parser.parse_args();run(args.benchmark,args.output,args.proof)
