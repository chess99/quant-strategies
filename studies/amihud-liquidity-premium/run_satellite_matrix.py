"""按正式冻结登记执行有限资本账户；默认只验绑定，须明确授权才运行。"""

import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from datetime import date,datetime
import math
import shutil

import pandas as pd


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"src"))
from quant_research.result_export import input_summary,public_metadata,write_local_result_manifest


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


INPUTS=load("satellite_matrix_inputs",HERE/"satellite_inputs.py")
CONTROLLER=load("satellite_matrix_controller",HERE/"satellite_controller.py")
AUDIT=load("satellite_matrix_independent",HERE/"satellite_validate.py")


def read_protocol(path,*,execute=False):
    protocol=json.loads(Path(path).read_text())
    if protocol.get("new_account_limit")!=41 or len(protocol.get("cases",[]))!=42:
        raise ValueError("capital case registry is not the approved 41+1 scope")
    if len({row["id"] for row in protocol["cases"]})!=42 or sum(row["run_required"] for row in protocol["cases"])!=41:
        raise ValueError("capital registry identity or reference count differs")
    if execute and protocol.get("execution_authorized") is not True:
        raise ValueError("frozen protocol still awaits explicit source-review authorization")
    for relative,expected in protocol["frozen_source_sha256"].items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=expected:
            raise ValueError("frozen capital source changed: "+relative)
    return protocol


def safe_json(value):
    if isinstance(value,dict):return {key:safe_json(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):return [safe_json(item) for item in value]
    if value is None or value is pd.NaT or value is pd.NA:return None
    if hasattr(value,"item") and not isinstance(value,(str,bytes)):
        return safe_json(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    if isinstance(value,(datetime,date,pd.Timestamp)):return value.isoformat()
    return value


def write_json(path,value):
    Path(path).write_text(json.dumps(public_metadata(safe_json(value),repo_root=ROOT),ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def require_prior_groups(spec,protocol,output):
    prior={"joint-controls":{"standalone-stock"},"joint-original-period":{"standalone-stock","joint-controls"},
           "common-listed-period":{"standalone-stock","joint-controls","joint-original-period"}}.get(spec["group"],set())
    for case in protocol["cases"]:
        if case["group"] not in prior:continue
        path=(output/case["id"]/"manifest.json") if case["run_required"] else HERE/case["existing_reference"]
        if not path.is_file() or not json.loads(path.read_text()).get("status","").startswith("passed"):
            raise ValueError("registered preceding group is incomplete: "+case["id"])


def execution_order(cases):
    order={"standalone-stock":0,"joint-controls":1,"joint-original-period":2,"common-listed-period":3}
    return sorted(cases,key=lambda row:(order[row["group"]],row.get("phase",0),row.get("stock_slippage_bps",0),row["id"]))


def joint_case(inputs,spec,folder,*,frozen_sources=None):
    dates=inputs.full_calendar[(inputs.full_calendar>=spec["period"]["start"])&(inputs.full_calendar<=spec["period"]["end"])]
    weights=spec.get("weights_within_satellite")
    kwargs=dict(full_calendar=inputs.full_calendar,actions=inputs.actions,market=inputs.stock.market,
        mode=spec["mode"],phase=spec.get("phase",0),stock_slippage_bps=spec.get("stock_slippage_bps",30),
        initial_cash=1000000.,lifecycle_events=inputs.stock.lifecycle_events,
        share_credit_events=getattr(inputs.stock,"share_credit_events",None),
        market_weights=weights,signal_origin=spec.get("signal_origin"))
    account=CONTROLLER.run_joint_account(inputs.bars,dates,**kwargs)
    frames=CONTROLLER.serializable_audit_frames({key:value for key,value in account.items() if isinstance(value,pd.DataFrame)})
    raw=folder/"raw";raw.mkdir(parents=True,exist_ok=True)
    for name,frame in frames.items():frame.to_csv(raw/(name+".csv.gz"),index=False)
    # 所有原生DataFrame均保留，包括mandatory share_credit_inputs/share_credits，不只基础表。
    with gzip.open(raw/"native-events.jsonl.gz","wt") as stream:
        for event in account["native_events"]:
            stream.write(json.dumps(public_metadata(safe_json(event),repo_root=ROOT),ensure_ascii=False,allow_nan=False)+"\n")
    with gzip.open(raw/"native-events.jsonl.gz","rt") as stream:
        published_events=[json.loads(line) for line in stream]
    parameters=dict(initial_cash=1000000.,asset_type="etf" if spec["mode"]=="core" else "stock",
        commission=.0003,min_commission=5.,slippage=.001 if spec["mode"]=="core" else spec.get("stock_slippage_bps",30)/10000.,
        max_adv=.01,cash_rate=0.,cash_dividend_tax=0. if spec["mode"]=="core" else .2,
        stock_bonus_tax=0. if spec["mode"]=="core" else .2,retry_days=2)
    overrides=None
    if spec["mode"]!="core":
        known_etfs={"SH510300","SH510500","SH511010","SH518880","SH512100"}
        overrides={symbol:dict(asset_type="etf",slippage=.001,max_adv=.01,cash_dividend_tax=0.,stock_bonus_tax=0.)
                   for symbol in known_etfs if symbol in set(inputs.bars.symbol)}
    context=None if spec["mode"]=="core" else dict(contract="amihud-low-touch-satellite-capital",mode=spec["mode"],
        native_events=account["native_events"],target_intents=account["target_intents"],
        funding_plans=account["funding_plans"],stock_signal_targets=account["stock_signal_targets"],capital_plans=account["capital_plans"])
    physical=CONTROLLER.STRICT.VALIDATE.validate_account(raw,parameters=parameters,instrument_overrides=overrides,
        execution_context=context,expected_metrics=account["metrics"],raw_bars=inputs.bars,
        source_actions=inputs.actions,require_full=True)
    stock_scope=set(inputs.stock.market.symbols)
    stock_scope.update(inputs.stock.lifecycle_events.new_symbol.dropna() if "new_symbol" in inputs.stock.lifecycle_events else [])
    held=account["holdings"][account["holdings"].symbol.isin(stock_scope)]
    runner=INPUTS.MATRIX.RUNNER
    action_conflicts=runner.MARKET.audit_held_action_conflicts(held,inputs.stock.unresolved_actions,dates)
    lifecycle=runner.MARKET.audit_held_lifecycle_events(held,inputs.stock.lifecycle_events,dates,
        executed_lifecycle=account.get("lifecycle",pd.DataFrame()))
    lifecycle_conflicts=lifecycle[lifecycle.blocks_confirmation] if len(lifecycle) else lifecycle
    quote_conflicts=runner.MARKET.audit_executed_quote_validity(
        account["trades"][account["trades"].symbol.isin(stock_scope)],inputs.stock.bars)
    owned=AUDIT.validate_satellite(raw,raw,published_events,initial_weights={"core":1.,"satellite":0.} if spec["mode"]=="core" else {"core":.8,"satellite":.2},
        stock_symbols=inputs.stock.market.symbols,raw_bars=inputs.bars,target_intents=account["target_intents"],
        stock_signal_targets=account["stock_signal_targets"],capital_plans=account["capital_plans"],funding_plans=account["funding_plans"],
        execution_gates=account["execution_gates"],signal_priming=account.get("signal_priming"),mode=spec["mode"],
        parameters=parameters,instrument_overrides=overrides,physical_audit=physical,source_actions=inputs.actions,
        full_calendar=inputs.full_calendar,phase=spec.get("phase",0),market_weights=weights,signal_origin=spec.get("signal_origin"),require_intents=True)
    source_changed = [relative for relative,expected in (frozen_sources or {}).items()
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=expected]
    if not physical["all_passed"] or not owned["all_passed"] or len(action_conflicts) or len(lifecycle_conflicts) or len(quote_conflicts) or source_changed:
        # 错误输入/验账失败不保留错误财富。
        shutil.rmtree(raw)
        write_json(folder/"failure.json",dict(status="input-or-ledger-failed",case=spec,physical=physical,capital=owned,
            held_action_conflicts=action_conflicts.to_dict("records"),lifecycle_conflicts=lifecycle_conflicts.to_dict("records"),
            executed_quote_conflicts=quote_conflicts.to_dict("records"),changed_execution_sources=source_changed))
        return dict(id=spec["id"],status="input-or-ledger-failed")
    write_json(folder/"physical-validation.json",physical);write_json(folder/"capital-validation.json",owned)
    write_local_result_manifest(folder,dict(status="passed-independent-joint-account",case=spec,parameters=parameters,
        metrics=account["metrics"],capital_approved=False,inputs=[input_summary("frozen-capital-study-inputs",dict(version=INPUTS.canonical_digest(inputs.binding)))],
        execution_source_sha256=frozen_sources or {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/"satellite_controller.py",HERE/"satellite_book.py",HERE/"satellite_validate.py"]}),
        source_paths=[Path(__file__),HERE/"satellite_controller.py",HERE/"satellite_book.py",HERE/"satellite_validate.py"],repo_root=ROOT)
    return dict(id=spec["id"],status="passed-independent-joint-account")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=HERE/"satellite-capital-protocol.json")
    parser.add_argument("--execute",action="store_true");parser.add_argument("--case",action="append",dest="ids")
    parser.add_argument("--output",type=Path,default=ROOT/"data/quant-research/experiments/amihud-satellite/cases")
    args=parser.parse_args();protocol=read_protocol(args.protocol,execute=args.execute)
    if not args.execute:
        print(json.dumps(dict(status="source-binding-verified-no-execution",new_accounts=41)));return
    selected=[row for row in protocol["cases"] if row["run_required"] and (not args.ids or row["id"] in args.ids)]
    if not selected or args.ids and set(args.ids)-{row["id"] for row in selected}:
        raise ValueError("unregistered or reused-reference case requested")
    selected=execution_order(selected)
    inputs=INPUTS.prepare(include_smallcap=True)
    if inputs.binding!=protocol["frozen_inputs"]:
        raise ValueError("frozen input version changed")
    for spec in selected:
        require_prior_groups(spec,protocol,args.output)
        folder=args.output/spec["id"];folder.mkdir(parents=True,exist_ok=True)
        for name in ("raw","manifest.json","physical-validation.json","capital-validation.json","failure.json"):
            old=folder/name
            if old.is_dir():shutil.rmtree(old)
            elif old.exists():old.unlink()
        if spec["group"]=="standalone-stock":
            result=INPUTS.MATRIX.RUNNER.run_case(inputs.stock,"low_touch",folder,phase=spec["phase"],initial_cash=200000,
                slippage_bps=spec["stock_slippage_bps"],cash_dividend_tax=.2,extra_source_paths=[Path(__file__),args.protocol])
            result=dict(id=spec["id"],status=result["status"])
        else:
            try:result=joint_case(inputs,spec,folder,frozen_sources=protocol["frozen_source_sha256"])
            except (CONTROLLER.STRICT.ACCOUNT.EntitlementInputError,CONTROLLER.STRICT.ACCOUNT.LifecycleInputError,
                    CONTROLLER.STRICT.ACCOUNT.ShareCreditInputError,CONTROLLER.STRICT.StrictReplayInputError,
                    CONTROLLER.BOOK.SleeveFundingError) as error:
                if (folder/"raw").exists():shutil.rmtree(folder/"raw")
                write_json(folder/"failure.json",dict(status="input-or-funding-blocked",case=spec,
                    reason=type(error).__name__,event=getattr(error,"audit",{})))
                result=dict(id=spec["id"],status="input-or-funding-blocked")
        print(json.dumps(result),flush=True)
        if not result["status"].startswith("passed"):
            break


if __name__=="__main__":main()
