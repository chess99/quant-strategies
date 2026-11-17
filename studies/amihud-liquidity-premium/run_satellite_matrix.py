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
FREEZE=load("satellite_matrix_frozen_contract",HERE/"freeze_satellite_protocol.py")


def read_protocol(path,*,execute=False):
    protocol=json.loads(Path(path).read_text())
    if protocol.get("new_account_limit")!=41 or protocol.get("all_entries")!=42 or len(protocol.get("cases",[]))!=42:
        raise ValueError("capital case registry is not the approved 41+1 scope")
    if len({row["id"] for row in protocol["cases"]})!=42 or sum(row["run_required"] for row in protocol["cases"])!=41:
        raise ValueError("capital registry identity or reference count differs")
    if execute and protocol.get("execution_authorized") is not True:
        raise ValueError("frozen protocol still awaits explicit source-review authorization")
    contract=protocol.get("investment_contract")
    if not isinstance(contract,dict) or set(contract)!=set(FREEZE.CONTRACT_KEYS) or INPUTS.canonical_digest(contract)!=protocol.get("contract_sha256"):
        raise ValueError("frozen capital contract digest differs")
    expected_cases={row["id"]:row for row in FREEZE.registry(contract)}
    for row in protocol["cases"]:
        expected=expected_cases.get(row["id"])
        if expected is None or INPUTS.canonical_digest(row)!=INPUTS.canonical_digest(expected):
            raise ValueError("registered capital case differs from frozen contract: "+row["id"])
    expected_sources={path.relative_to(ROOT).as_posix() for path in FREEZE.code_files()}
    if set(protocol.get("frozen_source_sha256",{}))!=expected_sources:
        raise ValueError("frozen capital source binding coverage differs")
    for relative,expected in protocol["frozen_source_sha256"].items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=expected:
            raise ValueError("frozen capital source changed: "+relative)
    evidence=protocol.get("verification_evidence_sha256",{})
    if set(evidence)!=set(FREEZE.VERIFICATION_FILES):
        raise ValueError("verification evidence binding coverage differs")
    for name,expected in evidence.items():
        path=HERE/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError("verification evidence changed: "+name)
        proof=json.loads(path.read_text())
        if proof.get("status")!="passed":
            raise ValueError("verification evidence is not passed: "+name)
        for relative,source_hash in proof.get("execution_source_window_sha256",{}).items():
            if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=source_hash:
                raise ValueError("calibrated source changed after verification: "+relative)
    return protocol


def verify_inputs(protocol):
    """只装配和核对冻结输入，不执行资金账户、不消费投资收益。"""
    inputs=INPUTS.prepare(include_smallcap=True)
    if inputs.binding!=protocol["frozen_inputs"]:
        raise ValueError("frozen input version changed")
    return inputs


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
        expected="passed-private-account" if case["group"]=="standalone-stock" else "passed-independent-joint-account"
        if not path.is_file() or json.loads(path.read_text()).get("status")!=expected:
            raise ValueError("registered preceding group is incomplete: "+case["id"])
        correction=protocol.get("source_correction",{})
        if correction and case["group"]=="standalone-stock" and case["run_required"]:
            record=correction.get("preserved_standalone_accounts",{}).get(case["id"])
            if not record:
                raise ValueError("preserved original account binding is missing: "+case["id"])
            for filename,key in (("manifest.json","manifest_sha256"),("validation.json","validation_sha256"),
                                 ("execution-audit.json","execution_audit_sha256")):
                artifact=path.parent/filename
                if not artifact.is_file() or hashlib.sha256(artifact.read_bytes()).hexdigest()!=record.get(key):
                    raise ValueError("preserved original account changed: "+case["id"]+"/"+filename)
            document=json.loads(path.read_text())
            if INPUTS.canonical_digest(document.get("execution_source_sha256",{}))!=record.get("execution_source_window_sha256"):
                raise ValueError("preserved original execution source changed: "+case["id"])
        preserved_controls=correction.get("preserved_control_accounts",{})
        if preserved_controls and case["group"]=="joint-controls":
            record=preserved_controls.get(case["id"])
            if not record:raise ValueError("preserved control binding missing: "+case["id"])
            for filename,key in (("manifest.json","manifest_sha256"),("physical-validation.json","physical_validation_sha256"),
                                 ("capital-validation.json","capital_validation_sha256")):
                item=path.parent/filename
                if not item.is_file() or hashlib.sha256(item.read_bytes()).hexdigest()!=record.get(key):
                    raise ValueError("preserved control artifact changed: "+case["id"]+"/"+filename)
            document=json.loads(path.read_text())
            if (INPUTS.canonical_digest(document.get("execution_source_sha256",{}))!=record.get("execution_source_window_sha256")
                    or document.get("published_bundle")!=record.get("published_bundle")):
                raise ValueError("preserved control source/bundle changed: "+case["id"])
            raw=path.parent/"raw"
            if (not raw.is_dir() or {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in raw.iterdir()}!=record.get("raw_artifact_sha256")):
                raise ValueError("preserved control raw changed: "+case["id"])


def execution_order(cases):
    order={"standalone-stock":0,"joint-controls":1,"joint-original-period":2,"common-listed-period":3}
    return sorted(cases,key=lambda row:(order[row["group"]],row.get("phase",0),row.get("stock_slippage_bps",0),row["id"]))


def publish_bundle(account,raw):
    """发布全部原生表与事件，同时保存其未压缩内容摘要用于完整回读校验。"""
    frames=CONTROLLER.serializable_audit_frames({key:value for key,value in account.items() if isinstance(value,pd.DataFrame)})
    expected={}
    for name,frame in frames.items():
        content=frame.to_csv(index=False).encode()
        filename=name+".csv.gz"
        with gzip.open(raw/filename,"wb") as stream:stream.write(content)
        expected[filename]=hashlib.sha256(content).hexdigest()
    content="".join(json.dumps(public_metadata(safe_json(event),repo_root=ROOT),ensure_ascii=False,allow_nan=False)+"\n"
        for event in account["native_events"]).encode()
    with gzip.open(raw/"native-events.jsonl.gz","wb") as stream:stream.write(content)
    expected["native-events.jsonl.gz"]=hashlib.sha256(content).hexdigest()
    return expected


def read_published_bundle(raw,expected):
    """所有计划与物理验账context只取发布文件；内存仅提供逐表完整性摘要。"""
    if {path.name for path in raw.iterdir()}!=set(expected):
        raise ValueError("published-bundle-file-coverage")
    for filename,digest in expected.items():
        try:
            with gzip.open(raw/filename,"rb") as stream:content=stream.read()
        except (OSError,EOFError) as error:
            raise ValueError("published-bundle-unreadable:"+filename) from error
        if hashlib.sha256(content).hexdigest()!=digest:
            raise ValueError("published-bundle-content-changed:"+filename)
    frames={filename.removesuffix(".csv.gz"):AUDIT._frame(raw,filename.removesuffix(".csv.gz"))
            for filename in expected if filename.endswith(".csv.gz")}
    if not set(AUDIT.PLAN_NAMES).issubset(frames):
        raise ValueError("published-bundle-missing-plan-table")
    with gzip.open(raw/"native-events.jsonl.gz","rt") as stream:
        events=[json.loads(line) for line in stream]
    return frames,events


def seal_published_audits(raw,expected,physical,capital):
    """只为全部通过的原审计封包；审计后再核最初发布字节，不能为损坏表重算新身份。"""
    if physical.get("all_passed") is not True or capital.get("all_passed") is not True:
        raise ValueError("cannot seal failed published account audits")
    read_published_bundle(raw,expected)
    binding=dict(schema_version=1,encoding="uncompressed-utf8",uncompressed_content_sha256=dict(expected),
        bundle_sha256=INPUTS.canonical_digest(expected))
    return dict(physical,published_bundle=binding),dict(capital,published_bundle=binding),binding


def joint_case(inputs,spec,folder,*,frozen_sources=None):
    dates=inputs.full_calendar[(inputs.full_calendar>=spec["period"]["start"])&(inputs.full_calendar<=spec["period"]["end"])]
    weights=spec.get("weights_within_satellite")
    executable_lifecycle=inputs.stock.lifecycle_events
    if spec["mode"]=="low_touch" and len(executable_lifecycle):
        # 与成熟独立股票入口同口径：只执行已核换股；原完整表仍用于下方实际持仓退出审计。
        executable_lifecycle=executable_lifecycle[executable_lifecycle.resolution_status.eq("documented-share-exchange")].copy()
    kwargs=dict(full_calendar=inputs.full_calendar,actions=inputs.actions,market=inputs.stock.market,
        mode=spec["mode"],phase=spec.get("phase",0),stock_slippage_bps=spec.get("stock_slippage_bps",30),
        initial_cash=1000000.,lifecycle_events=executable_lifecycle,
        share_credit_events=getattr(inputs.stock,"share_credit_events",None),
        market_weights=weights,signal_origin=spec.get("signal_origin"))
    account=CONTROLLER.run_joint_account(inputs.bars,dates,**kwargs)
    raw=folder/"raw";raw.mkdir(parents=True,exist_ok=True)
    expected=publish_bundle(account,raw)
    try:published,published_events=read_published_bundle(raw,expected)
    except (ValueError,OSError) as error:
        shutil.rmtree(raw)
        write_json(folder/"failure.json",dict(status="input-or-ledger-failed",case=spec,publication_error=str(error)))
        return dict(id=spec["id"],status="input-or-ledger-failed")
    parameters=dict(initial_cash=1000000.,asset_type="etf" if spec["mode"]=="core" else "stock",
        commission=.0003,min_commission=5.,slippage=.001 if spec["mode"]=="core" else spec.get("stock_slippage_bps",30)/10000.,
        max_adv=.01,cash_rate=0.,cash_dividend_tax=0. if spec["mode"]=="core" else .2,
        stock_bonus_tax=0. if spec["mode"]=="core" else .2,retry_days=2)
    overrides=None
    if spec["mode"]!="core":
        # 与控制器实际传给native的证券声明同范围；全输入含512100不等于本账户使用它。
        known_etfs=(set(CONTROLLER.CORE_WEIGHTS)|set(CONTROLLER.registered_market_weights(weights))
                    if spec["mode"]=="market" else set(CONTROLLER.KNOWN_ETFS))
        overrides={symbol:dict(asset_type="etf",slippage=.001,max_adv=.01,cash_dividend_tax=0.,stock_bonus_tax=0.)
                   for symbol in known_etfs if symbol in set(inputs.bars.symbol)}
    context=None if spec["mode"]=="core" else dict(contract="amihud-low-touch-satellite-capital",mode=spec["mode"],
        native_events=published_events,**{name:published[name] for name in
            ("target_intents","funding_plans","stock_signal_targets","capital_plans")})
    physical=CONTROLLER.STRICT.VALIDATE.validate_account(raw,parameters=parameters,instrument_overrides=overrides,
        execution_context=context,expected_metrics=account["metrics"],raw_bars=inputs.bars,
        source_actions=inputs.actions,require_full=True)
    stock_scope=set(inputs.stock.market.symbols)
    stock_scope.update(inputs.stock.lifecycle_events.new_symbol.dropna() if "new_symbol" in inputs.stock.lifecycle_events else [])
    held=published["holdings"][published["holdings"].symbol.isin(stock_scope)]
    runner=INPUTS.MATRIX.RUNNER
    action_conflicts=runner.MARKET.audit_held_action_conflicts(held,inputs.stock.unresolved_actions,dates)
    lifecycle=runner.MARKET.audit_held_lifecycle_events(held,inputs.stock.lifecycle_events,dates,
        executed_lifecycle=published.get("lifecycle",pd.DataFrame()))
    lifecycle_conflicts=lifecycle[lifecycle.blocks_confirmation] if len(lifecycle) else lifecycle
    quote_conflicts=runner.MARKET.audit_executed_quote_validity(
        published["trades"][published["trades"].symbol.isin(stock_scope)],inputs.stock.bars)
    owned=AUDIT.validate_satellite(raw,raw,published_events,initial_weights={"core":1.,"satellite":0.} if spec["mode"]=="core" else {"core":.8,"satellite":.2},
        stock_symbols=inputs.stock.market.symbols,raw_bars=inputs.bars,mode=spec["mode"],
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
    try:physical,owned,bundle=seal_published_audits(raw,expected,physical,owned)
    except (ValueError,OSError) as error:
        shutil.rmtree(raw)
        write_json(folder/"failure.json",dict(status="input-or-ledger-failed",case=spec,publication_error=str(error)))
        return dict(id=spec["id"],status="input-or-ledger-failed")
    write_json(folder/"physical-validation.json",physical);write_json(folder/"capital-validation.json",owned)
    write_local_result_manifest(folder,dict(status="passed-independent-joint-account",case=spec,parameters=parameters,
        metrics=account["metrics"],capital_approved=False,inputs=[input_summary("frozen-capital-study-inputs",dict(version=INPUTS.canonical_digest(inputs.binding)))],
        published_bundle=bundle,audit_artifact_sha256={name:hashlib.sha256((folder/name).read_bytes()).hexdigest()
            for name in ("physical-validation.json","capital-validation.json")},
        execution_source_sha256=frozen_sources or {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/"satellite_controller.py",HERE/"satellite_book.py",HERE/"satellite_validate.py"]}),
        source_paths=[Path(__file__),HERE/"satellite_controller.py",HERE/"satellite_book.py",HERE/"satellite_validate.py"],repo_root=ROOT)
    return dict(id=spec["id"],status="passed-independent-joint-account")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=HERE/"satellite-capital-protocol.json")
    parser.add_argument("--execute",action="store_true");parser.add_argument("--case",action="append",dest="ids")
    parser.add_argument("--verify-inputs",action="store_true",help="只读重装全部冻结输入并核对绑定；不运行账户")
    parser.add_argument("--output",type=Path,default=ROOT/"data/quant-research/experiments/amihud-satellite/cases")
    args=parser.parse_args();protocol=read_protocol(args.protocol,execute=args.execute)
    if not args.execute:
        if args.verify_inputs:verify_inputs(protocol)
        print(json.dumps(dict(status="frozen-protocol-verified-no-execution",new_account_limit=41,executed_accounts=0,
            verified=["contract-digest","42-exact-cases-and-reuse",
                str(len(protocol["frozen_source_sha256"]))+"-source-bindings",
                str(len(protocol["verification_evidence_sha256"]))+"-verification-evidence-bindings"]+
                (["full-prepared-input-binding"] if args.verify_inputs else []),
            input_binding_verified=args.verify_inputs,computed_returns=False)));return
    selected=[row for row in protocol["cases"] if row["run_required"] and (not args.ids or row["id"] in args.ids)]
    if not selected or args.ids and set(args.ids)-{row["id"] for row in selected}:
        raise ValueError("unregistered or reused-reference case requested")
    selected=execution_order(selected)
    inputs=verify_inputs(protocol)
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
