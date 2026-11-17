"""仅冻结有限资本实验的规则、源码及输入；不执行投资账户。"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"src"))
from quant_research.result_export import local_code_source


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


INPUTS=load("satellite_final_input_binding",HERE/"satellite_inputs.py")
CONTRACT_KEYS=("period","capital","h1_core_reference","stock_sleeve",
    "registered_scope_proposal","monthly_capital_rule_proposal","nav_definitions","acceptance_gates","smallcap_style_extension")
VERIFICATION_FILES=("satellite-default-equivalence.json","satellite-core-reference-equivalence.json","satellite-implementation-validation.json")


def registry(plan):
    cases=[]
    scope=plan["registered_scope_proposal"]
    stock_cash=plan["capital"]["standalone_stock_initial_cash_cny"]
    joint_cash=plan["capital"]["joint_initial_cash_cny"]
    reference=scope["standalone_existing_reference"]
    if reference["initial_cash_cny"]!=stock_cash:
        raise ValueError("reused stock reference capital differs from frozen contract")
    for phase in scope["phases"]:
        for cost in scope["stock_slippage_bps"]:
            identity=f"standalone-low-touch__phase-{phase:02d}__slip-{cost}bp__capital-{stock_cash}"
            case=dict(id=identity,group="standalone-stock",mode="low_touch",phase=phase,
                stock_slippage_bps=cost,initial_cash=stock_cash,period=dict(plan["period"]),run_required=True)
            if phase==reference["phase"] and cost==reference["slippage_bps"]:
                case.update(run_required=False,existing_reference=reference["source"])
            cases.append(case)
            cases.append(dict(id=f"joint-low-touch-20-core-80__phase-{phase:02d}__slip-{cost}bp__capital-{joint_cash}",
                group="joint-original-period",mode="low_touch",phase=phase,stock_slippage_bps=cost,
                initial_cash=joint_cash,period=dict(plan["period"]),run_required=True))
    for mode,control in zip(("market","core"),scope["joint_tradable_controls"]):
        cases.append(dict(id=control["id"],group="joint-controls",mode=mode,initial_cash=joint_cash,
            period=dict(plan["period"]),run_required=True))
    extension=plan["smallcap_style_extension"]
    for spec in extension["cases"]:
        case=dict(spec,id=spec["id"],group="common-listed-period",initial_cash=extension["fresh_capital_each_account_cny"],
            period=dict(start=extension["fixed_common_start"],end=extension["common_end"]),run_required=True)
        if case["mode"]=="low_touch":
            priming=extension["stock_signal_priming"]
            case.update(signal_origin=priming["origin"],signal_nominal_capital=priming["nominal_planning_capital_cny"])
        cases.append(case)
    if len(cases)!=42 or len({row["id"] for row in cases})!=42 or sum(row["run_required"] for row in cases)!=41:
        raise ValueError("fixed capital registry must contain 41 new and one existing reference")
    return cases


def code_files():
    relative=["studies/personal-active-quant/account.py","studies/personal-active-quant/h1_validate.py",
        "studies/personal-active-quant/h1_market.py","studies/personal-active-quant/h1_tushare.py",
        "src/quant_research/backtest.py","src/quant_research/share_credits.py",
        "strategies/joinquant/amihud-liquidity-premium/variants/low_touch.py",
        "studies/factor-research/audit_amihud_actions.py","studies/factor-research/project_amihud_execution_actions.py",
        "studies/factor-research/run_strategy_accounts.py"]
    relative += ["studies/amihud-liquidity-premium/"+name for name in (
        "research.py","local_backtest.py","strict_replay.py","run_strict_cases.py","run_matrix.py",
        "project_compensation.py","old_history_scope.py","satellite_book.py","satellite_controller.py",
        "satellite_validate.py","satellite_inputs.py","collect_smallcap_etf_inputs.py","freeze_satellite_protocol.py")]
    relative.append("studies/amihud-liquidity-premium/run_satellite_matrix.py")
    return [ROOT/path for path in relative]


def freeze(plan_path,output,*,store=None,benchmark=None):
    plan_path,output=Path(plan_path),Path(output)
    plan=json.loads(plan_path.read_text())
    if plan.get("new_account_runs_started")!=0 or plan.get("execution_authorized_by_this_file") is not False:
        raise ValueError("pre-execution source review requires zero new investment accounts")
    files=code_files(); hashes={path.relative_to(ROOT).as_posix():hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    proofs={}
    for name in VERIFICATION_FILES:
        path=HERE/name
        if not path.is_file():raise ValueError("implementation/calibration proof is missing: "+name)
        value=json.loads(path.read_text())
        if value.get("status")!="passed":raise ValueError("implementation/calibration proof is incomplete: "+name)
        for relative,expected in value.get("execution_source_window_sha256",{}).items():
            if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=expected:
                raise ValueError("calibrated source changed after verification: "+relative)
        proofs[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    validation=json.loads((HERE/"satellite-implementation-validation.json").read_text())
    if validation.get("full_intent_production_gate")!="passed":
        raise ValueError("partial ownership audit cannot authorize a capital experiment")
    data=INPUTS.prepare(store,benchmark,include_smallcap=True).binding
    contract={key:plan[key] for key in CONTRACT_KEYS}
    protocol=dict(schema_version=1,study_id=plan["study_id"],status="frozen-awaiting-source-review",
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),execution_authorized=False,
        new_investment_accounts_run=0,new_combination_returns_read=False,
        cases=registry(plan),new_account_limit=41,all_entries=42,
        investment_contract=contract,contract_sha256=INPUTS.canonical_digest(contract),
        frozen_source_sha256=hashes,frozen_inputs=data,verification_evidence_sha256=proofs,
        code_entries=dict(standalone="run_strict_cases.run_case",joint="satellite_controller.run_joint_account",
            prepare="satellite_inputs.prepare",physical_audit="h1_validate.validate_account",
            capital_audit="satellite_validate.validate_satellite"),
        source=local_code_source(files,repo_root=ROOT))
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(dict(status=protocol["status"],new_account_limit=41,executed_accounts=0)))
    return protocol


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,default=HERE/"satellite-capital-plan.json")
    parser.add_argument("--output",type=Path,default=HERE/"satellite-capital-protocol.json")
    parser.add_argument("--store",type=Path);parser.add_argument("--benchmark",type=Path)
    args=parser.parse_args();freeze(args.plan,args.output,store=args.store,benchmark=args.benchmark)
