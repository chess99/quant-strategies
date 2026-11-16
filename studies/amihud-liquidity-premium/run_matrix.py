"""执行预注册原策略压力/容量或17个独立控制账户；只读本地输入，不访问网络。"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import importlib.util
import json
import multiprocessing
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


RUNNER = _load("amihud_matrix_cases", HERE / "run_strict_cases.py")
CONTROLS = _load("amihud_matrix_controls", HERE / "strict_controls.py")
PROJECTION = _load("amihud_matrix_action_projection", ROOT / "studies/factor-research/project_amihud_execution_actions.py")
OLD_SCOPE = _load("amihud_matrix_old_history_scope", HERE / "old_history_scope.py")
COMPENSATION = _load("amihud_matrix_compensation", HERE / "project_compensation.py")
DEFAULT_OUTPUT = ROOT / "data/quant-research/experiments/amihud-strict-cases/registered-matrix"
_INPUTS = None
_EXTRA_REVIEW_PATHS = ()
_OLD_SCOPE_REVIEW_PATH = None
_COMPENSATION_REVIEW_PATH = None


def wrapper_source_hashes():
    return {path.relative_to(ROOT).as_posix(): RUNNER.sha256_file(path) for path in
        (Path(__file__), HERE / "strict_controls.py", HERE / "old_history_scope.py",
         HERE / "project_compensation.py",
         ROOT / "studies/factor-research/project_amihud_execution_actions.py")}


def registered_specs(group):
    filename = "strict-controls-protocol.json" if group == "controls" else "strict-matrix-protocol.json"
    protocol = json.loads((HERE / filename).read_text())
    for relative, expected in protocol["frozen_source_sha256"].items():
        if RUNNER.sha256_file(ROOT / relative) != expected:
            raise ValueError("frozen source changed: " + relative)
    cases = protocol["cases"]
    if len(cases) != protocol["maximum_cases"] or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("protocol case count or uniqueness is invalid")
    return protocol, cases


def _initialize(store, ts_cache, action_audit, bars_cache, extra_action_reviews=(), old_history_scope_review=None,
                compensation_review=None, accounting_scenario="floor-reserve20"):
    global _INPUTS, _EXTRA_REVIEW_PATHS, _OLD_SCOPE_REVIEW_PATH, _COMPENSATION_REVIEW_PATH
    RUNNER.LEGACY.forbid_network()
    _INPUTS = RUNNER.prepare_inputs(RUNNER.ResearchDataStore(store), Path(ts_cache), Path(action_audit),
        bars_cache=Path(bars_cache) if bars_cache else None)
    review_path = PROJECTION.DEFAULT_REVIEW
    PROJECTION.project(_INPUTS, json.loads(review_path.read_text()), RUNNER.ACTION_AUDIT.DEFAULT_WORK / "originals", review_path)
    _EXTRA_REVIEW_PATHS = tuple(Path(path).resolve() for path in extra_action_reviews)
    reviews = [dict(source=review_path.relative_to(ROOT).as_posix(), sha256=RUNNER.sha256_file(review_path))]
    all_keys = set(_INPUTS.metadata["additional_canonical_keys"])
    for path in _EXTRA_REVIEW_PATHS:
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError("additional reviewed action source must be inside the repository")
        review = json.loads(path.read_text())
        for entry in review["entries"]:
            documents = [entry.get("document", {}), *entry.get("supplementary_documents", [])]
            if (entry.get("terms", {}).get("stock_bonus_rate", 0.) > 0.
                    and entry["terms"].get("bonus_tax_basis_source_ref") not in {doc.get("url") for doc in documents}):
                raise ValueError("stock-bonus tax basis must cite a verified included original")
            for document in entry.get("supplementary_documents", []):
                # 面值等辅助原件同样检查官方域名、事前日期、PDF及指纹。
                PROJECTION.validate(dict(changes_strategy_rules=False,
                    entries=[dict(entry, document=document)]), RUNNER.ACTION_AUDIT.DEFAULT_WORK / "originals")
        PROJECTION.project(_INPUTS, review, RUNNER.ACTION_AUDIT.DEFAULT_WORK / "originals", path)
        all_keys.update(_INPUTS.metadata["additional_canonical_keys"])
        reviews.append(dict(source=path.relative_to(ROOT).as_posix(), sha256=RUNNER.sha256_file(path)))
    _INPUTS.metadata.update(additional_canonical_keys=sorted(all_keys), canonical_projected_keys=58 + len(all_keys),
        additional_execution_action_reviews=reviews)
    _OLD_SCOPE_REVIEW_PATH = Path(old_history_scope_review).resolve() if old_history_scope_review else None
    if _OLD_SCOPE_REVIEW_PATH is not None:
        if not _OLD_SCOPE_REVIEW_PATH.is_relative_to(ROOT):
            raise ValueError("old-rights scope review must be inside the repository")
        OLD_SCOPE.apply(_INPUTS, json.loads(_OLD_SCOPE_REVIEW_PATH.read_text()), Path(ts_cache),
            RUNNER.ACTION_AUDIT.DEFAULT_WORK / "originals", initial_state=OLD_SCOPE.ALL_CASH_SCOPE)
        _INPUTS.metadata["old_entitlement_scope"]["review_sha256"] = RUNNER.sha256_file(_OLD_SCOPE_REVIEW_PATH)
    _COMPENSATION_REVIEW_PATH = Path(compensation_review).resolve() if compensation_review else None
    if _COMPENSATION_REVIEW_PATH is not None:
        if not _COMPENSATION_REVIEW_PATH.is_relative_to(ROOT):
            raise ValueError("compensation source review must be inside the repository")
        COMPENSATION.project(_INPUTS, _COMPENSATION_REVIEW_PATH, Path(ts_cache),
            RUNNER.ACTION_AUDIT.DEFAULT_WORK / "originals", accounting_scenario)
    _INPUTS.metadata["cash_dividend_tax_assumption"] = .20
    _INPUTS.metadata["tax_model"] = "fixed reserve; not holding-period FIFO or actual broker debit timing"
    _INPUTS.metadata["execution_wrapper_source_sha256"] = wrapper_source_hashes()


def _execute(spec, group, output, accounting_scenario="floor-reserve20"):
    folder = Path(output) / spec["id"]
    if _COMPENSATION_REVIEW_PATH is not None and accounting_scenario != "floor-reserve20":
        folder = folder / "accounting-scenarios" / accounting_scenario
    if group == "controls":
        identity = dict(layer=spec["layer"], seed=spec["seed"], protocol="strict-controls-protocol.json")
        factory = lambda market, **kwargs: CONTROLS.ControlPolicy(market, layer=spec["layer"],
                                                                 seed=spec["seed"], **kwargs)
        options = dict(variant="baseline", phase=0, cash_dividend_tax=.20, policy_factory=factory,
            policy_identity=identity, extra_source_paths=[HERE / "strict_controls.py", HERE / "strict-controls-protocol.json"])
    else:
        options = {key: spec[key] for key in ("variant", "phase", "cash_dividend_tax", "initial_cash",
            "slippage_bps", "max_adv", "execution_delay_sessions")}
        options["extra_source_paths"] = [HERE / "strict-matrix-protocol.json"]
    options["extra_source_paths"] += [Path(__file__), ROOT / "studies/factor-research/project_amihud_execution_actions.py",
                                     *_EXTRA_REVIEW_PATHS]
    if _OLD_SCOPE_REVIEW_PATH is not None:
        options["extra_source_paths"] += [HERE / "old_history_scope.py", _OLD_SCOPE_REVIEW_PATH]
    if _COMPENSATION_REVIEW_PATH is not None:
        options["extra_source_paths"] += [HERE / "project_compensation.py", _COMPENSATION_REVIEW_PATH]
    status = RUNNER.run_case(_INPUTS, output=folder, **options)
    result = dict(case=spec, **{key: status[key] for key in ("status", "reason", "blocking_event_keys",
        "native_input_failure", "metrics") if key in status})
    gc.collect()
    return result


def require_stage_gate(group, stage, all_cases, output):
    if group == "controls":
        return
    if stage is None:
        raise ValueError("stress runs require an explicit registered stage")
    required = {"execution-sensitivity": {"main-cost-phases"},
                "capacity": {"main-cost-phases", "execution-sensitivity"}}.get(stage, set())
    for case in all_cases:
        if case["stage"] not in required:
            continue
        path = Path(output) / case["id"] / "manifest.json"
        if not path.exists() or json.loads(path.read_text()).get("status") != "passed-private-account":
            raise ValueError("stage gate requires passed input/ledger: " + case["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("controls", "stress"), required=True)
    parser.add_argument("--stage", choices=("main-cost-phases", "execution-sensitivity", "capacity"))
    parser.add_argument("--case", action="append", dest="case_ids")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--ts-cache", type=Path, default=RUNNER.ACTION_AUDIT.DEFAULT_CACHE)
    parser.add_argument("--action-audit", type=Path, default=ROOT / "studies/factor-research/inputs/amihud-action-audit.json")
    parser.add_argument("--bars-cache", type=Path)
    parser.add_argument("--extra-action-review", type=Path, action="append", default=[])
    parser.add_argument("--old-history-scope-review", type=Path)
    parser.add_argument("--compensation-review", type=Path)
    parser.add_argument("--accounting-scenario", choices=tuple(COMPENSATION.SCENARIOS), default="floor-reserve20")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    protocol, all_cases = registered_specs(args.group)
    cases = [case for case in all_cases if (not args.stage or case.get("stage") == args.stage)
        and (not args.case_ids or case["id"] in args.case_ids)]
    if args.group == "stress":
        cases = [case for case in cases if case["stage"] != "existing-zero-tax-reference"]
    if not cases or args.case_ids and set(args.case_ids).difference(case["id"] for case in cases):
        raise ValueError("requested case is not registered in selected group/stage")
    if args.compensation_review:
        affected = set(json.loads(args.compensation_review.read_text())["affected_registered_case_ids"])
        if args.group != "stress" or any(case["id"] not in affected for case in cases):
            raise ValueError("compensation accounting sensitivity is limited to the three predeclared entitled cases")
    elif args.accounting_scenario != "floor-reserve20":
        raise ValueError("accounting sensitivity requires its exact compensation source")
    output = args.output / args.group
    output.mkdir(parents=True, exist_ok=True)
    require_stage_gate(args.group, args.stage, all_cases, output)
    progress = dict(study_id=protocol["study_id"], protocol_sha256=RUNNER.sha256_file(HERE /
        ("strict-controls-protocol.json" if args.group == "controls" else "strict-matrix-protocol.json")),
        selected_case_ids=[case["id"] for case in cases], maximum_cases=protocol["maximum_cases"],
        status="running", results=[], capital_approved=False)
    progress_file = output / ("run-progress.json" if not args.compensation_review else
                               "accounting-progress-" + args.accounting_scenario + ".json")
    progress["accounting_scenario"] = args.accounting_scenario if args.compensation_review else None
    RUNNER._json(progress_file, progress)
    kwargs = dict(store=args.store, ts_cache=args.ts_cache, action_audit=args.action_audit, bars_cache=args.bars_cache,
                  extra_action_reviews=args.extra_action_review, old_history_scope_review=args.old_history_scope_review,
                  compensation_review=args.compensation_review, accounting_scenario=args.accounting_scenario)
    if args.workers == 1:
        _initialize(**kwargs)
        pending = ((_execute(case, args.group, output, args.accounting_scenario)) for case in cases)
        for result in pending:
            progress["results"].append(result)
            RUNNER._json(progress_file, progress)
            print(json.dumps(result, ensure_ascii=False, default=str), flush=True)
    else:
        # 每个spawn worker独立载入，只传小spec；不pickle Market/import对象，不在PyArrow初始化后fork。
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize, initargs=tuple(kwargs.values())) as executor:
            futures = [executor.submit(_execute, case, args.group, output, args.accounting_scenario) for case in cases]
            for future in as_completed(futures):
                result = future.result()
                progress["results"].append(result)
                RUNNER._json(progress_file, progress)
                print(json.dumps(result, ensure_ascii=False, default=str), flush=True)
    progress["status"] = "completed-selected-cases"
    RUNNER._json(progress_file, progress)


if __name__ == "__main__":
    main()
