"""可选混合接口的两原账户None回归；不运行追加资本投资规格。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import multiprocessing
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


MATRIX = load("satellite_none_matrix", HERE / "run_matrix.py")
COMPARE = load("satellite_none_comparator", HERE / "verify_default_regression.py")
CORE = (ROOT / "studies/personal-active-quant/account.py", ROOT / "studies/personal-active-quant/h1_validate.py")


def fingerprints():
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (*CORE, Path(__file__))}


def worker(variant, output):
    # 原58+6键输入，与原归档逐表比较；不把后来补充行动或资金覆盖混进黄金样本。
    MATRIX._initialize(None, MATRIX.RUNNER.ACTION_AUDIT.DEFAULT_CACHE,
        ROOT / "studies/factor-research/inputs/amihud-action-audit.json", None)
    if MATRIX._INPUTS.metadata["canonical_projected_keys"] != 64 or getattr(MATRIX._INPUTS, "share_credit_events", None) is not None:
        raise ValueError("None regression requires the original 64-key input recipe")
    status = MATRIX.RUNNER.run_case(MATRIX._INPUTS, variant, Path(output) / variant,
        cash_dividend_tax=.20, extra_source_paths=[Path(__file__)])
    return dict(variant=variant, status=status["status"], keys=status.get("blocking_event_keys", []))


def run(output, proof):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    expected = fingerprints()
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as executor:
        futures = [executor.submit(worker, variant, output) for variant in ("baseline", "low_touch")]
        for future in futures:
            result = future.result(); print(json.dumps(result), flush=True)
            if result["status"] != "passed-private-account":
                raise ValueError("original None account did not pass full input/ledger validation")
    if fingerprints() != expected:
        raise ValueError("executed source window changed during None regression")
    cases = {}
    for variant in ("baseline", "low_touch"):
        folder = output / variant
        prior = HERE / "results/2026-11-16__strict-phase0-account" / (variant.replace("_", "-") + "__cash-tax-20")
        comparison = COMPARE.compare(prior, folder)
        manifest = json.loads((folder / "manifest.json").read_text())
        for path in CORE:
            relative = path.relative_to(ROOT).as_posix()
            if manifest["execution_source_sha256"][relative] != expected[relative]:
                raise ValueError("captured actual source differs from the execution window")
        comparison["source_hash_method"] = "captured initialization hashes; identical source-byte window before/after execution"
        comparison["independent_full_ledger_passed"] = json.loads((folder / "validation.json").read_text())["all_passed"]
        cases[variant] = comparison
    from quant_research.result_export import local_code_source
    result = dict(study_id="amihud-satellite-default-none-equivalence", status="passed",
        instrument_overrides=None, event_observer=None, investment_accounts_added=0,
        legacy_input_recipe="58 reviewed keys plus original 6 exact official projections; no later additions, old-scope removal or compensation events",
        compared_csv_tables=sum(row["compared_tables"] for row in cases.values()), cases=cases,
        execution_source_window_sha256=expected,
        source=local_code_source([Path(__file__), HERE / "verify_default_regression.py", *CORE], repo_root=ROOT))
    proof = Path(proof); proof.parent.mkdir(parents=True, exist_ok=True)
    proof.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(status="passed", tables=result["compared_csv_tables"], source_window_unchanged=True)), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/quant-research/experiments/amihud-strict-cases/satellite-default-none-regression")
    parser.add_argument("--proof", type=Path, default=HERE / "satellite-default-equivalence.json")
    args = parser.parse_args()
    run(args.output, args.proof)
