"""用点时PB与完整财报可见日期重算初轮银行比较，输出仅留在忽略目录。"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
for path in [ROOT / "src", BASE, HERE]:
    sys.path.insert(0, str(path))

import run_study as base  # noqa: E402
from run_extended import ResearchMarket  # noqa: E402


def _replace_scenario(output, name, simulate):
    target = output / name
    temporary = output / (".building-" + name)
    if temporary.exists():
        shutil.rmtree(temporary)
    try:
        result = simulate(temporary)
        if target.exists():
            shutil.rmtree(target)
        temporary.replace(target)
        return result
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def run(output):
    output = Path(output).resolve()
    if not output.is_relative_to((ROOT / "data/quant-research/experiments").resolve()):
        raise ValueError("初轮修正仅写入忽略的研究实验目录")
    output.mkdir(parents=True, exist_ok=True)
    research = ResearchMarket(policy="deadline")
    market = research.base
    results = {}
    scenarios = base.scenario_matrix()
    status = {"experiment": "bank-initial-correction", "availability_policy": "deadline",
              "period": {"start": "2018-01-02", "end": "2026-10-23"},
              "expected_scenarios": len(scenarios)+2, "completed": [], "status": "running"}
    base.write_json(output / "status.json", status)
    for scenario in scenarios:
        name = scenario["id"]
        print("running", name, flush=True)
        results[name] = _replace_scenario(
            output, name, lambda target: base.simulate(market, scenario, target))
        status["completed"].append(name)
        base.write_json(output / "status.json", status)
        print(f"{name}: CAGR {results[name]['annualized_return']:.2%}, "
              f"DD {results[name]['maximum_drawdown']:.2%}", flush=True)
    for symbol, item in research.etfs.items():
        name = "etf_" + symbol
        benchmark = SimpleNamespace(symbol=symbol, bars=item["bars"], actions=item["actions"],
            metadata={"construction": "buy-and-hold", "initial_target": .98,
                      "transaction_costs": "commission3bp/slippage5bp/lagged_ADV1pct",
                      "source": "前轮银行ETF与红利低波ETF原始行情和份额变化，数据口径未改变"})
        print("running", name, flush=True)
        results[name] = _replace_scenario(output, name,
            lambda target: base.simulate_benchmark(benchmark, market.calendar, target))
        status["completed"].append(name)
        base.write_json(output / "status.json", status)
    base.write_json(output / "metrics.json", results)
    comparison = base.paired_inference(output, results)
    status["status"] = "complete"
    status["scenario_count"] = len(results)
    base.write_json(output / "status.json", status)
    old_path = BASE / "results/2026-11-12__frozen-v2__local-cn-v7/metrics.json"
    if old_path.exists():
        old = json.loads(old_path.read_text())
        # 原目录已修正后再运行，也保留最初公开数字作为更正基准。
        correction_path = old_path.parent / "correction.json"
        original = (json.loads(correction_path.read_text()).get("impact", {})
                    if correction_path.exists() else {})
        changes = {name: {
            "old_annualized_return": original.get(name, {}).get(
                "old_annualized_return", old[name]["annualized_return"]),
            "corrected_annualized_return": result["annualized_return"],
            "annualized_return_difference": result["annualized_return"]-original.get(name, {}).get(
                "old_annualized_return", old[name]["annualized_return"]),
            "old_maximum_drawdown": original.get(name, {}).get(
                "old_maximum_drawdown", old[name]["maximum_drawdown"]),
            "corrected_maximum_drawdown": result["maximum_drawdown"],
        } for name, result in results.items() if name in old}
        base.write_json(output / "correction-impact.json", {
            "reason": "供应商历史PB分母提前反映财报；改用已披露BPS和完整财报保守可见日，保留原50组投资规则",
            "source_kind": "local-reference", "source_entry": "studies/bank-quality-value/extended/repair_initial.py",
            "scenarios": changes})
    print("completed", output, flush=True)
    return results, comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/quant-research/experiments/bank-initial-correction")
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
