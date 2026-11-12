"""导入唯一一次聚宽运行结果并更新平台黄金对照结果。"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quant_research.data.store import sha256_file  # noqa: E402
from quant_research.result_export import prepare_result_directory, local_code_source, write_result_manifest  # noqa: E402
from quant_research.golden_comparison import (  # noqa: E402
    compare_small_cap_results,
    load_joinquant_stats,
    parse_joinquant_small_cap_log,
)


STUDY_DIR = ROOT / "studies" / "joinquant-small-cap-golden-comparison"


def build_report(comparison: dict) -> str:
    local = comparison["local_metrics"]
    jq = comparison["joinquant_metrics"]
    overlap = comparison["mean_overlap"]
    return f"""# 全市场小市值聚宽黄金对照

## 事实

- 状态：{comparison['status']}；逐项检查：{comparison['checks']}。
- 聚宽运行：{comparison['provenance']['backtest_url']}；初始资金
  {comparison['provenance']['joinquant_initial_cash']:,.0f} 元；平台实际源码与准备源码一致：
  {comparison['checks']['platform_source_matches_prepared_strategy']}。
- 聚宽候选日志 {comparison['joinquant_candidate_dates']}/
  {comparison['expected_rebalance_dates']} 个调仓日；持仓日志
  {comparison['joinquant_holding_dates']}/{comparison['expected_rebalance_dates']} 个调仓日。
- 目标候选平均重合率 {overlap.get('selected_candidates', 0):.2%}；实际持仓平均重合率
  {overlap.get('holdings', 0):.2%}；下单证券平均重合率
  {overlap.get('ordered_symbols', 0):.2%}。
- 本地年化 {local['annualized_return']:.2%}，聚宽年化 {jq['annualized_return']:.2%}，
  差 {comparison['differences']['annualized_return']:+.2%}。
- 本地最大回撤 {local['maximum_drawdown']:.2%}，聚宽最大回撤
  {jq['maximum_drawdown']:.2%}，差 {comparison['differences']['maximum_drawdown']:+.2%}。

## 判定

完成要求是候选和持仓重合率均至少 80%，年化及最大回撤绝对差均不超过 3 个百分点，
且 54 个调仓日的结构化日志完整。任何一项失败都保留本归档并继续定位，不能以聚合收益相近替代。
"""


def run(args) -> Path:
    local_dir = Path(args.local_result_dir).resolve()
    local_manifest = json.loads(
        (local_dir / "manifest.json").read_text(encoding="utf-8")
    )
    log_text = Path(args.log_file).read_text(encoding="utf-8", errors="replace")
    parsed = parse_joinquant_small_cap_log(log_text)
    jq_metrics = load_joinquant_stats(args.stats_json)
    comparison, overlaps = compare_small_cap_results(local_dir, parsed, jq_metrics)
    platform_source = Path(args.platform_source_file).resolve()
    prepared_source = Path(args.prepared_source_file).resolve()
    provenance_checks = {
        "initial_cash_matches_platform": float(local_manifest["initial_cash"])
        == float(args.joinquant_initial_cash),
        "platform_source_matches_prepared_strategy": sha256_file(platform_source)
        == sha256_file(prepared_source),
    }
    comparison["checks"].update(provenance_checks)
    comparison["status"] = (
        "passed" if all(comparison["checks"].values()) else "failed"
    )
    comparison["provenance"] = {
        "backtest_url": args.backtest_url,
        "joinquant_initial_cash": args.joinquant_initial_cash,
        "local_initial_cash": local_manifest["initial_cash"],
    }
    result_dir = prepare_result_directory(
        getattr(args, "output", None), experiment=f"{STUDY_DIR.name}__{args.run_id}", repo_root=ROOT)
    raw_dir = result_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if Path(args.log_file).resolve() != (raw_dir / "joinquant.log").resolve():
        shutil.copy2(args.log_file, raw_dir / "joinquant.log")
    if Path(args.stats_json).resolve() != (raw_dir / "joinquant-stats.json").resolve():
        shutil.copy2(args.stats_json, raw_dir / "joinquant-stats.json")
    parsed["candidates"].to_csv(raw_dir / "joinquant-candidates.csv", index=False)
    parsed["orders"].to_csv(raw_dir / "joinquant-orders.csv", index=False)
    parsed["holdings"].to_csv(raw_dir / "joinquant-holdings.csv", index=False)
    overlaps.to_csv(raw_dir / "overlap-by-rebalance.csv", index=False)
    (result_dir / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    source = result_dir / "source.py"
    if platform_source != source.resolve():
        shutil.copy2(platform_source, source)
    raw_hashes = {
        path.name: sha256_file(path) for path in sorted(raw_dir.iterdir()) if path.is_file()
    }
    manifest = {
        "schema_version": 2,
        "source": {"kind": "platform-snapshot", "file": "source.py", "sha256": sha256_file(source)},
        "importer": local_code_source([Path(__file__)], repo_root=ROOT),
        "status": comparison["status"],
        "platform": "joinquant-vs-local",
        "study": "joinquant-small-cap-golden-comparison",
        "run_id": args.run_id,
        "period": {"start": "2019-01-02", "end": "2023-06-30"},
        "joinquant": {
            "backtest_url": args.backtest_url,
            "initial_cash": args.joinquant_initial_cash,
            "platform_source_sha256": sha256_file(platform_source),
            "prepared_source_sha256": sha256_file(prepared_source),
        },
        "local_result": str(local_dir.relative_to(ROOT)).replace("\\", "/"),
        "local_manifest_sha256": sha256_file(local_dir / "manifest.json"),
        "source_sha256": sha256_file(source),
        "comparison_sha256": sha256_file(result_dir / "comparison.json"),
        "raw_sha256": raw_hashes,
        "checks": comparison["checks"],
    }
    write_result_manifest(result_dir, manifest, repo_root=ROOT)
    (result_dir / "report.md").write_text(build_report(comparison), encoding="utf-8")
    if comparison["status"] != "passed":
        raise RuntimeError(f"golden comparison failed; evidence preserved at {result_dir}")
    print(result_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="导入聚宽小市值黄金运行")
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--stats-json", type=Path, required=True)
    parser.add_argument("--platform-source-file", type=Path, required=True)
    parser.add_argument(
        "--prepared-source-file",
        type=Path,
        default=STUDY_DIR / "joinquant_strategy.py",
    )
    parser.add_argument("--backtest-url", required=True)
    parser.add_argument("--output", type=Path, default=None, help="显式发布目录；默认写入忽略的数据目录")
    parser.add_argument("--joinquant-initial-cash", type=float, required=True)
    parser.add_argument(
        "--local-result-dir",
        type=Path,
        default=STUDY_DIR / "results" / "2026-07-29__monthly-small-cap__local-preflight-v12",
    )
    parser.add_argument(
        "--run-id",
        default="monthly-small-cap-platform",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
