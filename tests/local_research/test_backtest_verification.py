from pathlib import Path
import json
import shutil

from quant_research.backtest_verification import verify_daily_backtester
from quant_research.result_export import local_code_source, public_metadata


ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = (
    ROOT
    / "studies"
    / "joinquant-small-cap-golden-comparison"
    / "results"
    / "2026-07-29__monthly-small-cap__local-preflight-v12"
)


def test_iteration_five_local_preflight_machine_verification_passes():
    report = verify_daily_backtester(ROOT, RESULT_DIR)

    assert report["local_preflight_status"] == "passed"
    assert report["iteration_status"] == "in_progress"
    assert all(report["checks"].values())
    assert report["checks"]["stock_and_etf_costs_are_independently_configurable"] is True


def test_local_code_verification_needs_no_per_run_sources_or_private_root(tmp_path):
    result = tmp_path / "result"
    shutil.copytree(RESULT_DIR, result, ignore=shutil.ignore_patterns(
        "source.py", "engine.py", "joinquant_strategy.py"))
    path = result / "manifest.json"
    manifest = public_metadata(json.loads(path.read_text()), repo_root=ROOT)
    for field in ("source_sha256", "engine_sha256", "joinquant_strategy_sha256"):
        manifest.pop(field, None)
    manifest["source"] = local_code_source([
        "studies/joinquant-small-cap-golden-comparison/run_local.py",
        "studies/joinquant-small-cap-golden-comparison/joinquant_strategy.py",
        "src/quant_research/backtest.py"], repo_root=ROOT)
    path.write_text(json.dumps(manifest))

    report = verify_daily_backtester(ROOT, result)
    assert report["local_preflight_status"] == "passed"
    assert report["checks"]["code_reference_valid"]
    assert str(ROOT) not in json.dumps(report)

    manifest["source"]["files"].append("src/quant_research/missing-engine.py")
    path.write_text(json.dumps(manifest))
    assert verify_daily_backtester(ROOT, result)["local_preflight_status"] == "failed"
