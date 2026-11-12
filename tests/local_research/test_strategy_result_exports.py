"""Local result publishing must not create another source archive per rerun."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]


def load_exporter(family):
    path = ROOT / "strategies" / "joinquant" / family / "local_backtest.py"
    name = "result_export_test_" + family.replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("family", [
    "ktv-macd-resonance", "oneil-canslim-a-share", "oneil-canslim-factor-a-share",
])
def test_strategy_export_updates_metrics_without_code_or_private_cache(tmp_path, monkeypatch, family):
    module = load_exporter(family)
    frame = pd.DataFrame({"total_value": [1000.0, 1100.0]},
                         index=pd.to_datetime(["2019-01-02", "2019-01-03"]))
    fingerprint = {"provider": "public-qlib", "row_count": 2,
                   "source_files": [{"path": "/Users/example-private/cache/source"}]}
    result = SimpleNamespace(
        config=module.BacktestConfig(), equity=frame, trades=frame, yearly=frame,
        round_trips=frame, anomalies=pd.DataFrame(), scans=frame, selections=frame,
        metrics={"total_return": .10}, excluded_symbols=[],
        data_fingerprint=fingerprint, qlib_fingerprint=fingerprint,
        financial_fingerprint=fingerprint,
    )
    report_name = "build_report" if family == "ktv-macd-resonance" else "render_report"
    monkeypatch.setattr(module, report_name, lambda *args, **kwargs: "Research result\n")
    target = tmp_path / family
    module.archive_result(result, "fixed-experiment", archived_at="2026-11-13", output=target)
    result.metrics["total_return"] = .12
    module.archive_result(result, "fixed-experiment", archived_at="2026-11-13", output=target)
    metadata = json.loads((target / "manifest.json").read_text())
    assert metadata["metrics"]["total_return"] == .12
    assert metadata["source"]["kind"] == "local-reference"
    assert all((ROOT / path).is_file() for path in metadata["source"]["files"])
    assert not {"source.py", "engine.py", "common_engine.py"} & {
        path.name for path in target.iterdir()}
    assert "example-private" not in json.dumps(metadata)
    assert pd.read_csv(target / "raw" / "equity.csv").total_value.tolist() == [1000, 1100]


def test_lazy_suite_exports_same_experiment_twice(tmp_path, monkeypatch):
    module = load_exporter("lazy-etf-regime-switch")
    frame = pd.DataFrame({"value": [1.0]})
    result = SimpleNamespace(equity=frame, trades=frame, positions=frame,
                             decisions=frame, metrics={"total_return": .10})
    data_manifest = tmp_path / "private-input.json"
    data_manifest.write_text("{}")
    bundle = {name: frame for name in (
        "model_metrics", "period_metrics", "replacement_metrics", "cost_metrics",
        "parameter_grid", "gem_index")}
    bundle.update(results={"m4": result}, dates=pd.to_datetime(["2020-01-02", "2020-01-03"]),
                  store=SimpleNamespace(manifest_path=lambda _: data_manifest))
    monkeypatch.setattr(module, "build_report", lambda *args: "Research result\n")
    target = tmp_path / "lazy-result"
    for _ in range(2):
        module.archive_results(bundle, "fixed-experiment", output=target)
    metadata = json.loads((target / "manifest.json").read_text())
    assert metadata["source"]["kind"] == "local-reference"
    assert metadata["reference"]["post"].startswith("https://")
    assert not (target / "engine.py").exists()
    assert str(tmp_path) not in json.dumps(metadata)


def test_etf_core_result_export_preserves_metrics_and_sanitizes_audit(tmp_path, monkeypatch):
    module = load_exporter("etf-core-rotation")
    frame = pd.DataFrame({"value": [1.0]})
    baseline = SimpleNamespace(**{key: frame for key in (
        "equity", "trades", "positions", "decisions", "contributions")},
        metrics={"total_return": .10})
    bundle = {key: frame for key in (
        "yearly", "rolling_three_year", "regimes", "ablation", "parameter_grid",
        "parameter_stability", "cost_stress", "capacity_as_coded", "capacity_stress",
        "contributions", "exclusion_stress", "walk_forward", "walk_forward_equity", "pbo_splits")}
    bundle.update(baseline=baseline, audit={"provider": "public", "path": "/Users/example-private/cache"},
                  pbo_summary={}, dsr={}, walk_forward_summary={}, overall_grid={}, concentration={},
                  experiment_counts={}, start="2020-01-02", end="2020-01-03",
                  data=SimpleNamespace(manifest_hashes={}))
    monkeypatch.setattr(module, "create_charts", lambda *args: None)
    monkeypatch.setattr(module, "build_report", lambda *args: "Research result\n")
    target = tmp_path / "etf-result"
    for _ in range(2):
        module.write_results(bundle, target, "fixed-experiment")
    metadata = json.loads((target / "manifest.json").read_text())
    assert metadata["metrics"]["total_return"] == .10
    assert metadata["source"]["kind"] == "local-reference"
    assert not (target / "source.py").exists()
    assert "example-private" not in (target / "audit.json").read_text()


def test_profitable_small_cap_accepts_explicit_result_directory(tmp_path, monkeypatch):
    module = load_exporter("profitable-small-cap-a-share")
    target = tmp_path / "result"
    monkeypatch.setattr(sys, "argv", ["local_backtest.py", "--output", str(target)])
    assert module.parse_args().output == target
