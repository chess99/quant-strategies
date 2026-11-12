import ast
import importlib.util
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]
SOURCES = [
    ROOT
    / "studies"
    / "joinquant-small-cap-golden-comparison"
    / "joinquant_strategy.py",
    ROOT
    / "studies"
    / "joinquant-value-quality-golden-comparison"
    / "joinquant_strategy.py",
]
LOCAL_SOURCES = [path.with_name("run_local.py") for path in SOURCES]
SMALL_CAP_SPEC = importlib.util.spec_from_file_location(
    "joinquant_small_cap_run_local", LOCAL_SOURCES[0]
)
SMALL_CAP_MODULE = importlib.util.module_from_spec(SMALL_CAP_SPEC)
SMALL_CAP_SPEC.loader.exec_module(SMALL_CAP_MODULE)
VALUE_QUALITY_SPEC = importlib.util.spec_from_file_location(
    "joinquant_value_quality_run_local", LOCAL_SOURCES[1]
)
VALUE_QUALITY_MODULE = importlib.util.module_from_spec(VALUE_QUALITY_SPEC)
VALUE_QUALITY_SPEC.loader.exec_module(VALUE_QUALITY_MODULE)


def _calls(tree, function_name):
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == function_name
    ]


@pytest.mark.parametrize("source_path", SOURCES, ids=lambda path: path.parent.name)
def test_joinquant_golden_source_is_self_contained_and_point_in_time(source_path):
    text = source_path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(source_path))

    assert "from __future__ import annotations" not in text
    assert "from quant_research" not in text
    assert 'set_option("avoid_future_data", True)' in text
    assert 'set_option("use_real_price", True)' in text
    assert "run_monthly(" in text
    assert "context.previous_date" in text
    assert "current[code]" in text
    assert "current.get(" not in text
    for marker in ("QR_CANDIDATES|", "QR_ORDERS|", "QR_HOLDINGS|"):
        assert marker in text
    assert "QR_ORDER|" not in text

    for function_name in ("get_all_securities", "get_fundamentals"):
        calls = _calls(tree, function_name)
        assert calls
        assert all(any(keyword.arg == "date" for keyword in call.keywords) for call in calls)

    forbidden_direct_builtins = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"sum", "all", "any"}
    }
    assert not forbidden_direct_builtins
    for builtin_name in ("sum", "all", "any"):
        assert f"builtins.{builtin_name}(" in text


def test_value_quality_source_batches_expensive_platform_queries():
    source_path = SOURCES[1]
    text = source_path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(source_path))

    industry_calls = _calls(tree, "get_industry")
    assert industry_calls
    assert all(any(keyword.arg == "date" for keyword in call.keywords) for call in industry_calls)
    assert text.count("for batch in _chunks(codes, 300)") == 2


@pytest.mark.parametrize("source_path", SOURCES, ids=lambda path: path.parent.name)
def test_joinquant_golden_orders_set_star_market_protection_prices(source_path):
    text = source_path.read_text(encoding="utf-8")

    assert "MarketOrderStyle(current[code].low_limit)" in text
    assert "MarketOrderStyle(current[code].high_limit)" in text


@pytest.mark.parametrize("source_path", LOCAL_SOURCES, ids=lambda path: path.parent.name)
def test_local_golden_source_uses_point_in_time_names(source_path):
    text = source_path.read_text(encoding="utf-8")

    assert "build_event_cross_sections" in text
    assert '"st_name_events"' in text
    assert '"delisting_events"' in text
    assert "INITIAL_CASH = 10_000_000.0" in text
    assert "build_delisting_actions" in text
    assert r"ST|\*|退" in text
    assert 'master[["symbol", "exchange", "start_date", "end_date", "display_name"]]' not in text


def test_small_cap_external_targets_require_complete_ten_stock_schedule(tmp_path):
    path = tmp_path / "targets.csv"
    rows = []
    for date in ("2023-01-03", "2023-02-01"):
        for rank in range(1, 11):
            rows.append(
                {
                    "execution_date": date,
                    "symbol": f"SH60{rank:04d}",
                    "rank": rank,
                    "selected": True,
                }
            )
        rows.append(
            {
                "execution_date": date,
                "symbol": "SH609999",
                "rank": 11,
                "selected": False,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    schedule = pd.DataFrame(
        {"execution_date": pd.to_datetime(["2023-01-03", "2023-02-01"])}
    )

    targets = SMALL_CAP_MODULE.load_external_targets(path, schedule)

    assert list(targets) == list(schedule["execution_date"])
    assert all(len(symbols) == 10 for symbols in targets.values())
    assert targets[pd.Timestamp("2023-01-03")][0] == "SH600001"


def test_small_cap_external_targets_reject_missing_rebalance_date(tmp_path):
    path = tmp_path / "targets.csv"
    pd.DataFrame(
        {
            "execution_date": ["2023-01-03"] * 10,
            "symbol": [f"SH60{rank:04d}" for rank in range(1, 11)],
            "rank": range(1, 11),
            "selected": [True] * 10,
        }
    ).to_csv(path, index=False)
    schedule = pd.DataFrame(
        {"execution_date": pd.to_datetime(["2023-01-03", "2023-02-01"])}
    )

    with pytest.raises(ValueError, match="rebalance dates"):
        SMALL_CAP_MODULE.load_external_targets(path, schedule)


def test_value_quality_external_targets_require_complete_twenty_stock_schedule(
    tmp_path,
):
    path = tmp_path / "targets.csv"
    rows = []
    for date in ("2023-01-03", "2023-02-01"):
        for rank in range(1, 21):
            rows.append(
                {
                    "execution_date": date,
                    "symbol": f"SH60{rank:04d}",
                    "rank": rank,
                    "selected": True,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    schedule = pd.DataFrame(
        {"execution_date": pd.to_datetime(["2023-01-03", "2023-02-01"])}
    )

    targets = VALUE_QUALITY_MODULE.load_external_targets(path, schedule)

    assert list(targets) == list(schedule["execution_date"])
    assert all(len(symbols) == 20 for symbols in targets.values())
    assert targets[pd.Timestamp("2023-01-03")][0] == "SH600001"


@pytest.mark.parametrize("module", [SMALL_CAP_MODULE, VALUE_QUALITY_MODULE])
def test_local_preflight_default_output_is_ignored_and_same_experiment_updates(tmp_path, monkeypatch, module):
    from types import SimpleNamespace

    monkeypatch.setattr(module, "ROOT", tmp_path)
    args = SimpleNamespace(output=None, run_id="monthly-validation")
    first = module.prepare_output(args)
    assert first == tmp_path / "data/quant-research/experiments" / f"{module.STUDY}__monthly-validation"
    (first / "report.md").write_text("valid report", encoding="utf-8")
    assert module.prepare_output(args) == first
    assert (first / "report.md").read_text(encoding="utf-8") == "valid report"


@pytest.mark.parametrize("module", [SMALL_CAP_MODULE, VALUE_QUALITY_MODULE])
def test_external_target_reference_does_not_publish_machine_directory(tmp_path, module):
    targets = tmp_path / "private-account" / "targets.csv"
    assert module.public_target_path(targets) == "targets.csv"


@pytest.mark.parametrize("relative", [
    "studies/joinquant-small-cap-golden-comparison/import_joinquant.py",
    "studies/joinquant-value-quality-golden-comparison/import_joinquant.py",
    "tools/import_joinquant_small_cap_golden.py",
    "tools/import_joinquant_value_quality_golden.py",
])
def test_platform_import_update_preserves_actual_source_without_importer_snapshot(tmp_path, monkeypatch, relative):
    import copy
    import json
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("golden_import_" + Path(relative).stem, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / "actual_platform.py"
    source.write_text("# exact source submitted to platform\n", encoding="utf-8")
    importer = tmp_path / "importer.py"
    importer.write_text("# importer fixture\n", encoding="utf-8")
    log = tmp_path / "input.log"; log.write_text("platform log", encoding="utf-8")
    stats = tmp_path / "stats.json"; stats.write_text("{}", encoding="utf-8")
    local = tmp_path / "local"; local.mkdir()
    (local / "manifest.json").write_text(json.dumps({"initial_cash": 10_000_000}), encoding="utf-8")
    output = tmp_path / "published"
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "STUDY_DIR", tmp_path / "study")
    monkeypatch.setattr(module, "__file__", str(importer))
    parsed = {name: pd.DataFrame({"symbol": ["SH600001"]}) for name in ["candidates", "orders", "holdings"]}
    comparison = {"checks": {}, "local_metrics": {"annualized_return": .1, "maximum_drawdown": .2},
        "joinquant_metrics": {"annualized_return": .1, "maximum_drawdown": .2},
        "mean_overlap": {"selected_candidates": 1, "holdings": 1, "ordered_symbols": 1},
        "differences": {"annualized_return": 0, "maximum_drawdown": 0},
        "joinquant_candidate_dates": 54, "expected_rebalance_dates": 54, "joinquant_holding_dates": 54}
    parse_name = "parse_joinquant_value_quality_log" if hasattr(module, "parse_joinquant_value_quality_log") else "parse_joinquant_small_cap_log"
    compare_name = "compare_value_quality_results" if hasattr(module, "compare_value_quality_results") else "compare_small_cap_results"
    monkeypatch.setattr(module, parse_name, lambda *args, **kwargs: parsed)
    monkeypatch.setattr(module, compare_name, lambda *args, **kwargs: (copy.deepcopy(comparison), pd.DataFrame({"overlap": [1.0]})))
    monkeypatch.setattr(module, "load_joinquant_stats", lambda *args: {})
    args = SimpleNamespace(local_result_dir=local, log_file=log, stats_json=stats,
        platform_source_file=source, prepared_source_file=source, joinquant_initial_cash=10_000_000,
        backtest_url="https://example.org/backtest/1", run_id="same-experiment", output=output)
    module.run(args)
    args.log_file = output / "raw/joinquant.log"
    args.stats_json = output / "raw/joinquant-stats.json"
    args.platform_source_file = output / "source.py"
    module.run(args)
    metadata = json.loads((output / "manifest.json").read_text())
    assert metadata["source"]["kind"] == "platform-snapshot"
    assert (output / "source.py").read_bytes() == source.read_bytes()
    assert not (output / "importer.py").exists()
