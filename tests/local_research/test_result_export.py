import hashlib
import importlib.util
import json
from datetime import date, datetime
import subprocess
from pathlib import Path

import pytest

from quant_research.result_export import (
    input_summary,
    local_code_source,
    prepare_result_directory,
    public_metadata,
    validate_manifest_source,
    validate_result_manifest,
    write_local_result_manifest,
    write_result_manifest,
)


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "research.py").write_text(
        "from __future__ import annotations\nvalue = 1\n"
    )
    return tmp_path


def test_default_output_stays_local_and_same_experiment_updates_without_snapshots(repo):
    first = prepare_result_directory(None, experiment="momentum", repo_root=repo)
    report = first / "report.md"
    report.write_text("Published research explanation\n")
    manifest = {"source": local_code_source([repo / "src/research.py"], repo_root=repo),
                "metrics": {"total_return": -0.1}}
    write_result_manifest(first, manifest, repo_root=repo)
    second = prepare_result_directory(None, experiment="momentum", repo_root=repo)
    manifest["metrics"]["total_return"] = -0.12
    write_result_manifest(second, manifest, repo_root=repo)

    assert first == second == repo / "data/quant-research/experiments/momentum"
    assert report.read_text() == "Published research explanation\n"
    assert json.loads((first / "manifest.json").read_text())["metrics"]["total_return"] == -0.12
    assert set(p.name for p in first.iterdir()) == {"manifest.json", "report.md"}


def test_input_summary_drops_nested_machine_cache_and_raw_file_inventories():
    original = {"provider": "public-source", "version": "2026-10",
                "date_range": {"start": "2015-01-01", "end": "2026-10-23"},
                "row_count": 300, "quality_grade": "B",
                "source_files": [{"path": "/example-private-home/cache/source.json"}],
                "data_files": [{"path": r"C:\private-example\prices.parquet"}],
                "notes": ["downloaded to /example-private-home/cache"]}
    result = input_summary("daily-bars", original)
    assert result == {key: original[key] for key in (
        "provider", "version", "date_range", "row_count", "quality_grade") } | {
            "dataset": "daily-bars"}
    assert "private" not in json.dumps(result)


def test_input_scope_aliases_keep_dates_without_confusing_sessions_and_panel_rows():
    summary = input_summary("panel", {"start": "2015-01-01", "end": "2026-10-23",
                                      "sessions": 250, "symbols": ["AAA", "BBB"],
                                      "input_file": "/example-private-home/bars.csv"})
    assert summary == {"dataset": "panel", "date_range": {"start": "2015-01-01",
                                                               "end": "2026-10-23"},
                       "session_count": 250, "symbol_count": 2}
    assert "row_count" not in summary


def test_public_metadata_preserves_public_urls_and_converts_repository_paths(repo):
    original = {"script": str(repo / "src/research.py"),
                "private": "/example-private-home/cache/source.csv",
                "windows": r"C:\private-example\source.csv",
                "source_url": "https://example.org/data?version=2",
                "nested": {"value": 4.2, "path": repo / "inputs/data.csv"},
                "data_manifests": [{"source_files": []}]}
    assert public_metadata(original, repo_root=repo) == {
        "script": "src/research.py", "source_url": "https://example.org/data?version=2",
        "nested": {"value": 4.2, "path": "inputs/data.csv"}}


def test_public_metadata_handles_file_urls_keys_and_nonfinite_values(repo):
    result = public_metadata({"source": (repo / "src/research.py").as_uri(),
                              "/example-private-home/private-key": 1,
                              "private_file_uri": "file:///example-private-home/cache/file",
                              "score": float("nan"), "values": [1, float("inf"), False]},
                             repo_root=repo)
    assert result == {"source": "src/research.py", "score": None,
                      "values": [1, None, False]}


def test_public_metadata_keeps_input_inventory_counts_but_not_full_inventories(repo):
    result = public_metadata({"coverage": {"data_files": 20, "source_files": 5},
                              "data_manifests": {"path": "/home/private-example/cache"},
                              "failures": ["bars:data_files:/home/private-example/missing.csv"],
                              "checks": {"data_complete": False}}, repo_root=repo)
    assert result == {"coverage": {"data_files": 20, "source_files": 5},
                      "failures": [], "checks": {"data_complete": False}}


def test_public_metadata_serializes_dates_and_scalar_types_without_changing_values(repo):
    import numpy as np
    import pandas as pd

    value = {"start": date(2015, 1, 1), "observed": datetime(2026, 10, 23, 15, 0),
             "end": pd.Timestamp("2026-10-23"), "count": np.int64(20),
             "passed": np.bool_(True), "score": np.float64(-0.25)}
    result = public_metadata(value, repo_root=repo)
    assert result == {"start": "2015-01-01", "observed": "2026-10-23T15:00:00",
                      "end": "2026-10-23T00:00:00", "count": 20, "passed": True,
                      "score": -0.25}
    json.dumps(result, allow_nan=False)


def test_local_manifest_migration_removes_snapshot_metadata_without_changing_results(repo):
    result = prepare_result_directory(None, experiment="momentum", repo_root=repo)
    original = {"source_file": "source.py", "source_sha256": "old",
                "engine_file": "engine.py", "engine_sha256": "old",
                "common_engine_file": "common_engine.py", "common_engine_sha256": "old",
                "metrics": {"total_return": -0.25, "sharpe": float("nan")},
                "configuration": {"holding_days": 20},
                "artifacts": [{"path": "source.py", "sha256": "old"},
                              {"path": "raw/equity.csv", "rows": 200}],
                "source": {"kind": "community-post", "post": "https://example.org/community/12"},
                "data_manifests": [{"dataset": "daily-bars", "manifest": {
                    "provider": "public", "row_count": 200,
                    "source_files": [{"path": "/example-private-home/cache"}]}}],
                "data_fingerprint": {"qlib": {"date_range": {"start": "2015-01-01",
                                                                             "end": "2026-10-23"}}}}
    destination = write_local_result_manifest(result, original, source_paths=["src/research.py"],
                                              repo_root=repo)
    value = json.loads(destination.read_text())
    assert value["source"] == {"kind": "local-reference", "files": ["src/research.py"]}
    assert value["metrics"] == {"total_return": -0.25, "sharpe": None}
    assert value["configuration"] == original["configuration"]
    assert value["artifacts"] == [{"path": "raw/equity.csv", "rows": 200}]
    assert value["reference"] == {"kind": "community-post", "post": "https://example.org/community/12"}
    assert value["inputs"] == [
        {"dataset": "qlib", "date_range": {"start": "2015-01-01", "end": "2026-10-23"}},
        {"dataset": "daily-bars", "provider": "public", "row_count": 200}]
    assert not {"source_file", "source_sha256", "engine_file", "common_engine_file",
                "data_manifests"} & value.keys()


@pytest.mark.parametrize("value", ["../outside.py", "/example-private-home/source.py",
                                   r"C:\private-example\source.py", "missing.py"])
def test_public_code_reference_rejects_missing_absolute_or_escaping_paths(repo, value):
    metadata = {"source": {"kind": "local-reference", "files": [value]}}
    assert validate_manifest_source(metadata, repo_root=repo, result_dir=repo / "result")


def test_code_reference_cannot_follow_symlink_outside_repository(repo, tmp_path):
    outside = tmp_path.parent / (tmp_path.name + "-outside.py")
    outside.write_text("value = 2\n")
    (repo / "src/linked.py").symlink_to(outside)
    metadata = {"source": {"kind": "local-reference", "files": ["src/linked.py"]}}
    assert validate_manifest_source(metadata, repo_root=repo, result_dir=repo / "result")


@pytest.mark.parametrize("extra", [
    {"inputs": [{"dataset": "bars", "manifest": {"rows": 12}}]},
    {"data_manifests": [{"source_files": []}]},
    {"inputs": [{"dataset": "bars", "provider": "/example-private-home/cache"}]},
    {"notes": ["loaded from C:\\private-example\\prices.csv"]},
])
def test_new_manifests_reject_machine_paths_and_complete_input_dumps(repo, extra):
    metadata = {"source": local_code_source(["src/research.py"], repo_root=repo), **extra}
    assert validate_result_manifest(metadata, repo_root=repo, result_dir=repo / "result")


def test_unknown_source_mode_is_not_accepted_as_legacy(repo):
    metadata = {"source": {"kind": "some-other-mode", "files": ["src/research.py"]}}
    assert validate_manifest_source(metadata, repo_root=repo, result_dir=repo / "result")


def test_platform_snapshot_requires_actual_file_and_matching_hash(repo):
    run = repo / "result"
    run.mkdir()
    snapshot = run / "source.py"
    snapshot.write_text("value = 1\n")
    metadata = {"source": {"kind": "platform-snapshot", "file": "source.py",
                            "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest()}}
    assert not validate_manifest_source(metadata, repo_root=repo, result_dir=run)
    snapshot.write_text("value = 2\n")
    assert validate_manifest_source(metadata, repo_root=repo, result_dir=run)
    snapshot.unlink()
    assert validate_manifest_source(metadata, repo_root=repo, result_dir=run)


def _validator():
    path = Path(__file__).resolve().parents[2] / "tools/validate_repo.py"
    spec = importlib.util.spec_from_file_location("result_test_repo_validator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_repository_validator_accepts_local_code_without_joinquant_runtime_restrictions(repo):
    validator = _validator()
    validator.ROOT = repo
    family = repo / "strategies/joinquant/sample"
    run = family / "backtests/local"
    run.mkdir(parents=True)
    (run / "report.md").write_text("Research results\n")
    metadata = {"schema_version": 2, "strategy_id": "sample", "variant": "baseline",
                "platform": "joinquant", "archived_at": "2026-11-13",
                "period": {"start": "2015-01-01", "end": "2026-10-23"}, "metrics": {},
                "source": local_code_source(["src/research.py"], repo_root=repo)}
    errors = []
    validator.validate_backtest(family, run, metadata, errors)
    assert not errors


def test_repository_validator_keeps_legacy_snapshot_hash_contract(repo):
    validator = _validator()
    validator.ROOT = repo
    family = repo / "strategies/joinquant/sample"
    run = family / "backtests/legacy"
    run.mkdir(parents=True)
    (run / "report.md").write_text("Platform results\n")
    source = run / "source.py"
    source.write_text("value = 1\n")
    metadata = {"schema_version": 1, "strategy_id": "sample", "variant": "baseline",
                "platform": "joinquant", "archived_at": "2026-11-13", "period": {},
                "metrics": {}, "source_file": "source.py",
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "source": {"description": "Legacy provenance, not an explicit source mode"}}
    errors = []
    validator.validate_backtest(family, run, metadata, errors)
    assert not errors
    source.write_text("value = 2\n")
    validator.validate_backtest(family, run, metadata, errors)
    assert any("source_sha256" in error for error in errors)


@pytest.mark.parametrize("filename", ["manifest.json", "oos-run-manifest.json"])
def test_repository_validator_also_checks_explicit_local_study_manifests(repo, monkeypatch, filename):
    validator = _validator()
    validator.ROOT = repo
    validator.STRATEGIES = repo / "strategies"
    (validator.STRATEGIES / "joinquant/sample").mkdir(parents=True)
    monkeypatch.setattr(validator, "validate_family", lambda family, errors: None)
    run = repo / "studies/example/related/results/local"
    run.mkdir(parents=True)
    path = run / filename
    metadata = {"source": local_code_source(["src/research.py"], repo_root=repo)}
    path.write_text(json.dumps(metadata))
    assert validator.main([]) == 0
    metadata["source"]["files"] = ["../not-repository-code.py"]
    path.write_text(json.dumps(metadata))
    assert validator.main([]) == 1


def _start_git_repository(root):
    subprocess.run(["git", "init", "--quiet"], cwd=root, check=True)
    subprocess.run(["git", "add", "src/research.py"], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "--quiet", "-m", "initial"], cwd=root, check=True)


@pytest.mark.parametrize("stage", [False, True])
@pytest.mark.parametrize("filename", ["manifest.json", "oos-run-manifest.json"])
def test_changed_validation_checks_untracked_worktree_and_staged_results(repo, stage, filename):
    _start_git_repository(repo)
    run = repo / "studies/example/results/local"
    run.mkdir(parents=True)
    path = run / filename
    metadata = {"source": local_code_source(["src/research.py"], repo_root=repo)}
    path.write_text(json.dumps(metadata))
    if stage:
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
    validator = _validator()
    report = validator.validate_changed_results(repo)
    assert report == {"manifests": ["studies/example/results/local/" + filename], "errors": []}
    metadata["notes"] = ["loaded from /example-private-home/cache"]
    path.write_text(json.dumps(metadata))
    assert validator.validate_changed_results(repo)["errors"]


def test_changed_validation_leaves_untouched_legacy_alone_but_requires_new_source_mode(repo):
    _start_git_repository(repo)
    run = repo / "strategies/joinquant/example/backtests/legacy"
    run.mkdir(parents=True)
    path = run / "manifest.json"
    metadata = {"source_file": "source.py", "source_sha256": "old", "metrics": {"return": -0.1}}
    path.write_text(json.dumps(metadata))
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "--quiet", "-m", "legacy result"], cwd=repo, check=True)
    validator = _validator()
    assert validator.validate_changed_results(repo) == {"manifests": [], "errors": []}
    metadata["metrics"]["return"] = -0.12
    path.write_text(json.dumps(metadata))
    assert any("source.kind" in error for error in validator.validate_changed_results(repo)["errors"])
