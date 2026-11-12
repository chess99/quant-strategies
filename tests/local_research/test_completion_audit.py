import hashlib
import json
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from quant_research.completion_audit import (
    _resolve_artifact,
    audit_archive_contracts,
)
from quant_research.result_export import local_code_source


def write_archive(
    root: Path,
    relative: str,
    *,
    source: str | None = "print('ok')\n",
    extra: dict | None = None,
) -> Path:
    directory = root / relative
    directory.mkdir(parents=True)
    (directory / "report.md").write_text("# report\n", encoding="utf-8")
    manifest = {"schema_version": 1}
    if source is not None:
        source_path = directory / "source.py"
        source_path.write_text(source, encoding="utf-8")
        manifest["source_sha256"] = hashlib.sha256(source_path.read_bytes()).hexdigest()
    manifest.update(extra or {})
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


def test_archive_audit_accepts_hash_valid_complete_archive(tmp_path):
    write_archive(tmp_path, "studies/example/results/complete")

    report = audit_archive_contracts(tmp_path)

    assert report["status"] == "passed"
    assert report["manifests"] == 1
    assert report["remediated_original_archives"] == []


def test_archive_audit_maps_addendum_without_mutating_original(tmp_path):
    original = write_archive(
        tmp_path,
        "studies/example/results/original",
        source=None,
    )
    engine = original / "engine.py"
    engine.write_text("print('engine')\n", encoding="utf-8")
    engine_hash = hashlib.sha256(engine.read_bytes()).hexdigest()
    write_archive(
        tmp_path,
        "studies/example/results/addendum",
        extra={
            "archive_type": "reproducibility_entrypoint_addendum",
            "original_archive": "studies/example/results/original",
            "original_engine_sha256": engine_hash,
        },
    )

    report = audit_archive_contracts(tmp_path)

    assert report["status"] == "passed"
    assert report["remediated_original_archives"] == ["studies/example/results/original"]


def test_archive_audit_rejects_missing_or_hash_drift(tmp_path):
    missing = write_archive(
        tmp_path,
        "studies/example/results/missing",
        source=None,
    )
    drifted = write_archive(tmp_path, "studies/example/results/drifted")
    (drifted / "source.py").write_text("changed\n", encoding="utf-8")
    (missing / "report.md").unlink()

    report = audit_archive_contracts(tmp_path)

    assert report["status"] == "failed"
    assert report["missing_report"] == ["studies/example/results/missing"]
    assert report["missing_source_without_addendum"] == ["studies/example/results/missing"]
    assert report["source_hash_mismatches"] == ["studies/example/results/drifted"]


def test_archive_audit_accepts_repository_references_without_copied_sources(tmp_path):
    driver = tmp_path / "src/driver.py"
    driver.parent.mkdir()
    driver.write_text("print('local research')\n")
    directory = write_archive(
        tmp_path, "studies/example/related/results/local", source=None,
        extra={"source": local_code_source([driver], repo_root=tmp_path)})

    report = audit_archive_contracts(tmp_path)
    assert report["status"] == "passed"
    assert report["manifests"] == 1
    assert report["missing_source_without_addendum"] == []
    driver.unlink()
    report = audit_archive_contracts(tmp_path)
    assert report["status"] == "failed"
    assert report["invalid_source_references"] == [directory.relative_to(tmp_path).as_posix()]


def test_archive_audit_checks_explicit_platform_snapshot_hash(tmp_path):
    directory = write_archive(tmp_path, "studies/example/results/platform", extra={})
    path = directory / "manifest.json"
    payload = json.loads(path.read_text())
    payload["source"] = {"kind": "platform-snapshot", "file": "source.py",
                         "sha256": payload.pop("source_sha256")}
    path.write_text(json.dumps(payload))
    assert audit_archive_contracts(tmp_path)["status"] == "passed"
    (directory / "source.py").write_text("changed\n")
    report = audit_archive_contracts(tmp_path)
    assert report["status"] == "failed"
    assert report["invalid_source_references"] == [directory.relative_to(tmp_path).as_posix()]


def test_archive_audit_keeps_existing_public_code_list_format_compatible(tmp_path):
    driver = tmp_path / "driver.py"
    driver.write_text("print('local')\n")
    write_archive(tmp_path, "studies/example/results/local", source=None,
                  extra={"code": ["driver.py"]})
    assert audit_archive_contracts(tmp_path)["status"] == "passed"


def test_archive_audit_uses_explicit_nested_snapshot_filename(tmp_path):
    directory = write_archive(tmp_path, "studies/example/results/nested")
    (directory / "source").mkdir()
    (directory / "source.py").rename(directory / "source/driver.py")
    path = directory / "manifest.json"
    payload = json.loads(path.read_text())
    payload["source_file"] = "source/driver.py"
    path.write_text(json.dumps(payload))
    assert audit_archive_contracts(tmp_path)["status"] == "passed"


def test_archive_audit_validates_declared_source_bundles(tmp_path):
    directory = write_archive(tmp_path, "studies/example/results/bundle", source=None)
    (directory / "source").mkdir()
    driver = directory / "source/driver.py"
    driver.write_text("print('research')\n")
    path = directory / "manifest.json"
    payload = {"artifacts_sha256": {"source/driver.py": hashlib.sha256(driver.read_bytes()).hexdigest()}}
    path.write_text(json.dumps(payload))
    assert audit_archive_contracts(tmp_path)["status"] == "passed"
    driver.write_text("changed\n")
    assert audit_archive_contracts(tmp_path)["source_hash_mismatches"] == [
        "studies/example/results/bundle"]


def test_resolve_artifact_maps_windows_data_roots(tmp_path):
    data_root = tmp_path / "quant-research"
    qlib_root = tmp_path / "qlib" / "cn_data"

    assert _resolve_artifact(
        data_root,
        r"D:\code\_open-source\_data\quant-research\manifests\etf_daily.json",
        qlib_root,
    ) == data_root / "manifests" / "etf_daily.json"
    assert _resolve_artifact(
        data_root,
        r"D:\code\_open-source\_data\qlib\cn_data\calendars\day.txt",
        qlib_root,
    ) == qlib_root / "calendars" / "day.txt"


def test_audit_tool_writes_portable_evidence_without_changing_checks_or_metrics(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[2] / "tools/audit_local_research_completion.py"
    spec = importlib.util.spec_from_file_location("audit_completion_cli_test", script)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    output = tmp_path / "docs/audit.json"
    original = {"status": "passed", "repo_root": str(tmp_path),
                "data_root": str(tmp_path / "data/quant-research"),
                "evidence": {"cache": "/home/private-example/cache",
                             "coverage": {"data_files": 20}, "return": -0.25},
                "checks": {"data_complete": True}}
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "parse_args", lambda: SimpleNamespace(
        data_root=tmp_path / "data/quant-research", qlib_root=tmp_path / "data/qlib/cn_data",
        verify_hashes=False, output=output))
    monkeypatch.setattr(tool, "build_completion_audit", lambda *args, **kwargs: original)
    assert tool.main() == 0
    saved = json.loads(output.read_text())
    assert saved == {"status": "passed", "repo_root": ".", "data_root": "data/quant-research",
                     "evidence": {"coverage": {"data_files": 20}, "return": -0.25},
                     "checks": {"data_complete": True}}
    assert str(tmp_path) not in output.read_text()
