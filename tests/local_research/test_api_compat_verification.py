from pathlib import Path
import json
import shutil

from quant_research.api_compat_verification import _sha256, build_api_compat_verification
from quant_research.result_export import local_code_source, public_metadata


def test_committed_api_compat_evidence_is_self_consistent():
    root = Path(__file__).resolve().parents[2]

    report = build_api_compat_verification(root)

    assert report["status"] == "passed"
    assert report["coverage"]["direct_coverage_ratio"] >= 0.85
    assert all(report["checks"].values())


def test_text_evidence_hash_is_stable_across_checkout_line_endings(tmp_path):
    lf = tmp_path / "lf.json"
    crlf = tmp_path / "crlf.json"
    lf.write_bytes(b'{"status": "passed"}\n')
    crlf.write_bytes(b'{"status": "passed"}\r\n')

    assert _sha256(lf) == _sha256(crlf)


def test_api_verification_accepts_repository_code_reference_without_snapshot(tmp_path):
    root = Path(__file__).resolve().parents[2]
    relative = Path("studies/joinquant-api-compat-validation/results/2026-07-27__three-strategy-migration__v4")
    result = tmp_path / relative
    shutil.copytree(root / relative, result, ignore=shutil.ignore_patterns("source.py"))
    coverage = Path("docs/local-research/jq-api-coverage.json")
    (tmp_path / coverage).parent.mkdir(parents=True)
    shutil.copy2(root / coverage, tmp_path / coverage)
    driver = tmp_path / "src/driver.py"
    driver.parent.mkdir()
    driver.write_text("value = 1\n")
    path = result / "manifest.json"
    manifest = public_metadata(json.loads(path.read_text()), repo_root=root)
    manifest.pop("source_sha256", None)
    manifest["source"] = local_code_source([driver], repo_root=tmp_path)
    path.write_text(json.dumps(manifest))

    report = build_api_compat_verification(tmp_path)
    assert report["status"] == "passed"
    assert report["checks"]["repository_code_reference"]
    assert "study_source" not in report["sha256"]
    driver.unlink()
    assert build_api_compat_verification(tmp_path)["status"] == "failed"
