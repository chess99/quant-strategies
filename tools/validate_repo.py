"""Validate strategy families and explicit public research-result metadata."""

from __future__ import annotations

import ast
import argparse
import hashlib
import json
import sys
import subprocess
from pathlib import Path

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quant_research.result_export import validate_result_manifest  # noqa: E402

STRATEGIES = ROOT / "strategies"
REQUIRED_FAMILY_PATHS = ("README.md", "strategy.toml", "baseline.py", "variants", "tests", "backtests")
REQUIRED_MANIFEST_KEYS = {
    "schema_version",
    "strategy_id",
    "variant",
    "platform",
    "archived_at",
    "period",
    "metrics",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_platform_python(path: Path, errors: list[str]) -> None:
    source = path.read_text(encoding="utf-8")
    try:
        ast.parse(source)
    except SyntaxError as exc:
        errors.append(f"{path.relative_to(ROOT)}: Python syntax error: {exc}")
    if "from __future__ import annotations" in source:
        errors.append(f"{path.relative_to(ROOT)}: JoinQuant runtime file uses future annotations")


def validate_backtest(family: Path, run: Path, metadata: dict, errors: list[str]) -> None:
    missing = REQUIRED_MANIFEST_KEYS - metadata.keys()
    if missing:
        errors.append(f"{run.relative_to(ROOT)}: missing manifest keys {sorted(missing)}")
        return
    if metadata["strategy_id"] != family.name:
        errors.append(f"{run.relative_to(ROOT)}: strategy_id does not match family directory")
    if metadata["platform"] != family.parent.name:
        errors.append(f"{run.relative_to(ROOT)}: platform does not match platform directory")

    report = run / "report.md"
    if not report.is_file():
        errors.append(f"{run.relative_to(ROOT)}: missing report.md")

    source_spec = metadata.get("source")
    if isinstance(source_spec, dict) and "kind" in source_spec:
        source_errors = validate_result_manifest(metadata, repo_root=ROOT, result_dir=run)
        errors.extend(f"{run.relative_to(ROOT)}: {error}" for error in source_errors)
        if (not source_errors and isinstance(source_spec, dict)
                and source_spec.get("kind") == "platform-snapshot"):
            validate_platform_python(run / source_spec["file"], errors)
        return

    missing_source = {"source_file", "source_sha256"} - metadata.keys()
    if missing_source:
        errors.append(f"{run.relative_to(ROOT)}: missing manifest keys {sorted(missing_source)}")
        return
    source = run / metadata["source_file"]
    if not source.is_file():
        errors.append(f"{run.relative_to(ROOT)}: missing source file {metadata['source_file']}")
        return
    actual_hash = sha256(source)
    if actual_hash != metadata["source_sha256"]:
        errors.append(f"{run.relative_to(ROOT)}: source_sha256 does not match source file")
    validate_platform_python(source, errors)


def validate_family(family: Path, errors: list[str]) -> None:
    for relative in REQUIRED_FAMILY_PATHS:
        if not (family / relative).exists():
            errors.append(f"{family.relative_to(ROOT)}: missing {relative}")

    manifest_path = family / "strategy.toml"
    if not manifest_path.is_file():
        return
    with manifest_path.open("rb") as handle:
        metadata = tomllib.load(handle)
    if metadata.get("id") != family.name:
        errors.append(f"{manifest_path.relative_to(ROOT)}: id must match directory name")
    if metadata.get("platform") != family.parent.name:
        errors.append(f"{manifest_path.relative_to(ROOT)}: platform must match parent directory")

    platform_files = [family / "baseline.py", *sorted((family / "variants").glob("*.py"))]
    for path in platform_files:
        if path.is_file():
            validate_platform_python(path, errors)

    for run in sorted((family / "backtests").iterdir()):
        if not run.is_dir():
            continue
        if "latest" in run.name.lower():
            errors.append(f"{run.relative_to(ROOT)}: mutable 'latest' directory is forbidden")
        run_manifest = run / "manifest.json"
        if not run_manifest.is_file():
            errors.append(f"{run.relative_to(ROOT)}: missing manifest.json")
            continue
        try:
            metadata = json.loads(run_manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"{run_manifest.relative_to(ROOT)}: invalid JSON: {exc}")
            continue
        validate_backtest(family, run, metadata, errors)


def validate_changed_results(repo_root: Path) -> dict:
    """仅约束本次 Git 变更的正式结果，旧历史格式保持可读取。"""
    root = Path(repo_root).resolve()
    has_head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=root,
                              capture_output=True).returncode == 0
    tracked_command = (["git", "diff", "--name-only", "--diff-filter=ACMR", "-z", "HEAD"]
                       if has_head else ["git", "ls-files", "-z"])
    changed = set()
    for command in (tracked_command, ["git", "ls-files", "--others", "--exclude-standard", "-z"]):
        result = subprocess.run(command, cwd=root, capture_output=True, check=True)
        changed.update(path for path in result.stdout.decode().split("\0") if path)
    manifests = sorted(root / name for name in changed
                       if Path(name).parts[0] in {"studies", "strategies"}
                       and (Path(name).name == "manifest.json" or Path(name).name.endswith("-manifest.json"))
                       and Path(name).parent.parent.name in {"results", "backtests"}
                       and (root / name).is_file())
    errors = []
    for path in manifests:
        relative = path.relative_to(root).as_posix()
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            errors.append(f"{relative}: invalid JSON: {exc}")
            continue
        if not isinstance(metadata, dict):
            errors.append(f"{relative}: result manifest must be a JSON object")
            continue
        for error in validate_result_manifest(metadata, repo_root=root, result_dir=path.parent):
            errors.append(f"{relative}: {error}")
    return {"manifests": [path.relative_to(root).as_posix() for path in manifests],
            "errors": errors}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--changed", action="store_true",
                        help="strictly validate only added or modified result manifests")
    args = parser.parse_args(argv)
    if args.changed:
        report = validate_changed_results(ROOT)
        if report["errors"]:
            print("Changed result validation failed:")
            for error in report["errors"]:
                print(f"- {error}")
            return 1
        print(f"Changed result validation passed: {len(report['manifests'])} manifest(s)")
        return 0
    errors: list[str] = []
    families = sorted(STRATEGIES.glob("*/*"))
    families = [path for path in families if path.is_dir() and not path.name.startswith("_")]
    if not families:
        errors.append("No strategy families found")
    for family in families:
        validate_family(family, errors)

    study_manifests = set((ROOT / "studies").rglob("manifest.json"))
    study_manifests.update((ROOT / "studies").rglob("*-manifest.json"))
    for manifest in sorted(study_manifests):
        try:
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue  # Legacy study formats are outside this validator's contract.
        if isinstance(metadata, dict) and isinstance(metadata.get("source"), dict):
            if "kind" in metadata["source"]:
                errors.extend(f"{manifest.relative_to(ROOT)}: {error}" for error in
                              validate_result_manifest(metadata, repo_root=ROOT,
                                                       result_dir=manifest.parent))

    if errors:
        print("Repository validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print(f"Repository validation passed: {len(families)} strategy family/families")
    return 0


if __name__ == "__main__":
    sys.exit(main())
