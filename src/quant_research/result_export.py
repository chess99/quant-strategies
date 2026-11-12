"""本地研究结果的目录、公开输入摘要和代码来源约定。"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from numbers import Integral, Real
from urllib.parse import unquote, urlsplit


SOURCE_KINDS = {"local-reference", "platform-snapshot"}
INPUT_FIELD_ORDER = ("provider", "version", "date_range", "row_count", "session_count",
                     "symbol_count", "quality_grade", "source_url")
INPUT_FIELDS = {"dataset", *INPUT_FIELD_ORDER}
INPUT_SCOPE_ALIASES = {"start", "end", "start_date", "end_date", "rows", "sessions", "symbols"}
INPUT_DUMP_KEYS = {"data_manifests", "data_files", "source_files", "input_manifest", "input_manifests"}
SNAPSHOT_NAMES = {"source", "engine", "support", "common_engine", "model", "signals",
                  "selection", "holding", "operations", "extension", "importer",
                  "joinquant_strategy", "platform_source", "prepared_source"}


def prepare_result_directory(output, *, experiment: str, repo_root: Path | str) -> Path:
    """默认写入忽略的数据目录；同一实验重跑保留报告并更新结果。"""
    root = Path(repo_root).resolve()
    if output is None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", experiment):
            raise ValueError("experiment must be a single stable directory name")
        target = root / "data" / "quant-research" / "experiments" / experiment
    else:
        target = Path(output).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    return target


def _absolute_path(value: str) -> bool:
    if value.startswith(("https://", "http://")):
        return False
    return (value.startswith(("file://", "~/", "~\\"))
            or Path(value).is_absolute() or PureWindowsPath(value).is_absolute()
            or bool(re.search(r"\b[A-Za-z]:[\\/]", value))
            or bool(re.search(r"(?<![\w/])/(?:Users|home|private|tmp|var|Volumes|mnt)/", value))
            or bool(re.search(r"(?:^|\s)/[^\s/]+/[^\s]+", value)))


def _public_string(value: str, repo_root: Path | None) -> str | None:
    if not _absolute_path(value):
        return value
    path_text = unquote(urlsplit(value).path) if value.startswith("file://") else value
    if repo_root is not None and Path(path_text).is_absolute():
        try:
            return Path(path_text).resolve().relative_to(repo_root).as_posix()
        except ValueError:
            pass
    return None


def _public_value(value, repo_root: Path | None = None):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, (str, Path)):
        return _public_string(str(value), repo_root)
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if key in INPUT_DUMP_KEYS and isinstance(item, (Mapping, list, tuple)):
                continue
            public_key = _public_string(key, repo_root) if isinstance(key, str) else key
            if public_key is None:
                continue
            cleaned = _public_value(item, repo_root)
            if cleaned is not None or item is None or isinstance(item, Real):
                result[public_key] = cleaned
        return result
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            cleaned = _public_value(item, repo_root)
            if cleaned is not None or item is None or isinstance(item, Real):
                result.append(cleaned)
        return result
    if isinstance(value, Integral):
        return bool(value) if isinstance(value, bool) else int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if getattr(value, "ndim", None) == 0 and callable(getattr(value, "item", None)):
        return _public_value(value.item(), repo_root)
    return value


def public_metadata(value, *, repo_root: Path | str):
    """清理旧导出的机器位置；仓库内位置变相对路径，外部私有位置省略。"""
    return _public_value(value, Path(repo_root).resolve())


public_result_metadata = public_metadata


def input_summary(dataset: str, metadata: Mapping) -> dict:
    """提取跨机器可用的数据范围，不复制下载缓存和原始文件清单。"""
    if not isinstance(dataset, str) or not dataset or _absolute_path(dataset):
        raise ValueError("dataset must be a public dataset identifier")
    scope = dict(metadata)
    if "date_range" not in scope:
        start = scope.get("start", scope.get("start_date"))
        end = scope.get("end", scope.get("end_date"))
        if start is not None and end is not None:
            scope["date_range"] = {"start": start, "end": end}
    if "row_count" not in scope and isinstance(scope.get("rows"), Integral):
        scope["row_count"] = scope["rows"]
    if "session_count" not in scope and isinstance(scope.get("sessions"), Integral):
        scope["session_count"] = scope["sessions"]
    if "symbol_count" not in scope and isinstance(scope.get("symbols"), (list, tuple, set)):
        scope["symbol_count"] = len(set(scope["symbols"]))
    result = {key: _public_value(scope[key]) for key in INPUT_FIELD_ORDER if key in scope}
    return {"dataset": dataset, **{key: value for key, value in result.items()
                                  if value is not None}}


public_input_summary = input_summary


def _relative_file(value, root: Path, *, allow_absolute: bool = False) -> tuple[str | None, str | None]:
    if not isinstance(value, (str, Path)) or not str(value):
        return None, "source file must be a nonempty relative path"
    text = str(value)
    path = Path(value)
    absolute = path.is_absolute() or PureWindowsPath(text).is_absolute()
    if absolute and not (allow_absolute and path.is_absolute()):
        return None, "source file must use a repository-relative path"
    if not absolute and ("\\" in text or ".." in PurePosixPath(text).parts):
        return None, "source file must not traverse directories or use platform-specific separators"
    resolved = path.resolve() if absolute else (root / path).resolve()
    try:
        relative = resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return None, "source file resolves outside its permitted directory"
    if not resolved.is_file():
        return None, "source file does not exist"
    return relative, None


def local_code_source(paths: Sequence[Path | str], *, repo_root: Path | str) -> dict:
    root = Path(repo_root).resolve()
    if isinstance(paths, (str, Path)) or not paths:
        raise ValueError("paths must be a nonempty sequence of source files")
    files = []
    for path in paths:
        relative, error = _relative_file(path, root, allow_absolute=True)
        if error:
            raise ValueError(error)
        if relative not in files:
            files.append(relative)
    return {"kind": "local-reference", "files": files}


def validate_manifest_source(metadata: Mapping, *, repo_root: Path | str,
                             result_dir: Path | str) -> list[str]:
    """校验明确声明的新来源格式；旧格式由原验证器继续处理。"""
    source = metadata.get("source")
    if not isinstance(source, Mapping) or source.get("kind") not in SOURCE_KINDS:
        return ["source.kind must be local-reference or platform-snapshot"]
    root = Path(repo_root).resolve()
    errors = []
    if source["kind"] == "local-reference":
        files = source.get("files")
        if not isinstance(files, list) or not files:
            return ["local-reference source.files must be a nonempty list"]
        for value in files:
            _, error = _relative_file(value, root)
            if error:
                errors.append(error)
    else:
        relative, error = _relative_file(source.get("file"), Path(result_dir).resolve())
        if error:
            errors.append(error)
        expected = source.get("sha256")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            errors.append("platform-snapshot source.sha256 must contain the actual SHA-256")
        elif not error:
            actual = hashlib.sha256((Path(result_dir) / relative).read_bytes()).hexdigest()
            if actual != expected:
                errors.append("platform-snapshot source.sha256 does not match source file")
    return errors


def validate_result_manifest(metadata: Mapping, *, repo_root: Path | str,
                             result_dir: Path | str) -> list[str]:
    errors = validate_manifest_source(metadata, repo_root=repo_root, result_dir=result_dir)

    def walk(value, field):
        if isinstance(value, Mapping):
            for key, item in value.items():
                if key in INPUT_DUMP_KEYS and isinstance(item, (Mapping, list, tuple)):
                    errors.append(f"{field}.{key}: keep an input summary instead of full input manifests")
                walk(item, f"{field}.{key}")
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item, field)
        elif isinstance(value, str) and _absolute_path(value):
            errors.append(f"{field}: machine-specific absolute paths are not public metadata")

    walk(metadata, "manifest")
    inputs = metadata.get("inputs", [])
    if not isinstance(inputs, list):
        errors.append("inputs must be a list of dataset summaries")
    else:
        for item in inputs:
            if not isinstance(item, Mapping) or not item.get("dataset"):
                errors.append("each input summary requires a dataset identifier")
            elif set(item) - INPUT_FIELDS:
                errors.append("input summary contains fields outside the public data-scope contract")
    return errors


def write_result_manifest(result_dir: Path | str, metadata: Mapping, *,
                          repo_root: Path | str) -> Path:
    target = Path(result_dir)
    errors = validate_result_manifest(metadata, repo_root=repo_root, result_dir=target)
    if errors:
        raise ValueError("; ".join(errors))
    target.mkdir(parents=True, exist_ok=True)
    destination = target / "manifest.json"
    temporary = target / "manifest.json.tmp"
    temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(destination)
    return destination


def write_local_result_manifest(result_dir: Path | str, metadata: Mapping, *,
                                source_paths: Sequence[Path | str],
                                repo_root: Path | str) -> Path:
    """把既有本地导出改成公开的代码引用，保留实验参数与数值。"""
    result = public_metadata(metadata, repo_root=repo_root)
    old_source = result.get("source")
    if old_source and not (isinstance(old_source, Mapping)
                           and old_source.get("kind") in SOURCE_KINDS):
        result.setdefault("reference", old_source)
    inputs = []

    def collect_inputs(value, label):
        if isinstance(value, Mapping):
            payload = value.get("manifest", value)
            if isinstance(payload, Mapping) and set(payload) & (INPUT_FIELDS | INPUT_SCOPE_ALIASES):
                dataset = value.get("dataset", payload.get("dataset", label))
                if not isinstance(dataset, str) or _absolute_path(dataset):
                    dataset = label
                summary = input_summary(dataset, payload)
                if summary not in inputs:
                    inputs.append(summary)
            else:
                for key, item in value.items():
                    if key not in INPUT_DUMP_KEYS and isinstance(item, (Mapping, list, tuple)):
                        collect_inputs(item, str(key))
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect_inputs(item, label)

    for field in ("inputs", "data", "data_fingerprint", "data_provenance", "data_manifests"):
        if field in metadata:
            collect_inputs(metadata[field], field)
        result.pop(field, None)
    if inputs:
        result["inputs"] = inputs
    for name in SNAPSHOT_NAMES:
        for suffix in ("_file", "_sha256", "_path"):
            result.pop(name + suffix, None)
    result["source"] = local_code_source(source_paths, repo_root=repo_root)
    snapshots = {name + ".py" for name in SNAPSHOT_NAMES}
    artifacts = result.get("artifacts")
    if isinstance(artifacts, list):
        result["artifacts"] = [item for item in artifacts if not (
            isinstance(item, Mapping) and item.get("path") in snapshots)]
    elif isinstance(artifacts, Mapping):
        result["artifacts"] = {key: value for key, value in artifacts.items() if key not in snapshots}
    return write_result_manifest(result_dir, result, repo_root=repo_root)
