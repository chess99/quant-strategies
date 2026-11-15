"""私有账户完成点：全类型输入签名、完整文件校验和原子提交。

不运行账户、不解释投资收益、不发布正式结果。只有调用方已完成全部执行审计的
账户才应传入 save；保存全部股票账本，公开导出范围由运行器另行决定。
"""

from collections.abc import Mapping
from datetime import date, datetime, timedelta
from decimal import Decimal
import errno
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import tempfile

import numpy as np
import pandas as pd


SCHEMA_VERSION = 1
KIND = "h1-private-account-checkpoint"
READY_STATUS = "ready-private-not-published"
REQUIRED_TABLES = ("equity", "orders", "trades", "cash", "holdings", "actions",
                   "receivables", "plans", "lifecycle")


class CheckpointError(ValueError):
    """已存在的完成点不符合合同；不能静默当作有效账户。"""


def _complete_token(tag, payload=b""):
    return struct.pack(">Q", len(tag)) + tag + struct.pack(">Q", len(payload)) + payload


@lru_cache(maxsize=4096)
def _string_value_token(value):
    return _complete_token(b"text", value.encode("utf-8"))


@lru_cache(maxsize=4096)
def _integer_value_token(value):
    return _complete_token(b"int", str(value).encode())


_NONE_TOKEN = _complete_token(b"none")
_NA_TOKEN = _complete_token(b"pandas-NA")
_NAT_TOKEN = _complete_token(b"pandas-NaT")
_TRUE_TOKEN = _complete_token(b"bool", b"true")
_FALSE_TOKEN = _complete_token(b"bool", b"false")
_FLOAT_PREFIX = struct.pack(">Q", 7) + b"float64" + struct.pack(">Q", 8)


def _simple_token(value):
    """与value慢分支完全同字节；严格区分bool/int、正负零和不同缺失类型。"""
    kind = type(value)
    if kind is str:
        return (_string_value_token(value) if len(value) <= 4096
                else _complete_token(b"text", value.encode("utf-8")))
    if value is None:
        return _NONE_TOKEN
    if kind is bool:
        return _TRUE_TOKEN if value else _FALSE_TOKEN
    if kind is int:
        return _integer_value_token(value)
    if kind is float:
        return _FLOAT_PREFIX + struct.pack(">d", value)
    if value is pd.NA:
        return _NA_TOKEN
    if value is pd.NaT:
        return _NAT_TOKEN
    return None


class _Signature:
    def __init__(self):
        self.hash = hashlib.sha256()
        self.active = set()
        self.token(b"signature-schema", b"h1-effective-input-v1")

    def token(self, tag, value=b""):
        self.hash.update(struct.pack(">Q", len(tag)))
        self.hash.update(tag)
        self.hash.update(struct.pack(">Q", len(value)))
        self.hash.update(value)

    def update(self, value):
        simple = _simple_token(value)
        if simple is not None:
            self.hash.update(simple)
            return
        composite = isinstance(value, (Mapping, list, tuple, np.ndarray, pd.DataFrame, pd.Series, pd.Index))
        identity = id(value)
        if composite and identity in self.active:
            raise TypeError("unsupported cyclic signature input")
        if composite:
            self.active.add(identity)
        try:
            self.value(value)
        finally:
            if composite:
                self.active.remove(identity)

    def array(self, array):
        self.token(b"ndarray")
        if type(array) is not np.ndarray or array.dtype.fields is not None or array.dtype.kind not in "ObiufcmMSU":
            raise TypeError("unsupported numpy dtype in signature")
        self.update(array.dtype.str)
        self.update(tuple(array.shape))
        if array.dtype.kind == "O":
            chunks = []
            for item in array.flat:
                simple = _simple_token(item)
                if simple is None:
                    if chunks:
                        self.hash.update(b"".join(chunks))
                        chunks.clear()
                    self.update(item)
                else:
                    chunks.append(simple)
                    if len(chunks) == 1024:
                        self.hash.update(b"".join(chunks))
                        chunks.clear()
            if chunks:
                self.hash.update(b"".join(chunks))
        else:
            contiguous = np.ascontiguousarray(array)
            # datetime64/timedelta64/unicode不支持直接buffer格式；uint8视图不转换或舍弃原字节。
            self.token(b"array-data", memoryview(contiguous.view(np.uint8)).cast("B") if contiguous.size else b"")

    def pandas_values(self, values):
        dtype = values.dtype
        self.token(b"pandas-values")
        self.update(type(dtype).__module__ + "." + type(dtype).__qualname__)
        self.update(str(dtype))
        self.update(repr(dtype))
        if isinstance(dtype, pd.CategoricalDtype):
            self.update(dtype.ordered)
            self.update(dtype.categories)
            self.update(values.cat.codes.to_numpy(copy=False))
        elif isinstance(dtype, (pd.DatetimeTZDtype, pd.PeriodDtype)):
            self.update(values.array.asi8)
        elif isinstance(dtype, np.dtype):
            self.update(values.to_numpy(copy=False))
        elif isinstance(dtype, pd.api.extensions.ExtensionDtype) and type(dtype).__module__.startswith("pandas."):
            self.update(values.to_numpy(dtype=object))
        else:
            raise TypeError("unsupported pandas dtype in signature")

    def index(self, value):
        self.token(b"pandas-index")
        self.update(type(value).__module__ + "." + type(value).__qualname__)
        self.update(list(value.names))
        if isinstance(value, pd.MultiIndex):
            self.update(list(value.levels))
            self.update([np.asarray(code) for code in value.codes])
            self.update(value.sortorder)
        elif isinstance(value, pd.RangeIndex):
            self.update((value.start, value.stop, value.step))
            self.update(str(value.dtype))
        elif isinstance(value, (pd.DatetimeIndex, pd.TimedeltaIndex, pd.PeriodIndex)):
            self.update(str(value.dtype))
            self.update(repr(value.dtype))
            self.update(value.freqstr)
            self.update(str(value.tz) if isinstance(value, pd.DatetimeIndex) else None)
            self.update(value.asi8)
        else:
            self.pandas_values(pd.Series(value.array))

    def mapping(self, value):
        self.token(b"mapping", str(len(value)).encode())
        entries = []
        for key, item in value.items():
            if type(key) is str:
                digest = _string_key_digest(key)
            else:
                key_signature = _Signature()
                key_signature.update(key)
                digest = key_signature.hash.digest()
            entries.append((digest, item))
        entries.sort(key=lambda item: item[0])
        if len({key for key, _ in entries}) != len(entries):
            raise ValueError("unsupported duplicate canonical mapping keys")
        for key, item in entries:
            self.token(b"mapping-key", key)
            self.update(item)

    def sequence(self, value):
        self.token(b"tuple" if isinstance(value, tuple) else b"list", str(len(value)).encode())
        for item in value:
            self.update(item)

    def value(self, value):
        if type(value) is dict:
            self.mapping(value)
        elif type(value) in (list, tuple):
            self.sequence(value)
        elif value is None:
            self.token(b"none")
        elif value is pd.NA:
            self.token(b"pandas-NA")
        elif value is pd.NaT:
            self.token(b"pandas-NaT")
        elif isinstance(value, pd.DataFrame):
            self.token(b"dataframe")
            self.update(value.shape)
            self.update(value.index)
            self.update(value.columns)
            self.update(value.attrs)
            self.update(value.flags.allows_duplicate_labels)
            for position in range(value.shape[1]):
                self.pandas_values(value.iloc[:, position])
        elif isinstance(value, pd.Series):
            self.token(b"series")
            self.update(value.name)
            self.update(value.index)
            self.update(value.attrs)
            self.update(value.flags.allows_duplicate_labels)
            self.pandas_values(value)
        elif isinstance(value, pd.Index):
            self.index(value)
        elif isinstance(value, np.ndarray):
            self.array(value)
        elif isinstance(value, np.generic):
            self.token(b"numpy-scalar")
            self.array(np.asarray(value))
        elif isinstance(value, pd.Timestamp):
            self.token(b"pandas-timestamp")
            self.update(value.asm8)
            self.update(str(value.tz))
            self.update(value.fold)
        elif isinstance(value, pd.Timedelta):
            self.token(b"pandas-timedelta")
            self.update(value.asm8)
        elif isinstance(value, pd.Period):
            self.token(b"pandas-period")
            self.update(value.ordinal)
            self.update(value.freqstr)
        elif isinstance(value, pd.Interval):
            self.token(b"pandas-interval")
            self.update((value.left, value.right, value.closed))
        elif isinstance(value, Mapping):
            self.mapping(value)
        elif isinstance(value, (list, tuple)):
            self.sequence(value)
        elif type(value) is bool:
            self.token(b"bool", b"true" if value else b"false")
        elif type(value) is int:
            self.token(b"int", str(value).encode())
        elif type(value) is float:
            self.token(b"float64", struct.pack(">d", value))
        elif type(value) is str:
            self.token(b"text", value.encode("utf-8"))
        elif type(value) is bytes:
            self.token(b"bytes", value)
        elif isinstance(value, Decimal):
            self.token(b"decimal")
            parts = value.as_tuple()
            self.update((parts.sign, tuple(parts.digits), parts.exponent))
        elif isinstance(value, datetime):
            self.token(b"datetime")
            self.update(value.isoformat())
            self.update(value.fold)
        elif isinstance(value, date):
            self.token(b"date", value.isoformat().encode())
        elif isinstance(value, timedelta):
            self.token(b"timedelta")
            self.update((value.days, value.seconds, value.microseconds))
        else:
            raise TypeError("unsupported signature value type: " + type(value).__module__ + "." + type(value).__qualname__)


@lru_cache(maxsize=4096)
def _string_key_digest(key):
    """重复的财务字段名只编码一次；缓存不参与数据签名，也不缓存可变值。"""
    value = _Signature()
    value.update(key)
    return value.hash.digest()


def signature(parts):
    """保留类型、schema与序列顺序；mapping顺序无关，未知对象一律拒绝。"""
    if not isinstance(parts, Mapping):
        raise TypeError("unsupported signature root: mapping required")
    value = _Signature()
    value.update(parts)
    return value.hash.hexdigest()


def _plain_json(value):
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is list:
        for item in value:
            _plain_json(item)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _plain_json(item)
        return
    raise ValueError("checkpoint payload requires finite plain JSON values")


def _json_bytes(value):
    _plain_json(value)
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CheckpointError("checkpoint JSON contains duplicate keys")
        result[key] = value
    return result


def _read_json(path):
    try:
        def invalid_constant(value):
            raise ValueError("nonfinite JSON constant")
        return json.loads(path.read_bytes(), object_pairs_hook=_unique_pairs, parse_constant=invalid_constant)
    except (OSError, UnicodeError, ValueError):
        raise CheckpointError("checkpoint JSON is missing or invalid") from None


def _digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _component(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,180}", value):
        raise CheckpointError("checkpoint account id must be one safe path component")
    return value


def _relative(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise CheckpointError("checkpoint artifact path is invalid")
    path = PurePosixPath(value)
    if path.is_absolute() or path.as_posix() != value or any(part in {".", ".."} for part in path.parts):
        raise CheckpointError("checkpoint artifact path escapes its package")
    return path


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class CheckpointStore:
    """root/run_signature/account_id；.partial目录不构成完成点，损坏final显式报错。"""

    def __init__(self, root, signature):
        if not isinstance(signature, str) or not re.fullmatch(r"[0-9a-f]{64}", signature):
            raise CheckpointError("checkpoint run signature must be a SHA256 hex digest")
        self.root = Path(root).resolve()
        self.run_signature = signature
        self.namespace = self.root / signature

    def _directory(self, account_id):
        account_id = _component(account_id)
        if self.namespace.is_symlink() or self.namespace.exists() and not self.namespace.is_dir():
            raise CheckpointError("checkpoint namespace must be a real directory")
        target = self.namespace / account_id
        if target.is_symlink() or target.exists() and not target.is_dir():
            raise CheckpointError("checkpoint account must be a real directory")
        return target

    def _inventory(self, directory, account_id):
        files = {}
        for path in directory.rglob("*"):
            if path.is_symlink():
                raise CheckpointError("checkpoint symlinks are not allowed")
            relative = path.relative_to(directory).as_posix()
            _relative(relative)
            if path.is_file():
                if (relative not in {"ready.json", "payload.json"}
                        and not relative.startswith("raw/" + account_id + "/")):
                    raise CheckpointError("checkpoint contains an unexpected artifact")
                files[relative] = path
            elif not path.is_dir():
                raise CheckpointError("checkpoint contains a non-file artifact")
        raw = directory / "raw" / account_id
        if not raw.is_dir():
            raise CheckpointError("checkpoint requires a private raw account directory")
        for name in REQUIRED_TABLES:
            if sum((raw / (name + suffix)).is_file() for suffix in (".csv", ".csv.gz")) != 1:
                raise CheckpointError("checkpoint requires one complete raw table: " + name)
        return files

    def load(self, account_id):
        target = self._directory(account_id)
        if not target.exists():
            return None
        ready = target / "ready.json"
        if ready.is_symlink():
            raise CheckpointError("checkpoint ready manifest cannot be a symlink")
        manifest = _read_json(ready)
        if (not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION
                or manifest.get("kind") != KIND or manifest.get("status") != READY_STATUS
                or manifest.get("run_signature") != self.run_signature or manifest.get("account_id") != account_id
                or manifest.get("payload_path") != "payload.json" or not isinstance(manifest.get("files"), list)):
            raise CheckpointError("checkpoint ready identity or schema mismatch")
        files = self._inventory(target, account_id)
        declared = {}
        try:
            for item in manifest["files"]:
                if not isinstance(item, dict):
                    raise CheckpointError("checkpoint file entry must be an object")
                relative = item.get("path")
                _relative(relative)
                if relative == "ready.json" or relative in declared or relative not in files:
                    raise CheckpointError("checkpoint artifact list is ambiguous or incomplete")
                if (type(item.get("size")) is not int or item["size"] < 0
                        or not isinstance(item.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])):
                    raise CheckpointError("checkpoint artifact checksum is invalid")
                path = files[relative]
                if path.stat().st_size != item["size"] or _digest(path) != item["sha256"]:
                    raise CheckpointError("checkpoint artifact size or checksum mismatch")
                declared[relative] = item
        except OSError:
            raise CheckpointError("checkpoint artifact could not be read") from None
        if set(files) != set(declared) | {"ready.json"} or "payload.json" not in declared:
            raise CheckpointError("checkpoint file inventory mismatch")
        if manifest.get("payload_sha256") != declared["payload.json"]["sha256"]:
            raise CheckpointError("checkpoint payload checksum mismatch")
        payload = _read_json(files["payload.json"])
        if type(payload) is not dict:
            raise CheckpointError("checkpoint payload must be a plain JSON object")
        _plain_json(payload)
        return dict(payload=payload, raw=target / "raw" / account_id)

    def save(self, account_id, payload, exporter):
        """调用方审计通过后导出全部账本；ready包以同文件系统rename一次提交。"""
        target = self._directory(account_id)
        if type(payload) is not dict:
            raise CheckpointError("checkpoint payload must be a plain JSON object")
        payload_bytes = _json_bytes(payload)
        if not callable(exporter):
            raise CheckpointError("checkpoint exporter must be callable")
        existing = self.load(account_id)
        if existing is not None:
            if _json_bytes(existing["payload"]) != payload_bytes:
                raise CheckpointError("checkpoint existing payload mismatch")
            return existing
        self.namespace.mkdir(parents=True, exist_ok=True)
        self._directory(account_id)
        temporary = Path(tempfile.mkdtemp(prefix=".partial-" + account_id + "-", dir=self.namespace))
        try:
            exporter(temporary)
            if (temporary / "payload.json").exists() or (temporary / "ready.json").exists():
                raise CheckpointError("checkpoint exporter must only write raw account artifacts")
            with (temporary / "payload.json").open("xb") as stream:
                stream.write(payload_bytes)
                stream.flush()
                os.fsync(stream.fileno())
            files = self._inventory(temporary, account_id)
            artifacts = []
            for relative, path in sorted(files.items()):
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
                artifacts.append(dict(path=relative, size=path.stat().st_size, sha256=_digest(path)))
            manifest = dict(schema_version=SCHEMA_VERSION, kind=KIND, status=READY_STATUS,
                run_signature=self.run_signature, account_id=account_id, payload_path="payload.json",
                payload_sha256=hashlib.sha256(payload_bytes).hexdigest(), files=artifacts)
            with (temporary / "ready.json").open("xb") as stream:
                stream.write(_json_bytes(manifest))
                stream.flush()
                os.fsync(stream.fileno())
            for directory in sorted((p for p in temporary.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
                _sync_directory(directory)
            _sync_directory(temporary)
            try:
                temporary.rename(target)
            except OSError as error:
                if error.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise
                existing = self.load(account_id)
                if existing is None or _json_bytes(existing["payload"]) != payload_bytes:
                    raise CheckpointError("checkpoint concurrent commit mismatch") from None
                return existing
            _sync_directory(self.namespace)
            return self.load(account_id)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary, ignore_errors=True)
