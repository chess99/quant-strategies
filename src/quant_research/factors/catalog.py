"""因子候选目录：验证研究身份和数据合同，不执行因子或推断投资有效性。"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Mapping
from urllib.parse import urlsplit


DEFAULT_CATALOG = Path(__file__).resolve().parents[3] / "studies/factor-research/catalog.json"
ROLES = frozenset({"alpha", "risk", "cost", "context"})
STATUSES = frozenset({"registered", "data-blocked", "implemented-unvalidated"})
DIRECTIONS = frozenset({"positive", "negative", "unknown", "not-applicable"})
SOURCE_KINDS = frozenset({"primary-paper", "open-source", "own-hypothesis"})
SOURCE_RELATIONSHIPS = frozenset({
    "definition", "adaptation", "implementation-reference", "hypothesis-inspiration",
})
REQUIRED_FACTOR_FIELDS = frozenset({
    "id", "version", "name", "family", "factor_role", "formula", "required_fields",
    "availability", "expected_direction", "sources", "status", "implementation", "parameters",
    "batch", "blocked_by",
})
AVAILABILITY_FIELDS = ("observation", "available_at", "earliest_execution", "missing_policy")
_ID = re.compile(r"[a-z][a-z0-9_]*\Z")
_FAMILY = re.compile(r"[a-z][a-z0-9-]*\Z")
_VERSION = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\Z")


class CatalogValidationError(ValueError):
    """候选身份、来源或输入合同不完整；不是投资检验失败。"""


def _fail(where: str, message: str) -> None:
    raise CatalogValidationError(f"{where}: {message}")


def _text(value: Any, where: str) -> None:
    if not isinstance(value, str) or not value.strip():
        _fail(where, "must be a non-empty string")


def _strings(value: Any, where: str, *, allow_empty: bool = False) -> None:
    if not isinstance(value, list) or (not value and not allow_empty):
        _fail(where, "must be a non-empty string list" if not allow_empty else "must be a list")
    for entry in value:
        _text(entry, where)
    if len(value) != len(set(value)):
        _fail(where, "must not contain duplicates")


def _json_value(value: Any, where: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail(where, "non-finite numeric value")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _json_value(item, f"{where}[{index}]")
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for key, item in value.items():
            _json_value(item, f"{where}.{key}")
        return
    _fail(where, "must contain only JSON values")


def validate_catalog(payload: Mapping[str, Any]) -> None:
    """校验元数据；不联网、读取行情、执行公式或访问标签。"""
    if not isinstance(payload, dict):
        _fail("catalog", "must be an object")
    if type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
        _fail("schema_version", "unsupported schema")
    _text(payload.get("catalog_id"), "catalog_id")
    if payload.get("evidence_scope") != "candidate-definitions-only":
        _fail("evidence_scope", "candidate metadata must not claim verified alpha")
    factors = payload.get("factors")
    if not isinstance(factors, list) or not factors:
        _fail("factors", "must be a non-empty list")
    identities: set[tuple[str, str]] = set()
    source_urls: dict[str, str | None] = {}
    for index, record in enumerate(factors):
        where = f"factors[{index}]"
        if not isinstance(record, dict):
            _fail(where, "must be an object")
        missing = REQUIRED_FACTOR_FIELDS.difference(record)
        if missing:
            _fail(where, "missing fields: " + ", ".join(sorted(missing)))
        for key in ("id", "version", "name", "family", "formula"):
            _text(record[key], f"{where}.{key}")
        if not _ID.fullmatch(record["id"]):
            _fail(f"{where}.id", "use lower snake_case identity")
        if not _VERSION.fullmatch(record["version"]):
            _fail(f"{where}.version", "use explicit major.minor.patch")
        if not _FAMILY.fullmatch(record["family"]):
            _fail(f"{where}.family", "use a stable lower kebab-case economic family")
        identity = (record["id"], record["version"])
        if identity in identities:
            _fail(where, f"duplicate factor identity {identity}")
        identities.add(identity)
        roles = record["factor_role"]
        if isinstance(roles, str):
            roles = [roles]
        _strings(roles, f"{where}.factor_role")
        if set(roles).difference(ROLES):
            _fail(f"{where}.factor_role", "unsupported role")
        if (not isinstance(record["expected_direction"], str)
                or record["expected_direction"] not in DIRECTIONS):
            _fail(f"{where}.expected_direction", "unsupported prior direction")
        if not isinstance(record["status"], str) or record["status"] not in STATUSES:
            _fail(f"{where}.status", "must retain an explicitly unvalidated candidate state")
        _strings(record["required_fields"], f"{where}.required_fields")
        availability = record["availability"]
        if not isinstance(availability, dict):
            _fail(f"{where}.availability", "must be an object")
        for key in AVAILABILITY_FIELDS:
            _text(availability.get(key), f"{where}.availability.{key}")
        implementation = record["implementation"]
        if not isinstance(implementation, dict):
            _fail(f"{where}.implementation", "must be an object")
        _text(implementation.get("operator"), f"{where}.implementation.operator")
        if (not isinstance(implementation.get("status"), str)
                or implementation["status"] not in {"pending", "implemented-unvalidated"}):
            _fail(f"{where}.implementation.status", "unsupported implementation state")
        if record["status"] == "implemented-unvalidated" and implementation["status"] != "implemented-unvalidated":
            _fail(f"{where}.implementation.status", "must agree with factor implementation state")
        parameters = record["parameters"]
        if not isinstance(parameters, dict):
            _fail(f"{where}.parameters", "must be an object")
        _json_value(parameters, f"{where}.parameters")
        for key in ("window", "min_history", "annualization", "skip"):
            if key in parameters:
                minimum = 0 if key == "skip" else 1
                if type(parameters[key]) is not int or parameters[key] < minimum:
                    _fail(f"{where}.parameters.{key}", f"must be an integer >= {minimum}")
        if record["batch"] is not None:
            _text(record["batch"], f"{where}.batch")
        _strings(record["blocked_by"], f"{where}.blocked_by", allow_empty=True)
        if record["status"] == "data-blocked":
            if not record["blocked_by"]:
                _fail(f"{where}.blocked_by", "data-blocked candidate needs a specific missing contract")
            if record["batch"] is not None:
                _fail(f"{where}.batch", "data-blocked candidate cannot enter an execution batch")
        elif record["blocked_by"]:
            _fail(f"{where}.blocked_by", "record missing data using the data-blocked state")
        sources = record["sources"]
        if not isinstance(sources, list) or not sources:
            _fail(f"{where}.sources", "must retain at least one source or declared own hypothesis")
        for n, source in enumerate(sources):
            source_where = f"{where}.sources[{n}]"
            if not isinstance(source, dict):
                _fail(source_where, "must be an object")
            for key in ("source_id", "title", "note"):
                _text(source.get(key), f"{source_where}.{key}")
            if not isinstance(source.get("kind"), str) or source["kind"] not in SOURCE_KINDS:
                _fail(f"{source_where}.kind", "unsupported source kind")
            if (not isinstance(source.get("relationship"), str)
                    or source["relationship"] not in SOURCE_RELATIONSHIPS):
                _fail(f"{source_where}.relationship", "declare definition, adaptation or inspiration")
            url = source.get("url")
            if not (url is None and source["kind"] == "own-hypothesis"):
                _text(url, f"{source_where}.url")
                try:
                    split = urlsplit(url)
                except ValueError as error:
                    raise CatalogValidationError(f"{source_where}.url: invalid public URL") from error
                if split.scheme not in {"https", "http"} or not split.netloc or split.username or split.password:
                    _fail(f"{source_where}.url", "must be a public HTTP(S) reference without credentials")
            source_id = source["source_id"]
            if source_id in source_urls and source_urls[source_id] != url:
                _fail(f"{source_where}.source_id", "one source_id must resolve to one URL")
            source_urls[source_id] = url
        _json_value(record, where)


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


@dataclass(frozen=True)
class FactorDefinition:
    """已通过元数据校验的候选，不意味着因子实现或投资检验通过。"""
    id: str
    version: str
    _record: Mapping[str, Any]

    def __getattr__(self, key: str) -> Any:
        try:
            return object.__getattribute__(self, "_record")[key]
        except KeyError as error:
            raise AttributeError(key) from error

    @property
    def factor_roles(self) -> tuple[str, ...]:
        value = self._record["factor_role"]
        return (value,) if isinstance(value, str) else value

    def as_dict(self) -> dict[str, Any]:
        return _thaw(self._record)


@dataclass(frozen=True)
class FactorCatalog:
    factors: tuple[FactorDefinition, ...]
    _document: Mapping[str, Any]

    def get(self, factor_id: str, version: str | None = None) -> FactorDefinition:
        matches = [f for f in self.factors if f.id == factor_id and (version is None or f.version == version)]
        if not matches:
            raise KeyError((factor_id, version))
        return max(matches, key=lambda f: tuple(map(int, f.version.split("."))))

    def for_batch(self, batch: str) -> tuple[FactorDefinition, ...]:
        return tuple(f for f in self.factors if f.batch == batch)

    def as_dict(self) -> dict[str, Any]:
        return _thaw(self._document)


def load_catalog(path: str | Path = DEFAULT_CATALOG) -> FactorCatalog:
    """读取并校验本地JSON；所有窗口、来源与阻断状态保留供后续审计。"""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_json_keys)
    except json.JSONDecodeError as error:
        raise CatalogValidationError("catalog: invalid JSON") from error
    validate_catalog(payload)
    document = _freeze(payload)
    factors = tuple(FactorDefinition(r["id"], r["version"], r) for r in document["factors"])
    return FactorCatalog(factors=factors, _document=document)


def _unique_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            _fail("catalog", f"duplicate JSON field: {key}")
        output[key] = value
    return output
