"""目录测试验证研究身份、可得日合同及未验证状态，不检验投资收益。"""
import copy
import json
from pathlib import Path

import pytest

from quant_research.factors.catalog import (
    CatalogValidationError,
    load_catalog,
    validate_catalog,
)


ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "studies/factor-research/catalog.json"


def candidate():
    return {
        "id": "amount_cv_20",
        "version": "1.0.0",
        "name": "20日成交额变异系数",
        "family": "trading-activity",
        "factor_role": "alpha",
        "formula": "sample_std(amount_cny,20)/mean(amount_cny,20)",
        "required_fields": ["amount_cny"],
        "availability": {
            "observation": "观察日收盘后",
            "available_at": "最后一条所需输入实际可见时点",
            "earliest_execution": "严格晚于信息可用时点的可交易时段",
            "missing_policy": "缺历史或非正分母保留缺失并记录原因",
        },
        "expected_direction": "unknown",
        "sources": [{
            "source_id": "hou-qiao-zhang-2024",
            "title": "Finding Anomalies in China，2024年8月稿",
            "url": "https://eng.pbcsf.tsinghua.edu.cn/dfiles/wp6.pdf",
            "kind": "primary-paper",
            "relationship": "adaptation",
            "note": "方向和本地窗口是待验证改写，不继承论文业绩。",
        }],
        "status": "registered",
        "implementation": {"operator": "amount_cv", "status": "pending"},
        "parameters": {"window": 20},
        "batch": "initial-daily-income",
        "blocked_by": [],
    }


def document(*factors):
    return {
        "schema_version": 1,
        "catalog_id": "factor-research",
        "evidence_scope": "candidate-definitions-only",
        "factors": list(factors or [candidate()]),
    }


def test_tracked_catalog_registers_breadth_without_claiming_alpha():
    catalogue = load_catalog(CATALOG_PATH)
    assert 50 <= len(catalogue.factors) <= 100
    assert len({factor.family for factor in catalogue.factors}) >= 8
    initial = catalogue.for_batch("initial-daily-income")
    assert 10 <= len(initial) <= 20
    assert all(f.status != "data-blocked" for f in initial)
    assert all(f.implementation["status"] in {"pending", "implemented-unvalidated"}
               for f in catalogue.factors)
    blocked = [f for f in catalogue.factors if f.status == "data-blocked"]
    assert blocked and all(f.blocked_by for f in blocked)
    assert {role for f in catalogue.factors for role in f.factor_roles} == {"alpha", "risk", "cost", "context"}


def test_load_catalog_preserves_metadata_and_supports_explicit_versions(tmp_path):
    older, newer = candidate(), candidate()
    newer["version"] = "1.1.0"
    newer["batch"] = None
    p = tmp_path / "catalog.json"
    p.write_text(json.dumps(document(older, newer)), encoding="utf-8")
    catalogue = load_catalog(p)
    assert catalogue.get("amount_cv_20").version == "1.1.0"
    assert catalogue.get("amount_cv_20", "1.0.0").batch == "initial-daily-income"
    assert catalogue.as_dict() == document(older, newer)
    with pytest.raises(KeyError):
        catalogue.get("missing")
    with pytest.raises(KeyError):
        catalogue.get("amount_cv_20", "2.0.0")


def test_duplicate_identity_is_rejected_but_same_family_windows_are_allowed():
    with pytest.raises(CatalogValidationError, match="duplicate"):
        validate_catalog(document(candidate(), candidate()))
    other = candidate()
    other.update(id="amount_cv_63", parameters={"window": 63})
    validate_catalog(document(candidate(), other))


@pytest.mark.parametrize("field", [
    "id", "version", "family", "factor_role", "formula", "required_fields",
    "availability", "expected_direction", "sources", "status", "implementation", "parameters",
])
def test_missing_research_contract_fields_are_rejected(field):
    f = candidate()
    del f[field]
    with pytest.raises(CatalogValidationError, match=field):
        validate_catalog(document(f))


@pytest.mark.parametrize("field,value", [
    ("id", "Bad ID"), ("version", "latest"), ("family", ""),
    ("factor_role", "proven-alpha"), ("expected_direction", "winner"),
    ("status", "validated-alpha"), ("required_fields", []),
    ("required_fields", ["amount_cny", "amount_cny"]), ("formula", ""),
    ("parameters", {"window": -20}), ("parameters", {"window": True}),
    ("parameters", {"window": float("nan")}),
])
def test_invalid_contract_values_are_rejected(field, value):
    f = candidate()
    f[field] = value
    with pytest.raises(CatalogValidationError):
        validate_catalog(document(f))


def test_data_blocked_candidates_are_retained_but_not_added_to_execution_batch():
    f = candidate()
    f.update(status="data-blocked", batch=None, blocked_by=["可信原始资产负债表缺失"])
    validate_catalog(document(f))
    f["blocked_by"] = []
    with pytest.raises(CatalogValidationError, match="blocked_by"):
        validate_catalog(document(f))
    f["blocked_by"] = ["缺失字段"]
    f["batch"] = "initial-daily-income"
    with pytest.raises(CatalogValidationError, match="batch"):
        validate_catalog(document(f))


def test_source_urls_and_relationships_cannot_imply_unread_or_exact_replication():
    f = candidate()
    f["sources"][0]["url"] = "file:///private/cache.json"
    with pytest.raises(CatalogValidationError, match="url"):
        validate_catalog(document(f))
    f = candidate()
    f["sources"][0]["relationship"] = "guaranteed-replication"
    with pytest.raises(CatalogValidationError, match="relationship"):
        validate_catalog(document(f))


def test_availability_must_include_causal_execution_and_missing_contracts():
    f = candidate()
    del f["availability"]["earliest_execution"]
    with pytest.raises(CatalogValidationError, match="earliest_execution"):
        validate_catalog(document(f))


@pytest.mark.parametrize("field", ["expected_direction", "status"])
def test_invalid_enum_shapes_raise_the_catalog_error(field):
    f = candidate()
    f[field] = {"invalid": "shape"}
    with pytest.raises(CatalogValidationError, match=field):
        validate_catalog(document(f))


def test_multi_role_metadata_and_repeated_source_identity_are_consistent(tmp_path):
    f = candidate()
    f["factor_role"] = ["alpha", "cost"]
    p = tmp_path / "catalog.json"
    p.write_text(json.dumps(document(f)), encoding="utf-8")
    assert load_catalog(p).get("amount_cv_20").factor_roles == ("alpha", "cost")
    other = copy.deepcopy(f)
    other["id"] = "amount_cv_63"
    other["sources"][0]["url"] = "https://example.org/different-source"
    with pytest.raises(CatalogValidationError, match="source_id"):
        validate_catalog(document(f, other))


def test_loader_rejects_duplicate_json_fields_instead_of_silently_taking_last(tmp_path):
    p = tmp_path / "catalog.json"
    p.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
    with pytest.raises(CatalogValidationError, match="duplicate JSON"):
        load_catalog(p)


def test_loading_does_not_mutate_input_or_drop_optional_research_metadata(tmp_path):
    f = candidate()
    f["research_note"] = "同族窗口用于敏感性研究，不算独立经济机制。"
    doc = document(f)
    original = copy.deepcopy(doc)
    p = tmp_path / "catalog.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    catalogue = load_catalog(p)
    copied = catalogue.as_dict()
    copied["factors"][0]["parameters"]["window"] = 999
    assert catalogue.get("amount_cv_20").parameters["window"] == 20
    assert doc == original
    assert catalogue.as_dict()["factors"][0]["research_note"] == f["research_note"]


@pytest.mark.parametrize("change", [
    {"schema_version": 99}, {"evidence_scope": "verified-alpha"}, {"factors": []},
])
def test_document_schema_and_evidence_scope_are_explicit(change):
    doc = document()
    doc.update(change)
    with pytest.raises(CatalogValidationError):
        validate_catalog(doc)
