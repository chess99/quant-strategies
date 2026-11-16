"""将一条精确非稀释补偿源重分类为强制股份信用输入；不修改行情或普通行动。"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import pandas as pd

from quant_research.share_credits import (normalize_events, ELIGIBILITY_ROLE,
    RECOGNITION_POLICY, SETTLEMENT_BASIS, TAX_BASIS)


ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = {"floor-reserve20": ("floor", ".20"), "floor-reserve0": ("floor", "0"),
             "ceil-reserve20": ("ceil", ".20"), "ceil-reserve0": ("ceil", "0")}


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def row_sha(row):
    return _sha(json.dumps(row, sort_keys=True, ensure_ascii=False, default=str).encode())


def validate_source(review, cache_dir, originals):
    if review.get("changes_strategy_rules") is not False:
        raise ValueError("compensation cannot change investment rules")
    facts, model = review["source_facts"], review["model_assumptions"]
    if (facts["shares_created"] is not False or facts["total_issued_share_capital_changes"] is not False
            or model["recognition_policy"] != RECOGNITION_POLICY or model["settlement_basis"] != SETTLEMENT_BASIS
            or model["market_price_scale"] != 1 or model["share_unit_scale"] != 1
            or model["recipient_nontrading_transfer_fee_cny"] != 0
            or model["primary_tax_reserve_scenario_selection"] != "floor-reserve20"):
        raise ValueError("unsupported or unregistered compensation classification")
    declared = {row["id"]: (row["quantity_rounding"], str(row["income_tax_reserve_rate"])) for row in model["accounting_scenarios"]}
    if set(declared) != set(SCENARIOS):
        raise ValueError("all four predeclared accounting scenarios are required")
    from decimal import Decimal
    if any(declared[key][0] != value[0] or Decimal(declared[key][1]) != Decimal(value[1]) for key, value in SCENARIOS.items()):
        raise ValueError("accounting scenarios conflict with the predeclared policies")
    binding = facts["vendor_binding"]; request = binding["request"]
    key = _sha(json.dumps(request, sort_keys=True).encode())
    if (request != dict(api_name="dividend", params={"ts_code": "600785.SH"}, fields="")
            or key != binding["request_sha256"] or facts["symbol"] != "SH600785"):
        raise ValueError("compensation source must bind the exact reviewed public request")
    payload = (Path(cache_dir) / (key + ".json")).read_bytes()
    if _sha(payload) != binding["cache_sha256"]:
        raise ValueError("compensation cache fingerprint changed")
    cached = json.loads(payload)
    if any(cached.get(k) != v for k, v in request.items()) or cached.get("status") != "success":
        raise ValueError("compensation request/status mismatch")
    fields, items = cached["response_fields"], cached["items"]
    if len(fields) != len(set(fields)) or len(items) != binding["cache_row_count"] or any(len(row) != len(fields) for row in items):
        raise ValueError("compensation cache shape changed")
    rows = [dict(zip(fields, row)) for row in items]; raw = binding["raw_row"]
    index = binding["cache_row_index_zero_based"]
    if (index < 0 or index >= len(rows) or rows[index] != raw or row_sha(raw) != binding["raw_row_sha256"]
            or sum(row_sha(row) == binding["raw_row_sha256"] for row in rows) != 1
            or raw.get("ex_date") is not None or raw.get("cash_div") != 0 or raw.get("cash_div_tax") != 0
            or pd.to_datetime(raw.get("record_date"), format="%Y%m%d") != pd.Timestamp(facts["record_date"])):
        raise ValueError("compensation row is not the unique approved undated source")
    for document in facts["documents"]:
        url = urlsplit(document["url"])
        if (url.scheme != "https" or url.hostname != "static.cninfo.com.cn" or url.username or url.password
                or not re.fullmatch(r"/finalpage/\d{4}-\d{2}-\d{2}/\d+\.PDF", url.path)
                or url.path.split("/")[2] != document["published_on"]
                or Path(document["file"]).name != document["file"]):
            raise ValueError("unapproved compensation official document")
        original = (Path(originals) / document["file"]).read_bytes()
        if not original.startswith(b"%PDF-") or _sha(original) != document["sha256"]:
            raise ValueError("compensation official fingerprint mismatch")
    return facts, binding


def project(inputs, review_path, cache_dir, originals, scenario):
    if scenario not in SCENARIOS:
        raise ValueError("unregistered compensation accounting scenario")
    review_path = Path(review_path).resolve(); review = json.loads(review_path.read_text())
    facts, binding = validate_source(review, cache_dir, originals)
    matches = []
    for i, candidate in enumerate(inputs.unresolved_actions):
        versions = candidate.get("vendor_versions", [])
        if (candidate.get("symbol") != facts["symbol"] or candidate.get("ex_date") is not None
                or candidate.get("record_date") != facts["record_date"]
                or candidate.get("reasons") != ["vendor-invalid-ex-date"] or len(versions) != 1):
            continue
        version = versions[0]
        if (version.get("raw") == binding["raw_row"] and row_sha(version["raw"]) == binding["raw_row_sha256"]
                and version.get("cache_file") == binding["request_sha256"] + ".json"
                and version.get("cache_row_index_zero_based") == binding["cache_row_index_zero_based"]):
            matches.append(i)
    if len(matches) != 1 or getattr(inputs, "share_credit_events", None) is not None:
        raise ValueError("compensation must reclassify exactly one candidate once")
    actions = inputs.actions
    if len(actions) and "record_date" in actions:
        conflict = actions.symbol.eq(facts["symbol"]) & pd.to_datetime(actions.record_date).eq(pd.Timestamp(facts["record_date"]))
        if (conflict & actions.share_multiplier.ne(1)).any():
            raise ValueError("compensation may already be incorrectly embedded in ordinary actions")
    rounding, reserve = SCENARIOS[scenario]
    final_terms = facts["early_ratio_knowledge_boundary"]["exact_gift_denominator_directly_labeled_in_inspected_original_on"]
    implementation = next(doc for doc in facts["documents"] if doc.get("announcement_number") == "2017-058")
    event = dict(event_id="600785-2017-compensation", kind="non-dilutive-compensation-transfer", symbol=facts["symbol"],
        record_date=facts["record_date"], definitive_terms_publication_date=final_terms,
        credit_date=facts["scheduled_credit_date"], share_available_date=facts["derived_available_date"],
        quantity_numerator=facts["quantity_numerator"], quantity_denominator=facts["quantity_denominator"],
        eligibility_role=ELIGIBILITY_ROLE, recognition_policy=RECOGNITION_POLICY, settlement_basis=SETTLEMENT_BASIS,
        quantity_rounding=rounding, income_tax_reserve_rate=reserve, income_tax_reserve_basis=TAX_BASIS,
        market_price_scale=1, share_unit_scale=1, recipient_transfer_fee_cny=0, source_ref=implementation["url"])
    normalized = normalize_events([event], inputs.calendar)
    remaining = deepcopy(inputs.unresolved_actions); remaining.pop(matches[0])
    inputs.share_credit_events = pd.DataFrame(normalized)
    inputs.unresolved_actions = remaining
    try:
        source = review_path.relative_to(ROOT).as_posix()
    except ValueError:
        source = review_path.name
    inputs.metadata["compensation_share_credit"] = dict(source=source, review_sha256=_sha(review_path.read_bytes()),
        projector_sha256=_sha(Path(__file__).read_bytes()), accounting_scenario=scenario,
        required_execution_ledger=True, reclassified_raw_row_sha256=binding["raw_row_sha256"],
        request_sha256=binding["request_sha256"], cache_sha256=binding["cache_sha256"],
        event_ids=[event["event_id"]], ordinary_actions_mutated=False, raw_bars_or_units_mutated=False,
        provider_values_mutated=False, no_pre_credit_nav_receivable=True,
        legal_tax_or_actual_allocation_certified=False)
    return inputs
