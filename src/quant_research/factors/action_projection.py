"""经独立typed approval的毛经济行动投影，不是成交或行情单位适配器。

来源审查本身不授权运行。每个获准条目必须绑定审查文件原始字节SHA，或字典的
canonical JSON SHA。输出actions必须与unresolved/uncertainty一起使用；它不承诺
输入历史完整、股份可卖、付款/税务正确，也不允许据此修改原价或市场成交量。
share_multiplier是相应合格持有人的比例数量，未被解释为全市场统一股份倍率。
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import numpy as np
import pandas as pd


KINDS = ("original", "cash", "reorganization")
PROOF_KEYS = ("frozen_schedule_scope_proof", "frozen_scope_proof")
CONDITION_KEYS = ("eligibility_no_acquisition_window", "eligibility_model_scope",
                  "eligibility_conditions", "eligibility_additional_conditions")
DATE_FIELDS = ("ex_date", "record_date", "pay_date", "share_available_date",
               "share_credit_date", "source_publication_date")
CASH_REASONS = frozenset({
    "local-vendor-cash-conflict", "local-vendor-share-conflict", "vendor-implemented-conflict",
    "independent-action-conflict", "independent-cash-amount-conflict", "independent-share-multiplier-conflict",
    "vendor-unknown-or-invalid-terms", "unmatched-vendor-action", "unmatched-local-action",
    "missing-pay-date", "missing-record-date", "missing-share-available-date", "pay-date-conflict",
    "record-date-conflict", "share-availability-date-conflict", "payment-before-ex-date",
    "stock_bonus_rate-conflict", "capital_conversion_rate-conflict",
})
VENDOR_REJECTION_REASONS = frozenset({
    "vendor-invalid-ex-date", "invalid-ex-date", "vendor-implemented-conflict",
    "vendor-unknown-or-invalid-terms", "unmatched-vendor-action", "missing-pay-date",
    "missing-record-date", "missing-share-available-date", "duplicate-action-version",
})
CANONICAL_FIELDS = frozenset({
    "symbol", "action_type", "ex_date", "record_date", "pay_date", "cash_per_share",
    "share_multiplier", "stock_bonus_rate", "capital_conversion_rate", "share_credit_date",
    "share_available_date", "entitlement_basis", "cash_tax_basis", "cash_unit", "cash_components",
    "gross_cash_per_10_pre_action_shares", "capital_conversion_per_10_pre_action_shares",
    "total_company_shares_before", "eligible_distribution_base_shares",
    "excluded_company_repurchase_shares", "source_ref", "source_publication_date", "quality_grade",
})


@dataclass(frozen=True)
class GrossActionProjection:
    actions: pd.DataFrame
    unresolved: list
    rejected_versions: list
    audit: dict
    uncertainty: list


def _unique_pairs(pairs):
    output = {}
    for key, value in pairs:
        if key in output:
            raise ValueError("duplicate JSON key in projection input")
        output[key] = value
    return output


def _read(source):
    if isinstance(source, Mapping):
        return deepcopy(dict(source))
    if isinstance(source, (str, Path)):
        return json.loads(Path(source).read_text(), object_pairs_hook=_unique_pairs,
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    raise ValueError("projection review/approval requires a dictionary or JSON file")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def review_digest(source):
    """只计算指纹，不创建或批准运行权限。文件绑定原字节，字典绑定canonical JSON。"""
    data = Path(source).read_bytes() if isinstance(source, (str, Path)) else _json(dict(source))
    return hashlib.sha256(data).hexdigest()


def _missing(value):
    return value is None or (not isinstance(value, (dict, list, tuple, str, np.ndarray))
                             and bool(pd.isna(value)))


def _plain(value):
    if _missing(value):
        return None
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return _plain(value.item())
    return value


def _day(value, *, nullable=False):
    if _missing(value):
        if nullable:
            return None
        raise ValueError("missing required action date")
    if isinstance(value, (bool, int, float, np.number)):
        raise ValueError("ambiguous numeric action date")
    try:
        stamp = pd.Timestamp(value)
        if pd.isna(stamp):
            raise ValueError
        if stamp.tzinfo is not None:
            stamp = stamp.tz_convert("Asia/Shanghai").tz_localize(None)
        return stamp.normalize().date().isoformat()
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("invalid action date") from error


def _symbol(value):
    text = str(value).strip().upper()
    if re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", text):
        text = text[-2:] + text[:6]
    if not re.fullmatch(r"(SH|SZ|BJ)\d{6}", text):
        raise ValueError("invalid action symbol")
    return text


def _key(row, field="ex_date"):
    return _symbol(row["symbol"]), _day(row.get(field), nullable=True)


def _event_id(kind, entry):
    if kind == "cash":
        identity = entry.get("id")
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError("cash review entry requires a stable nonempty id")
        return identity
    symbol, day = _key(entry, "vendor_event_date" if kind == "reorganization" else "ex_date")
    if day is None:
        raise ValueError("review event id needs a dated key")
    return symbol + "@" + day


def base_action_digest(row):
    """整行规范化指纹；缺失仍为未知，绝不与金额0合并或使用数值容差。"""
    value = deepcopy(dict(row))
    for field in DATE_FIELDS:
        if field in value:
            value[field] = _day(value[field], nullable=True)
    return hashlib.sha256(_json(_plain(value))).hexdigest()


def _number(value, *, positive=False):
    if value is None or isinstance(value, (bool, np.bool_)):
        raise ValueError("missing or invalid canonical amount")
    try:
        number = Decimal(str(value))
        if not number.is_finite() or number < 0 or (positive and number <= 0):
            raise ValueError
        return number
    except (InvalidOperation, ValueError, TypeError) as error:
        raise ValueError("missing or invalid canonical amount") from error


def _url(value):
    if not isinstance(value, str):
        raise ValueError("missing canonical source")
    parts = urlsplit(value)
    if parts.scheme not in {"https", "http"} or not parts.netloc or parts.username or parts.password:
        raise ValueError("invalid canonical source")
    return value


def _bound_sources(entry, source, kind):
    id_field, reference_field = (("id", "source_ids") if kind == "cash"
                                 else ("document_id", "source_document_ids"))
    documents = {}
    for row in source.get("source_documents", []):
        identity = row.get(id_field)
        if not isinstance(identity, str) or identity in documents:
            raise ValueError("duplicate or missing reviewed source id")
        documents[identity] = row
    ids = entry.get(reference_field, [])
    if not ids or any(identity not in documents for identity in ids):
        raise ValueError("projection source ids are not in reviewed documents")
    return [(_url(documents[identity].get("url", documents[identity].get("source_ref"))),
             _day(documents[identity].get("publication_date",
                  documents[identity].get("source_publication_date")))) for identity in ids]


def _canonical(entry, source):
    action = deepcopy(entry["canonical_action"])
    if not isinstance(action, dict) or set(action).difference(CANONICAL_FIELDS):
        raise ValueError("unsupported canonical field outside gross economic terms")
    if _key(action) != _key(entry) or action.get("cash_tax_basis") != "gross-before-tax":
        raise ValueError("canonical action key or gross basis mismatch")
    cash = _number(action.get("cash_per_share"))
    multiplier = _number(action.get("share_multiplier"), positive=True)
    bonus = _number(action.get("stock_bonus_rate"))
    capital = _number(action.get("capital_conversion_rate"))
    if multiplier != 1 + bonus + capital:
        raise ValueError("canonical share components do not sum exactly")
    if "cash_components" in action:
        components = action["cash_components"]
        if not isinstance(components, list) or not components or sum(
                (_number(item.get("cash_per_share")) for item in components), Decimal(0)) != cash:
            raise ValueError("canonical cash components do not sum exactly")
    record, ex = _day(action.get("record_date")), _day(action.get("ex_date"))
    if record >= ex:
        raise ValueError("canonical record date must precede ex date")
    available = _day(action.get("share_available_date"), nullable=True)
    if available is not None and available < ex:
        raise ValueError("canonical share availability contradicts ex date")
    sources = _bound_sources(entry, source, "cash")
    source_ref = _url(action.get("source_ref"))
    published = _day(action.get("source_publication_date"))
    if (source_ref, published) not in sources:
        raise ValueError("canonical source or publication date is not reviewed")
    return action


def _rows(table):
    return deepcopy(table.to_dict("records") if isinstance(table, pd.DataFrame) else list(table))


def _raw_json(value):
    try:
        return _json(value) if isinstance(value, dict) else None
    except (TypeError, ValueError):
        return None


def project_gross_actions(base_actions, unresolved_candidates, *, original_review, cash_review,
                          reorganization_review, approval):
    """仅投影四类已定义操作，所有未知版本和资格/时间路径继续保留。

    approval格式为schema_version=1、scope=gross-economic-information，reviews中
    original/cash/reorganization各有sha256及allowed_entry_ids。cash使用来源id；
    另两类使用SYMBOL@日期。source-only runtime_projection_approved字段不授运行权。
    base_revisions只能用operation=remove-exact-base-action、review=reorganization、
    entry_id与base_action_sha256授权精确base行删除。它不是全证券或全日期豁免。
    """
    sources = dict(zip(KINDS, (original_review, cash_review, reorganization_review)))
    payloads = {kind: _read(source) for kind, source in sources.items()}
    digests = {kind: review_digest(source) for kind, source in sources.items()}
    entries = {}
    for kind, payload in payloads.items():
        if type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
            raise ValueError("unsupported review schema")
        rows = payload.get("entries" if kind == "cash" else "events", [])
        entries[kind] = {}
        for entry in rows:
            identity = _event_id(kind, entry)
            if identity in entries[kind]:
                raise ValueError("duplicate review entry id")
            entries[kind][identity] = entry
    if approval is None:
        raise ValueError("independent typed approval is required")
    permit = _read(approval)
    if permit.get("scope") != "gross-economic-information":
        raise ValueError("approval scope must be gross-economic-information")
    if type(permit.get("schema_version")) is not int or permit["schema_version"] != 1:
        raise ValueError("unsupported approval schema")
    allowed = {}
    for kind in KINDS:
        declaration = permit.get("reviews", {}).get(kind, {})
        if declaration.get("sha256") != digests[kind]:
            raise ValueError("review hash mismatch: " + kind)
        ids = declaration.get("allowed_entry_ids")
        if (not isinstance(ids, list) or any(not isinstance(item, str) for item in ids)
                or len(ids) != len(set(ids)) or set(ids).difference(entries[kind])):
            raise ValueError("approval has unknown or duplicate entry id: " + kind)
        allowed[kind] = set(ids)

    actions = _rows(base_actions)
    keys = [_key(row) for row in actions]
    if any(day is None for _, day in keys) or len(set(keys)) != len(keys):
        raise ValueError("missing or duplicate base action event")
    action_map = dict(zip(keys, actions))
    unresolved, rejected, uncertainty = _rows(unresolved_candidates), [], []
    replaced, condition_keys, removed_base = [], [], set()
    revisions = permit.get("base_revisions", [])
    if not isinstance(revisions, list):
        raise ValueError("base revisions must be a list")
    for revision in revisions:
        identity = revision.get("entry_id")
        if (revision.get("review") != "reorganization"
                or revision.get("operation") != "remove-exact-base-action"
                or identity not in allowed["reorganization"]):
            raise ValueError("base revision is not separately approved")
        entry = entries["reorganization"][identity]
        key = _key(entry, "vendor_event_date")
        if (entry.get("classification") != "third-party-capitalization" or key not in action_map
                or base_action_digest(action_map[key]) != revision.get("base_action_sha256")):
            raise ValueError("exact base action revision mismatch")
        del action_map[key]
        removed_base.add(key)

    def note(kind, identity, key, reason):
        uncertainty.append(dict(kind=reason, review=kind, entry_id=identity,
                                symbol=key[0], ex_date=key[1], review_sha256=digests[kind]))

    def flag(key, reason):
        problems = [row for row in unresolved if _key(row) == key]
        if not problems:
            problems = [dict(symbol=key[0], ex_date=key[1], reasons=[], vendor_versions=[])]
            unresolved.extend(problems)
        for problem in problems:
            problem["reasons"] = list(dict.fromkeys(problem.get("reasons", []) + [reason]))
        return problems

    def reject_raw(kind, identity, key, signatures):
        nonlocal unresolved
        fingerprints = {_raw_json(row) for row in signatures}
        if not fingerprints or None in fingerprints:
            raise ValueError("raw rejection requires complete JSON dictionaries")
        output = []
        for problem in unresolved:
            if _key(problem) != key:
                output.append(problem)
                continue
            versions = problem.get("vendor_versions", [])
            retained, rejected_here = [], 0
            for version in versions:
                if _raw_json(version.get("raw")) in fingerprints:
                    rejected.append(dict(review=kind, entry_id=identity, symbol=key[0], ex_date=key[1],
                                         raw=deepcopy(version["raw"]), review_sha256=digests[kind]))
                    rejected_here += 1
                else:
                    retained.append(version)
            if not rejected_here:
                output.append(problem)
                continue
            problem["vendor_versions"] = retained
            covered = VENDOR_REJECTION_REASONS | (CASH_REASONS if key in removed_base else frozenset())
            other_problem = not set(problem.get("reasons", [])).issubset(covered)
            other_evidence = any(not _missing(problem.get(field)) for field in (
                "local_cash_per_share", "local_share_multiplier", "independent_cash_per_share",
                "independent_share_multiplier")) and key not in removed_base
            if retained or key in action_map or other_problem or other_evidence:
                output.append(problem)
        unresolved = output

    for identity, entry in entries["cash"].items():
        key = _key(entry)
        if identity not in allowed["cash"]:
            if key in action_map or any(_key(row) == key for row in unresolved):
                note("cash", identity, key, "entry-not-approved")
                flag(key, "entry-not-approved")
            continue
        if entry.get("canonical_action") is None:
            if entry.get("disposition") != "reject-exact-vendor-row-as-ordinary-distribution":
                raise ValueError("unsupported cash projection disposition")
            _bound_sources(entry, payloads["cash"], "cash")
            reject_raw("cash", identity, key, entry.get("observed_inputs", {}).get("raw_vendor_versions", []))
            continue
        if entry.get("disposition") not in {"replace-one-combined-event-from-official-original",
                                             "replace-full-terms-from-official-original"}:
            raise ValueError("unsupported canonical cash disposition")
        canonical = _canonical(entry, payloads["cash"])
        action_map[key] = {**action_map.get(key, {}), **canonical,
                           "gross_projection_status": "canonical-reviewed",
                           "gross_projection_entry_id": identity,
                           "gross_projection_review_sha256": digests["cash"]}
        unresolved = [row for row in unresolved if _key(row) != key
                      or not set(row.get("reasons", [])).issubset(CASH_REASONS)]
        replaced.append(identity)

    for identity, entry in entries["reorganization"].items():
        key = _key(entry, "vendor_event_date")
        if entry.get("classification") != "third-party-capitalization":
            known = {field: deepcopy(entry[field]) for field in ("ordinary_holder", "dates", "no_ex_rights",
                "timing_evidence", "source_document_ids", "integration") if field in entry}
            matching = [row for row in unresolved if _key(row) == key]
            if not matching:
                matching = [dict(symbol=key[0], ex_date=key[1], reasons=[], vendor_versions=[])]
                unresolved.extend(matching)
            for problem in matching:
                problem["reasons"] = list(dict.fromkeys(problem.get("reasons", [])
                    + ["conditional-source-not-runtime-projected"]))
                problem["known_source_evidence"] = known
            note("reorganization", identity, key, "conditional-source-not-runtime-projected")
            continue
        if identity not in allowed["reorganization"]:
            if key in action_map or any(_key(row) == key for row in unresolved):
                note("reorganization", identity, key, "entry-not-approved")
                flag(key, "entry-not-approved")
            continue
        if str(entry.get("ordinary_holder", {}).get("ordinary_new_share_increment")) != "0":
            raise ValueError("third-party rejection lacks ordinary-holder role evidence")
        _bound_sources(entry, payloads["reorganization"], "reorganization")
        reject_raw("reorganization", identity, key, entry.get("raw_vendor_signatures", []))
        if key in action_map:
            problems = [row for row in unresolved if _key(row) == key]
            if not problems:
                problems = [dict(symbol=key[0], ex_date=key[1], reasons=[], vendor_versions=[])]
                unresolved.extend(problems)
            for problem in problems:
                problem["reasons"] = list(dict.fromkeys(problem.get("reasons", [])
                    + ["base-action-revision-not-approved"]))
            note("reorganization", identity, key, "base-action-revision-not-approved")

    for identity, entry in entries["original"].items():
        if not any(field in entry for field in CONDITION_KEYS):
            continue
        key = _key(entry)
        if identity not in allowed["original"]:
            if key in action_map:
                note("original", identity, key, "conditional-metadata-not-approved")
                flag(key, "conditional-metadata-not-approved")
            continue
        if key not in action_map:
            note("original", identity, key, "conditional-base-action-missing")
            continue
        condition_source = _url(entry.get("source_ref"))
        condition_published = _day(entry.get("source_publication_date"))
        action_map[key].update({field: deepcopy(entry[field]) for field in CONDITION_KEYS if field in entry})
        action_map[key]["conditional_entitlement"] = True
        action_map[key]["condition_source_ref"] = condition_source
        action_map[key]["condition_source_publication_date"] = condition_published
        condition_keys.append(identity)
    output = []
    for key, row in sorted(action_map.items(), key=lambda item: (item[0][1], item[0][0])):
        for field in PROOF_KEYS:
            row.pop(field, None)
        row["symbol"] = key[0]
        for field in DATE_FIELDS:
            if field in row:
                day = _day(row[field], nullable=True)
                row[field] = pd.Timestamp(day) if day is not None else pd.NaT
        output.append(row)
    columns = list(dict.fromkeys([field for row in output for field in row]
                   + ["symbol", "ex_date", "record_date", "cash_per_share", "share_multiplier", "source_ref"]))
    for problem in unresolved:
        key = _key(problem)
        uncertainty.append(dict(kind="unresolved-input", symbol=key[0], ex_date=key[1],
            record_date=_plain(problem.get("record_date")), reasons=deepcopy(problem.get("reasons", []))))
    return GrossActionProjection(pd.DataFrame(output, columns=columns), unresolved, rejected,
        dict(scope="gross-economic-information", review_sha256=digests,
             canonical_replacement_ids=replaced, reattached_condition_ids=condition_keys,
             removed_base_action_count=len(removed_base), rejected_version_count=len(rejected),
             unresolved_count=len(unresolved), market_price_or_volume_units_modified=False,
             holder_multiplier_is_not_global_market_multiplier=True,
             execution_or_tax_approval=False, other_account_frozen_proof_used=False), uncertainty)
