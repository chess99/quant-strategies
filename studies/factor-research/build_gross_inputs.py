"""离线恢复毛经济标签输入；未解条款保留为逐标签阻断，不运行IC或账户。"""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quant_research.data.store import ResearchDataStore, sha256_file
from quant_research.factors.action_projection import (
    CONDITION_KEYS, base_action_digest, project_gross_actions, review_digest,
)
from quant_research.paths import data_path

HERE = Path(__file__).resolve().parent
PREVIOUS = ROOT / "studies/personal-active-quant"
REVIEW_PATHS = dict(original=PREVIOUS / "inputs/h1-original-action-review.json",
    cash=HERE / "inputs/gross-cash-review.json",
    reorganization=HERE / "inputs/gross-reorganization-review.json")


def _read(value):
    return json.loads(Path(value).read_text()) if isinstance(value, (Path, str)) else value


def _load(name):
    spec = importlib.util.spec_from_file_location("factor_gross_" + name, PREVIOUS / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = result
    spec.loader.exec_module(result)
    return result


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, np.ndarray)):
        return [_plain(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.isoformat()
    if isinstance(value, np.generic):
        return _plain(value.item())
    if value is pd.NaT or value is pd.NA or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return value


def _day(value):
    if isinstance(value, (bool, int, float, np.number)):
        return pd.NaT
    stamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(stamp):
        return pd.NaT
    return stamp.tz_localize(None).normalize() if stamp.tzinfo else stamp.normalize()


EXECUTION_ONLY_REASONS = frozenset({
    "missing-pay-date", "pay-date-conflict", "payment-before-ex-date",
    "missing-share-available-date", "share-availability-date-conflict",
    "unknown-stock-bonus-tax-basis", "missing-stock-bonus-tax-basis",
})


def economic_unresolved(event):
    reasons = event.get("reasons")
    return not reasons or bool(set(reasons).difference(EXECUTION_ONLY_REASONS))


def effective_day(event):
    evidence = event.get("known_source_evidence") or {}
    if evidence.get("no_ex_rights") is True and not evidence.get("dates", {}).get("official_ex_date"):
        # 供应商定位键不是无除权/延迟分配的经济生效日。
        return pd.NaT
    return _day(event.get("ex_date"))


def action_records(frame):
    """稀疏DataFrame列不等于每条普通行动显式声明了未知条件。"""
    records = _plain(frame.to_dict("records"))
    for row in records:
        declared = (row.get("conditional_entitlement") is True
                    or any(row.get(key) is not None for key in CONDITION_KEYS))
        if not declared:
            for key in (*CONDITION_KEYS, "conditional_entitlement"):
                row.pop(key, None)
    return records


def make_selection(sources, base_actions, *, base_revision_keys=()):
    """供研究者明确选用已核证据；不会自动运行，也不凭分类自动删除base行。"""
    payloads = {key: _read(value) for key, value in sources.items()}
    ids = dict(original=[row["symbol"] + "@" + row["ex_date"]
                        for row in payloads["original"].get("events", [])
                        if any(field in row for field in CONDITION_KEYS)],
        cash=[row["id"] for row in payloads["cash"].get("entries", [])],
        reorganization=[row["symbol"] + "@" + row["vendor_event_date"]
                        for row in payloads["reorganization"].get("events", [])
                        if row["classification"] == "third-party-capitalization"])
    rows = base_actions.to_dict("records") if isinstance(base_actions, pd.DataFrame) else list(base_actions)
    by_key = {(row["symbol"], _day(row["ex_date"]).date().isoformat()): row for row in rows}
    revisions = []
    for symbol, day in base_revision_keys:
        identity = symbol + "@" + day
        if identity not in ids["reorganization"] or (symbol, day) not in by_key:
            raise ValueError("explicit base revision is not a reviewed third-party action")
        revisions.append(dict(operation="remove-exact-base-action", review="reorganization",
            entry_id=identity, base_action_sha256=base_action_digest(by_key[(symbol, day)])))
    return dict(schema_version=1, scope="gross-economic-information",
        selection_basis="Independent source review; research use only; no account or market-unit override.",
        reviews={kind: dict(sha256=review_digest(source), allowed_entry_ids=ids[kind])
                 for kind, source in sources.items()}, base_revisions=revisions)


def gate_unresolved_labels(labels, unresolved):
    """保留全网格。已知生效日仅影响跨日持有；未知日按登记资格界定潜在影响。"""
    result = labels.copy()
    for event in unresolved:
        if not economic_unresolved(event):
            continue
        same = result.symbol.eq(event["symbol"])
        start = result.label_start.dt.tz_localize(None).dt.normalize()
        end = result.label_end.dt.tz_localize(None).dt.normalize()
        ex, record = effective_day(event), _day(event.get("record_date"))
        if pd.notna(ex):
            affected = same & start.lt(ex) & end.ge(ex)
            reason = "unresolved_action_terms"
        elif pd.notna(record):
            # 登记日后买入的初始单位不取得旧持有人的分配；登记日前结束也不受影响。
            affected = same & start.le(record) & end.gt(record)
            reason = "unknown_action_effective_date"
        else:
            affected = same
            reason = "unbounded_action_uncertainty"
        affected &= result.status.ne("not_matured")
        for index in result.index[affected]:
            result.at[index, "reason_codes"] = tuple(dict.fromkeys(
                tuple(result.at[index, "reason_codes"]) + (reason,)))
        result.loc[affected, "status"] = "blocked"
        for field in ("gross_return", "ending_shares", "gross_cash_entitlement",
                      "locked_shares_at_exit", "unknown_availability_shares"):
            if field in result:
                result.loc[affected, field] = np.nan
        if "exit_tradability" in result:
            result.loc[affected, "exit_tradability"] = "not_evaluated"
    return result


def load_source_inputs(*, start="2018-01-02", end="2026-10-23", dividend_review=None):
    """复用已验单位和来源规则，不继承H1选股、资金、流动性或税务准入。"""
    market, vendor, independent_module = (_load(name) for name in
        ("h1_market", "h1_tushare", "h1_sina_actions"))
    store = ResearchDataStore()
    symbol_file = PREVIOUS / "inputs/h1-review.json"
    requested = _read(symbol_file)["symbols"]
    symbols = sorted(symbol[-2:] + symbol[:6] for symbol in requested)
    calendar_file = data_path("qlib/cn_data/calendars/day.txt")
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar_file.read_text().splitlines()))
    master = store.read_parquet("security_master")
    stocks = master.loc[master.asset_type.eq("stock")]
    raw = store.read_parquet("corporate_actions")
    independent = independent_module.load_sina_actions(
        data_path("quant-research/experiments/personal-active-quant/h1-sina-actions"))
    multipliers = market.local_action_share_multipliers(symbols=symbols, end=end)
    report = vendor.load_dividend_cache(
        data_path("quant-research/experiments/personal-active-quant/h1-tushare"), requested,
        start=pd.Timestamp(start).strftime("%Y%m%d"), end=pd.Timestamp(end).strftime("%Y%m%d"),
        share_multipliers=multipliers,
        review=dividend_review or PREVIOUS / "inputs/h1-dividend-review.json",
        cash_evidence=independent["cash_evidence"])
    local = market._prepare_actions(raw[raw.symbol.isin(symbols)], None, symbols, calendar[0], end)
    rec = market.reconcile_corporate_actions(local, report, symbols=symbols,
        start=calendar[0], end=end, independent_actions=independent["actions"])
    rec = market.apply_original_action_evidence(rec, _read(REVIEW_PATHS["original"]),
        symbols=symbols, start=calendar[0], end=end)
    lifecycle = market._lifecycle_events(stocks[stocks.symbol.isin(symbols)], start, end)
    provenance = dict(symbols_sha256=sha256_file(symbol_file), calendar_sha256=sha256_file(calendar_file),
        dividend_review_sha256=sha256_file(dividend_review or PREVIOUS / "inputs/h1-dividend-review.json"),
        review_sha256={kind: review_digest(path) for kind, path in REVIEW_PATHS.items()},
        source_request_history_complete_proven=report["complete_history_proven"],
        source_manifest_sha256={name: sha256_file(store.manifest_path(name))
                               for name in ("security_master", "corporate_actions")},
        dividend_request_status_counts=report["cache_status_counts"])
    return dict(reconciliation=rec, lifecycle=lifecycle, symbols=symbols,
                calendar=calendar, provenance=provenance)


def project_inputs(inputs, selection, *, start="2018-01-02", end="2026-10-23"):
    rec = inputs["reconciliation"]
    projection = project_gross_actions(rec["actions"], rec["unresolved_candidates"],
        original_review=REVIEW_PATHS["original"], cash_review=REVIEW_PATHS["cash"],
        reorganization_review=REVIEW_PATHS["reorganization"], approval=selection)
    actions = projection.actions
    actions = actions.loc[actions.ex_date.between(start, end)].copy()
    unresolved = []
    for row in projection.unresolved:
        ex, record = _day(row.get("ex_date")), _day(row.get("record_date"))
        if pd.notna(ex) and not pd.Timestamp(start) <= ex <= pd.Timestamp(end):
            continue
        if pd.isna(ex) and pd.notna(record) and (record < pd.Timestamp(start) or record > pd.Timestamp(end)):
            continue
        unresolved.append(row)
    # 此表只用于毛标签。未解经济键不准把base里的旧金额/倍率送入有效标签。
    blocked_keys = {(row["symbol"], _day(row.get("ex_date"))) for row in unresolved
                    if economic_unresolved(row) and pd.notna(_day(row.get("ex_date")))}
    mask = [(row.symbol, row.ex_date) in blocked_keys for row in actions.itertuples(index=False)]
    actions = actions.loc[~np.asarray(mask, dtype=bool)].copy()
    return dict(actions=actions, unresolved=unresolved, lifecycle=inputs["lifecycle"],
                projection_audit=projection.audit, rejected_versions=projection.rejected_versions,
                uncertainty=projection.uncertainty)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=HERE / "inputs/gross-action-selection.json")
    parser.add_argument("--output", type=Path,
        default=data_path("quant-research/experiments/factor-research/gross-inputs"))
    parser.add_argument("--inspect", action="store_true", help="仅查看未解键和base条款，不采用证据选用记录")
    parser.add_argument("--start", default="2018-01-02")
    parser.add_argument("--end", default="2026-10-23")
    parser.add_argument("--dividend-review", type=Path)
    args = parser.parse_args()
    inputs = load_source_inputs(start=args.start, end=args.end, dividend_review=args.dividend_review)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.inspect:
        payload = dict(unresolved=inputs["reconciliation"]["unresolved_candidates"],
                       actions=inputs["reconciliation"]["actions"].to_dict("records"))
        (args.output / "inspection.json").write_text(json.dumps(_plain(payload), ensure_ascii=False,
            indent=2, allow_nan=False) + "\n")
        print(json.dumps(dict(inspected_actions=len(payload["actions"]),
                              unresolved=len(payload["unresolved"]))))
        return
    bundle = project_inputs(inputs, args.selection, start=args.start, end=args.end)
    # 条件元数据等嵌套结构以JSON保留，不由parquet推断稀疏结构。
    for name in ("actions", "unresolved", "lifecycle", "rejected_versions"):
        values = bundle[name]
        if isinstance(values, pd.DataFrame):
            values = action_records(values) if name == "actions" else values.to_dict("records")
        (args.output / (name + ".json")).write_text(json.dumps(_plain(values), ensure_ascii=False,
            indent=2, allow_nan=False) + "\n")
    summary = dict(kind="gross-label-input-projection-not-population-or-account-acceptance",
        period=dict(start=args.start, end=args.end),
        symbols=len(inputs["symbols"]), projected_actions=len(bundle["actions"]),
        unresolved_keys=len(bundle["unresolved"]), unresolved_reasons=dict(Counter(
            reason for row in bundle["unresolved"] for reason in row.get("reasons", []))),
        lifecycle_keys=len(bundle["lifecycle"]), projection=bundle["projection_audit"],
        provenance=inputs["provenance"], selection_sha256=review_digest(args.selection),
        artifacts_sha256={name: sha256_file(args.output / (name + ".json"))
                          for name in ("actions", "unresolved", "lifecycle", "rejected_versions")},
        generation_source_sha256={name: sha256_file(ROOT / name) for name in (
            "studies/factor-research/build_gross_inputs.py", "src/quant_research/factors/action_projection.py")},
        mandatory_label_gate="build_forward_labels followed by gate_unresolved_labels; preserve full grid",
        limits=["No causal total-return features or pre2018 action warmup accepted by this projection.",
                "Unknown or malformed dates/terms and lifecycle outcomes remain blocked, not zero returns.",
                "Source request scope does not certify exhaustive issuer histories."],
        source=dict(kind="local-reference", files=["studies/factor-research/build_gross_inputs.py",
            "src/quant_research/factors/action_projection.py", "src/quant_research/factors/labels.py"]))
    (args.output / "summary.json").write_text(json.dumps(_plain(summary), ensure_ascii=False,
        indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: summary[key] for key in ("symbols", "projected_actions", "unresolved_keys",
                                                  "unresolved_reasons")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
