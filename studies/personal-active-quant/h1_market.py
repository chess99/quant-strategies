"""H1 本地市场适配器：原始股价/股数、前一交易日筛选和未结权益审计。

仅访问本地公开数据，不选择投资信号、不计算收益。逐证券读取必要列和日期；
原始成交量采用已验收的 Qlib ``volume * factor * 100`` 股数口径。
日终成交量推导的停牌状态仅保留审计，不当作开盘已知事实。
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import re
from dataclasses import dataclass
from collections import Counter
from decimal import Decimal, InvalidOperation, ROUND_FLOOR, localcontext
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from quant_research.data.index_membership import read_qlib_index_membership
from quant_research.data.security_master import normalize_symbol
from quant_research.data.store import ResearchDataStore, sha256_file
from quant_research.paths import data_path


START = "2018-01-02"
END = "2026-10-23"
DEFAULT_OUTPUT = "quant-research/experiments/personal-active-quant/h1-market"
ACTION_COLUMNS = ["symbol", "ex_date", "pay_date", "cash_per_share", "share_multiplier",
                  "share_available_date", "source_ref", "quality_grade",
                  "cash_pay_date_known", "share_availability_known", "record_date",
                  "stock_bonus_rate", "capital_conversion_rate",
                  "bonus_tax_par_value_per_share", "bonus_tax_basis_source_ref", "bonus_tax_pay_date",
                  "action_requires_manual_review", "action_audit_status", "action_audit_flags",
                  "local_cash_per_share", "local_share_multiplier",
                  "vendor_cash_per_share", "vendor_share_multiplier", "date_source_ref",
                  "stock_component_source", "derived_fields", "cash_amount_source_ref",
                  "independent_cash_per_share", "independent_share_multiplier",
                  "independent_action_source_ref", "independent_action_conflicted",
                  "independent_action_audit_flags", "original_action_source_ref",
                  "original_action_source_publication_date", "original_resolution_id",
                  "cash_precision_evidence", "cash_precision_audit", "cash_precision_flags"]
STATE_COLUMNS = ["symbol", "trade_date", "paused", "is_st", "high_limit", "low_limit",
                 "no_price_limit", "status_quality", "st_quality", "limit_quality",
                 "status_source", "st_source", "limit_source"]
MASTER_COLUMNS = ["symbol", "asset_type", "start_date", "end_date", "listing_date",
                  "delisting_date", "active_at_source_end", "canonical_symbol",
                  "lifecycle_status", "lifecycle_quality", "lifecycle_source"]


@dataclass
class MarketInputs:
    bars: pd.DataFrame
    calendar: pd.DatetimeIndex
    membership_intervals: pd.DataFrame
    industry_intervals: pd.DataFrame
    corporate_actions: pd.DataFrame
    lifecycle_events: pd.DataFrame
    security_master: pd.DataFrame
    audit: dict


class _Reader:
    def __init__(self, root):
        self.store = ResearchDataStore(root)
        self.manifests = {}
        self.files = {}

    def manifest(self, name, optional=False):
        if name not in self.manifests:
            try:
                self.manifests[name] = self.store.read_manifest(name)
            except FileNotFoundError:
                if not optional:
                    raise
                self.manifests[name] = None
        return self.manifests[name]

    def read(self, name, columns, filters=None, symbol=None, optional=False):
        manifest = self.manifest(name, optional)
        if manifest is None:
            return pd.DataFrame(columns=columns)
        requested = [c for c in columns if c in manifest["columns"]]
        files = manifest["data_files"]
        if symbol is not None:
            if name not in self.files:
                self.files[name] = {
                    f.get("partition_values", {}).get("symbol", ""): f for f in files
                }
                # 历史小清单可能省略 partition_values，仍只接受清单列出的文件。
                for item in files:
                    for segment in Path(item["path"]).parts:
                        if segment.startswith("symbol="):
                            self.files[name][segment[7:]] = item
            files = [self.files[name][symbol]] if symbol in self.files[name] else []
        frames = []
        for item in files:
            path = self.store.root / item["path"]
            frames.append(pd.read_parquet(path, columns=requested, filters=filters))
        result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=requested)
        return result.reindex(columns=columns)


def _raw_prices(root, symbol, calendar, end):
    """二进制只映射单只证券，保留足够历史供前20条真实成交观测。"""
    values, interval = {}, None
    for field in ("open", "high", "low", "close", "volume", "amount", "factor"):
        path = Path(root) / "features" / symbol.lower() / f"{field}.day.bin"
        raw = np.memmap(path, mode="r", dtype="<f4")
        if len(raw) < 2 or not np.isfinite(raw[0]) or int(raw[0]) != raw[0]:
            raise ValueError(f"invalid Qlib feature header: {symbol}/{field}")
        current = (int(raw[0]), len(raw) - 1)
        if current[0] < 0 or sum(current) > len(calendar):
            raise ValueError(f"Qlib feature exceeds calendar: {symbol}/{field}")
        if interval is not None and current != interval:
            raise ValueError(f"Qlib feature interval mismatch: {symbol}")
        interval = current
        count = min(current[1], calendar.searchsorted(end, side="right") - current[0])
        values[field] = np.asarray(raw[1:1 + max(0, count)], dtype=float)
    dates = calendar[interval[0]:interval[0] + len(values["factor"])]
    frame = pd.DataFrame(values, index=dates)
    factor = frame.factor.where(frame.factor.gt(0) & np.isfinite(frame.factor))
    for field in ("open", "high", "low", "close"):
        frame[field] = (frame[field] / factor).round(2)
    frame["volume"] = (frame.volume * factor * 100).round()
    frame["money"] = frame.amount * 1000
    return frame.drop(columns="amount")


def _prepare_actions(local, overrides, symbols, start, end):
    records = []
    for (symbol, day), group in local.groupby(["symbol", "action_date"], sort=True):
        cash = pd.to_numeric(group.loc[group.action_type.eq("cash_dividend"), "cash_per_share"],
                             errors="raise").sum()
        multiples = pd.to_numeric(group.loc[group.action_type.isin(["bonus", "split"]),
                                          "share_multiplier"], errors="raise")
        if not group.action_type.isin(["cash_dividend", "bonus", "split"]).all():
            raise ValueError("unsupported local corporate action requires explicit adapter")
        records.append(dict(symbol=symbol, ex_date=day, pay_date=pd.NaT,
                            cash_per_share=float(cash), share_multiplier=float(multiples.prod()),
                            share_available_date=pd.NaT,
                            source_ref="eastmoney/sharebonus", quality_grade="B"))
    frame = pd.DataFrame(records, columns=ACTION_COLUMNS[:8])
    if overrides is not None and len(overrides):
        extra = pd.DataFrame(overrides).copy()
        required = {"symbol", "ex_date", "pay_date", "cash_per_share", "share_multiplier", "source_ref"}
        if required.difference(extra):
            raise ValueError("corporate action overrides require dated cash/share terms and source_ref")
        extra["symbol"] = extra.symbol.map(normalize_symbol)
        extra["ex_date"] = pd.to_datetime(extra.ex_date).dt.normalize()
        if extra.duplicated(["symbol", "ex_date"]).any():
            raise ValueError("combine same-date override actions in pre-action share units")
        for name, default in (("share_available_date", pd.NaT), ("quality_grade", "B")):
            if name not in extra:
                extra[name] = default
        keys = pd.MultiIndex.from_frame(extra[["symbol", "ex_date"]])
        if not frame.empty:
            frame = frame[~pd.MultiIndex.from_frame(frame[["symbol", "ex_date"]]).isin(keys)]
        frame = pd.concat([frame, extra], ignore_index=True)
    for name in ("ex_date", "pay_date", "share_available_date"):
        frame[name] = pd.to_datetime(frame[name]).dt.normalize()
    for name in ("cash_per_share", "share_multiplier"):
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    if (frame.ex_date.isna().any() or frame.source_ref.isna().any()
            or frame.source_ref.astype(str).str.strip().eq("").any()
            or not np.isfinite(frame[["cash_per_share", "share_multiplier"]]).all().all()
            or frame.cash_per_share.lt(0).any() or frame.share_multiplier.le(0).any()
            or frame.pay_date.lt(frame.ex_date).any()
            or frame.share_available_date.lt(frame.ex_date).any()):
        raise ValueError("invalid or undocumented corporate action")
    frame = _action_fields(frame)
    return frame[frame.symbol.isin(symbols) & frame.ex_date.between(start, end)].sort_values(
        ["ex_date", "symbol"]).reset_index(drop=True)[ACTION_COLUMNS]


def _action_fields(frame):
    """补接口列，不补未知条款；送股面值和税基必须另有来源。"""
    frame = frame.copy()
    defaults = {"record_date": pd.NaT, "stock_bonus_rate": np.nan,
        "capital_conversion_rate": np.nan, "bonus_tax_par_value_per_share": np.nan,
        "bonus_tax_basis_source_ref": None, "bonus_tax_pay_date": pd.NaT,
        "action_requires_manual_review": False, "action_audit_status": "local-only",
        "action_audit_flags": None, "vendor_cash_per_share": np.nan,
        "vendor_share_multiplier": np.nan, "date_source_ref": None,
        "stock_component_source": None, "derived_fields": None, "cash_amount_source_ref": None,
        "independent_cash_per_share": np.nan, "independent_share_multiplier": np.nan,
        "independent_action_source_ref": None, "independent_action_conflicted": False,
        "independent_action_audit_flags": None, "original_action_source_ref": None,
        "original_action_source_publication_date": pd.NaT, "original_resolution_id": None,
        "cash_precision_evidence": None, "cash_precision_audit": None, "cash_precision_flags": None}
    for name, default in defaults.items():
        if name not in frame:
            frame[name] = default
    for field in ("source_ref", "date_source_ref", "stock_component_source", "cash_amount_source_ref",
                  "independent_action_source_ref", "bonus_tax_basis_source_ref",
                  "original_action_source_ref", "original_resolution_id"):
        frame[field] = frame[field].astype(object)
    for field in ("ex_date", "pay_date", "share_available_date", "record_date", "bonus_tax_pay_date",
                  "original_action_source_publication_date"):
        frame[field] = pd.to_datetime(frame[field], errors="coerce").dt.normalize()
    for field in ("cash_per_share", "share_multiplier", "stock_bonus_rate",
                  "capital_conversion_rate", "bonus_tax_par_value_per_share",
                  "vendor_cash_per_share", "vendor_share_multiplier",
                  "independent_cash_per_share", "independent_share_multiplier"):
        frame[field] = pd.to_numeric(frame[field], errors="coerce")
    for name, source in (("local_cash_per_share", "cash_per_share"),
                         ("local_share_multiplier", "share_multiplier")):
        if name not in frame:
            frame[name] = frame[source]
    frame["action_audit_flags"] = frame.action_audit_flags.map(
        lambda value: tuple(value) if isinstance(value, (list, tuple, set)) else ())
    frame["derived_fields"] = frame.derived_fields.map(
        lambda value: tuple(value) if isinstance(value, (list, tuple, set)) else ())
    frame["independent_action_audit_flags"] = frame.independent_action_audit_flags.map(
        lambda value: tuple(value) if isinstance(value, (list, tuple, set)) else ())
    frame["cash_precision_evidence"] = frame.cash_precision_evidence.map(
        lambda value: dict(value) if isinstance(value, dict) else None)
    frame["cash_precision_audit"] = frame.cash_precision_audit.map(
        lambda value: tuple(value) if isinstance(value, (list, tuple)) else (value,) if isinstance(value, dict) else ())
    frame["cash_precision_flags"] = frame.cash_precision_flags.map(
        lambda value: tuple(value) if isinstance(value, (list, tuple, set)) else ())
    frame["independent_action_conflicted"] = frame.independent_action_conflicted.astype("boolean").fillna(False).astype(bool)
    frame["action_requires_manual_review"] = frame.action_requires_manual_review.astype("boolean").fillna(False).astype(bool)
    frame["cash_pay_date_known"] = frame.cash_per_share.eq(0) | frame.pay_date.notna()
    frame["share_availability_known"] = frame.share_multiplier.eq(1) | frame.share_available_date.notna()
    return frame.reindex(columns=ACTION_COLUMNS)


def _action_symbol(value):
    text = str(value).strip().upper()
    if len(text) == 9 and text[:6].isdigit() and text[6] == "." and text[7:] in {"SH", "SZ", "BJ"}:
        text = text[7:] + text[:6]
    return normalize_symbol(text)


@lru_cache(maxsize=1)
def _cash_precision_rule():
    """同目录纯函数单一事实源；加载不初始化认证、不联网。"""
    spec = importlib.util.spec_from_file_location("personal_h1_shared_cash_precision",
        Path(__file__).with_name("h1_tushare.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.cash_precision_compatibility


def _consistent_cash_precision_evidence(candidates):
    fields = ("cash_per_share", "share_multiplier", "raw_cash_per_10", "source_unit", "source_ref")
    supplied = [e for e in candidates if isinstance(e, dict)]
    if not supplied or len({json.dumps({k: e.get(k) for k in fields}, sort_keys=True, default=str)
                            for e in supplied}) != 1:
        return None
    return dict(supplied[0])


def reconcile_corporate_actions(local_actions, dividend_report=None, *, symbols=None, start=None, end=None,
                                cash_tolerance=1e-8, share_tolerance=1e-9, independent_actions=None):
    """核对已合并的本地除权条款与离线TS候选；差异两侧保留，不自动改本地金额。

    返回 actions、逐事件 comparisons 与 unresolved_candidates。缺数量的供应商独有事件
    只进入未解清单，不伪造零金额动作；必须在实际持仓审计后决定是否阻断确认结果。
    日期补齐仅限现金/送转条款匹配且无实施版本冲突。容差仅吸收数值表示误差。
    """
    if independent_actions is not None:
        precision_by_key = {}
        for record in (dividend_report or {}).get("records", (dividend_report or {}).get("actions", [])):
            evidence = record.get("independent_cash_evidence")
            ex = pd.to_datetime(record.get("ex_date"), errors="coerce")
            if not isinstance(evidence, dict) or pd.isna(ex):
                continue
            try:
                key = _action_symbol(record["symbol"]), ex.normalize()
            except (ValueError, TypeError, KeyError):
                continue
            precision_by_key.setdefault(key, []).append(evidence)
        independent = _merge_independent_actions(local_actions, independent_actions, symbols=symbols,
            start=start, end=end, cash_tolerance=cash_tolerance, share_tolerance=share_tolerance,
            cash_precision_evidence={k: _consistent_cash_precision_evidence(v) for k, v in precision_by_key.items()})
        if dividend_report is None:
            return independent
        result = reconcile_corporate_actions(independent["actions"], dividend_report, symbols=symbols,
            start=start, end=end, cash_tolerance=cash_tolerance, share_tolerance=share_tolerance)
        result["independent_comparisons"] = independent["comparisons"]
        existing = {(c["symbol"], c.get("ex_date")) for c in result["unresolved_candidates"]}
        final = {(r["symbol"], r["ex_date"].strftime("%Y-%m-%d")): r
                 for r in result["actions"].to_dict("records")}
        for candidate in independent["unresolved_candidates"]:
            key = candidate["symbol"], candidate.get("ex_date")
            row = final.get(key)
            if key not in existing and (row is None or row["action_requires_manual_review"]):
                result["unresolved_candidates"].append(candidate)
        return result
    dividend_report = dividend_report or {"records": []}
    if (not np.isfinite(cash_tolerance) or not np.isfinite(share_tolerance)
            or cash_tolerance < 0 or share_tolerance < 0):
        raise ValueError("invalid action reconciliation tolerance")
    selected = None if symbols is None else {_action_symbol(s) for s in symbols}
    lower = pd.Timestamp(start).normalize() if start is not None else None
    upper = pd.Timestamp(end).normalize() if end is not None else None

    def day(value):
        return pd.to_datetime(value, errors="coerce") if value is not None else pd.NaT

    def number(value):
        try:
            result = float(value)
            return result if np.isfinite(result) else None
        except (ValueError, TypeError):
            return None

    def include(symbol, ex):
        return ((selected is None or symbol in selected) and pd.notna(ex)
                and (lower is None or ex >= lower) and (upper is None or ex <= upper))

    local = pd.DataFrame(local_actions).copy()
    if not local.empty:
        required = {"symbol", "ex_date", "pay_date", "cash_per_share", "share_multiplier",
                    "share_available_date", "source_ref", "quality_grade"}
        if required.difference(local):
            raise ValueError("reconciliation requires prepared local corporate actions")
        local["symbol"] = local.symbol.map(_action_symbol)
        local["ex_date"] = pd.to_datetime(local.ex_date).dt.normalize()
        if local.duplicated(["symbol", "ex_date"]).any():
            raise ValueError("reconciliation requires one local action per symbol/ex-date")
        local = _action_fields(local)
    local_by_key = {(r["symbol"], r["ex_date"]): r for r in local.to_dict("records")
                    if include(r["symbol"], r["ex_date"])}
    groups, undated = {}, []
    for source in dividend_report.get("cache_sources", []):
        if (source.get("status") not in {"success", "empty"}
                and source.get("effective_coverage_status") != "accepted-known-date-supplement"):
            try:
                symbol = _action_symbol(source["symbol"])
            except (ValueError, KeyError):
                continue
            if selected is None or symbol in selected:
                undated.append(dict(symbol=symbol, ex_date=None, record_date=None,
                    reasons=["vendor-dividend-coverage-unresolved"],
                    cache_status=source.get("status"), vendor_versions=[]))
    records = dividend_report.get("records", dividend_report.get("actions", []))
    for item in records:
        if item.get("raw", {}).get("div_proc", "实施") != "实施":
            continue
        if "outside-ex-date-range" in item.get("exclusion_reasons", []):
            continue
        try:
            symbol = _action_symbol(item["symbol"])
        except (ValueError, KeyError):
            continue
        if selected is not None and symbol not in selected:
            continue
        ex = day(item.get("ex_date"))
        if pd.isna(ex):
            if (number(item.get("cash_dividend_per_pre_action_share")) == 0
                    and number(item.get("share_multiplier")) == 1):
                continue
            undated.append(dict(symbol=symbol, ex_date=None, record_date=item.get("record_date"),
                reasons=["vendor-invalid-ex-date"], vendor_versions=[dict(item)]))
        elif include(symbol, ex):
            groups.setdefault((symbol, ex.normalize()), []).append(item)
    dates = {"pay_date": "cash_available_date", "share_available_date": "share_available_date",
             "record_date": "record_date", "bonus_tax_pay_date": "bonus_tax_pay_date"}
    numeric = {"cash_per_share": "cash_dividend_per_pre_action_share",
               "share_multiplier": "share_multiplier", "stock_bonus_rate": "stock_bonus_rate",
               "capital_conversion_rate": "capital_conversion_rate",
               "bonus_tax_par_value_per_share": "bonus_tax_par_value_per_share"}
    names = {**dates, **numeric, "bonus_tax_basis_source_ref": "bonus_tax_basis_source_ref"}
    numeric_tolerances = {"cash_per_share": cash_tolerance,
        "share_multiplier": share_tolerance, "stock_bonus_rate": share_tolerance,
        "capital_conversion_rate": share_tolerance, "bonus_tax_par_value_per_share": 0.}
    allowed_missing = {"missing-pay-date", "missing-share-available-date", "missing-record-date",
                       "missing-gross-cash-dividend", "missing-stock-dividend-rate",
                       "duplicate-action-version"}
    output, comparisons, unresolved = [], [], undated
    for key in sorted(set(local_by_key) | set(groups), key=lambda key: (key[1], key[0])):
        origin, versions = local_by_key.get(key), groups.get(key, [])
        values, flags = {}, []
        precision_evidence = _consistent_cash_precision_evidence(
            ([origin.get("cash_precision_evidence")] if origin is not None else [])
            + [v.get("independent_cash_evidence") for v in versions])
        precision_audit = list(origin.get("cash_precision_audit", ())) if origin is not None else []
        precision_flags = set(origin.get("cash_precision_flags", ())) if origin is not None else set()
        expected_mult = origin["share_multiplier"] if origin is not None else next(
            (number(v.get("share_multiplier")) for v in versions if number(v.get("share_multiplier")) is not None), None)
        def compare_cash(a, b, stage):
            check = _cash_precision_rule()(a, b, precision_evidence,
                share_multiplier=expected_mult, base_tolerance=cash_tolerance)
            if check.get("difference_cny") is not None and Decimal(check["difference_cny"]) != 0:
                audited = dict(check, stage=stage)
                if audited not in precision_audit:
                    precision_audit.append(audited)
            if check["comparison"] == "rounded-compatible":
                precision_flags.add("cash-rounded-compatible")
            return check
        if origin is not None and origin.get("independent_action_conflicted", False):
            flags.extend(["independent-action-conflict", *origin.get("independent_action_audit_flags", ())])
        for target, source in names.items():
            known = []
            for version in versions:
                raw = version.get(source)
                value = day(raw) if target in dates else number(raw) if target in numeric else raw
                if value is not None and not (not isinstance(value, str) and pd.isna(value)):
                    same_cash = (target == "cash_per_share" and known and all(
                        compare_cash(old, value, "vendor-version-comparison")["compatible"] for old in known))
                    if value not in known and not same_cash:
                        known.append(value)
            if len(known) > 1:
                flags.append("vendor-implemented-conflict")
            values[target] = known[0] if len(known) == 1 else None
        critical = {reason for v in versions for reason in v.get("exclusion_reasons", [])
                    if reason not in allowed_missing}
        if critical:
            flags.append("vendor-implemented-conflict")
        gross, mult = values["cash_per_share"], values["share_multiplier"]
        valid_terms = (gross is not None and gross >= 0 and mult is not None and mult > 0)
        if versions and not valid_terms:
            flags.append("vendor-unknown-or-invalid-terms")
        if origin is not None and versions and valid_terms:
            if not compare_cash(origin["cash_per_share"], gross, "local-vendor-comparison")["compatible"]:
                flags.append("local-vendor-cash-conflict")
            if abs(origin["share_multiplier"] - mult) > share_tolerance:
                flags.append("local-vendor-share-conflict")
        if origin is not None and not versions:
            flags.append("unmatched-local-action")
        if origin is None:
            flags.append("unmatched-vendor-action")
        status = ("local-only" if not versions else "vendor-only" if origin is None
                  else "conflict" if flags else "matched")
        has_independent = origin is not None and bool(origin.get("independent_action_source_ref"))
        no_original_local = origin is not None and pd.isna(origin.get("local_cash_per_share"))
        if has_independent and no_original_local and status == "matched":
            status = "vendor-independent-matched"
        elif has_independent and no_original_local and status == "local-only":
            status = "independent-only"
        no_entitlement = (valid_terms and gross == 0 and mult == 1
                          and (origin is None or origin["cash_per_share"] == 0
                               and origin["share_multiplier"] == 1))
        if no_entitlement:
            flags, status = [], "no-entitlement"
        can_fill = origin is not None and versions and not flags and valid_terms
        row = dict(origin) if origin is not None else None
        if (row is not None and no_original_local and valid_terms and not flags
                and precision_flags):
            # 独立表只是为缺本地键提供第二来源；账户现金仍保留供应商原有较细数值。
            row["cash_per_share"] = gross
            row["cash_amount_source_ref"] = next((v.get("cash_amount_source_ref") or v.get("source_ref")
                                                  for v in versions if v.get("source_ref")), row.get("cash_amount_source_ref"))
        elif row is not None and precision_flags and not row.get("cash_amount_source_ref"):
            row["cash_amount_source_ref"] = row.get("source_ref")
        if row is None and valid_terms and not no_entitlement and "vendor-implemented-conflict" not in flags:
            row = dict(symbol=key[0], ex_date=key[1], pay_date=pd.NaT,
                cash_per_share=gross, share_multiplier=mult, share_available_date=pd.NaT,
                source_ref=versions[0].get("source_ref", "tushare-compatible/dividend"), quality_grade="B",
                local_cash_per_share=np.nan, local_share_multiplier=np.nan)
        if row is not None:
            if can_fill or origin is None:
                missing = {}
                for target in names:
                    current, value = row.get(target), values[target]
                    known = current is not None and not pd.isna(current)
                    if known and value is not None:
                        a = day(current) if target in dates else number(current) if target in numeric else current
                        different = (not compare_cash(a, value, "later-account-term-fill")["compatible"]
                                     if target == "cash_per_share" else
                                     a is None or abs(a - value) > numeric_tolerances[target]
                                     if target in numeric else a != value)
                        if different:
                            flags.append({"pay_date": "pay-date-conflict",
                                "share_available_date": "share-availability-date-conflict",
                                "record_date": "record-date-conflict"}.get(target, target + "-conflict"))
                    elif value is not None:
                        missing[target] = value
                # 任一已有日期/税基冲突时整次补齐暂停，尤其不能猜登记日后误判为无权益。
                if origin is None or not flags:
                    row.update(missing)
                    row["date_source_ref"] = versions[0].get("source_ref", "tushare-compatible/dividend")
                    sources = sorted({v.get("stock_component_source") for v in versions
                                      if v.get("stock_component_source")})
                    if sources and not row.get("stock_component_source"):
                        row["stock_component_source"] = ";".join(sources)
                    row["derived_fields"] = tuple(sorted(set(row.get("derived_fields") or ())
                        | {field for v in versions for field in v.get("derived_fields", [])}))
                    cash_sources = [v.get("cash_amount_source_ref") for v in versions
                                    if v.get("cash_amount_source_ref")]
                    if cash_sources and not row.get("cash_amount_source_ref"):
                        row["cash_amount_source_ref"] = cash_sources[0]
            if flags and origin is not None and status == "matched":
                status = "conflict"
            if not flags and precision_flags and status in {"matched", "vendor-independent-matched"}:
                status = "rounded-compatible"
            row.update(vendor_cash_per_share=gross, vendor_share_multiplier=mult,
                       action_requires_manual_review=bool(flags), action_audit_status=status,
                       action_audit_flags=tuple(sorted(set(flags))), cash_precision_evidence=precision_evidence,
                       cash_precision_audit=tuple(precision_audit), cash_precision_flags=tuple(sorted(precision_flags)))
            output.append(row)
        version_summary = [{k: v.get(k) for k in ["row_index", "source_ref", "cache_file",
            "cache_row_index_zero_based", "cash_dividend_per_pre_action_share", "share_multiplier",
            "cash_available_date", "share_available_date", "record_date", "stock_bonus_rate",
            "capital_conversion_rate", "stock_component_source", "derived_fields", "cash_amount_source_ref",
            "independent_cash_evidence", "independent_tax_basis_evidence",
            "cash_precision_audit",
            "exclusion_reasons", "audit_flags"]} for v in versions]
        for summary, version in zip(version_summary, versions):
            summary["raw"] = copy.deepcopy(version.get("raw"))
        comparison = dict(symbol=key[0], ex_date=key[1].strftime("%Y-%m-%d"), status=status,
            local_cash_per_share=origin.get("local_cash_per_share", origin["cash_per_share"]) if origin is not None else None,
            local_share_multiplier=origin.get("local_share_multiplier", origin["share_multiplier"]) if origin is not None else None,
            vendor_cash_per_share=gross, vendor_share_multiplier=mult,
            reasons=sorted(set(flags)), vendor_versions=version_summary,
            cash_precision_audit=precision_audit, cash_precision_flags=sorted(precision_flags),
            record_date=(values["record_date"].strftime("%Y-%m-%d")
                         if pd.notna(values["record_date"]) else None))
        if origin is not None:
            comparison.update({name: origin.get(name) for name in ["independent_cash_per_share",
                "independent_share_multiplier", "independent_action_source_ref", "independent_action_conflicted"]})
        if flags and origin is not None:
            known_record = pd.to_datetime(origin.get("record_date"), errors="coerce")
            comparison["record_date"] = known_record.strftime("%Y-%m-%d") if pd.notna(known_record) else None
        comparisons.append(comparison)
        missing_dates = []
        if row is not None:
            if row["cash_per_share"] > 0 and pd.isna(row.get("pay_date")):
                missing_dates.append("missing-pay-date")
            if row["share_multiplier"] != 1 and pd.isna(row.get("share_available_date")):
                missing_dates.append("missing-share-available-date")
        if not no_entitlement and (flags or missing_dates or row is None):
            unresolved.append(dict(comparison, reasons=sorted(set(flags + missing_dates))))
    frame = _action_fields(pd.DataFrame(output, columns=list(dict.fromkeys(
        ACTION_COLUMNS + [k for row in output for k in row]))))
    return {"actions": frame.sort_values(["ex_date", "symbol"]).reset_index(drop=True),
            "comparisons": comparisons, "unresolved_candidates": unresolved,
            "counts": dict(Counter(c["status"] for c in comparisons)),
            "cash_tolerance": cash_tolerance, "share_tolerance": share_tolerance,
            "complete_history_proven": False}


def _merge_independent_actions(local_actions, independent_actions, *, cash_precision_evidence=None, **options):
    """只核对独立来源明确提供的键；已有本地实质条款保留，冲突不能被第三方消除。"""
    supplied = pd.DataFrame(independent_actions).to_dict("records")
    records = []
    for index, action in enumerate(supplied):
        reasons = [flag for flag in action.get("audit_flags") or () if flag != "cash-rounded-compatible"]
        source = action.get("source_ref")
        parsed = urlsplit(str(source or ""))
        if not (parsed.scheme == "https" and parsed.hostname and not parsed.username and not parsed.password):
            reasons.append("invalid-independent-action-source")
        key = (_action_symbol(action.get("symbol", action.get("ts_code"))),
               pd.to_datetime(action.get("ex_date"), errors="coerce"))
        precision = (cash_precision_evidence or {}).get(key)
        if not isinstance(precision, dict):
            raw = action.get("raw") or {}
            precision = dict(cash_per_share=action.get("cash_per_share"),
                share_multiplier=action.get("share_multiplier"), source_ref=source,
                raw_cash_per_10=action.get("raw_cash_per_10", raw.get("cash_per_10")),
                source_unit=action.get("source_unit"))
        records.append(dict(symbol=action.get("symbol", action.get("ts_code")), ex_date=action.get("ex_date"),
            cash_dividend_per_pre_action_share=action.get("cash_per_share"), share_multiplier=action.get("share_multiplier"),
            cash_available_date=action.get("pay_date"), share_available_date=action.get("share_available_date"),
            record_date=action.get("record_date"), stock_bonus_rate=action.get("stock_bonus_rate"),
            capital_conversion_rate=action.get("capital_conversion_rate"), row_index=index,
            bonus_tax_par_value_per_share=action.get("bonus_tax_par_value_per_share"),
            bonus_tax_basis_source_ref=action.get("bonus_tax_basis_source_ref"),
            bonus_tax_pay_date=action.get("bonus_tax_pay_date"), source_ref=source,
            cash_amount_source_ref=source if action.get("cash_per_share") is not None else None,
            independent_cash_evidence=precision,
            exclusion_reasons=reasons, audit_flags=[], raw={"div_proc": action.get("progress", "实施")}))
    local = pd.DataFrame(local_actions).copy()
    keys = {(_action_symbol(r["symbol"]), pd.to_datetime(r["ex_date"])) for r in records
            if r.get("symbol") and pd.notna(pd.to_datetime(r.get("ex_date"), errors="coerce"))}
    if local.empty:
        subset, untouched = local, local
    else:
        local["symbol"] = local.symbol.map(_action_symbol)
        local["ex_date"] = pd.to_datetime(local.ex_date).dt.normalize()
        mask = pd.Series([(s, d) in keys for s, d in zip(local.symbol, local.ex_date)], index=local.index)
        subset, untouched = _action_fields(local[mask].copy()), local[~mask].copy()
        grouped = {}
        for record in records:
            ex = pd.to_datetime(record.get("ex_date"), errors="coerce")
            if pd.notna(ex):
                grouped.setdefault((_action_symbol(record["symbol"]), ex), []).append(record)
        for index, previous in subset.iterrows():
            old_flags = set(previous.independent_action_audit_flags)
            if (not previous.independent_action_conflicted or not old_flags
                    or not old_flags.issubset({"local-vendor-cash-conflict", "cash_per_share-conflict"})):
                continue
            current = grouped.get((previous.symbol, previous.ex_date), [])
            if len(current) != 1 or current[0].get("source_ref") != previous.independent_action_source_ref:
                continue
            evidence = current[0].get("independent_cash_evidence")
            old_check = _cash_precision_rule()(previous.cash_per_share, previous.independent_cash_per_share,
                evidence, share_multiplier=previous.share_multiplier, base_tolerance=options.get("cash_tolerance", 1e-8))
            new_check = _cash_precision_rule()(previous.cash_per_share,
                current[0].get("cash_dividend_per_pre_action_share"), evidence,
                share_multiplier=previous.share_multiplier, base_tolerance=options.get("cash_tolerance", 1e-8))
            if old_check["comparison"] != "rounded-compatible" or not new_check["compatible"]:
                continue
            subset.at[index, "independent_action_conflicted"] = False
            subset.at[index, "independent_action_audit_flags"] = ()
            subset.at[index, "cash_precision_audit"] = tuple(previous.cash_precision_audit) + (dict(old_check,
                stage="cached-independent-cash-conflict-revalidation", superseded_cash_conflict_flags=sorted(old_flags)),)
            subset.at[index, "cash_precision_flags"] = tuple(sorted(set(previous.cash_precision_flags)
                | {"cash-rounded-compatible"}))
    result = reconcile_corporate_actions(subset, {"records": records}, **options)
    compared = {(c["symbol"], c["ex_date"]): c for c in result["comparisons"]}
    conflicts = {"local-vendor-cash-conflict", "local-vendor-share-conflict", "vendor-implemented-conflict",
        "pay-date-conflict", "share-availability-date-conflict", "record-date-conflict",
        "stock_bonus_rate-conflict", "capital_conversion_rate-conflict",
        "bonus_tax_par_value_per_share-conflict", "bonus_tax_basis_source_ref-conflict"}
    for index, row in result["actions"].iterrows():
        comparison = compared[(row.symbol, row.ex_date.strftime("%Y-%m-%d"))]
        sources = [v["source_ref"] for v in comparison["vendor_versions"] if v.get("source_ref")]
        result["actions"].at[index, "independent_cash_per_share"] = comparison["vendor_cash_per_share"]
        result["actions"].at[index, "independent_share_multiplier"] = comparison["vendor_share_multiplier"]
        result["actions"].at[index, "independent_action_source_ref"] = sources[0] if sources else None
        protected = sorted(set(comparison["reasons"]) & conflicts)
        result["actions"].at[index, "independent_action_conflicted"] = bool(protected)
        result["actions"].at[index, "independent_action_audit_flags"] = tuple(protected)
    result["actions"] = _action_fields(pd.concat([untouched, result["actions"]], ignore_index=True))
    return result


def _missing_evidence_date(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, str):
        return not value.strip()
    return isinstance(value, (float, np.floating)) and np.isnan(value)


def _validate_official_document(entry):
    parts = urlsplit(entry["source_ref"])
    host = parts.hostname or ""
    if (parts.scheme != "https" or not parts.path or parts.username or parts.password
            or not any(host == h or host.endswith("." + h) for h in
                       ("cninfo.com.cn", "sse.com.cn", "szse.cn"))
            or not isinstance(entry.get("source_title"), str) or not entry["source_title"].strip()):
        raise ValueError
    published = entry.get("source_publication_date")
    if not isinstance(published, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", published):
        raise ValueError
    pd.Timestamp(published)  # 原件可以在事后证明历史事实，不伪改其真实公开日。
    path_date = re.search(r"/finalpage/(\d{4}-\d{2}-\d{2})/", parts.path)
    if path_date and path_date.group(1) != published:
        raise ValueError
    pages = entry.get("source_pages", entry.get("pages"))
    if (not isinstance(pages, list) or not pages
            or any(type(page) is not int or page <= 0 for page in pages)
            or "pages" in entry and entry["pages"] != pages):
        raise ValueError
    count = entry.get("document_page_count")
    if count is not None and (type(count) is not int or count < max(pages)):
        raise ValueError


def _validated_undated_dates(review, field):
    """日期证据只定位完整原行；B双表与A官方原件分别验收，不恢复其他权益。"""
    label = "record" if field == "record_date" else "ex"
    prefix = "undated-" + label
    entries = review.get("undated_" + label + "_dates", [])
    if not isinstance(entries, list):
        raise ValueError(prefix + "-evidence-requires-list")
    validated, seen = [], set()
    for entry in entries:
        try:
            if (not isinstance(entry, dict) or entry.get("status") != "documented"
                    or not isinstance(entry.get("source_title"), str) or not entry["source_title"].strip()
                    or not isinstance(entry.get("raw_signature"), dict) or not entry["raw_signature"]
                    or not isinstance(entry.get("source_refs"), list)):
                raise ValueError
            symbol = _action_symbol(entry["symbol"])
            raw = entry["raw_signature"]
            if ({"ts_code", "record_date", "ex_date"}.difference(raw)
                    or _action_symbol(raw["ts_code"]) != symbol
                    or not _missing_evidence_date(raw[field])
                    or field == "record_date" and not _missing_evidence_date(raw["ex_date"])):
                raise ValueError
            if not isinstance(entry[field], str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", entry[field]):
                raise ValueError
            day = pd.Timestamp(entry[field])
            families = set()
            for source in entry["source_refs"]:
                parts = urlsplit(source)
                if (parts.scheme != "https" or not parts.hostname or not parts.path
                        or parts.username or parts.password):
                    raise ValueError
                labels = parts.hostname.lower().rstrip(".").split(".")
                # 区分新浪/大智慧等来源，不能把同站不同子域作为两个独立表。
                length = 3 if ".".join(labels[-2:]) in {"com.cn", "org.cn", "net.cn"} else 2
                if len(labels) < length:
                    raise ValueError
                families.add(".".join(labels[-length:]))
            if entry.get("quality_grade") == "B-independent-tables":
                if len(families) < 2:
                    raise ValueError
            elif field == "record_date" and entry.get("quality_grade") == "A-original-document":
                if len(entry["source_refs"]) != 1:
                    raise ValueError
                _validate_official_document(dict(entry, source_ref=entry["source_refs"][0]))
            else:
                raise ValueError
            signature = json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            raise ValueError(prefix + "-invalid-or-unverified-evidence") from None
        key = symbol, signature
        if key in seen:
            raise ValueError(prefix + "-duplicate-resolution-key")
        seen.add(key)
        resolution_id = symbol + "/" + prefix + "/" + hashlib.sha256(
            json.dumps(entry, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]
        validated.append((symbol, signature, day.strftime("%Y-%m-%d"),
                          copy.deepcopy(entry), resolution_id))
    return validated


def _third_party_decimal(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError
    return number


def _third_party_cash_guard(value):
    """任何来源的已知正现金都不能被第三方资本化归类吞掉。"""
    cash_fields = {"cash_div", "cash_div_tax", "cash_per_share", "cash_dividend_per_pre_action_share",
                   "local_cash_per_share", "vendor_cash_per_share", "independent_cash_per_share"}
    if isinstance(value, dict):
        for field, item in value.items():
            if field in cash_fields and not _missing_evidence_date(item):
                try:
                    if _third_party_decimal(item) > 0:
                        raise ValueError
                except (ValueError, InvalidOperation):
                    raise ValueError("third-party-capitalization-positive-or-invalid-cash") from None
            elif isinstance(item, (dict, list, tuple)):
                _third_party_cash_guard(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _third_party_cash_guard(item)


def _validated_third_party_capitalizations(review):
    entries = review.get("third_party_capitalizations", [])
    if not isinstance(entries, list):
        raise ValueError("third-party-capitalization-requires-list")
    validated, seen = [], set()
    action_fields = {"symbol", "ex_date", "cash_per_share", "share_multiplier", "source_ref"}
    for entry in entries:
        try:
            if (not isinstance(entry, dict) or entry.get("status") != "documented"
                    or entry.get("quality_grade") != "A-original-document"
                    or entry.get("purpose") != "third-party-only-capitalization"
                    or entry.get("ordinary_role") != "secondary-market-holder-not-creditor"
                    or any(_third_party_decimal(entry[field]) != 0 for field in
                           ("ordinary_original_share_increment", "ordinary_old_shares_deducted"))):
                raise ValueError
            _validate_official_document(entry)
            symbol, day = _action_symbol(entry["symbol"]), entry["vendor_event_date"]
            if not isinstance(day, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
                raise ValueError
            day = pd.Timestamp(day)
            raws = entry["approved_raw_signatures"]
            if not isinstance(raws, list) or not raws:
                raise ValueError
            signatures = set()
            for raw in raws:
                if (not isinstance(raw, dict) or {"ts_code", "ex_date", "cash_div", "cash_div_tax"}.difference(raw)
                        or _action_symbol(raw["ts_code"]) != symbol
                        or pd.to_datetime(str(raw["ex_date"]), errors="coerce") != day):
                    raise ValueError
                _third_party_cash_guard(raw)
                signature = json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False)
                if signature in signatures:
                    raise ValueError
                signatures.add(signature)
            approved = entry.get("approved_effective_action")
            if approved is not None:
                if (not isinstance(approved, dict) or set(approved) != action_fields
                        or _action_symbol(approved["symbol"]) != symbol
                        or approved["ex_date"] != day.strftime("%Y-%m-%d")
                        or _third_party_decimal(approved["cash_per_share"]) != 0
                        or _third_party_decimal(approved["share_multiplier"]) <= 0
                        or not isinstance(approved["source_ref"], str) or not approved["source_ref"].strip()):
                    raise ValueError
            resolution_id = symbol + "/third-party-capitalization/" + hashlib.sha256(
                json.dumps(entry, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, InvalidOperation):
            raise ValueError("third-party-capitalization-invalid-or-unverified-evidence") from None
        if (symbol, day) in seen:
            raise ValueError("third-party-capitalization-duplicate-resolution-key")
        seen.add((symbol, day))
        validated.append((symbol, day, signatures, approved, copy.deepcopy(entry), resolution_id))
    return validated


def apply_original_action_evidence(reconciliation, review, *, actions=None, symbols=None,
                                   start=None, end=None):
    """纯函数：以有据原公告恢复单日账户条款，三方比较及旧阻断原因留在原件审计。

    可将 cached market 的 audit['corporate_action_reconciliation'] 与 actions=其动作表
    直接传入，无需重载行情。若倍率发生变化，返回 requires_cached_share_unit_refresh；
    调用者须重算缓存成交量单位，不能仅更新账户动作。完整 load_market_inputs 会重算。
    可选 undated_record_dates / undated_ex_dates 仅按完整原行精确匹配补各自已核日期，
    保留候选、原始记录和其他未知字段，不构造动作或推断相邻日期；A/B来源分别留审计。
    third_party_capitalizations 只将有据第三方资本化移入独立审计；未知现金不改0。
    移除已精确批准的错误普通动作时，仍要求按恢复后的动作重建行情股数单位。
    """
    if isinstance(review, (str, Path)):
        review = json.loads(Path(review).read_text(encoding="utf-8"))
    if not isinstance(review, dict) or not isinstance(review.get("events"), list):
        raise ValueError("original-action-review-requires-events")
    undated_dates = [(field, _validated_undated_dates(review, field))
                     for field in ("record_date", "ex_date")]
    third_party = _validated_third_party_capitalizations(review)
    required = {"symbol", "ex_date", "record_date", "pay_date", "share_available_date",
        "cash_per_share", "share_multiplier", "stock_bonus_rate", "capital_conversion_rate",
        "source_ref", "source_publication_date", "status", "basis"}
    amounts = ("cash_per_share", "share_multiplier", "stock_bonus_rate", "capital_conversion_rate")
    dates = ("ex_date", "record_date", "pay_date", "share_available_date", "source_publication_date")
    validated, seen = [], set()
    for evidence in review["events"]:
        if (not isinstance(evidence, dict) or required.difference(evidence)
                or evidence.get("status") != "documented"
                or evidence.get("basis") != "gross-CNY-per-pre-action-share"):
            raise ValueError("original-action-incomplete-or-unverified-evidence")
        try:
            parts = urlsplit(evidence["source_ref"])
            host = parts.hostname or ""
            official = any(host == h or host.endswith("." + h) for h in
                           ("cninfo.com.cn", "sse.com.cn", "szse.cn"))
            if not (parts.scheme == "https" and official and parts.path
                    and not parts.username and not parts.password):
                raise ValueError
            row = dict(evidence, symbol=_action_symbol(evidence["symbol"]))
            for field in amounts:
                if isinstance(evidence[field], (bool, np.bool_)):
                    raise ValueError
                row[field] = float(evidence[field])
            if (not all(np.isfinite(row[f]) and row[f] >= 0 for f in amounts)
                    or row["share_multiplier"] < 1
                    or abs(1 + row["stock_bonus_rate"] + row["capital_conversion_rate"]
                           - row["share_multiplier"]) > 1e-9):
                raise ValueError
            for field in dates:
                value = pd.to_datetime(evidence[field], errors="coerce")
                row[field] = value.normalize() if pd.notna(value) else pd.NaT
            ex, record, published = row["ex_date"], row["record_date"], row["source_publication_date"]
            if (pd.isna(ex) or pd.isna(record) or pd.isna(published) or record >= ex or published >= ex
                    or row["cash_per_share"] > 0 and (pd.isna(row["pay_date"]) or row["pay_date"] < ex)
                    or row["share_multiplier"] > 1 and (pd.isna(row["share_available_date"])
                                                       or row["share_available_date"] < ex)
                    or pd.notna(row["pay_date"]) and row["pay_date"] < ex
                    or pd.notna(row["share_available_date"]) and row["share_available_date"] < ex):
                raise ValueError
            path_date = re.search(r"/finalpage/(\d{4}-\d{2}-\d{2})/", parts.path)
            if path_date and path_date.group(1) != published.strftime("%Y-%m-%d"):
                raise ValueError
        except (ValueError, TypeError, OverflowError, KeyError):
            raise ValueError("original-action-invalid-source-date-or-quantity") from None
        key = row["symbol"], row["ex_date"]
        if key in seen:
            raise ValueError("original-action-duplicate-resolution-key")
        seen.add(key)
        resolution_id = "%s/%s/%s" % (row["symbol"], row["ex_date"].strftime("%Y-%m-%d"),
            hashlib.sha256(json.dumps(evidence, sort_keys=True, default=str).encode()).hexdigest()[:16])
        validated.append((row, copy.deepcopy(evidence), resolution_id))
    result = copy.deepcopy(reconciliation) if isinstance(reconciliation, dict) else {}
    supplied = actions if actions is not None else result.get("actions", reconciliation if not result else None)
    if supplied is None:
        raise ValueError("original-action-resolution-requires-actions")
    frame = pd.DataFrame(supplied).copy()
    for target, source in (("local_cash_per_share", "cash_per_share"),
                           ("local_share_multiplier", "share_multiplier")):
        if target not in frame and source in frame:
            frame[target] = frame[source]
    frame = _action_fields(frame.reindex(columns=list(dict.fromkeys(ACTION_COLUMNS + list(frame)))))
    frame["symbol"] = frame.symbol.map(_action_symbol)
    if frame.duplicated(["symbol", "ex_date"]).any():
        raise ValueError("original-action-ambiguous-account-actions")
    selected = None if symbols is None else {_action_symbol(s) for s in symbols}
    lower = pd.Timestamp(start).normalize() if start is not None else None
    upper = pd.Timestamp(end).normalize() if end is not None else None
    resolutions = list(result.get("original_resolution", []))
    recorded = {r.get("resolution_id") for r in resolutions}
    resolved = set()
    changed_units = list(result.get("share_unit_refresh_events", [])) if result.get(
        "requires_cached_share_unit_refresh") else []
    for row, evidence, resolution_id in validated:
        if (selected is not None and row["symbol"] not in selected
                or lower is not None and row["ex_date"] < lower
                or upper is not None and row["ex_date"] > upper):
            continue
        key = row["symbol"], row["ex_date"]
        match = frame.symbol.eq(key[0]) & frame.ex_date.eq(key[1])
        previous = frame.loc[match].iloc[0].to_dict() if match.any() else None
        final = dict(previous or {}, **{field: row[field] for field in amounts + dates
            if field != "source_publication_date"}, symbol=row["symbol"])
        if previous is None or abs(previous["share_multiplier"] - row["share_multiplier"]) > 1e-9:
            if previous is not None or row["share_multiplier"] != 1:
                change = dict(symbol=key[0], ex_date=key[1].strftime("%Y-%m-%d"))
                if change not in changed_units:
                    changed_units.append(change)
        final.update(source_ref=evidence["source_ref"], quality_grade="A-original-document",
            cash_amount_source_ref=evidence["source_ref"], date_source_ref=evidence["source_ref"],
            action_requires_manual_review=False, action_audit_status="original-document-resolved",
            action_audit_flags=(), independent_action_conflicted=False, independent_action_audit_flags=(),
            original_action_source_ref=evidence["source_ref"],
            original_action_source_publication_date=row["source_publication_date"],
            original_resolution_id=resolution_id)
        frame = pd.concat([frame.loc[~match], pd.DataFrame([final])], ignore_index=True)
        if resolution_id not in recorded:
            resolutions.append(dict(symbol=key[0], ex_date=key[1].strftime("%Y-%m-%d"),
                resolution_id=resolution_id, evidence=evidence, prior_terms=previous,
                resolution="documented-original-overrides-effective-account-terms"))
            recorded.add(resolution_id)
        resolved.add(key)
    def keep(candidate):
        try:
            ex = pd.to_datetime(candidate.get("ex_date"), errors="coerce")
            return pd.isna(ex) or (_action_symbol(candidate["symbol"]), ex.normalize()) not in resolved
        except (ValueError, TypeError, KeyError):
            return True
    result["actions"] = _action_fields(frame).sort_values(["ex_date", "symbol"]).reset_index(drop=True)
    result["unresolved_candidates"] = [c for c in result.get("unresolved_candidates", []) if keep(c)]
    for field, entries in undated_dates:
        if not entries:
            continue
        label = "record" if field == "record_date" else "ex"
        audit_key = "undated_" + label + "_date_resolution"
        record_audit = list(result.get(audit_key, []))
        record_ids = {r.get("resolution_id") for r in record_audit}
        for symbol, signature, day, evidence, resolution_id in entries:
            if selected is not None and symbol not in selected:
                continue
            for index, candidate in enumerate(result["unresolved_candidates"]):
                try:
                    if _action_symbol(candidate["symbol"]) != symbol:
                        continue
                    versions = candidate.get("vendor_versions", [])
                    if (not isinstance(versions, list) or not versions or not all(
                            isinstance(version, dict) and isinstance(version.get("raw"), dict)
                            and json.dumps(version["raw"], sort_keys=True, separators=(",", ":"),
                                           allow_nan=False) == signature for version in versions)):
                        continue
                except (ValueError, TypeError, KeyError, AttributeError):
                    continue
                existing = candidate.get(field)
                if not _missing_evidence_date(existing):
                    known = pd.to_datetime(existing, errors="coerce")
                    if pd.isna(known) or known.tzinfo is not None or known.normalize() != pd.Timestamp(day):
                        raise ValueError("undated-" + label + "-known-date-conflict")
                    continue
                # 登记日入口保留原来的无除权日候选范围；两类同次补证先登记、后除权。
                if field == "record_date" and not _missing_evidence_date(candidate.get("ex_date")):
                    continue
                if field == "ex_date" and not _missing_evidence_date(candidate.get("record_date")):
                    record = pd.to_datetime(candidate["record_date"], errors="coerce")
                    if pd.isna(record) or record.tzinfo is not None or record >= pd.Timestamp(day):
                        raise ValueError("undated-ex-inconsistent-record-date")
                candidate[field] = day
                if resolution_id not in record_ids:
                    record_audit.append(dict(symbol=symbol, resolution_id=resolution_id,
                        candidate_index=index, **{"prior_" + field: existing, field: day},
                        evidence=evidence,
                        resolution=("documented-record-date-only-no-ex-date-or-action-resolution"
                            if field == "record_date" else "documented-ex-date-only-no-record-date-or-action-resolution")))
                    record_ids.add(resolution_id)
        result.update({audit_key: record_audit, audit_key + "_count": len(record_audit)})
    if third_party:
        role_audit = list(result.get("third_party_capitalization_resolution", []))
        role_ids = {row.get("resolution_id") for row in role_audit}
        for symbol, day, signatures, approved, evidence, resolution_id in third_party:
            if (selected is not None and symbol not in selected
                    or lower is not None and day < lower or upper is not None and day > upper):
                continue
            def same_key(row):
                try:
                    return (_action_symbol(row["symbol"]) == symbol
                            and pd.to_datetime(row.get("ex_date"), errors="coerce") == day)
                except (ValueError, TypeError, KeyError):
                    return False
            candidates = [row for row in result["unresolved_candidates"] if same_key(row)]
            comparisons = [row for row in result.get("comparisons", []) if same_key(row)]
            independent = [row for row in result.get("independent_comparisons", []) if same_key(row)]
            frame = result["actions"]
            match = frame.symbol.eq(symbol) & frame.ex_date.eq(day)
            previous = frame.loc[match].iloc[0].to_dict() if match.any() else None
            if any(same_key(row) for row in resolutions) or previous is not None and (
                    str(previous.get("quality_grade", "")).startswith("A") or any(
                        not _missing_evidence_date(previous.get(field)) for field in
                        ("original_action_source_ref", "original_resolution_id"))):
                raise ValueError("third-party-capitalization-protected-original-action")
            _third_party_cash_guard([*candidates, *comparisons, *independent, previous or {}])
            # 独立表没有TS完整raw键；不能借主候选归类吞掉其另一个纯股份计划。
            # 仅允许单一、无实施/日期/成分冲突的独立版本，跨表全局倍率差异仍留原审计。
            independent_conflicts = {"vendor-implemented-conflict", "record-date-conflict", "pay-date-conflict",
                                     "share-availability-date-conflict", "stock_bonus_rate-conflict",
                                     "capital_conversion_rate-conflict"}
            if independent and (len(independent) != 1
                    or independent_conflicts.intersection(independent[0].get("reasons") or ())
                    or not isinstance(independent[0].get("vendor_versions"), list)
                    or len(independent[0]["vendor_versions"]) != 1
                    or not isinstance(independent[0]["vendor_versions"][0], dict)):
                raise ValueError("third-party-capitalization-unapproved-independent-versions")
            if independent:
                bonus = independent[0]["vendor_versions"][0].get("stock_bonus_rate")
                try:
                    if not _missing_evidence_date(bonus) and _third_party_decimal(bonus) != 0:
                        raise ValueError
                except (ValueError, InvalidOperation):
                    raise ValueError("third-party-capitalization-unapproved-independent-bonus") from None
            for row in [*candidates, *comparisons]:
                versions = row.get("vendor_versions")
                try:
                    if not isinstance(versions, list) or not versions or any(
                            not isinstance(version, dict) or not isinstance(version.get("raw"), dict)
                            or json.dumps(version["raw"], sort_keys=True, separators=(",", ":"),
                                          allow_nan=False) not in signatures for version in versions):
                        raise ValueError
                except (ValueError, TypeError):
                    raise ValueError("third-party-capitalization-unapproved-provider-record") from None
            if previous is not None:
                try:
                    if (approved is None or not (candidates or comparisons)
                            or previous["source_ref"] != approved["source_ref"]
                            or _third_party_decimal(previous["cash_per_share"]) != 0
                            or _third_party_decimal(previous["share_multiplier"])
                               != _third_party_decimal(approved["share_multiplier"])):
                        raise ValueError
                except (ValueError, TypeError, InvalidOperation):
                    raise ValueError("third-party-capitalization-unapproved-effective-action") from None
            if not candidates and not comparisons:
                continue
            if previous is not None:
                result["actions"] = frame.loc[~match].reset_index(drop=True)
                if _third_party_decimal(previous["share_multiplier"]) != 1:
                    change = dict(symbol=symbol, ex_date=day.strftime("%Y-%m-%d"))
                    if change not in changed_units:
                        changed_units.append(change)
            result["unresolved_candidates"] = [row for row in result["unresolved_candidates"] if not same_key(row)]
            if resolution_id not in role_ids:
                role_audit.append(dict(symbol=symbol, vendor_event_date=day.strftime("%Y-%m-%d"),
                    resolution_id=resolution_id, evidence=evidence, prior_candidates=copy.deepcopy(candidates),
                    verified_provider_comparisons=copy.deepcopy(comparisons), removed_effective_action=previous,
                    resolution="documented-third-party-capitalization-not-ordinary-shareholder-entitlement"))
                role_ids.add(resolution_id)
        result.update(third_party_capitalization_resolution=role_audit,
                      third_party_capitalization_resolution_count=len(role_audit))
    result.update(original_resolution=resolutions, original_resolution_count=len(resolutions),
        requires_cached_share_unit_refresh=bool(changed_units), share_unit_refresh_events=changed_units)
    if changed_units:
        result["share_unit_refresh_applied"] = False
    return result


def audit_held_action_conflicts(holdings, unresolved_candidates, calendar):
    """对完整日终持仓检查未解动作；无权益的证券不阻断整个投资池。

    使用真实登记日收盘旧股快照。登记日未知或不合法时只阻断实际曾持有的可能权益，
    不猜前一交易日。除权日未知时，仅实际出现过持仓的证券进入待人工检查清单。
    """
    columns = ["symbol", "ex_date", "record_date", "holding_date", "held_shares",
               "reasons", "blocks_confirmation"]
    if holdings is None or len(holdings) == 0 or not unresolved_candidates:
        return pd.DataFrame(columns=columns)
    positions = pd.DataFrame(holdings).copy()
    positions["trade_date"] = pd.to_datetime(positions.trade_date).dt.normalize()
    positions["symbol"] = positions.symbol.map(normalize_symbol)
    positions["shares"] = pd.to_numeric(positions.shares, errors="raise")
    dates = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize()
    if (dates.has_duplicates or not dates.is_monotonic_increasing or positions.duplicated(
            ["symbol", "trade_date"]).any() or not np.isfinite(positions.shares).all()
            or positions.shares.lt(0).any()):
        raise ValueError("action audit requires complete unique daily position snapshots")
    output = []
    for candidate in unresolved_candidates:
        symbol = normalize_symbol(candidate["symbol"])
        ex = pd.to_datetime(candidate.get("ex_date"), errors="coerce")
        record = pd.to_datetime(candidate.get("record_date"), errors="coerce")
        valid_record = pd.notna(record) and record in dates and (pd.isna(ex) or record < ex)
        if valid_record:
            matched = positions[positions.symbol.eq(symbol) & positions.trade_date.eq(record)
                                & positions.shares.gt(0)]
        else:
            if pd.notna(record) and len(dates) and record < dates[0]:
                continue
            matched = positions[positions.symbol.eq(symbol) & positions.shares.gt(0)]
            if pd.notna(ex):
                matched = matched[matched.trade_date.lt(ex)]
        if not matched.empty:
            output.append(dict(symbol=symbol, ex_date=candidate.get("ex_date"),
                record_date=candidate.get("record_date"), holding_date=matched.iloc[0].trade_date,
                held_shares=float(matched.iloc[0].shares), reasons=candidate.get("reasons", []),
                blocks_confirmation=True))
    return pd.DataFrame(output, columns=columns)


def local_action_share_multipliers(root=None, symbols=None, end=None):
    """只读本地动作轻量取得拆前/拆后倍率，供TS缺失stk_div独立交叉填充。"""
    selected = None if symbols is None else sorted({_action_symbol(s) for s in symbols})
    filters = []
    if selected is not None:
        filters.append(("symbol", "in", selected))
    if end is not None:
        filters.append(("action_date", "<=", pd.Timestamp(end).normalize()))
    raw = _Reader(root).read("corporate_actions", ["symbol", "action_date", "action_type",
        "share_multiplier"], filters=filters or None)
    output = {}
    for (symbol, ex), group in raw.groupby(["symbol", "action_date"], sort=True):
        if not group.action_type.isin(["cash_dividend", "bonus", "split"]).all():
            raise ValueError("unsupported local corporate action in share multiplier crosscheck")
        rates = pd.to_numeric(group.loc[group.action_type.isin(["bonus", "split"]),
                                        "share_multiplier"], errors="raise")
        if not np.isfinite(rates).all() or rates.le(0).any():
            raise ValueError("invalid local share multiplier crosscheck")
        output[(symbol[2:] + "." + symbol[:2], pd.Timestamp(ex).strftime("%Y-%m-%d"))] = float(rates.prod())
    return output


def _interval_value(dates, frame, field):
    result = pd.Series(pd.NA, index=dates, dtype="string")
    for row in frame.sort_values("start_date").itertuples(index=False):
        active = (dates >= row.start_date) & (dates <= row.end_date)
        if result.loc[active].notna().any():
            raise ValueError("overlapping industry intervals")
        result.loc[active] = str(getattr(row, field))
    return result


def _symbol_bars(symbol, security, prices, state, value, turnover, industry, membership,
                 actions, calendar, start, end):
    dates = prices.index
    frame = prices.copy()
    frame["symbol"] = symbol
    frame["security_model"] = "CDR" if symbol.startswith("SH689") else "ordinary-a-share"
    previous = pd.Series(calendar[:-1], index=calendar[1:])
    frame["observation_date"] = dates.map(previous)
    frame["in_historical_universe"] = False
    for row in membership.itertuples(index=False):
        active = frame.observation_date.between(row.start_date, row.end_date)
        frame.loc[active, "in_historical_universe"] = True
    frame["industry"] = _interval_value(dates, industry, "industry_code").shift(1)
    listed = calendar.searchsorted(pd.Timestamp(security.listing_date), side="left")
    frame["listing_sessions_lag"] = calendar.get_indexer(dates) - listed
    frame["amount_med20_lag"] = frame.money.where(
        np.isfinite(frame.money) & frame.money.ge(0)).rolling(20, min_periods=20).median().shift(1)
    # 拆份只转换股数单位；现金分红引起的复权因子变化绝不能用于改变股数。
    cumulative = pd.Series(1., index=dates)
    for row in actions[actions.symbol.eq(symbol)].itertuples(index=False):
        cumulative.loc[dates >= row.ex_date] *= row.share_multiplier
    available_volume = frame.volume.where(np.isfinite(frame.volume) & frame.volume.gt(0)
                                         & frame.open.gt(0)).dropna()
    real_volume = available_volume / cumulative.loc[available_volume.index]
    median = real_volume.rolling(20, min_periods=20).median().reindex(dates).ffill().shift(1)
    frame["lag_median_volume"] = median * cumulative
    frame["share_unit_multiplier"] = cumulative
    for name in ("market_cap", "circulating_market_cap"):
        series = (value.set_index("trade_date")[name].reindex(dates)
                  if not value.empty else pd.Series(np.nan, index=dates))
        if name == "circulating_market_cap" and not turnover.empty:
            series = series.fillna(turnover.set_index("trade_date")[name].reindex(dates))
        frame[name + "_lag"] = series.shift(1)
    market = state.set_index("trade_date").reindex(dates)
    for name in ("is_st", "high_limit", "low_limit", "no_price_limit",
                 "status_quality", "st_quality", "limit_quality", "status_source",
                 "st_source", "limit_source"):
        frame[name] = market[name]
    frame["reported_paused"] = market.paused.astype("boolean")
    direct_pause = (market.status_source.notna()
                    & ~market.status_source.eq("qlib-community-cn/derived")
                    & market.status_quality.isin(["A", "B"]))
    frame["paused_at_open"] = market.paused.where(direct_pause).astype("boolean")
    # 已有真实开盘报价可作为日频开盘代理；未拿到报价则拒单。它不证明盘口可成交。
    open_known = np.isfinite(frame.open) & frame.open.gt(0)
    # 仅供成交后的输入验收，不能用于当日开盘下单或当日事前选股。
    frame["not_executable_quote"] = (~open_known | ~np.isfinite(frame.volume) | frame.volume.le(0))
    st_known = frame.st_quality.isin(["A", "B"]) & frame.is_st.notna()
    limits_known = frame.limit_quality.isin(["A", "B"]) & (
        frame.no_price_limit.eq(True)
        | (frame.high_limit.notna() & frame.low_limit.notna()))
    known = open_known & st_known & limits_known
    pause = frame.paused_at_open.fillna(False).astype(bool)
    for side, limit, compare in (("buy", "high_limit", "ge"), ("sell", "low_limit", "le")):
        at_limit = (frame.open.ge(frame[limit] - .001) if compare == "ge"
                    else frame.open.le(frame[limit] + .001)) & ~frame.no_price_limit.eq(True)
        blocked = pause | at_limit
        if side == "buy":
            blocked |= frame.is_st.eq(True).fillna(False)
        frame[side + "_blocked"] = blocked.where(known).astype("boolean")
    # 账户接口用此列；不把日终推导暂停传给开盘撮合。
    frame["paused"] = frame.paused_at_open.fillna(False).astype(bool)
    lag_st = pd.Series(frame.is_st.to_numpy(), index=dates).shift(1)
    lag_st_quality = frame.st_quality.shift(1).isin(["A", "B"])
    frame["screen_eligible"] = (frame.in_historical_universe & frame.industry.notna()
        & ~frame.industry.isin(["480000", "490000"])
        & frame.security_model.ne("CDR")
        & frame.listing_sessions_lag.ge(120) & frame.amount_med20_lag.ge(20_000_000)
        & lag_st.eq(False).fillna(False) & lag_st_quality)
    frame["mom21_lag"] = prices.close.mul(prices.factor).pct_change(21, fill_method=None).shift(1)
    frame.index.name = "trade_date"
    return frame.loc[(dates >= start) & (dates <= end)].reset_index()


def _lifecycle_events(master, start, end):
    ended = master[(master.end_date.ge(start)) & master.end_date.lt(end)
                   & ~master.active_at_source_end.fillna(False)].copy()
    ended = ended.rename(columns={"end_date": "last_quote_date", "delisting_date": "event_date"})
    ended["event_date"] = ended.event_date.fillna(ended.last_quote_date)
    ended["resolution_status"] = "unresolved"
    ended["required_evidence"] = "official cash exit / share exchange / code continuity / delisting settlement"
    return ended[["symbol", "last_quote_date", "event_date", "canonical_symbol",
                  "lifecycle_status", "lifecycle_quality", "lifecycle_source",
                  "resolution_status", "required_evidence"]].reset_index(drop=True)


def _documented_share_exchange(evidence):
    """只解析官方有据换股；缓存区间边界不代表实际最后交易日。"""
    required = {"kind", "symbol", "new_symbol", "exchange_date", "share_available_date", "ratio",
                "source_ref", "source_publication_date", "fractional_policy"}
    if (not isinstance(evidence, dict) or required.difference(evidence)
            or evidence.get("kind") != "share-exchange"
            or evidence.get("fractional_policy") != "floor-whole-shares-conservative"):
        raise ValueError("lifecycle-review-incomplete-share-exchange")
    def source(value, published):
        parsed = urlsplit(str(value or ""))
        host = parsed.hostname or ""
        if not (parsed.scheme == "https" and parsed.path and not parsed.username and not parsed.password
                and any(host == h or host.endswith("." + h) for h in ("cninfo.com.cn", "sse.com.cn", "szse.cn"))):
            raise ValueError
        dated = re.search(r"/finalpage/(\d{4}-\d{2}-\d{2})/", parsed.path)
        if dated and dated.group(1) != published.strftime("%Y-%m-%d"):
            raise ValueError
    try:
        row = dict(evidence, symbol=_action_symbol(evidence["symbol"]),
                   new_symbol=_action_symbol(evidence["new_symbol"]))
        if isinstance(evidence["ratio"], (bool, np.bool_)):
            raise ValueError
        ratio = Decimal(str(evidence.get("ratio_decimal", evidence["ratio"])))
        original_ratio = Decimal(str(evidence["ratio"]))
        if (row["symbol"] == row["new_symbol"] or not ratio.is_finite() or ratio <= 0
                or not original_ratio.is_finite() or original_ratio != ratio):
            raise ValueError
        row["ratio_decimal"] = format(ratio, "f")
        row["ratio"] = evidence["ratio"] if isinstance(evidence["ratio"], str) else float(ratio)
        for field in ("exchange_date", "share_available_date", "source_publication_date", "record_date",
                      "last_tradable_date", "old_suspension_start", "old_suspension_source_publication_date"):
            value = pd.to_datetime(evidence.get(field), errors="coerce")
            row[field] = value.normalize() if pd.notna(value) else pd.NaT
        ex, listed, published = row["exchange_date"], row["share_available_date"], row["source_publication_date"]
        if (pd.isna(ex) or pd.isna(listed) or pd.isna(published) or listed < ex or published >= ex
                or pd.notna(row["record_date"]) and row["record_date"] >= ex
                or pd.notna(row["last_tradable_date"]) and row["last_tradable_date"] >= ex):
            raise ValueError
        policy = evidence.get("pre_listing_valuation_policy")
        if pd.notna(policy) and policy != "carry-old-last-value-through-final-ratio":
            raise ValueError
        row["pre_listing_valuation_policy"] = policy
        source(row["source_ref"], published)
        if pd.notna(row["old_suspension_start"]):
            row["old_suspension_source_ref"] = (evidence.get("old_suspension_source_ref")
                or evidence.get("suspension_source_ref") or row["source_ref"])
            if pd.isna(row["old_suspension_source_publication_date"]):
                alias_date = pd.to_datetime(evidence.get("suspension_source_publication_date"), errors="coerce")
                row["old_suspension_source_publication_date"] = alias_date.normalize() if pd.notna(alias_date) else published
            source(row["old_suspension_source_ref"], row["old_suspension_source_publication_date"])
            if (row["old_suspension_start"] > ex or pd.notna(row["last_tradable_date"])
                    and row["last_tradable_date"] >= row["old_suspension_start"]):
                raise ValueError
        row["conversion_id"] = str(evidence.get("conversion_id") or "%s->%s@%s" % (
            row["symbol"], row["new_symbol"], ex.strftime("%Y-%m-%d")))
    except (ValueError, TypeError, OverflowError, InvalidOperation):
        raise ValueError("lifecycle-review-invalid-source-date-symbol-or-ratio") from None
    return row


def apply_lifecycle_review(lifecycle_events, review, *, symbols=None, start=None, end=None):
    """纯函数：保留所有原结束事件，仅给对应行补已文档化换股，不能直接resolved。"""
    if isinstance(review, (str, Path)):
        review = json.loads(Path(review).read_text(encoding="utf-8"))
    if not isinstance(review, dict) or not isinstance(review.get("events"), list):
        raise ValueError("lifecycle-review-requires-events")
    normalized = [_documented_share_exchange(e) for e in review["events"]]
    if len({r["symbol"] for r in normalized}) != len(normalized):
        raise ValueError("lifecycle-review-duplicate-old-symbol")
    frame = pd.DataFrame(lifecycle_events).copy(deep=True)
    if not frame.empty:
        frame["symbol"] = frame.symbol.map(_action_symbol)
    selected = None if symbols is None else {_action_symbol(s) for s in symbols}
    lower, upper = pd.to_datetime(start), pd.to_datetime(end)
    extra = {"kind": None, "new_symbol": None, "exchange_date": pd.NaT, "share_available_date": pd.NaT,
        "ratio": None, "ratio_decimal": None, "source_ref": None, "source_publication_date": pd.NaT, "record_date": pd.NaT,
        "fractional_policy": None, "conversion_id": None, "last_tradable_date": pd.NaT,
        "old_suspension_start": pd.NaT, "old_suspension_source_ref": None,
        "old_suspension_source_publication_date": pd.NaT, "lifecycle_review_evidence": None,
        "raw_resolution_status": None, "pre_listing_valuation_policy": None}
    for name, default in extra.items():
        if name not in frame:
            frame[name] = pd.Series([default] * len(frame), index=frame.index,
                                   dtype=object if default is None else None)
    pauses, applied = [], 0
    for row in normalized:
        if (selected is not None and row["symbol"] not in selected
                or pd.notna(lower) and row["exchange_date"] < lower
                or pd.notna(upper) and row["exchange_date"] > upper):
            continue
        matches = frame.symbol.map(_action_symbol).eq(row["symbol"])
        if int(matches.sum()) != 1:
            raise ValueError("lifecycle-review-unmatched-or-ambiguous-old-symbol")
        index = frame.index[matches][0]
        if not frame.at[index, "raw_resolution_status"]:
            frame.at[index, "raw_resolution_status"] = frame.at[index, "resolution_status"]
        for field in extra:
            if field in row:
                frame.at[index, field] = row[field]
        frame.at[index, "resolution_status"] = "documented-share-exchange"
        frame.at[index, "lifecycle_review_evidence"] = copy.deepcopy(next(e for e in review["events"]
            if _action_symbol(e["symbol"]) == row["symbol"]))
        applied += 1
        if pd.notna(row["old_suspension_start"]):
            pauses.append(dict(symbol=row["symbol"], start_date=row["old_suspension_start"].strftime("%Y-%m-%d"),
                end_date=row["exchange_date"].strftime("%Y-%m-%d"), source_ref=row["old_suspension_source_ref"],
                source_publication_date=row["old_suspension_source_publication_date"].strftime("%Y-%m-%d"),
                retains_original_prices_for_valuation=True))
    return {"lifecycle_events": frame, "pause_override_events": pauses,
            "documented_share_exchange_count": applied,
            "last_quote_date_semantics": "last cached-bar interval boundary; not proof of tradability"}


def _share_exchange_execution_errors(event, ledger, positions, dates, documented_ids):
    errors = []
    try:
        documented = _documented_share_exchange(event)
    except ValueError:
        return ["undocumented-share-exchange"]
    if event.get("resolution_status") != "documented-share-exchange":
        return ["undocumented-share-exchange"]
    required = {"symbol", "new_symbol", "conversion_id", "exchange_date", "executed_date",
        "share_available_date", "ratio", "source_ref", "fractional_policy", "status",
        "old_shares_before", "old_shares_after", "new_shares_before", "new_shares_after", "new_shares_issued"}
    if ledger.empty:
        return ["missing-execution-ledger"]
    if required.difference(ledger):
        return ["incomplete-execution-ledger"]
    matches = ledger[ledger.conversion_id.eq(documented["conversion_id"])]
    if len(matches) != 1:
        return ["missing-or-duplicate-conversion-execution"]
    row = matches.iloc[0]
    try:
        execution = pd.Timestamp(row.executed_date).normalize()
        index = dates.searchsorted(documented["exchange_date"], side="left")
        if index >= len(dates) or execution != dates[index]:
            errors.append("incorrect-execution-date")
        ledger_ratio = Decimal(str(row.ratio))
        if (row.status != "executed" or _action_symbol(row.symbol) != documented["symbol"]
                or _action_symbol(row.new_symbol) != documented["new_symbol"]
                or pd.Timestamp(row.exchange_date).normalize() != documented["exchange_date"]
                or pd.Timestamp(row.share_available_date).normalize() != documented["share_available_date"]
                or row.source_ref != documented["source_ref"]
                or row.fractional_policy != documented["fractional_policy"]
                or not ledger_ratio.is_finite() or ledger_ratio != Decimal(documented["ratio_decimal"])):
            errors.append("execution-terms-or-source-mismatch")
        quantities = {name: float(row[name]) for name in ("old_shares_before", "old_shares_after",
            "new_shares_before", "new_shares_after", "new_shares_issued")}
        if (any(not np.isfinite(v) or v < 0 or abs(v - round(v)) > 1e-8 for v in quantities.values())
                or quantities["old_shares_before"] <= 0):
            return errors + ["invalid-execution-share-quantities"]
        old = quantities["old_shares_before"]
        ratio_decimal = Decimal(documented["ratio_decimal"])
        with localcontext() as context:
            context.prec = max(50, len(str(int(old))) + len(ratio_decimal.as_tuple().digits) + 4)
            exact = Decimal(int(old)) * ratio_decimal
            issued = exact.to_integral_value(rounding=ROUND_FLOOR)
            fraction = exact - issued
        if (quantities["old_shares_after"] != 0 or quantities["new_shares_issued"] != float(issued)
                or abs(quantities["new_shares_after"] - quantities["new_shares_before"] - float(issued)) > 1e-8):
            errors.append("old-clearance-or-new-issuance-mismatch")
        if fraction and (pd.isna(row.get("uncredited_fractional_shares")) or abs(
                float(row["uncredited_fractional_shares"]) - float(fraction)) > 1e-8):
            errors.append("unreported-or-inconsistent-fractional-shares")
        if pd.notna(row.get("uncredited_fractional_shares_decimal")) and Decimal(str(
                row["uncredited_fractional_shares_decimal"])) != fraction:
            errors.append("exact-fractional-share-conservation-mismatch")
        previous_day = dates[index - 1] if 0 < index <= len(dates) else pd.NaT
        previous_old = positions.loc[positions.symbol.eq(documented["symbol"])
            & positions.trade_date.eq(previous_day), "shares"].sum()
        if abs(previous_old - old) > 1e-8:
            errors.append("old-shares-before-snapshot-mismatch")
        if not positions[positions.symbol.eq(documented["symbol"]) & positions.trade_date.ge(execution)
                         & positions.shares.gt(0)].empty:
            errors.append("old-security-residual-after-conversion")
        group = ledger[ledger.new_symbol.map(_action_symbol).eq(documented["new_symbol"])
                       & pd.to_datetime(ledger.executed_date).dt.normalize().eq(execution)
                       & ledger.status.eq("executed")].sort_values("conversion_id")
        if not set(group.conversion_id).issubset(documented_ids):
            errors.append("undocumented-receipt-in-same-day-group")
        before = pd.to_numeric(group.new_shares_before, errors="raise").to_numpy(float)
        after = pd.to_numeric(group.new_shares_after, errors="raise").to_numpy(float)
        credits = pd.to_numeric(group.new_shares_issued, errors="raise").to_numpy(float)
        if (not np.isfinite(np.r_[before, after, credits]).all() or (np.r_[before, after, credits] < 0).any()
                or not np.allclose(after - before, credits, rtol=0, atol=1e-8)
                or len(before) > 1 and not np.allclose(before[1:], after[:-1], rtol=0, atol=1e-8)):
            errors.append("same-day-new-share-credit-chain-mismatch")
        previous_new = positions.loc[positions.symbol.eq(documented["new_symbol"])
            & positions.trade_date.eq(previous_day), "shares"].sum()
        if not len(before) or abs(before[0] - previous_new) > 1e-8:
            errors.append("new-shares-before-snapshot-mismatch")
        flows = []
        for field in ("new_shares_bought_after_conversion", "new_shares_sold_after_conversion"):
            values = pd.to_numeric(group[field], errors="raise") if field in group else pd.Series([0.])
            if not np.isfinite(values).all() or values.lt(0).any() or values.nunique() != 1:
                errors.append("ambiguous-post-conversion-trading-flow")
                flows.append(float("nan"))
            else:
                flows.append(float(values.iloc[0]))
        closing = positions.loc[positions.symbol.eq(documented["new_symbol"])
            & positions.trade_date.eq(execution), "shares"].sum()
        if not len(after) or abs(closing - after[-1] - flows[0] + flows[1]) > 1e-8:
            errors.append("new-security-receipt-not-visible-in-closing-holdings")
        if "new_shares_end_of_day" in group and not np.allclose(pd.to_numeric(
                group.new_shares_end_of_day, errors="raise"), closing, rtol=0, atol=1e-8):
            errors.append("execution-ledger-closing-position-mismatch")
    except (ValueError, TypeError, KeyError, InvalidOperation, IndexError):
        errors.append("invalid-execution-ledger")
    return sorted(set(errors))


def audit_held_lifecycle_events(holdings, lifecycle_events, calendar, executed_lifecycle=None):
    """检查原缓存区间结束边界及以后首次实际正持仓；换股必须有可核对执行凭证。

    holdings 必须来自完整逐日账户持仓快照；calendar 是同次账户完整日历。
    结果只作阻断清单，不自动归零、换股或用末价进行现金结算。
    """
    columns = list(dict.fromkeys(list(lifecycle_events.columns) + ["holding_date", "held_shares", "material_evidence",
        "blocks_confirmation", "execution_audit_status", "execution_errors"]))
    if len(lifecycle_events) == 0:
        return pd.DataFrame(columns=columns)
    frame = (pd.DataFrame(holdings).copy() if holdings is not None and len(holdings)
             else pd.DataFrame(columns=["symbol", "trade_date", "shares"]))
    frame["symbol"] = frame.symbol.map(_action_symbol)
    frame["trade_date"] = pd.to_datetime(frame.trade_date).dt.normalize()
    frame["shares"] = pd.to_numeric(frame.shares, errors="raise").astype(float)
    dates = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize()
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("account calendar must be unique and increasing")
    if (frame.duplicated(["symbol", "trade_date"]).any()
            or not np.isfinite(frame.shares).all() or frame.shares.lt(0).any()):
        raise ValueError("holdings must be complete daily position snapshots")
    ledger = pd.DataFrame(executed_lifecycle) if executed_lifecycle is not None else pd.DataFrame()
    documented_ids = {str(r.get("conversion_id")) for r in lifecycle_events.to_dict("records")
                      if r.get("kind") == "share-exchange" and r.get("resolution_status") == "documented-share-exchange"}
    records = []
    for row in lifecycle_events.to_dict("records"):
        row["symbol"] = _action_symbol(row["symbol"])
        last_quote = pd.Timestamp(row["last_quote_date"])
        if dates.empty or last_quote > dates[-1]:
            continue
        index = dates.searchsorted(last_quote, side="right") - 1
        boundary = dates[max(0, index)]
        position = frame[frame.symbol.eq(row["symbol"]) & frame.trade_date.ge(boundary)
                         & frame.trade_date.isin(dates) & frame.shares.gt(0)].sort_values("trade_date")
        material_evidence = "daily-holdings-after-cached-boundary"
        share_exchange = row.get("kind") == "share-exchange" or row.get("resolution_status") == "documented-share-exchange"
        if position.empty and share_exchange:
            exchange = pd.to_datetime(row.get("exchange_date"), errors="coerce")
            before_index = dates.searchsorted(exchange, side="left") - 1 if pd.notna(exchange) else -1
            if before_index >= 0:
                position = frame[frame.symbol.eq(row["symbol"]) & frame.trade_date.eq(dates[before_index])
                                 & frame.shares.gt(0)]
                material_evidence = "pre-conversion-daily-holdings"
        if position.empty and share_exchange and not ledger.empty and "conversion_id" in ledger:
            claims = ledger[ledger.conversion_id.eq(row.get("conversion_id"))]
            for claim in claims.to_dict("records"):
                before = pd.to_numeric(claim.get("old_shares_before"), errors="coerce")
                issued = pd.to_numeric(claim.get("new_shares_issued"), errors="coerce")
                if (pd.notna(before) and before > 0) or (pd.notna(issued) and issued > 0):
                    claimed_day = pd.to_datetime(claim.get("executed_date"), errors="coerce")
                    position = pd.DataFrame([dict(trade_date=claimed_day if pd.notna(claimed_day)
                        else row.get("exchange_date"), shares=float(before) if pd.notna(before) else 0.)])
                    material_evidence = "positive-execution-ledger-claim"
                    break
        if not position.empty:
            first = position.iloc[0]
            errors = _share_exchange_execution_errors(row, ledger, frame, dates, documented_ids) if share_exchange else []
            records.append(dict(row, holding_date=first.trade_date, held_shares=float(first.shares), material_evidence=material_evidence,
                blocks_confirmation=bool(errors) if share_exchange else row.get("resolution_status") != "resolved",
                execution_audit_status=("verified-share-exchange" if not errors else "blocked-share-exchange")
                    if share_exchange else "legacy-lifecycle-audit",
                execution_errors=errors))
    return pd.DataFrame(records, columns=columns)


def audit_executed_quote_validity(trades, bars):
    """成交后检查实际是否有成交量；完整日量不能反向决定开盘可交易状态。"""
    columns = ["trade_date", "symbol", "filled_shares", "filled_shares_daily_total", "open", "volume", "reason",
               "blocks_confirmation"]
    if trades is None or len(trades) == 0:
        return pd.DataFrame(columns=columns)
    orders = pd.DataFrame(trades).copy()
    orders["trade_date"] = pd.to_datetime(orders.trade_date).dt.normalize()
    orders["filled_shares"] = pd.to_numeric(orders.filled_shares, errors="raise")
    quotes = bars[["trade_date", "symbol", "open", "volume"]].copy()
    quotes["trade_date"] = pd.to_datetime(quotes.trade_date).dt.normalize()
    if quotes.duplicated(["trade_date", "symbol"]).any():
        raise ValueError("quote audit requires unique raw bars")
    joined = orders.loc[orders.filled_shares.gt(0), ["trade_date", "symbol", "filled_shares"]].merge(
        quotes, on=["trade_date", "symbol"], how="left", validate="many_to_one")
    joined["filled_shares_daily_total"] = joined.groupby(["trade_date", "symbol"])[
        "filled_shares"].transform("sum")
    bad_quote = (~np.isfinite(joined.open) | joined.open.le(0)
                 | ~np.isfinite(joined.volume) | joined.volume.le(0))
    single_excess = joined.filled_shares.gt(joined.volume + 1e-8)
    combined_excess = joined.filled_shares_daily_total.gt(joined.volume + 1e-8)
    invalid = bad_quote | single_excess | combined_excess
    joined["reason"] = np.select([bad_quote, single_excess, combined_excess],
        ["missing_or_nonpositive_realized_volume_or_quote", "fill-exceeds-realized-volume",
         "combined-fills-exceed-realized-volume"], default="")
    joined = joined.loc[invalid].copy()
    joined["blocks_confirmation"] = True
    return joined.reindex(columns=columns)


def load_market_inputs(root=None, symbols=None, start=START, end=END, *, qlib_root=None,
                       corporate_actions=None, dividend_report=None, independent_actions=None,
                       original_action_review=None, lifecycle_review=None, warmup_sessions=63):
    """加载请求范围的历史市场输入；空缺保持空缺，不据回报选择证券。

    symbols=None 只加载区间曾属于 CSI300 或 CSI500 的证券；传 symbols 可用于分批。
    corporate_actions 允许注入有来源的支付日/新增股上市日；同证券除权日整条替换。
    dividend_report 为离线TS标准化候选，按金额和送转核对后补日期，冲突保留两侧。
    independent_actions 为有URL的独立行动表；本地缺键才添加，已有实质差异不覆盖。
    calendar 仅含评价日期，bars 默认保留此前63个交易日供账户自身计算历史量。
    bars 自带前20条真实股数中位数，筛选字段落在 observation_date。
    """
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if pd.isna(start) or pd.isna(end) or start > end:
        raise ValueError("invalid market date range")
    if (not np.isfinite(warmup_sessions) or warmup_sessions < 0
            or int(warmup_sessions) != warmup_sessions):
        raise ValueError("warmup_sessions must be a nonnegative integer")
    reader = _Reader(root)
    qlib_root = Path(qlib_root) if qlib_root is not None else data_path("qlib/cn_data")
    calendar = pd.DatetimeIndex(pd.to_datetime((qlib_root / "calendars/day.txt").read_text().splitlines()))
    if calendar.empty or calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError("invalid Qlib calendar")
    requested_calendar = calendar[(calendar >= start) & (calendar <= end)]
    if requested_calendar.empty:
        raise ValueError("requested range has no local trading sessions")
    position = calendar.searchsorted(requested_calendar[0])
    observation_start = calendar[max(0, position - 1)]
    bar_start = calendar[max(0, position - int(warmup_sessions))]
    state_start = calendar[max(0, position - int(warmup_sessions) - 21)]
    membership = pd.concat([
        read_qlib_index_membership(index, qlib_root / "instruments" / name)
        for index, name in (("SH000300", "csi300.txt"), ("SH000905", "csi500.txt"))
    ], ignore_index=True)
    membership = membership[membership.end_date.ge(observation_start)
                            & membership.start_date.le(end)].reset_index(drop=True)
    candidates = set(membership.symbol)
    selected = sorted(candidates if symbols is None else {normalize_symbol(s) for s in symbols})
    if not selected:
        raise ValueError("at least one historical security is required")
    master = reader.read("security_master", MASTER_COLUMNS,
                         filters=[("symbol", "in", selected), ("asset_type", "=", "stock")])
    missing_master = sorted(set(selected).difference(master.symbol))
    if missing_master:
        raise ValueError(f"missing security lifecycle rows: {missing_master}")
    local_actions = reader.read("corporate_actions", ["symbol", "action_date", "action_type",
        "cash_per_share", "share_multiplier"], filters=[("symbol", "in", selected),
        ("action_date", "<=", end)])
    # 早于请求期的送转也用于单位对齐，最终返回值再裁剪。
    actions = _prepare_actions(local_actions, corporate_actions, selected, calendar[0], end)
    reconciliation = None
    if dividend_report is not None or independent_actions is not None:
        reconciliation = reconcile_corporate_actions(actions, dividend_report,
            symbols=selected, start=calendar[0], end=end, independent_actions=independent_actions)
        actions = reconciliation["actions"]
    if original_action_review is not None:
        reconciliation = apply_original_action_evidence(reconciliation or {
            "actions": actions, "comparisons": [], "unresolved_candidates": []}, original_action_review,
            symbols=selected, start=calendar[0], end=end)
        actions = reconciliation["actions"]
    bar_parts, industry_parts, missing = [], [], []
    quality_counts = {name: {} for name in ("status_quality", "st_quality", "limit_quality")}
    for security in master.itertuples(index=False):
        symbol = security.symbol
        prices = _raw_prices(qlib_root, symbol, calendar, end)
        if prices.empty or prices.index[-1] < start:
            missing.append(dict(symbol=symbol, reason="no_quote_in_requested_range"))
            continue
        date_filter = [("trade_date", ">=", state_start), ("trade_date", "<=", end)]
        state = reader.read("daily_market_state", STATE_COLUMNS, filters=date_filter, symbol=symbol)
        value = reader.read("daily_valuation", ["trade_date", "market_cap", "circulating_market_cap"],
                            filters=date_filter, symbol=symbol, optional=True)
        turnover = reader.read("daily_turnover", ["trade_date", "circulating_market_cap"],
                               filters=date_filter, symbol=symbol, optional=True)
        industry = reader.read("industry_membership", ["symbol", "industry_code", "classification",
            "start_date", "end_date", "quality_grade"], filters=[("classification", "=", "sw_l1"),
            ("start_date", "<=", end), ("end_date", ">=", state_start)], symbol=symbol)
        industry_parts.append(industry)
        bars = _symbol_bars(symbol, security, prices, state, value, turnover, industry,
                           membership[membership.symbol.eq(symbol)], actions, calendar, bar_start, end)
        evaluation_bars = bars[bars.trade_date.ge(start)]
        for name in quality_counts:
            for grade, count in evaluation_bars[name].fillna("unknown").value_counts().items():
                quality_counts[name][str(grade)] = quality_counts[name].get(str(grade), 0) + int(count)
        bar_parts.append(bars)
    bars = pd.concat(bar_parts, ignore_index=True) if bar_parts else pd.DataFrame()
    if not bars.empty:
        bars = bars.sort_values(["trade_date", "symbol"]).reset_index(drop=True)
        for name in ("symbol", "security_model", "industry", "status_quality", "st_quality", "limit_quality",
                     "status_source", "st_source", "limit_source"):
            bars[name] = bars[name].astype("category")
    industry = pd.concat(industry_parts, ignore_index=True) if industry_parts else pd.DataFrame()
    events = _lifecycle_events(master, start, end)
    lifecycle_details = None
    if lifecycle_review is not None:
        lifecycle_details = apply_lifecycle_review(events, lifecycle_review,
            symbols=selected, start=start, end=end)
        events = lifecycle_details["lifecycle_events"]
        for override in lifecycle_details["pause_override_events"]:
            changed = (bars.symbol.eq(override["symbol"]) & bars.trade_date.between(
                pd.Timestamp(override["start_date"]), pd.Timestamp(override["end_date"]))
                & ~bars.paused_at_open.eq(True).fillna(False)) if len(bars) else pd.Series(False, index=bars.index)
            override["newly_paused_rows"] = int(changed.sum())
            if changed.any():
                for field in ("paused_at_open", "paused", "buy_blocked", "sell_blocked"):
                    bars.loc[changed, field] = True
                if "pause_override_source_ref" not in bars:
                    bars["pause_override_source_ref"] = None
                bars.loc[changed, "pause_override_source_ref"] = override["source_ref"]
    returned_actions = actions[actions.ex_date.ge(bar_start)].reset_index(drop=True)
    evaluation_actions = returned_actions[returned_actions.ex_date.ge(start)]
    evaluation_bars = bars[bars.trade_date.ge(start)] if len(bars) else bars
    if reconciliation is not None and reconciliation.get("requires_cached_share_unit_refresh"):
        reconciliation["requires_cached_share_unit_refresh"] = False
        reconciliation["share_unit_refresh_applied"] = True  # 本次行情字段已按恢复后的动作重新构造。
    audit = {"schema_version": 1, "period": {"start": str(start.date()), "end": str(end.date())},
        "bar_warmup_start": str(bar_start.date()), "warmup_sessions": int(warmup_sessions),
        "historical_pool_symbols": len(candidates), "loaded_symbols": int(bars.symbol.nunique()) if len(bars) else 0,
        "bar_rows": len(bars), "evaluation_bar_rows": len(evaluation_bars),
        "missing_quotes": missing, "quality_counts": quality_counts,
        "evaluation_postclose_invalid_quote_rows": int(evaluation_bars.not_executable_quote.sum()) if len(bars) else 0,
        "source_quality": {name: {"provider": m["provider"], "quality_grade": m["quality_grade"]}
                           for name, m in reader.manifests.items() if m is not None},
        "source_manifests": [{"dataset": name, "manifest_sha256": sha256_file(reader.store.manifest_path(name)),
            "row_count": m.get("row_count"), "date_range": m.get("date_range")}
            for name, m in reader.manifests.items() if m is not None],
        "qlib_provenance": {"provider": "qlib-community-cn", "quality_grade": "B",
            "calendar_sha256": sha256_file(qlib_root / "calendars/day.txt"),
            "csi300_sha256": sha256_file(qlib_root / "instruments/csi300.txt"),
            "csi500_sha256": sha256_file(qlib_root / "instruments/csi500.txt"),
            "source_manifest_sha256": (sha256_file(qlib_root / "source-manifest.json")
                                        if (qlib_root / "source-manifest.json").exists() else None)},
        "membership_quality": "B", "unresolved_lifecycle_events": len(events),
        "lifecycle_review": ({k: v for k, v in lifecycle_details.items() if k != "lifecycle_events"}
                             if lifecycle_details is not None else None),
        "excluded_security_models": {"CDR": [s for s in selected if s.startswith("SH689")]},
        "security_model_exclusion_rules": {"CDR": {
            "symbol_prefix": "SH689", "source_scope_retained": True,
            "reason": "CDR underlying-share earnings, cash distribution, tax and receipt units are outside the ordinary A-share model"}},
        "actions_missing_cash_pay_date": int((~evaluation_actions.cash_pay_date_known).sum()),
        "actions_missing_share_availability": int((~evaluation_actions.share_availability_known).sum()),
        "corporate_action_reconciliation": ({k: v for k, v in reconciliation.items() if k != "actions"}
                                             if reconciliation is not None else None),
        "execution_contract": {"prices": "raw CNY", "volume": "raw shares = Qlib volume * same-date factor * 100",
            "money": "CNY = Qlib amount * 1000", "selection_asof": "prior trading session",
            "capacity": "prior 20 actual positive quoted volume observations, split-unit aligned",
            "account_capacity": "account owns its own lag20 implementation using warmup bars",
            "pause_inferred_from_full_day_is_not_preopen": True,
            "realized_volume_validity": "post-run audit of actual fills; full-day volume is never a preopen signal",
            "missing_open_or_required_st_limit_state": "reject order; account may carry last price for valuation only",
            "dividends": "ex-date receivable; cash only on documented pay_date",
            "share_events": "ex-date units; tradable availability requires documented share_available_date",
            "security_models": "ordinary A-share units; SH689* CDR cash, tax and receipt units excluded from common screen"},
        "limitations": ["B/C public-source history may be revised; historical intervals are not strict vintages.",
            "Daily open is an execution proxy and does not establish auction queue fills.",
            "Unknown pay/list dates remain missing; no default cash settlement or same-day bonus availability.",
            "Unresolved lifecycle events require actual-held-position audit; no universal zero or last-price settlement."]}
    return MarketInputs(bars, requested_calendar, membership[membership.symbol.isin(selected)].reset_index(drop=True),
                        industry, returned_actions, events, master, audit)


def main():
    parser = argparse.ArgumentParser(description="导出 H1 本地市场输入审计，不计算收益")
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=END)
    parser.add_argument("--symbols", nargs="+")
    parser.add_argument("--warmup-sessions", type=int, default=63)
    parser.add_argument("--output", type=Path, default=data_path(DEFAULT_OUTPUT))
    args = parser.parse_args()
    result = load_market_inputs(symbols=args.symbols, start=args.start, end=args.end,
                                warmup_sessions=args.warmup_sessions)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("membership_intervals", "industry_intervals", "corporate_actions", "lifecycle_events"):
        getattr(result, name).to_parquet(args.output / f"{name}.parquet", index=False)
    (args.output / "audit.json").write_text(json.dumps(result.audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"bar_rows": len(result.bars), "symbols": result.audit["loaded_symbols"],
                      "unresolved_lifecycle_events": len(result.lifecycle_events),
                      "excluded_security_models": result.audit["excluded_security_models"]}))


if __name__ == "__main__":
    main()
