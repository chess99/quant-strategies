"""H1 冻结规格的离线运行器；缓存和明确验收不足时只保存原因。

导入与输入准备不计算投资收益。run_study 须由监督者显式调用；使用原始价股票
账户，所有诊断与20个匹配控制一起执行。供应商历史仍是B级回溯证据。
"""

import argparse
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quant_research.backtest import performance_metrics
from quant_research.paths import data_path
from quant_research.result_export import input_summary, prepare_result_directory, public_metadata, write_local_result_manifest


PROTOCOL = json.loads((HERE / "h1-protocol.json").read_text())
FIELDS = {
    "income": ("ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "comp_type", "n_income_attr_p", "update_flag"),
    "forecast": ("ts_code", "ann_date", "end_date", "type", "net_profit_min", "net_profit_max", "first_ann_date"),
    "express": ("ts_code", "ann_date", "end_date", "n_income", "is_audit"),
}
ACCOUNT_FIELDS = ("initial_cash", "commission", "min_commission", "slippage")


class InputAuditError(ValueError):
    """仅携带失败输入、来源与场景定位，不携带错误账户业绩。"""

    def __init__(self, reason_code, audit):
        self.audit = audit
        super().__init__(reason_code)


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SIGNAL = _load("personal_h1_run_signal", "h1_signal.py")
MARKET = _load("personal_h1_run_market", "h1_market.py")
PORTFOLIO = _load("personal_h1_run_portfolio", "h1_portfolio.py")
ACCOUNT = _load("personal_h1_run_account", "account.py")
TUSHARE = _load("personal_h1_run_tushare", "h1_tushare.py")
SINA = _load("personal_h1_run_sina", "h1_sina_actions.py")


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(v) for v in value]
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp, np.datetime64, date)):
        return None if pd.isna(value) else pd.Timestamp(value).isoformat()
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(public_metadata(clean_json(value), repo_root=ROOT), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _ts(symbol):
    value = str(symbol).upper()
    if re.fullmatch(r"(?:SH|SZ|BJ)\d{6}", value):
        value = value[2:] + "." + value[:2]
    if not re.fullmatch(r"\d{6}\.(?:SH|SZ|BJ)", value):
        raise ValueError("invalid-financial-symbol")
    return value


def _day(value):
    return pd.to_datetime(str(value), format="%Y%m%d" if re.fullmatch(r"\d{8}", str(value)) else "%Y-%m-%d").date()


def _semantic(row):
    normalized = {}
    for key, value in row.items():
        if key in {"n_income_attr_p", "net_profit_min", "net_profit_max", "n_income"} and value is not None:
            try:
                value = format(Decimal(str(value)).normalize(), "f")
            except InvalidOperation:
                value = str(value)
        elif value is not None and key in {"report_type", "update_flag", "comp_type", "is_audit"}:
            value = str(value)
        normalized[key] = value
    return hashlib.sha256(json.dumps(normalized, sort_keys=True, allow_nan=False).encode()).digest()


def _gaps(intervals, start, end):
    cursor, gaps = start, []
    for first, last in sorted(intervals):
        if last < cursor or first > end:
            continue
        if first > cursor:
            gaps.append((cursor, min(end, first - timedelta(days=1))))
        cursor = max(cursor, last + timedelta(days=1))
    if cursor <= end:
        gaps.append((cursor, end))
    return gaps


def load_financial_cache(cache_dir, symbols, start="20140101", end="20261023"):
    """逐请求装载最小H1字段；完整成功区间并集判断覆盖，不把截断父请求当成功。

    重叠窗口只按完整保留字段的经济语义去重；不同金额、公告日、report_type和
    update_flag均留作版本。单个请求解析后即丢弃宽表，不累积数百个收入表字段。
    scope complete 只是本地请求覆盖，不证明供应商首版、原件与非标准公告完整。
    """
    symbols, lower, upper = sorted({_ts(s) for s in symbols}), _day(start), _day(end)
    if not symbols or lower > upper:
        raise ValueError("invalid-financial-scope")
    output = {api: [] for api in FIELDS}
    seen = {api: set() for api in FIELDS}
    intervals, statuses, duplicates, input_rows = {}, Counter(), 0, 0
    for path in sorted(Path(cache_dir).glob("*.json")):
        if not re.fullmatch(r"[a-f0-9]{64}\.json", path.name):
            continue
        try:
            payload = json.loads(path.read_text())
            if not isinstance(payload, dict):
                continue  # 同目录可能有采集进度或覆盖摘要；它们不是API响应。
            api, params = payload.get("api_name"), payload.get("params", {})
            if not isinstance(params, dict):
                raise ValueError("invalid-request-params")
            symbol = params.get("ts_code")
            if api not in FIELDS or symbol not in symbols:
                continue
            kind = str(params.get("report_type")) if api == "income" else None
            if api == "income" and kind not in {"1", "4"}:
                continue
            first, last = _day(params["start_date"]), _day(params["end_date"])
            status = payload.get("status", "missing-status")
            statuses[status] += 1
            if status in {"success", "empty"}:
                intervals.setdefault((symbol, api, kind), []).append((first, last))
            if status not in {"success", "empty", "potential_truncation"}:
                continue
            fields, items = payload["response_fields"], payload["items"]
            if len(fields) != len(set(fields)) or not isinstance(items, list):
                raise ValueError("invalid-fields")
            positions = {name: fields.index(name) for name in FIELDS[api] if name in fields}
            if items and {"ts_code", "ann_date", "end_date"} - positions.keys():
                raise ValueError("missing-record-identity")
            for values in items:
                if not isinstance(values, list) or len(values) != len(fields):
                    raise ValueError("invalid-row-shape")
                row = {name: values[index] for name, index in positions.items()}
                if row["ts_code"] != symbol or (api == "income" and str(row.get("report_type")) != kind):
                    raise ValueError("record-outside-request-scope")
                input_rows += 1
                fingerprint = _semantic(row)
                if fingerprint in seen[api]:
                    duplicates += 1
                else:
                    seen[api].add(fingerprint)
                    output[api].append(row)
        except (ValueError, TypeError, KeyError, OSError) as error:
            raise ValueError("invalid-cached-financial-request") from error
    gaps = []
    for symbol in symbols:
        for api, kind in (("income", "1"), ("income", "4"), ("forecast", None), ("express", None)):
            for first, last in _gaps(intervals.get((symbol, api, kind), []), lower, upper):
                gaps.append(dict(symbol=symbol, api_name=api, report_type=kind,
                                 start=first.isoformat(), end=last.isoformat()))
    version = hashlib.sha256()
    for api in FIELDS:
        version.update(api.encode())
        for fingerprint in sorted(seen[api]):
            version.update(fingerprint)
    output["audit"] = dict(request_scope_complete=not gaps, provider_history_proven=False, input_version=version.hexdigest(),
        period={"start": lower.isoformat(), "end": upper.isoformat()}, symbols=len(symbols),
        request_status_counts=dict(statuses), input_rows=input_rows, duplicate_rows=duplicates,
        retained_rows={api: len(rows) for api, rows in output.items()}, coverage_gaps=gaps)
    return output


def _review(review):
    value = json.loads(Path(review).read_text()) if isinstance(review, (str, Path)) else dict(review)
    for key in ("original_mapping_checked", "scope_coverage_checked", "earlier_disclosures_checked"):
        if value.get(key) is not True:
            raise ValueError("input-review-required:" + key)
    if not value.get("symbols") or not isinstance(value.get("known_exclusions"), list) or not value.get("limitations"):
        raise ValueError("review-requires-scope-exclusions-limitations")
    value["symbols"] = sorted({_ts(s) for s in value["symbols"]})
    return value


def apply_timing_barrier(events, income):
    """较早原报时点缺失时不把晚到版本当首发；不改变收入值和历史可见日。"""
    earliest, count = {}, 0
    for row in income:
        if str(row.get("report_type")) != "1":
            continue
        try:
            announced, actual = _day(row["ann_date"]), _day(row["f_ann_date"])
            key = _ts(row["ts_code"]), _day(row["end_date"]).isoformat()
        except (ValueError, TypeError, KeyError):
            continue  # 畸形日期由signal合同单独阻断，不猜测其较早时点。
        if announced < actual:
            count += 1
            earliest[key] = min(earliest.get(key, announced), announced)
    output, records = [], []
    for original in events:
        event = dict(original)
        key = event["symbol"], event["report_period"]
        if key in earliest:
            published = event.get("publication_date")
            blocked = published is None or _day(published) > earliest[key]
            if blocked:
                event.update(eligible=False, reasons=list(dict.fromkeys(event["reasons"] + ["missing-initial-timing"])))
            records.append(dict(symbol=key[0], report_period=key[1], earliest_ann_date=earliest[key].isoformat(),
                first_recoverable_quantitative_date=published, blocks_first_event=blocked))
        output.append(event)
    blocked = sum(r["blocks_first_event"] for r in records)
    return output, dict(date_difference_rows=count, date_difference_periods=len(earliest),
        blocked_periods=blocked, covered_by_earlier_quantitative_periods=len(records) - blocked, records=records,
        interpretation="unrecovered initial timing; date differences alone do not prove numerical backfill")


def select_tax_basis_evidence(records, review):
    """按行动前可引用日max(公开日,有效起日)选最新批；坏批和冲突不退旧证据。"""
    entries, dates, audit_rows = {}, set(), []
    for row in review.get("evidence", []):
        try:
            published, valid = _day(row["source_publication_date"]), _day(row["validity_start"])
            available = max(published, valid)
            if pd.isna(available):
                raise ValueError("invalid-evidence-date")
        except (ValueError, TypeError, KeyError):
            published = valid = available = None
        entries.setdefault(_ts(row["symbol"]), []).append((available, published, valid, dict(row)))
    for record in records:
        try:
            ex = _day(record["ex_date"])
            if (not pd.isna(ex) and _day(PROTOCOL["period"]["start"]) <= ex <= _day(PROTOCOL["period"]["end"])
                    and record.get("raw", {}).get("div_proc", "实施") == "实施"):
                dates.add((_ts(record.get("symbol", record.get("ts_code"))), ex))
        except (ValueError, TypeError, KeyError):
            continue
    result, blocked = {}, 0
    for symbol, ex in sorted(dates):
        candidates = [r for r in entries.get(symbol, []) if r[0] is None or r[0] < ex]
        status, selected = "no-pre-action-evidence", []
        if candidates:
            if any(r[0] is None for r in candidates):
                selected, status = [r for r in candidates if r[0] is None], "latest-evidence-invalid"
            else:
                latest = max(r[0] for r in candidates)
                selected = [r for r in candidates if r[0] == latest]
                numbers = []
                for _, _, _, row in selected:
                    try:
                        value = Decimal(str(row["par_value_cny"]))
                        if (isinstance(row["par_value_cny"], bool) or not value.is_finite() or value <= 0
                                or row.get("status") != "documented" or not TUSHARE._public_evidence_url(row.get("source_url"))):
                            raise ValueError("invalid-evidenced-par-value")
                        numbers.append(value)
                    except (ValueError, TypeError, KeyError, InvalidOperation):
                        break
                if len(numbers) != len(selected):
                    status = "latest-evidence-invalid"
                elif len(set(numbers)) != 1:
                    status = "latest-evidence-conflict"
                else:
                    _, published, valid, row = sorted(selected, key=lambda r: r[3]["source_url"])[0]
                    result[(symbol, ex.isoformat())] = dict(bonus_tax_par_value_per_share=float(numbers[0]),
                        bonus_tax_basis_source_ref=row["source_url"], source_publication_date=published.isoformat(),
                        validity_start=valid.isoformat(), status="documented", raw_review_evidence=[r[3] for r in selected])
                    status = "matched"
            blocked += status in {"latest-evidence-invalid", "latest-evidence-conflict"}
        audit_rows.append(dict(symbol=symbol, ex_date=ex.isoformat(), status=status,
                               source_evidence=[r[3] for r in selected]))
    return result, dict(action_dates=len(dates), review_evidence_rows=len(review.get("evidence", [])),
        matched_action_dates=len(result), blocked_action_dates=blocked, records=audit_rows,
        basis=review.get("basis"), unit="documented CNY par value per bonus share; no default value")


def _optional_json(value, default):
    if isinstance(value, dict):
        return dict(value)
    path = Path(value) if value is not None else default
    return json.loads(path.read_text()) if path.exists() else {}


def prepare_inputs(financial_cache, review, *, market=None, signal_calendar=None, market_options=None,
                   dividend_cache=None, dividend_review=None, sina_actions_cache=None, tax_basis_review=None,
                   original_action_review=None, lifecycle_review=None):
    review = _review(review)
    financial = load_financial_cache(financial_cache, review["symbols"],
        PROTOCOL["financial_warmup_start"], PROTOCOL["period"]["end"])
    if not financial["audit"]["request_scope_complete"]:
        raise InputAuditError("incomplete-financial-request-coverage",
            dict(coverage_gaps=financial["audit"]["coverage_gaps"],
                 request_status_counts=financial["audit"]["request_status_counts"]))
    exclusions, first_only = {}, {}
    for row in review["known_exclusions"]:
        key = _ts(row["symbol"]), _day(row["report_period"]).isoformat()
        scope = row.get("scope", "event-and-history")
        if scope not in {"first-event-only", "event-and-history"} or not row.get("reasons"):
            raise ValueError("invalid-period-exclusion")
        (first_only if scope == "first-event-only" else exclusions).setdefault(key, []).extend(row["reasons"])
    kwargs = {api: financial[api] for api in FIELDS}
    events = SIGNAL.build_events(**kwargs, period_exclusions=exclusions,
        allow_express_parent_mapping=review.get("allow_express_parent_mapping") is True)
    events, timing_audit = apply_timing_barrier(events, financial["income"])
    financial["audit"]["missing_initial_timing"] = timing_audit
    for event in events:
        reasons = first_only.get((event["symbol"], event["report_period"]), [])
        if reasons:
            event["eligible"] = False
            event["reasons"] = list(dict.fromkeys(event["reasons"] + reasons))
    history = SIGNAL.FinancialHistoryIndex(financial["income"], period_exclusions=exclusions)
    options = dict(market_options or {})
    original_input, lifecycle_input = {}, {}
    if market is None:
        supplied = original_action_review if original_action_review is not None else options.get("original_action_review")
        original_input = _optional_json(supplied, HERE / "inputs/h1-original-action-review.json")
        if original_input:
            options["original_action_review"] = original_input
        supplied_lifecycle = lifecycle_review if lifecycle_review is not None else options.get("lifecycle_review")
        lifecycle_input = _optional_json(supplied_lifecycle, HERE / "inputs/h1-lifecycle-review.json")
        if lifecycle_input:
            options["lifecycle_review"] = lifecycle_input
    source_audit, tax_audit = {}, {}
    if market is None and "dividend_report" not in options:
        sina_path = Path(sina_actions_cache) if sina_actions_cache is not None else Path(financial_cache).parent / "h1-sina-actions"
        expected = review.get("independent_action_sources", {})
        independent = dict(actions=[], cash_evidence={})
        source_audit = dict(status="missing-cache", expected_scope_sha256=expected.get("scope_sha256"))
        if sina_path.exists():
            try:
                independent = SINA.load_sina_actions(sina_path)
                source_audit = dict(independent["scope_summary"], status="loaded")
            except FileNotFoundError:
                source_audit["status"] = "missing-cache-artifacts"
            for key in ("scope_sha256", "candidate_records_sha256"):
                if source_audit["status"] == "loaded" and expected.get(key) and source_audit.get(key) != expected[key]:
                    raise InputAuditError("independent-action-scope-hash-mismatch", dict(expected=expected, actual=source_audit))
        multipliers = MARKET.local_action_share_multipliers(root=options.get("root"),
            symbols=review["symbols"], end=PROTOCOL["period"]["end"])
        review_path = Path(dividend_review) if dividend_review is not None else HERE / "inputs/h1-dividend-review.json"
        dividend_acceptance = json.loads(review_path.read_text()) if review_path.exists() else {}
        dividend_options = dict(start=PROTOCOL["period"]["start"].replace("-", ""),
            end=PROTOCOL["period"]["end"].replace("-", ""), share_multipliers=multipliers,
            review=dividend_acceptance, cash_evidence=independent["cash_evidence"])
        report = TUSHARE.load_dividend_cache(dividend_cache or financial_cache, review["symbols"], **dividend_options)
        tax_review = _optional_json(tax_basis_review, HERE / "inputs/h1-tax-basis-review.json")
        tax_evidence, tax_audit = select_tax_basis_evidence(report.get("records", []), tax_review)
        if tax_evidence:
            report = TUSHARE.load_dividend_cache(dividend_cache or financial_cache, review["symbols"],
                **dividend_options, tax_basis_evidence=tax_evidence)
        options["dividend_report"] = report
        if independent["actions"]:
            options["independent_actions"] = independent["actions"]
    market = market or MARKET.load_market_inputs(symbols=[s[-2:] + s[:6] for s in review["symbols"]],
        start=PROTOCOL["period"]["start"], end=PROTOCOL["period"]["end"], **options)
    if original_input:
        fields = ("symbol", "ex_date", "record_date", "pay_date", "share_available_date", "cash_per_share",
            "share_multiplier", "stock_bonus_rate", "capital_conversion_rate", "source_ref",
            "source_publication_date", "source_locator", "pages", "document_sha256", "basis", "status")
        market.audit["original_action_review_input"] = dict(schema_version=original_input.get("schema_version"),
            review_sha256=hashlib.sha256(json.dumps(clean_json(original_input), sort_keys=True).encode()).hexdigest(),
            events=[{key: event[key] for key in fields if key in event} for event in original_input.get("events", [])])
    if lifecycle_input:
        fields = ("symbol", "kind", "new_symbol", "exchange_date", "share_available_date", "record_date",
            "ratio", "source_ref", "source_publication_date", "conversion_id", "fractional_policy", "pages", "status")
        market.audit["lifecycle_review_input"] = dict(schema_version=lifecycle_input.get("schema_version"),
            review_sha256=hashlib.sha256(json.dumps(clean_json(lifecycle_input), sort_keys=True).encode()).hexdigest(),
            events=[{key: event[key] for key in fields if key in event} for event in lifecycle_input.get("events", [])])
    if source_audit:
        market.audit["independent_action_sources"] = source_audit
    if tax_audit:
        market.audit["tax_basis_review"] = tax_audit
    membership = {_ts(s) for s in market.membership_intervals.symbol}
    if membership != set(review["symbols"]) or len(membership) != market.audit["historical_pool_symbols"]:
        raise ValueError("review-scope-does-not-cover-historical-universe")
    if signal_calendar is None:
        root = Path(options["qlib_root"]) if options.get("qlib_root") else data_path("qlib/cn_data")
        signal_calendar = pd.to_datetime((root / "calendars/day.txt").read_text().splitlines())
    return dict(market=market, events=events, history=history, signal_calendar=signal_calendar,
                financial_audit=financial["audit"], review=review)


def case_registry():
    specs = {"base": {}, "delay2": {"delay_sessions": 2}, "delay5": {"delay_sessions": 5},
             "doublecost": {"commission": .0006, "min_commission": 10., "slippage": .004},
             "age40": {"max_age": 40}, "age80": {"max_age": 80},
             "capital200k": {"initial_cash": 200000.}, "capital2m": {"initial_cash": 2000000.}}
    rows = []
    for spec, changes in specs.items():
        for seed in [None, *range(20261114, 20261134)]:
            role = "primary" if seed is None else "control"
            rows.append(dict(case_id=spec + "__" + role + ("" if seed is None else "__" + str(seed)),
                spec=spec, role=role, seed=seed, delay_sessions=0, max_age=60, initial_cash=1000000.,
                commission=.0003, min_commission=5., slippage=.002, **{}))
            rows[-1].update(changes)
    return rows


def _account_params(case):
    return {**{key: case[key] for key in ACCOUNT_FIELDS}, "max_adv": .005, "retry_days": 2,
            "cash_rate": 0., "asset_type": "stock", "cash_dividend_tax": .2, "stock_bonus_tax": .2}


def account_fingerprint(schedule, case):
    rows = schedule.to_dict("records") if isinstance(schedule, pd.DataFrame) else list(schedule)
    canonical = [dict(execution_date=pd.Timestamp(row["execution_date"]).date().isoformat(),
                      observation_date=pd.Timestamp(row["observation_date"]).date().isoformat(),
                      weights=[(s.upper(), float(w)) for s, w in row["weights"].items()]) for row in rows]
    return hashlib.sha256(json.dumps(dict(schedule=canonical, account=_account_params(case)), sort_keys=True).encode()).hexdigest()


def _fractional_totals(frame, columns):
    result = dict(ledger_rows=len(frame) if frame is not None else None)
    observed, available = None, 0
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce") if frame is not None and column in frame else None
        valid = values is not None and np.isfinite(values).all() and values.ge(0).all()
        result[column] = float(values.sum()) if valid else None
        if valid:
            available += 1
            observed = values.gt(0) if observed is None else observed | values.gt(0)
    result["status"] = "available" if available == len(columns) else "partial" if available else "unavailable"
    result["affected_event_count"] = int(observed.sum()) if result["status"] == "available" else None
    return result


def _raw_open_index(raw_bars):
    if isinstance(raw_bars, pd.Series) and isinstance(raw_bars.index, pd.MultiIndex):
        return raw_bars
    if raw_bars is not None and {"trade_date", "symbol", "open"}.issubset(raw_bars.columns):
        quotes = raw_bars[["trade_date", "symbol", "open"]].copy()
        quotes["trade_date"] = pd.to_datetime(quotes.trade_date).dt.normalize()
        return quotes.set_index(["trade_date", "symbol"]).open
    return None


def account_cost_summary(account, raw_bars=None):
    """固定已成交路径的账本成本诊断；不重算净值，不将算术费用回加解释为alpha。"""
    nav = account["equity"].set_index("trade_date").total_value.copy()
    nav.index = pd.DatetimeIndex(pd.to_datetime(nav.index)).normalize()
    unavailable = lambda reason: dict(status="unavailable", total_cny=None, annualized_nav_drag=None, reason=reason)
    def amounts(values, dates, signed=False):
        numbers = pd.to_numeric(values, errors="coerce")
        if not np.isfinite(numbers).all() or (not signed and numbers.lt(0).any()):
            return unavailable("missing-or-invalid-cost-values")
        if len(numbers) == 0:
            return dict(status="available", total_cny=0., annualized_nav_drag=0.)
        days = pd.DatetimeIndex(pd.to_datetime(dates, errors="coerce")).normalize()
        result = dict(status="partial", total_cny=float(numbers.sum()), annualized_nav_drag=None)
        if (days.isna().any() or nav.index.has_duplicates or not days.isin(nav.index).all()
                or not np.isfinite(nav).all() or nav.le(0).any()):
            result["reason"] = "cost-recognition-date-or-daily-nav-unavailable"
        else:
            daily = pd.Series(numbers.to_numpy(), index=days).groupby(level=0).sum()
            result.update(status="available", annualized_nav_drag=float((daily / nav.reindex(daily.index)).sum() * 250 / len(nav)))
        return result
    def component(frame, column, day, empty_trades=False):
        if frame is not None and empty_trades and frame.empty:
            return dict(status="available", total_cny=0., annualized_nav_drag=0.)
        if frame is None or {column, day}.difference(frame.columns):
            return unavailable("missing-ledger-columns:" + column + "," + day)
        return amounts(frame[column], frame[day])
    trades = account["trades"]
    parts = {name: component(trades, name, "trade_date", empty_trades=True)
             for name in ("commission", "stamp_tax", "transfer_fee")}
    if trades.empty:
        parts["slippage"] = dict(status="available", total_cny=0., annualized_nav_drag=0.)
    elif {"trade_date", "symbol", "side", "price", "filled_shares"}.difference(trades.columns):
        parts["slippage"] = unavailable("missing-fill-price-side-or-quantity")
    else:
        quotes = _raw_open_index(raw_bars)
        if "raw_open" in trades:
            opened = pd.to_numeric(trades.raw_open, errors="coerce").to_numpy()
        elif quotes is not None and not quotes.index.has_duplicates:
            keys = pd.MultiIndex.from_arrays([pd.to_datetime(trades.trade_date).dt.normalize(), trades.symbol])
            opened = pd.to_numeric(quotes.reindex(keys), errors="coerce").to_numpy()
        else:
            opened = np.full(len(trades), np.nan)
        side = trades.side.map({"buy": 1., "sell": -1.}).to_numpy()
        price, shares = pd.to_numeric(trades.price, errors="coerce"), pd.to_numeric(trades.filled_shares, errors="coerce")
        if not np.isfinite(opened).all() or (opened <= 0).any() or not price.gt(0).all() or not shares.gt(0).all():
            parts["slippage"] = unavailable("raw-open-or-effective-fill-unavailable")
        else:
            parts["slippage"] = amounts(pd.Series((price.to_numpy() - opened) * side * shares.to_numpy()), trades.trade_date, signed=True)
    claims = account.get("receivables")
    for name, kind in (("cash_dividend_tax", "cash_dividend"), ("stock_bonus_tax", "stock_bonus_tax")):
        if claims is None or {"claim_kind", "tax_amount", "ex_date"}.difference(claims.columns):
            parts[name] = unavailable("missing-typed-tax-receivables")
        elif not claims.claim_kind.isin(["cash_dividend", "stock_bonus_tax"]).all():
            parts[name] = unavailable("unknown-tax-claim-kind")
        else:
            parts[name] = component(claims[claims.claim_kind.eq(kind)], "tax_amount", "ex_date")
    known = [part["total_cny"] for part in parts.values() if part["total_cny"] is not None]
    drags = [part["annualized_nav_drag"] for part in parts.values() if part["annualized_nav_drag"] is not None]
    ordinary = ("uncredited_fractional_value_cny", "fractional_value_upper_bound_cny", "bonus_tax_rounding_surcharge_cny",
                "bonus_tax_rounding_upper_bound_cny", "fractional_pressure_value_cny", "fractional_pressure_upper_bound_cny")
    return dict(status="available" if all(p["status"] == "available" for p in parts.values()) else "partial" if known else "unavailable",
        components=parts, total_cny=sum(known) if len(known) == len(parts) else None,
        known_components_total_cny=sum(known) if known else None,
        annualized_nav_drag=sum(drags) if len(drags) == len(parts) else None,
        slippage_definition="(effective fill price - matched raw open) * filled shares for buys; sign reversed for sells; price improvement is negative cost",
        recognition="trade_date for fees/slippage; ex_date for typed receivable taxes, including unpaid claims; cash payments never counted again",
        annualization="sum(cost on recognition date / same-date net NAV) * 250 / account sessions; arithmetic diagnostic, not a costless account or gross alpha",
        fractional_rights=dict(ordinary_distributions=_fractional_totals(account.get("actions"), ordinary),
            share_exchanges=_fractional_totals(account.get("lifecycle"), ordinary[:2]),
            interpretation="event-price marks already reflected in credited shares and tax reserves; not included in cost total or deducted again; bounds are event-date marks, not future performance-loss bounds"))


def summarize_account(account, raw_bars=None):
    equity, trades = account["equity"], account["trades"]
    result = performance_metrics(equity, trades, trading_days=250)
    nav = equity.set_index("trade_date").total_value
    gross = trades.groupby("trade_date").gross_value.sum() if len(trades) else pd.Series(dtype=float)
    result["annualized_half_side_turnover"] = float((gross.reindex(nav.index, fill_value=0) / (2 * nav)).sum() * 250 / len(nav))
    result["cost_summary"] = account_cost_summary(account, raw_bars)
    result["stages"] = []
    for start, end in PROTOCOL["diagnostics_not_parameter_selection"]["calendar_stages"]:
        selected = equity[equity.trade_date.between(start, end)]
        if len(selected):
            fills = trades[trades.trade_date.between(start, end)] if len(trades) else trades
            result["stages"].append(dict(start=start, end=end,
                **performance_metrics(selected, fills, trading_days=250)))
    return clean_json(result)


def _save_account(stage, fingerprint, account, *, full=False):
    directory = stage / "raw" / fingerprint
    directory.mkdir(parents=True)
    for name, frame in account.items():
        if isinstance(frame, pd.DataFrame) and (full or name in {"equity", "trades"}):
            target = directory / (name + ".csv")
            frame.to_csv(target, index=False)
            if target.stat().st_size > 25 * 1024 * 1024:
                with target.open("rb") as source, gzip.open(str(target) + ".gz", "wb") as destination:
                    shutil.copyfileobj(source, destination)
                target.unlink()


def compress_ledger_tables(stage):
    """较大的输出表按原始 CSV 字节压缩；独立验账器可直接读取。"""
    for table in (stage / "raw").glob("*/*.csv"):
        if table.stat().st_size < 64 * 1024:
            continue
        with table.open("rb") as source, table.with_suffix(".csv.gz").open("wb") as output:
            with gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0, compresslevel=6) as archive:
                shutil.copyfileobj(source, archive)
        table.unlink()


def _checkpoint_parts(data, review_paths=()):
    """签全部有效输入与可执行来源；历史索引的派生查询memo不属于输入。"""
    sources = [HERE / name for name in ("h1_run.py", "h1_checkpoint.py", "h1_signal.py", "h1_market.py",
        "h1_portfolio.py", "h1_tushare.py", "h1_sina_actions.py", "account.py", "h1-protocol.json")]
    sources += sorted((ROOT / "src/quant_research").rglob("*.py"))
    sources += sorted((HERE / "inputs").glob("h1*.json"))
    files = {path.relative_to(ROOT).as_posix(): path.read_bytes() for path in sources}
    for index, value in enumerate(review_paths):
        if isinstance(value, (str, Path)) and Path(value).is_file():
            files["external-review-%d" % index] = Path(value).read_bytes()
    history = data.get("history")
    return dict(schema_version=1, prepared={k: v for k, v in data.items() if k not in {"market", "history"}},
        market=dict(vars(data["market"])), history=None if history is None else {
            k: v for k, v in vars(history).items() if k != "_cache"},
        protocol=PROTOCOL, registry=case_registry(),
        account_parameters={case["case_id"]: _account_params(case) for case in case_registry()},
        source_files=files, runtime=dict(python=sys.version, platform=sys.platform,
            byteorder=sys.byteorder, pandas=pd.__version__, numpy=np.__version__))


def _checkpoint_payload(summary):
    returns = summary["returns"]
    return clean_json(dict(metrics=summary["metrics"], exposure=summary["exposure"],
        returns=dict(dates=[day.isoformat() for day in returns.index], values=returns.tolist()),
        qualification=dict(executed_quotes="passed", held_lifecycle="passed", held_actions="passed")))


def _checkpoint_summary(payload, calendar):
    try:
        if (not isinstance(payload, dict) or not {"metrics", "exposure", "returns", "qualification"}.issubset(payload)
                or payload["qualification"] != dict(executed_quotes="passed", held_lifecycle="passed", held_actions="passed")):
            raise ValueError
        costs = payload["metrics"]["cost_summary"]
        components = {"commission", "stamp_tax", "transfer_fee", "slippage", "cash_dividend_tax", "stock_bonus_tax"}
        if (costs["status"] != "available" or set(costs["components"]) != components
                or not all(costs["components"][name]["status"] == "available" for name in components)):
            raise ValueError
        dates = pd.DatetimeIndex(pd.to_datetime(payload["returns"]["dates"]))
        values = np.asarray(payload["returns"]["values"], dtype=float)
        if (not dates.equals(pd.DatetimeIndex(calendar)) or len(values) != len(dates)
                or not np.isfinite(values).all() or (values <= -1).any()
                or not isinstance(payload["exposure"], dict)):
            raise ValueError
        return dict(metrics=payload["metrics"], exposure=payload["exposure"],
                    returns=pd.Series(values, index=dates, name="daily_return"))
    except (ValueError, TypeError, KeyError, AttributeError):
        raise ValueError("checkpoint-summary-incomplete-or-incompatible") from None


def _copy_checkpoint_account(stage, fingerprint, private_raw, *, full):
    target = stage / "raw" / fingerprint
    target.mkdir(parents=True)
    for source in sorted(Path(private_raw).iterdir()):
        table = source.name.removesuffix(".gz").removesuffix(".csv")
        if full or table in {"equity", "trades"}:
            shutil.copyfile(source, target / source.name)


def audit_conditional_allocations(schedule, market):
    """不能证明旧股取得早于排除窗口时拒绝输入适用性，不修改任何投资目标。"""
    resolutions = market.audit.get("corporate_action_reconciliation", {}).get("original_resolution", [])
    dates = pd.DatetimeIndex(market.calendar)
    rows = schedule.to_dict("records") if isinstance(schedule, pd.DataFrame) else list(schedule)
    checked = 0
    for resolution in resolutions:
        evidence = resolution.get("evidence", {})
        window = evidence.get("eligibility_no_acquisition_window")
        if window is None:
            continue
        try:
            start, end = pd.Timestamp(window["start"]), pd.Timestamp(window["end"])
            symbol = MARKET.normalize_symbol(evidence["symbol"])
            if (pd.isna(start) or pd.isna(end) or start.tzinfo or end.tzinfo or start > end
                    or start != pd.Timestamp(evidence["source_publication_date"])
                    or end != pd.Timestamp(evidence["record_date"])):
                raise ValueError
        except (ValueError, TypeError, KeyError):
            raise ValueError("conditional-allocation-invalid-window") from None
        if len(dates) and end < dates[0]:
            continue  # 起始全现金，开始日前无本账户股份权益。
        ambiguous = []
        for row in rows:
            if not any(str(code).upper() == symbol and float(weight) > 0
                       for code, weight in row["weights"].items()):
                continue
            index = dates.get_indexer([pd.Timestamp(row["execution_date"])])[0]
            if index < 0:
                raise ValueError("conditional-allocation-execution-outside-calendar")
            attempts = dates[index:index + int(PROTOCOL["portfolio"]["retries"]) + 1]
            ambiguous.extend(day.isoformat() for day in attempts if start <= day <= end)
        lifecycle = pd.DataFrame(market.lifecycle_events)
        if {"kind", "resolution_status", "new_symbol", "exchange_date"}.issubset(lifecycle):
            incoming = lifecycle[lifecycle.kind.eq("share-exchange")
                & lifecycle.resolution_status.eq("documented-share-exchange")
                & lifecycle.new_symbol.eq(symbol)]
            ambiguous.extend(pd.Timestamp(day).isoformat() for day in incoming.exchange_date
                             if start <= pd.Timestamp(day) <= end)
        if ambiguous:
            raise InputAuditError("ordinary-allocation-acquisition-window-unverified",
                dict(symbol=symbol, excluded_window=[start.date().isoformat(), end.date().isoformat()],
                     possible_acquisition_sessions=sorted(set(ambiguous)),
                     interpretation="unverified holder/share-source eligibility; target schedule kept unchanged"))
        checked += 1
    return checked


def paired_control_comparison(primary, controls, *, block_sessions=63, replications=2000, seed=20261114):
    """全部控制的中位数，逐次共同抽取63交易日环形区块；仅为回溯不确定性。"""
    if (not primary.index.equals(controls.index) or controls.empty or len(primary) == 0
            or controls.shape[1] != 20 or block_sessions < 1 or replications < 1):
        raise ValueError("paired-returns-must-be-aligned-with-all-20-controls")
    values = np.column_stack([primary.to_numpy(dtype=float), controls.to_numpy(dtype=float)])
    if not np.isfinite(values).all() or (values <= -1).any():
        raise ValueError("paired-returns-must-be-aligned-finite-and-above-minus-one")
    logs, generator = np.log1p(values), np.random.default_rng(seed)
    def measure(sample):
        annualized = np.expm1(sample.mean(axis=0) * 250)
        return float(annualized[0] - np.median(annualized[1:])), annualized
    point, annualized = measure(logs)
    samples = []
    for _ in range(replications):
        starts = generator.integers(0, len(logs), size=math.ceil(len(logs) / block_sessions))
        indices = ((starts[:, None] + np.arange(block_sessions)) % len(logs)).ravel()[:len(logs)]
        samples.append(measure(logs[indices])[0])
    return dict(annualized_difference=point, ci95=np.quantile(samples, [.025, .975]).tolist(),
        primary_annualized=float(annualized[0]), median_control_annualized=float(np.median(annualized[1:])),
        control_annualized_distribution=annualized[1:].tolist(), block_sessions=block_sessions,
        replications=replications, seed=seed, point_estimate_meets_hurdle=point >= .02,
        sample_warning="fewer-than-two-full-blocks" if len(logs) < block_sessions * 2 else None,
        interpretation="paired circular time blocks on retrospective history; not independent OOS")


def exposure_diagnostics(account, bars):
    equity, holdings = account["equity"], account["holdings"]
    result = dict(average_equity_exposure=float((equity.positions_value / equity.total_value).mean()),
                  average_industry_weights={}, valuation={"status": "unavailable", "reason": "no audited historical valuation field"},
                  joint_drawdown_with_simple_core={"status": "pending-separate-reference"})
    if holdings.empty:
        return result
    fields = ["industry", "circulating_market_cap_lag", "amount_med20_lag", "mom21_lag"]
    quotes = bars.reindex(columns=["symbol", "trade_date", *fields])
    merged = holdings[["symbol", "trade_date", "market_value"]].merge(quotes, on=["symbol", "trade_date"], how="left", validate="many_to_one")
    merged = merged.merge(equity[["trade_date", "total_value"]], on="trade_date", validate="many_to_one")
    merged["weight"] = merged.market_value / merged.total_value
    merged["industry"] = merged.industry.astype("string").fillna("unknown")
    result["average_industry_weights"] = (merged.groupby("industry").weight.sum() / len(equity)).to_dict()
    for field, label, logarithm in (("circulating_market_cap_lag", "log_circulating_market_cap", True),
                                    ("amount_med20_lag", "log_liquidity", True), ("mom21_lag", "momentum21_lag", False)):
        value = pd.to_numeric(merged[field], errors="coerce")
        valid = np.isfinite(value) & (value.gt(0) if logarithm else True)
        weight = merged.loc[valid, "weight"]
        result["equity_weighted_" + label] = (float(((np.log(value[valid]) if logarithm else value[valid]) * weight).sum() / weight.sum())
                                              if weight.sum() else None)
        result["missing_" + field + "_average_exposure"] = float(merged.loc[~valid, "weight"].sum() / len(equity))
    return clean_json(result)


def _comparisons(cases, accounts):
    result = {}
    for spec in dict.fromkeys(c["spec"] for c in cases):
        rows = [c for c in cases if c["spec"] == spec]
        primary = next(c for c in rows if c["role"] == "primary")
        controls = [c for c in rows if c["role"] == "control"]
        comparison = paired_control_comparison(accounts[primary["account_id"]]["returns"],
            pd.DataFrame({str(c["seed"]): accounts[c["account_id"]]["returns"] for c in controls}))
        result[spec] = dict(comparison, effective_control_accounts=len({c["account_id"] for c in controls}))
    return result


def public_market_audit(audit):
    """保留权益差异的必要口径与覆盖，不公开逐条个人缓存定位清单。"""
    result = dict(audit)
    reconciliation = result.get("corporate_action_reconciliation")
    if reconciliation is not None:
        compact = {key: value for key, value in reconciliation.items()
                   if key not in {"comparisons", "unresolved_candidates"}}
        compact["comparison_rows"] = len(reconciliation.get("comparisons", []))
        unresolved = reconciliation.get("unresolved_candidates", [])
        compact["unresolved_candidate_rows"] = len(unresolved)
        fields = ("symbol", "ex_date", "record_date", "status", "reasons", "local_cash_per_share",
                  "vendor_cash_per_share", "local_share_multiplier", "vendor_share_multiplier")
        compact["unresolved_candidates"] = [{key: row.get(key) for key in fields} for row in unresolved]
        result["corporate_action_reconciliation"] = compact
    return result


def _audit_inputs(financial_cache, review, output, **options):
    target = prepare_result_directory(output, experiment="personal-active-quant-h1-input-census", repo_root=ROOT)
    if (target / "manifest.json").exists():
        raise ValueError("audit-only-output-already-contains-investment-results")
    (target / "input-audit.json").unlink(missing_ok=True)
    try:
        data = prepare_inputs(financial_cache, review, **options)
        _json(target / "input-audit.json", dict(financial=data["financial_audit"],
            market=public_market_audit(data["market"].audit), review=data["review"]))
        (target / "failure.json").unlink(missing_ok=True)
        return dict(status="input-audit-completed", investment_returns_calculated=False)
    except (ValueError, OSError, KeyError, TypeError) as error:
        failure = public_metadata(clean_json(dict(status="blocked", reason=type(error).__name__,
            reason_code=str(error) if isinstance(error, ValueError) else "input-audit-contract-failed",
            input_failure_audit=getattr(error, "audit", None), investment_equity_published=False)), repo_root=ROOT)
        _json(target / "failure.json", failure)
        return failure


def run_study(financial_cache, review, output=None, *, market=None, signal_calendar=None,
              market_options=None, dividend_cache=None, dividend_review=None, progress=None,
              sina_actions_cache=None, tax_basis_review=None, audit_only=False, original_action_review=None,
              lifecycle_review=None, checkpoint_dir=None):
    if audit_only:
        return _audit_inputs(financial_cache, review, output, market=market, signal_calendar=signal_calendar,
            market_options=market_options, dividend_cache=dividend_cache, dividend_review=dividend_review,
            sina_actions_cache=sina_actions_cache, tax_basis_review=tax_basis_review,
            original_action_review=original_action_review, lifecycle_review=lifecycle_review)
    output = prepare_result_directory(output, experiment="personal-active-quant-h1", repo_root=ROOT)
    if (output / "manifest.json").exists():
        previous = json.loads((output / "manifest.json").read_text())
        if previous.get("study_id") != "personal-active-quant-h1":
            raise ValueError("output-belongs-to-another-study")
        for item in previous.get("artifacts", []):
            target = (output / item["path"]).resolve()
            if not target.is_relative_to(output):
                raise ValueError("unsafe-existing-artifact")
            target.unlink(missing_ok=True)
        (output / "manifest.json").unlink()
    if any(path.is_file() and path.name != "failure.json" for path in output.rglob("*")):
        raise ValueError("output-contains-unmanaged-files")
    for directory in sorted((p for p in output.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        directory.rmdir()
    registry = [{**case, "status": "not-run"} for case in case_registry()]
    try:
        data = prepare_inputs(financial_cache, review, market=market, signal_calendar=signal_calendar,
                              market_options=market_options, dividend_cache=dividend_cache,
                              dividend_review=dividend_review, sina_actions_cache=sina_actions_cache,
                              tax_basis_review=tax_basis_review, original_action_review=original_action_review,
                              lifecycle_review=lifecycle_review)
        market, schedules, accounts = data["market"], {}, {}
        checkpoint, run_signature, restored_accounts = None, None, 0
        if checkpoint_dir is not None:
            checkpoint_root = Path(checkpoint_dir).resolve()
            if checkpoint_root.is_relative_to(output.resolve()) or output.resolve().is_relative_to(checkpoint_root):
                raise ValueError("checkpoint-directory-overlaps-result")
            checkpoint_module = _load("personal_h1_run_checkpoint", "h1_checkpoint.py")
            review_paths = (review, dividend_review, tax_basis_review, original_action_review, lifecycle_review)
            current_signature = lambda: checkpoint_module.signature(_checkpoint_parts(data, review_paths))
            run_signature = current_signature()
            checkpoint = checkpoint_module.CheckpointStore(checkpoint_root, run_signature)
        raw_open = _raw_open_index(market.bars)
        documented = pd.DataFrame(market.lifecycle_events)
        lifecycle_options = {}
        if {"kind", "resolution_status"}.issubset(documented.columns):
            documented = documented[documented.kind.eq("share-exchange")
                & documented.resolution_status.eq("documented-share-exchange")]
            if not documented.empty:
                lifecycle_options["lifecycle_events"] = documented
        def history_checker(symbol, *, cutoff_date):
            return data["history"].status(_ts(symbol), cutoff_date)["eligible"]
        with tempfile.TemporaryDirectory(prefix="h1-result-", dir=output.parent) as temporary:
            stage = Path(temporary)
            with gzip.open(stage / "financial-versions.jsonl.gz", "wt", encoding="utf-8") as handle:
                for event in data["events"]:
                    for version in event.get("versions", []):
                        handle.write(json.dumps(dict(api_name=version["source"], raw=version["raw"]),
                                                ensure_ascii=False, allow_nan=False) + "\n")
            for case in registry:
                key = case["delay_sessions"], case["max_age"]
                if key not in schedules:
                    bundle = PORTFOLIO.build_schedules(market, data["events"], data["signal_calendar"], history_checker,
                        start=PROTOCOL["period"]["start"], end=PROTOCOL["period"]["end"],
                        delay_sessions=key[0], max_age=key[1], seeds=range(20261114, 20261134))
                    if not bundle.audit.get("confirmation_ready"):
                        raise ValueError("portfolio-input-audit-not-ready")
                    folder = stage / "schedules" / f"d{key[0]}-age{key[1]}"
                    folder.mkdir(parents=True)
                    _json(folder / "audit.json", bundle.audit)
                    bundle.event_catalog.to_csv(folder / "event-catalog.csv.gz", index=False, compression="gzip")
                    schedules[key] = dict(primary=bundle.primary, controls=bundle.controls)
                    _json(folder / "primary.json", bundle.primary.to_dict("records"))
                    del bundle
                schedule = schedules[key]["primary"] if case["role"] == "primary" else schedules[key]["controls"][case["seed"]]
                fingerprint = account_fingerprint(schedule, case)
                case["account_id"] = fingerprint
                case["conditional_allocation_scopes_checked"] = audit_conditional_allocations(schedule, market)
                if fingerprint not in accounts:
                    restored = checkpoint.load(fingerprint) if checkpoint is not None else None
                    full = case["case_id"] in {"base__primary", "base__control__20261114"}
                    if restored is not None:
                        accounts[fingerprint] = _checkpoint_summary(restored["payload"], market.calendar)
                        _copy_checkpoint_account(stage, fingerprint, restored["raw"], full=full)
                        restored_accounts += 1
                        case["status"] = "completed"
                        if progress:
                            progress(dict(case_id=case["case_id"], status="completed", unique_accounts=len(accounts),
                                          restored_from_checkpoint=True))
                        continue
                    account = ACCOUNT.run_account(market.bars, market.calendar, schedule, market.corporate_actions,
                                                  **_account_params(case), **lifecycle_options)
                    quote = MARKET.audit_executed_quote_validity(account["trades"], market.bars)
                    ledger = account.get("lifecycle")
                    lifecycle = MARKET.audit_held_lifecycle_events(account["holdings"], market.lifecycle_events,
                        market.calendar, *([ledger] if ledger is not None else []))
                    if (len(quote) and quote.blocks_confirmation.any()) or (len(lifecycle) and lifecycle.blocks_confirmation.any()):
                        raise InputAuditError("executed-quote-or-held-lifecycle-audit-failed",
                            dict(case_id=case["case_id"], account_id=fingerprint,
                                 quote_failures=quote[quote.blocks_confirmation.eq(True)].to_dict("records") if len(quote) else [],
                                 lifecycle_failures=lifecycle[lifecycle.blocks_confirmation.eq(True)].to_dict("records") if len(lifecycle) else []))
                    unresolved = market.audit.get("corporate_action_reconciliation", {}).get("unresolved_candidates", [])
                    if unresolved:
                        if not hasattr(MARKET, "audit_held_action_conflicts"):
                            raise ValueError("unresolved-action-audit-unavailable")
                        conflicts = MARKET.audit_held_action_conflicts(account["holdings"], unresolved, market.calendar)
                        if len(conflicts) and conflicts.blocks_confirmation.any():
                            failed = conflicts[conflicts.blocks_confirmation.eq(True)]
                            affected = set(failed.symbol)
                            raise InputAuditError("held-corporate-action-conflict",
                                dict(case_id=case["case_id"], account_id=fingerprint,
                                     action_failures=failed.to_dict("records"),
                                     source_candidates=[r for r in unresolved if r.get("symbol") in affected]))
                    accounts[fingerprint] = dict(metrics=summarize_account(account, raw_bars=raw_open),
                        exposure=exposure_diagnostics(account, market.bars),
                        returns=account["equity"].set_index("trade_date").daily_return.copy())
                    if checkpoint is not None:
                        if current_signature() != run_signature:
                            raise ValueError("checkpoint-inputs-changed-during-run")
                        payload = _checkpoint_payload(accounts[fingerprint])
                        _checkpoint_summary(payload, market.calendar)  # 费用和返回值完整才可提交ready包。
                        checkpoint.save(fingerprint, payload,
                            lambda private_stage: _save_account(private_stage, fingerprint, account, full=True))
                    _save_account(stage, fingerprint, account, full=full)
                    del account
                case["status"] = "completed"
                if progress:
                    progress(dict(case_id=case["case_id"], status="completed", unique_accounts=len(accounts)))
            if checkpoint is not None and current_signature() != run_signature:
                raise ValueError("checkpoint-inputs-changed-during-run")
            comparisons = _comparisons(registry, accounts)
            summaries = [{**case, **accounts[case["account_id"]]["metrics"]} for case in registry]
            table = []
            for row in summaries:
                costs = row["cost_summary"]
                flat = {key: value for key, value in row.items() if key not in {"stages", "yearly_returns", "cost_summary"}}
                flat.update(cost_summary_status=costs["status"], cost_total_cny=costs["total_cny"],
                            cost_total_annualized_nav_drag=costs["annualized_nav_drag"])
                for name, component in costs["components"].items():
                    flat["cost_" + name + "_cny"] = component["total_cny"]
                    flat["cost_" + name + "_annualized_nav_drag"] = component["annualized_nav_drag"]
                table.append(flat)
            summary_frame = pd.DataFrame(table)
            leading = ["case_id", "spec", "role", "seed"]
            summary_frame = summary_frame.reindex(columns=leading + [name for name in sorted(summary_frame)
                if name not in leading])
            summary_frame.to_csv(stage / "case-summary.csv", index=False)
            _json(stage / "registry.json", registry)
            _json(stage / "analysis.json", dict(cases=summaries, comparisons=comparisons,
                exposures={key: value["exposure"] for key, value in accounts.items()}))
            _json(stage / "input-audit.json", dict(financial=data["financial_audit"], market=public_market_audit(market.audit), review=data["review"]))
            (stage / "report.md").write_text("# H1 首次定量盈利披露回溯研究\n\n主账户与20个控制使用相同账户和成本规格；完整控制分布及固定诊断见 analysis.json。\n供应商B级历史与日频开盘代理不构成独立样本外证据或部署批准。\n")
            compress_ledger_tables(stage)
            artifacts = [{"path": p.relative_to(stage).as_posix()} for p in stage.rglob("*") if p.is_file()]
            metadata = dict(schema_version=1, study_id="personal-active-quant-h1", platform="local",
                period=PROTOCOL["period"], status="completed-retrospective", case_labels=len(registry),
                unique_accounts=len(accounts), comparisons=comparisons, artifacts=artifacts,
                full_account_ids=list(dict.fromkeys(next(case["account_id"] for case in registry if case["case_id"] == name)
                    for name in ("base__primary", "base__control__20261114"))),
                archive_policy="all labels: equity/trades/summary; base primary and fixed first control: full ledger; primary targets, event catalog and schedule audits retained",
                protocol_sha256=hashlib.sha256((HERE / "h1-protocol.json").read_bytes()).hexdigest(),
                inputs=[input_summary("h1-minimal-versioned-financial-cache", dict(provider="Tushare-compatible local cache",
                    start=PROTOCOL["financial_warmup_start"], end=PROTOCOL["period"]["end"],
                    version=data["financial_audit"].get("input_version"),
                    rows=sum(data["financial_audit"].get("retained_rows", {}).values()),
                    symbols=data["review"]["symbols"], quality_grade="B-retrospective"))])
            if checkpoint is not None:
                metadata["checkpoint"] = dict(run_signature=run_signature, restored_unique_accounts=restored_accounts,
                    computed_unique_accounts=len(accounts) - restored_accounts,
                    contract="all effective inputs and executable sources signed; only fully audited atomic account packages reused")
            write_local_result_manifest(stage, clean_json(metadata), repo_root=ROOT,
                source_paths=[HERE / f for f in ("h1_run.py", "h1_signal.py", "h1_market.py", "h1_portfolio.py", "h1_tushare.py", "h1_sina_actions.py", "account.py", "h1-protocol.json")]
                             + [ROOT / "src/quant_research/backtest.py"]
                             + ([HERE / "h1_checkpoint.py"] if checkpoint is not None else []))
            (output / "failure.json").unlink(missing_ok=True)
            stage.replace(output)  # 同一父目录内原子发布；此前任何失败都只留下原因。
        (output / "failure.json").unlink(missing_ok=True)
        return dict(status="completed", case_labels=len(registry), unique_accounts=len(accounts), comparisons=comparisons)
    except (ValueError, OSError, KeyError, TypeError) as error:
        message = str(error)
        code = message if isinstance(error, ValueError) and not re.search(r"/(?:Users|home|private|tmp|var)/", message) else "input-or-account-contract-failed"
        failure = dict(status="blocked", reason=type(error).__name__, reason_code=code,
                       registry=registry, investment_equity_published=False)
        if getattr(error, "audit", None):
            failure["input_failure_audit"] = clean_json(error.audit)
            if "case" in locals():
                failure["input_failure_audit"].setdefault("case_id", case["case_id"])
                failure["input_failure_audit"].setdefault("account_id", case.get("account_id"))
        else:
            found = re.search(r"\b(?:SH|SZ|BJ)\d{6}\b", message)
            if found and "data" in locals():
                actions = data["market"].corporate_actions
                if "symbol" in actions:
                    failure["input_failure_audit"] = dict(symbol=found.group(),
                        candidate_actions=clean_json(actions[actions.symbol.eq(found.group())].to_dict("records")),
                        interpretation="candidate source actions; exception did not identify the exact row")
        failure = public_metadata(clean_json(failure), repo_root=ROOT)
        _json(output / "failure.json", failure)
        return failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--financial-cache", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--dividend-cache", type=Path, help="默认与financial-cache同目录；只读取离线股息请求")
    parser.add_argument("--dividend-review", type=Path, default=HERE / "inputs/h1-dividend-review.json",
                        help="固定股息补充请求验收；文件缺失时不放宽覆盖")
    parser.add_argument("--sina-actions-cache", type=Path, help="默认financial-cache同层h1-sina-actions；缺失时保留基础差异审计")
    parser.add_argument("--tax-basis-review", type=Path, default=HERE / "inputs/h1-tax-basis-review.json")
    parser.add_argument("--original-action-review", type=Path, default=HERE / "inputs/h1-original-action-review.json",
                        help="可选原件权益修复；文件不存在时保持原输入行为")
    parser.add_argument("--lifecycle-review", type=Path, default=HERE / "inputs/h1-lifecycle-review.json",
                        help="可选已文档化换股来源；执行账本仍须通过实际持仓审计")
    parser.add_argument("--audit-only", action="store_true", help="仅准备并保存输入审计，不构建目标或账户")
    parser.add_argument("--checkpoint-dir", type=Path,
                        help="可选忽略目录：按全部有效输入和源码签名，原子保存审计通过的账户供中断恢复")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_study(args.financial_cache, args.review, args.output,
                      dividend_cache=args.dividend_cache,
                      dividend_review=args.dividend_review,
                      sina_actions_cache=args.sina_actions_cache, tax_basis_review=args.tax_basis_review,
                      original_action_review=args.original_action_review,
                      lifecycle_review=args.lifecycle_review,
                      checkpoint_dir=args.checkpoint_dir,
                      audit_only=args.audit_only,
                      progress=lambda value: print(json.dumps(value), flush=True))
    print(json.dumps(clean_json(result), ensure_ascii=False, allow_nan=False))
    return 0 if result["status"] in {"completed", "input-audit-completed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
