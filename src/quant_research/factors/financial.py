"""宽income的最新标准日历季度/年报TTM快照；不读取收益、标签或账户。

本模块只能保证给定版本与可见日下的选择和算术，不能认证供应商保留了真实首版。
日期精度财报在上海时区该日结束时可见，日线决策批次为观察日次日00:00。
市值必须来自精确观察日期及实际可见时点，不填充其他日期、流通市值或供应商PE。
原始type1公告日已知而当前金额仅从较晚f_ann_date可恢复时，保留披露屏障，
不将该期整体当成尚未披露，也不跳回旧期救结果。恢复缺口不等于证明金额错误。
IPO或过渡期的非标准报告保留范围外身份审计，不纳入本标准季度模型的状态或
披露屏障；不近似成季度，不删证券和其他季报，也不声称覆盖所有已披露报表。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import hashlib
from itertools import product
import json
import math
from numbers import Integral
import re
from typing import Any

import numpy as np
import pandas as pd


TIMEZONE = "Asia/Shanghai"
FINANCIAL_FIELDS = (
    "parent_profit_ttm", "net_income_ttm", "revenue_ttm", "operating_profit_ttm",
    "cogs_ttm", "gross_profit_ttm", "total_market_cap",
)
FINANCIAL_STATUSES = frozenset({
    "ok", "missing_income_history", "unsupported_company_type", "missing_component",
    "missing_field", "invalid_field", "conflicting_versions", "missing_market_cap",
    "invalid_market_cap", "conflicting_market_caps", "not_available",
    "unrecoverable_disclosed_period",
})
LINEAGE_COLUMNS = (
    "symbol", "observation_date", "component", "report_period", "selected_public_date",
    "selected_available_at", "selected_report_type", "source_row_ids", "source_refs",
    "source_ann_dates", "source_f_ann_dates", "revenue_input_field", "field_statuses",
    "field_values",
    "evidence_kind",
)
_TTM_FIELDS = FINANCIAL_FIELDS[:5]
MODEL_SCOPE = "latest-standard-calendar-quarter-or-year-ttm"
_FAILURE_PRIORITY = (
    "unsupported_company_type", "unrecoverable_disclosed_period", "conflicting_versions", "invalid_field",
    "missing_field", "missing_component",
)


def _records(table) -> list[dict[str, Any]]:
    if table is None:
        return []
    if isinstance(table, pd.DataFrame):
        return table.to_dict("records")
    return [dict(row) for row in table]


def _symbol(value) -> str:
    if not isinstance(value, str):
        raise ValueError("security identity must be an explicit symbol")
    text = value.strip().upper()
    if re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", text):
        text = text[7:] + text[:6]
    if not re.fullmatch(r"(SH|SZ|BJ)\d{6}", text):
        raise ValueError("invalid A-share security identity")
    return text


def _day(value, name: str, *, raw_api_date: bool = False) -> pd.Timestamp:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} requires an explicit date")
    if isinstance(value, (int, float, np.number)):
        if not raw_api_date or not isinstance(value, Integral) or not re.fullmatch(r"\d{8}", str(value)):
            raise ValueError(f"{name} does not accept numeric date/epoch guesses")
        value = str(value)
    try:
        stamp = (pd.to_datetime(value, format="%Y%m%d")
                 if isinstance(value, str) and re.fullmatch(r"\d{8}", value) else pd.Timestamp(value))
        if pd.isna(stamp):
            raise ValueError("missing date")
        if stamp.tzinfo is not None:
            stamp = stamp.tz_convert(TIMEZONE).tz_localize(None)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"invalid {name}") from error
    return stamp.normalize()


def _observation_dates(observations) -> pd.DatetimeIndex:
    values = list(observations)
    result = pd.DatetimeIndex([_day(value, "observation_date") for value in values])
    for raw, day in zip(values, result):
        stamp = pd.Timestamp(raw)
        if stamp.tzinfo is not None:
            stamp = stamp.tz_convert(TIMEZONE).tz_localize(None)
        if stamp != day:
            raise ValueError("observations must contain date-only values")
    if result.has_duplicates or not result.is_monotonic_increasing:
        raise ValueError("observations must be unique increasing dates")
    return result


def _end_of_day(day: pd.Timestamp) -> pd.Timestamp:
    return day.tz_localize(TIMEZONE) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)


def _timestamp(value) -> pd.Timestamp:
    if value is None or isinstance(value, (bool, int, float, np.number)):
        return pd.NaT
    try:
        date_only = ((isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}|\d{8}", value.strip()))
                     or (isinstance(value, date) and not isinstance(value, datetime)))
        stamp = (pd.to_datetime(value, format="%Y%m%d")
                 if isinstance(value, str) and re.fullmatch(r"\d{8}", value) else pd.Timestamp(value))
        if pd.isna(stamp):
            return pd.NaT
        stamp = (stamp.tz_localize(TIMEZONE) if stamp.tzinfo is None
                 else stamp.tz_convert(TIMEZONE))
        return _end_of_day(stamp.tz_localize(None).normalize()) if date_only else stamp
    except (ValueError, TypeError, OverflowError):
        return pd.NaT


def _numeric(value) -> tuple[str, Decimal | None]:
    if value is None or value is pd.NA or value is pd.NaT:
        return "missing_field", None
    if isinstance(value, (float, np.floating)) and math.isnan(value):
        return "missing_field", None
    if isinstance(value, (bool, np.bool_)):
        return "invalid_field", None
    if isinstance(value, str) and not value.strip():
        return "missing_field", None
    try:
        number = Decimal(str(value))
        if not number.is_finite() or not math.isfinite(float(number)):
            return "invalid_field", None
        return "ok", number
    except (InvalidOperation, ValueError, TypeError, OverflowError):
        return "invalid_field", None


def _numeric_key(value) -> tuple[str, str]:
    status, number = _numeric(value)
    return status, str(number.normalize()) if number is not None else str(value) if status == "invalid_field" else ""


def _type_code(value) -> str:
    """JSON字符串及DataFrame整值浮点枚举同义；布尔和非整数不是类型代码。"""
    status, number = _numeric(value)
    if status != "ok" or number != number.to_integral_value():
        return ""
    return str(int(number))


def _row_id(record) -> str:
    # 指纹只供来源定位，不通过它把完整宽行冲突传播给不相关字段。
    raw = json.dumps(record, sort_keys=True, default=str, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _sources(records, key) -> tuple[str, ...]:
    return tuple(sorted({str(row[key]) for row in records if row.get(key) is not None}))


def _standard_period(period) -> bool:
    return period.strftime("%m%d") in {"0331", "0630", "0930", "1231"}


def _out_of_scope_identity(raw, symbol, period, announced, *, actual=None, public=None):
    """只保留精确原始身份/来源与原因，不把范围外金额变成模型输入。"""
    source_id = raw.get("source_record_id", raw.get("source_row_id"))
    raw_f_ann = raw.get("f_ann_date")
    f_ann_present = raw_f_ann is not None and raw_f_ann is not pd.NA and not pd.isna(raw_f_ann)
    return {
        "symbol": symbol, "end_date": period.strftime("%Y-%m-%d"),
        "ann_date": announced.strftime("%Y-%m-%d"),
        "f_ann_date": actual.strftime("%Y-%m-%d") if actual is not None and f_ann_present else None,
        "effective_public_date": public.strftime("%Y-%m-%d") if public is not None else None,
        "report_type": _type_code(raw.get("report_type")) or "1",
        "comp_type": _type_code(raw.get("comp_type")) or None,
        "source_row_id": str(source_id) if source_id is not None else _row_id(raw),
        "source_ref": raw.get("source_ref"), "reason": "non-calendar-quarter-period",
    }


@dataclass(frozen=True)
class _Report:
    symbol: str
    period: pd.Timestamp
    public_day: pd.Timestamp
    report_type: str
    values: dict[str, Decimal | None]
    statuses: dict[str, str]
    source_row_ids: tuple[str, ...]
    source_refs: tuple[str, ...]
    ann_dates: tuple[str, ...]
    f_ann_dates: tuple[str, ...]

    @property
    def available_at(self):
        return _end_of_day(self.public_day)


@dataclass(frozen=True)
class _Disclosure:
    """只有披露身份与时间；绝不承载尚不可恢复的金额或未来恢复日。"""
    symbol: str
    period: pd.Timestamp
    ann_day: pd.Timestamp
    source_row_ids: tuple[str, ...]
    source_refs: tuple[str, ...]

    @property
    def available_at(self):
        return _end_of_day(self.ann_day)


def _disclosure_notices(income_rows, explicit_rows, requested):
    allowed = {"symbol", "ts_code", "end_date", "ann_date", "report_type", "comp_type",
               "source_ref", "source_row_id"}
    clean_rows = []
    for raw in income_rows:
        if _type_code(raw.get("report_type")) == "1":
            clean_rows.append(({key: value for key, value in raw.items() if key in allowed}, False))
    for raw in explicit_rows:
        if set(raw).difference(allowed):
            raise ValueError("disclosure barrier must contain timing identity only, no amounts or future recovery dates")
        if "report_type" in raw and _type_code(raw["report_type"]) != "1":
            raise ValueError("disclosure barrier requires original report_type1")
        clean_rows.append((dict(raw), True))
    groups, invalid_timing, out_of_scope = defaultdict(list), [], []
    for raw, explicit in clean_rows:
        symbol = _symbol(raw.get("ts_code", raw.get("symbol")))
        if symbol not in requested:
            continue
        if raw.get("ts_code") is not None and raw.get("symbol") is not None:
            if _symbol(raw["ts_code"]) != _symbol(raw["symbol"]):
                raise ValueError("disclosure barrier security identities disagree")
        announced = _day(raw.get("ann_date"), "barrier ann_date", raw_api_date=True)
        period = _day(raw.get("end_date"), "barrier end_date", raw_api_date=True)
        if not _standard_period(period):
            if explicit:
                if period > announced:
                    raise ValueError("disclosure barrier cannot precede its report period")
                out_of_scope.append(_out_of_scope_identity(raw, symbol, period, announced,
                                                           public=announced))
            # 原始宽行的精确范围外审计已由_income_reports保留，不重复计成披露证据。
            continue
        if period > announced:
            if explicit:
                raise ValueError("disclosure barrier must identify an already completed fiscal quarter")
            invalid_timing.append({"symbol": symbol, "end_date": period.strftime("%Y-%m-%d"),
                                   "ann_date": announced.strftime("%Y-%m-%d"),
                                   "reason": "original-announcement-before-completed-report-period"})
            continue
        # 自动和外部屏障同义；该指纹不受后来f_ann或金额的扰动影响。
        identity = {"symbol": symbol, "end_date": period.strftime("%Y-%m-%d"),
                    "ann_date": announced.strftime("%Y-%m-%d"), "report_type": "1",
                    "comp_type": _type_code(raw.get("comp_type")) or None}
        source_id = raw.get("source_row_id")
        if source_id is not None and (not isinstance(source_id, str) or not source_id.strip()):
            raise ValueError("disclosure barrier source_row_id must be an explicit metadata identity")
        groups[(symbol, period, announced)].append((identity, raw.get("source_ref"), source_id))
    notices = defaultdict(list)
    for (symbol, period, announced), group in groups.items():
        notices[symbol].append(_Disclosure(
            symbol, period, announced,
            tuple(sorted({source_id or _row_id(identity) for identity, _, source_id in group})),
            tuple(sorted({str(ref) for _, ref, _ in group if ref is not None})),
        ))
    for local in notices.values():
        local.sort(key=lambda row: (row.ann_day, row.period))
    return notices, invalid_timing, out_of_scope


def _income_reports(rows, requested, revenue_field):
    groups, ignored, out_of_scope = defaultdict(list), Counter(), []
    raw_fields = dict(parent_profit_ttm="n_income_attr_p", net_income_ttm="n_income",
                      revenue_ttm=revenue_field, operating_profit_ttm="operate_profit", cogs_ttm="oper_cost")
    for raw in rows:
        symbol = _symbol(raw.get("ts_code", raw.get("symbol")))
        if symbol not in requested:
            ignored["outside_requested_symbols"] += 1
            continue
        typ = _type_code(raw.get("report_type"))
        if typ not in {"1", "4", "5"}:
            ignored["unsupported_report_type"] += 1
            continue
        announced = _day(raw.get("ann_date"), "ann_date", raw_api_date=True)
        f_ann = raw.get("f_ann_date")
        actual = (announced if f_ann is None or f_ann is pd.NA or pd.isna(f_ann)
                  else _day(f_ann, "f_ann_date", raw_api_date=True))
        public = max(announced, actual)
        period = _day(raw.get("end_date"), "end_date", raw_api_date=True)
        if period > public:
            raise ValueError("income end_date cannot be later than its actual publication")
        if not _standard_period(period):
            ignored["non_calendar_quarter_report_period"] += 1
            out_of_scope.append(_out_of_scope_identity(raw, symbol, period, announced,
                                                       actual=actual, public=public))
            continue
        groups[(symbol, period, public)].append(dict(raw))
    reports = defaultdict(list)
    for (symbol, period, public), group in groups.items():
        # type5为变更前版本，不因枚举值更大盖过同日调整版。1/5同日分歧
        # 仍按字段保留冲突，不自动挑较好金额；时间先后在外层状态推进中处理。
        priority = {"1": 1, "5": 1, "4": 2}
        best = max(priority[_type_code(row["report_type"])] for row in group)
        chosen = [row for row in group if priority[_type_code(row["report_type"])] == best]
        typ = "+".join(sorted({_type_code(row["report_type"]) for row in chosen}))
        in_scope = all(_type_code(row.get("comp_type")) == "1" for row in chosen)
        values, statuses = {}, {}
        for field, raw_field in raw_fields.items():
            if not in_scope:
                status, value = "unsupported_company_type", None
            else:
                keys = {_numeric_key(row.get(raw_field)) for row in chosen}
                status, value = ("conflicting_versions", None) if len(keys) != 1 else _numeric(chosen[0].get(raw_field))
            values[field], statuses[field] = value, status
        reports[symbol].append(_Report(
            symbol, period, public, typ, values, statuses,
            tuple(sorted({_row_id(row) for row in chosen})), _sources(chosen, "source_ref"),
            _sources(chosen, "ann_date"), _sources(chosen, "f_ann_date"),
        ))
    for local in reports.values():
        local.sort(key=lambda r: (r.public_day, r.period))
    return reports, ignored, out_of_scope


def _cap_records(rows, requested):
    grouped = defaultdict(list)
    for raw in rows:
        symbol = _symbol(raw.get("symbol", raw.get("ts_code")))
        if symbol not in requested:
            continue
        raw_day = raw.get("observation_date", raw.get("trade_date"))
        observed = _day(raw_day, "capitalization observation_date")
        if raw.get("observation_date") is not None and raw.get("trade_date") is not None:
            if observed != _day(raw["trade_date"], "capitalization trade_date"):
                raise ValueError("capitalization observation_date and trade_date disagree")
        grouped[(symbol, observed)].append((dict(raw), _timestamp(raw.get("available_at"))))
    return grouped


def _latest_timestamp(times):
    known = [stamp for stamp in times if pd.notna(stamp)]
    return max(known) if known else pd.NaT


def _failure(statuses):
    return next((status for status in _FAILURE_PRIORITY if status in statuses), "ok")


def _trace(symbol, observed, component, period, report, revenue_field, notice=None):
    result = {
        "symbol": symbol, "observation_date": observed, "component": component,
        "report_period": period.strftime("%Y-%m-%d") if period is not None else None,
        "selected_public_date": report.public_day.strftime("%Y-%m-%d") if report else None,
        "selected_available_at": report.available_at if report else pd.NaT,
        "selected_report_type": report.report_type if report else None,
        "source_row_ids": report.source_row_ids if report else (),
        "source_refs": report.source_refs if report else (),
        "source_ann_dates": report.ann_dates if report else (),
        "source_f_ann_dates": report.f_ann_dates if report else (),
        "revenue_input_field": revenue_field,
        "field_statuses": dict(report.statuses) if report else {f: "missing_component" for f in _TTM_FIELDS},
        "field_values": {f: float(v) if v is not None else None for f, v in report.values.items()} if report else {},
        "evidence_kind": "recovered-income-version" if report else "missing-component",
    }
    if report is None and notice is not None:
        result.update(
            selected_public_date=notice.ann_day.strftime("%Y-%m-%d"),
            selected_available_at=notice.available_at, selected_report_type="1",
            source_row_ids=notice.source_row_ids, source_refs=notice.source_refs,
            source_ann_dates=(notice.ann_day.strftime("%Y-%m-%d"),), source_f_ann_dates=(),
            field_statuses={field: "unrecoverable_disclosed_period" for field in _TTM_FIELDS},
            field_values={}, evidence_kind="timing-only-disclosure",
        )
    return result


def _financial_values(symbol, observed, state, revenue_field, disclosed):
    values = {f: np.nan for f in FINANCIAL_FIELDS[:-1]}
    available = {f: pd.NaT for f in values}
    statuses = {f: "missing_income_history" for f in values}
    known_periods = set(state) | set(disclosed)
    if not known_periods:
        trace = _trace(symbol, observed, "current", None, None, revenue_field)
        trace["field_statuses"] = dict(statuses)
        return values, available, statuses, [trace]
    latest = max(known_periods)
    periods = [("current", latest)]
    if latest.month != 12:
        periods += [("prior_annual", pd.Timestamp(latest.year - 1, 12, 31)),
                    ("prior_same_quarter", pd.Timestamp(latest.year - 1, latest.month, latest.day))]
    components = [state.get(period) for _, period in periods]
    times = [record.available_at if record else pd.NaT for record in components]
    common_time = _latest_timestamp(times)
    trace = [_trace(symbol, observed, role, period, state.get(period), revenue_field,
                    notice=disclosed.get(period))
             for role, period in periods]
    # 最新期已披露但金额不可恢复：不能退回旧年报，也不能用较晚金额倒填。
    if latest not in state:
        statuses = {field: "unrecoverable_disclosed_period" for field in values}
        return values, available, statuses, trace
    for field in _TTM_FIELDS:
        component_statuses = [
            report.statuses[field] if report else
            "unrecoverable_disclosed_period" if period in disclosed else "missing_component"
            for (_, period), report in zip(periods, components)
        ]
        statuses[field] = _failure(component_statuses)
        available[field] = pd.NaT if statuses[field] == "unrecoverable_disclosed_period" else common_time
        if statuses[field] == "ok":
            numbers = [r.values[field] for r in components]
            number = numbers[0] if len(numbers) == 1 else numbers[0] + numbers[1] - numbers[2]
            value = float(number)
            if math.isfinite(value):
                values[field] = value
            else:
                statuses[field] = "invalid_field"
    gross_status = _failure([statuses["revenue_ttm"], statuses["cogs_ttm"]])
    statuses["gross_profit_ttm"] = gross_status
    available["gross_profit_ttm"] = pd.NaT if gross_status == "unrecoverable_disclosed_period" else common_time
    if gross_status == "ok":
        gross = values["revenue_ttm"] - values["cogs_ttm"]
        if math.isfinite(gross):
            values["gross_profit_ttm"] = gross
        else:
            statuses["gross_profit_ttm"] = "invalid_field"
    return values, available, statuses, trace


def _market_cap_value(symbol, observed, candidates, revenue_field):
    decision = observed.tz_localize(TIMEZONE) + pd.Timedelta(days=1)
    close = observed.tz_localize(TIMEZONE) + pd.Timedelta(hours=15)
    known = [(row, stamp) for row, stamp in candidates if pd.notna(stamp) and close <= stamp <= decision]
    selected = known if known else candidates
    stamp = _latest_timestamp([stamp for _, stamp in selected])
    value, status = np.nan, "missing_market_cap"
    if candidates and not known:
        status = "not_available"
    elif known:
        keys = {_numeric_key(row.get("total_market_cap")) for row, _ in known}
        if len(keys) != 1:
            status = "conflicting_market_caps"
        else:
            numeric_status, number = _numeric(known[0][0].get("total_market_cap"))
            if numeric_status == "ok" and number > 0:
                value, status = float(number), "ok"
            else:
                status = "invalid_market_cap"
    rows = [row for row, _ in selected]
    trace = _trace(symbol, observed, "market_cap", None, None, revenue_field)
    trace.update(selected_available_at=stamp,
                 source_row_ids=tuple(sorted({_row_id(row) for row in rows})),
                 source_refs=_sources(rows, "source_ref"),
                 field_statuses={"total_market_cap": status},
                 field_values={"total_market_cap": value if status == "ok" else None},
                 evidence_kind="market-cap")
    return value, stamp, status, trace


@dataclass(frozen=True)
class FinancialSnapshots:
    values: pd.DataFrame
    available_at: pd.DataFrame
    status: pd.DataFrame
    decision_at: pd.Series
    lineage: pd.DataFrame
    audit: dict[str, Any]
    periods: pd.DataFrame

    def for_symbol(self, symbol) -> pd.DataFrame:
        """输出逐字段合同；两期别均限标准季度模型，common时点仅为摘要。"""
        symbol = _symbol(symbol)
        if symbol not in self.values.index.get_level_values("symbol"):
            raise KeyError(symbol)
        values = self.values.xs(symbol, level="symbol").copy()
        statuses = self.status.xs(symbol, level="symbol")
        times = self.available_at.xs(symbol, level="symbol")
        for field in FINANCIAL_FIELDS:
            values[field + "__status"] = statuses[field]
            values[field + "__available_at"] = times[field]
        good_times = times.where(statuses.eq("ok"))
        common = [_latest_timestamp(row) for row in good_times.itertuples(index=False, name=None)]
        values["available_at"] = pd.to_datetime(common, utc=True).tz_convert(TIMEZONE)
        values["decision_at"] = self.decision_at.xs(symbol, level="symbol")
        for field in self.periods:
            values[field] = self.periods.xs(symbol, level="symbol")[field]
        values = values.reset_index()
        values.insert(0, "symbol", symbol)
        return values


def build_financial_snapshots(income_records, observations, symbols, market_caps=None, *,
                              revenue_field="revenue", disclosure_barriers=None) -> FinancialSnapshots:
    """构建完整网格的标准日历季度/年报TTM；不择优跳回模型内旧期。

    income_records接受宽Tushare合并income的1/4/5版本；当前公司类型不是1时阻断。
    type5按自身公开日期恢复，不能因为枚举值大于4而覆盖同日明确调整版。
    observations为唯一递增日期，symbols接受SH600519或600519.SH等显式代码。
    market_caps每行需symbol、observation_date（或trade_date）、total_market_cap及
    actual available_at；未知或早于该日收盘、晚于decision的市值都不参与计算。
    revenue_field可显式选择total_revenue，但没有任何自动字段替代。
    disclosure_barriers只含原始type1的ts_code/symbol、end_date、ann_date及来源身份，
    用于上游按source_asof裁去未来金额后仍保留已知披露；不接受f_ann_date或金额。
    合法非季度报告及外部屏障只进入out_of_scope审计，不近似季度、不删证券；
    end_date晚于实际公开日仍是结构失败，不以范围外分类吞掉或抬高公开日。
    """
    if revenue_field not in {"revenue", "total_revenue"}:
        raise ValueError("revenue_field must explicitly select revenue or total_revenue")
    observed = _observation_dates(observations)
    requested = [_symbol(symbol) for symbol in symbols]
    if len(requested) != len(set(requested)):
        raise ValueError("symbols must be unique after normalization")
    income_rows, cap_rows = _records(income_records), _records(market_caps)
    reports, ignored, out_of_scope_income = _income_reports(income_rows, set(requested), revenue_field)
    barrier_rows = _records(disclosure_barriers)
    notices, invalid_timing, out_of_scope_barriers = _disclosure_notices(
        income_rows, barrier_rows, set(requested))
    caps = _cap_records(cap_rows, set(requested))
    index = pd.MultiIndex.from_tuples(list(product(requested, observed)),
                                     names=["symbol", "observation_date"])
    value_rows, time_rows, status_rows, decisions, traces, period_rows = [], [], [], [], [], []
    for symbol in requested:
        records = reports.get(symbol, [])
        local_notices = notices.get(symbol, [])
        position, notice_position, state, disclosed = 0, 0, {}, {}
        for day in observed:
            while position < len(records) and records[position].public_day <= day:
                report = records[position]
                state[report.period] = report
                position += 1
            while notice_position < len(local_notices) and local_notices[notice_position].ann_day <= day:
                notice = local_notices[notice_position]
                disclosed[notice.period] = notice
                notice_position += 1
            values, available, statuses, financial_trace = _financial_values(symbol, day, state, revenue_field, disclosed)
            value, stamp, status, cap_trace = _market_cap_value(symbol, day, caps.get((symbol, day), []), revenue_field)
            values["total_market_cap"], available["total_market_cap"] = value, stamp
            statuses["total_market_cap"] = status
            value_rows.append(values)
            time_rows.append(available)
            status_rows.append(statuses)
            decisions.append(day.tz_localize(TIMEZONE) + pd.Timedelta(days=1))
            known = set(state) | set(disclosed)
            period_rows.append({"known_disclosed_period": max(known) if known else pd.NaT,
                                "latest_recovered_period": max(state) if state else pd.NaT})
            traces.extend(financial_trace)
            traces.append(cap_trace)
    values = pd.DataFrame(value_rows, index=index, columns=FINANCIAL_FIELDS, dtype=float)
    statuses = pd.DataFrame(status_rows, index=index, columns=FINANCIAL_FIELDS, dtype=object)
    available = pd.DataFrame(index=index)
    for field in FINANCIAL_FIELDS:
        available[field] = pd.Series(pd.to_datetime([row[field] for row in time_rows], utc=True).tz_convert(TIMEZONE), index=index)
    decision = pd.Series(pd.to_datetime(decisions, utc=True).tz_convert(TIMEZONE), index=index, name="decision_at")
    lineage = pd.DataFrame(traces, columns=LINEAGE_COLUMNS)
    periods = pd.DataFrame(period_rows, index=index,
                           columns=["known_disclosed_period", "latest_recovered_period"], dtype="datetime64[ns]")
    audit = {
        "scope": "point-in-time selection and TTM arithmetic only; supplied vendor versions are not independently certified",
        "model_scope": MODEL_SCOPE,
        "input_income_rows": len(income_rows), "input_market_cap_rows": len(cap_rows),
        "requested_symbols": len(requested), "observation_dates": len(observed),
        "requested_grid_rows": len(index), "revenue_field": revenue_field,
        "ignored_income_rows": dict(ignored),
        "out_of_scope_income_records": out_of_scope_income,
        "out_of_scope_disclosure_barriers": out_of_scope_barriers,
        "explicit_timing_barrier_rows": len(barrier_rows),
        "known_original_disclosure_notices": sum(len(rows) for rows in notices.values()),
        "known_disclosure_scope": "only standard calendar quarter/year periods from supplied original type1 ann_date and explicit timing-only barriers; type4 alone is not original-presence evidence; not exhaustive disclosure coverage",
        "invalid_original_disclosure_timing": invalid_timing,
        "field_status_counts": {field: statuses[field].value_counts().to_dict() for field in FINANCIAL_FIELDS},
    }
    return FinancialSnapshots(values, available, statuses, decision, lineage, audit, periods)
