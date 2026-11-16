"""单证券、因果的毛收盘总收益指数，供历史价格因子使用。

只读取原始收盘价及调用方已审计的完整经济行动集合。无条件普通行动采用
TRI[t] = TRI[t-1] * (close[t] * share_multiplier + cash_per_share) / close[t-1]，
即毛股息再投资约定；它不是不再投资的持有标签，也不是可成交账户收益。
付款及股份可卖日只作描述，不把经济权益与交易准入混为一谈。

未知经济条款、个人资格条件、价格缺口等保留NaN断点。断点后从100新建段，
不能跨段比较。无正式除权日但有登记日的未解事件，在登记后首交易日断开，
随后新段仅描述登记后新取得单位，不声称恢复旧持有人的延迟分配。完全无法
定位的经济不确定性及未恢复生命周期持续阻断。不使用供应商未来复权因子。

日线可用时点来自bars；缺行动实际公开时点时，仅采用除权日16:00上海时区
B级已实施批次假设，逐行动审计。已知但迟于除权日的来源不能回填当天收益。
"""

from collections import Counter
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


TIMEZONE = "Asia/Shanghai"
ORDINARY_KINDS = frozenset({"distribution", "cash_dividend", "stock_dividend", "bonus",
    "split", "capital_conversion", "consolidation"})
CONDITION_FIELDS = ("eligibility_no_acquisition_window", "eligibility_model_scope",
    "eligibility_additional_conditions", "eligibility_conditions",
    "frozen_schedule_scope_proof", "frozen_scope_proof")
EXECUTION_ONLY_REASONS = frozenset({"missing-pay-date", "pay-date-conflict",
    "payment-before-ex-date", "missing-share-available-date", "share-availability-date-conflict",
    "unknown-stock-bonus-tax-basis", "missing-stock-bonus-tax-basis"})


@dataclass(frozen=True)
class TotalReturnInputs:
    frame: pd.DataFrame
    source_audit: dict


def _present(value):
    if value is None:
        return False
    if isinstance(value, (dict, list, tuple, set, np.ndarray)):
        return True
    if isinstance(value, str):
        return bool(value.strip())
    return not bool(pd.isna(value))


def _day(value):
    if isinstance(value, (bool, int, float, np.number)):
        return pd.NaT
    try:
        stamp = pd.Timestamp(value)
        if pd.isna(stamp):
            return pd.NaT
        if stamp.tzinfo is not None:
            stamp = stamp.tz_convert(TIMEZONE).tz_localize(None)
        return stamp.normalize()
    except (TypeError, ValueError, OverflowError):
        return pd.NaT


def _timestamp(value):
    if isinstance(value, (bool, int, float, np.number)):
        return pd.NaT
    try:
        stamp = pd.Timestamp(value)
        if pd.isna(stamp):
            return pd.NaT
        return (stamp.tz_localize(TIMEZONE) if stamp.tzinfo is None
                else stamp.tz_convert(TIMEZONE))
    except (TypeError, ValueError, OverflowError):
        return pd.NaT


def _symbol(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("symbol must be a nonempty string")
    return value.strip().upper()


def _number(value):
    if isinstance(value, (bool, np.bool_)):
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan


def _records(table, symbol):
    rows = table.to_dict("records") if isinstance(table, pd.DataFrame) else list(table)
    return [dict(row) for row in rows if _symbol(row.get("symbol")) == symbol]


def _conditional(event):
    if event.get("_conditional_window_declared") is True:
        return True
    if any(_present(event.get(field)) for field in CONDITION_FIELDS):
        return True
    marker = event.get("conditional_entitlement")
    return bool(marker) if isinstance(marker, (bool, np.bool_)) else _present(marker)


def _publication(event, ex):
    stamps = []
    for prefix in ("source_publication", "original_action_source_publication",
                   "condition_source_publication"):
        for suffix in ("_at", "_date"):
            value = event.get(prefix + suffix)
            if not _present(value):
                continue
            stamp = _timestamp(value)
            if pd.isna(stamp):
                return pd.NaT, "invalid", None
            if suffix == "_date":
                stamp = stamp.normalize() + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
            stamps.append(stamp)
    if stamps:
        return max(stamps), "source-publication-bound", "source-reported"
    return (ex.tz_localize(TIMEZONE) + pd.Timedelta(hours=16),
            "ex-day-16h-implemented-batch-assumption", "B")


def _economic_unresolved(event):
    reasons = event.get("reasons")
    return not reasons or bool(set(reasons).difference(EXECUTION_ONLY_REASONS))


def _effective_day(event):
    evidence = event.get("known_source_evidence") or {}
    official = _day((evidence.get("dates") or {}).get("official_ex_date"))
    if pd.notna(official):
        return official
    if evidence.get("no_ex_rights") is True:
        return pd.NaT
    return _day(event.get("ex_date"))


def build_total_return(bars, calendar, *, actions=(), unresolved=(), lifecycle=()):
    """返回完整calendar；调用方须禁止跨NaN或segment_id计算价格因子。

    bars必须恰有一个证券，含symbol/trade_date/raw_close/available_at；空actions
    表示调用方确认所需范围无行动，不表示本函数从价格推断无行动。同日多行动
    不擅自合并。仅支持登记日为除权前一交易日的无条件普通分配。
    """
    dates = pd.DatetimeIndex([_day(value) for value in calendar])
    if (dates.empty or dates.hasnans or dates.has_duplicates
            or not dates.is_monotonic_increasing):
        raise ValueError("calendar must be nonempty, valid, unique and increasing")
    quotes = pd.DataFrame(bars).copy()
    if {"symbol", "trade_date", "raw_close", "available_at"}.difference(quotes):
        raise ValueError("bars require symbol/trade_date/raw_close/available_at")
    symbols = quotes.symbol.map(_symbol).unique()
    if len(symbols) != 1:
        raise ValueError("build_total_return requires exactly one symbol")
    symbol = symbols[0]
    quotes["trade_date"] = quotes.trade_date.map(_day)
    if quotes.trade_date.duplicated().any():
        raise ValueError("duplicate symbol/date bars")
    if not quotes.trade_date.isin(dates).all():
        raise ValueError("bars contain dates outside calendar")
    quotes = quotes.set_index("trade_date").reindex(dates)
    prices = quotes.raw_close.map(_number)
    price_available = quotes.available_at.map(_timestamp)
    close_times = pd.Series(dates.tz_localize(TIMEZONE) + pd.Timedelta(hours=15), index=dates)
    if (price_available.notna() & price_available.lt(close_times)).any():
        raise ValueError("raw daily close cannot be available before observation close")
    reasons = {day: [] for day in dates}
    action_available, terms, action_audit = {}, {}, []

    def block(mask, reason):
        for day in dates[mask]:
            if reason not in reasons[day]:
                reasons[day].append(reason)

    def point(day, reason):
        # 非交易日的供应商日期不成为虚构的行情日；下一实际session留断点。
        position = dates.searchsorted(day)
        if position < len(dates) and day >= dates[0]:
            block(dates == dates[position], reason)

    def uncertain(event):
        lower, upper = _day(event.get("scope_start")), _day(event.get("scope_end"))
        if pd.notna(lower) and pd.notna(upper) and lower <= upper:
            block((dates >= lower) & (dates <= upper), "unresolved_action_scope")
            return
        effective = _effective_day(event)
        record = _day(event.get("record_date"))
        if pd.notna(effective):
            point(effective, "unresolved_action_terms")
        elif pd.notna(record):
            position = dates.searchsorted(record, side="right")
            if position < len(dates):
                block(dates == dates[position], "unknown_action_effective_date")
        else:
            block(np.ones(len(dates), dtype=bool), "unbounded_action_uncertainty")

    action_rows = _records(actions, symbol)
    ex_counts = Counter(_day(row.get("ex_date")) for row in action_rows)
    for event in action_rows:
        ex, record = _day(event.get("ex_date")), _day(event.get("record_date"))
        if pd.isna(ex):
            uncertain(event)
            action_audit.append(dict(ex_date=None, status="blocked", reason_codes=["unknown_ex_date"]))
            continue
        if ex < dates[0] or ex > dates[-1]:
            continue
        problems = []
        position = dates.searchsorted(ex)
        if ex != dates[position]:
            problems.append("action_date_not_calendar")
        if ex_counts[ex] != 1:
            problems.append("duplicate_action_date")
        kind = event.get("action_type") if _present(event.get("action_type")) else event.get("kind")
        if _present(kind) and kind not in ORDINARY_KINDS:
            problems.append("unsupported_action_type")
        if _conditional(event):
            problems.append("conditional_entitlement_not_market_wide")
        cash, multiplier = _number(event.get("cash_per_share")), _number(event.get("share_multiplier"))
        if not math.isfinite(cash) or cash < 0:
            problems.append("unknown_or_invalid_cash")
        if not math.isfinite(multiplier) or multiplier <= 0:
            problems.append("unknown_or_invalid_multiplier")
        if not _present(event.get("source_ref")):
            problems.append("missing_action_source")
        if pd.isna(record):
            problems.append("unknown_record_date")
        elif position == 0 or record != dates[position - 1]:
            problems.append("record_not_previous_session")
            if record < ex:
                block((dates > record) & (dates <= ex), "record_not_previous_session")
        available, timing, grade = _publication(event, ex)
        if pd.isna(available):
            problems.append("invalid_action_source_timestamp")
        elif available >= ex.tz_localize(TIMEZONE) + pd.Timedelta(days=1):
            problems.append("action_source_not_known_on_ex_date")
        share_date = _day(event.get("share_available_date"))
        availability = ("not-applicable" if multiplier <= 1 else "unknown" if pd.isna(share_date)
                        else "delayed" if share_date > ex else "known")
        action_audit.append(dict(ex_date=ex.date().isoformat(), status="blocked" if problems else "ok",
            reason_codes=problems, source_ref=event.get("source_ref"),
            available_at=available.isoformat() if pd.notna(available) else None,
            publication_timing=timing, timing_quality=grade, share_availability=availability))
        if problems:
            for reason in problems:
                point(ex, reason)
        else:
            terms[ex] = cash, multiplier
            action_available[ex] = available

    unresolved_rows = _records(unresolved, symbol)
    for event in unresolved_rows:
        if _economic_unresolved(event):
            uncertain(event)
    lifecycle_rows = _records(lifecycle, symbol)
    for event in lifecycle_rows:
        day, last = _day(event.get("event_date")), _day(event.get("last_quote_date"))
        if pd.notna(last):
            after_last = dates.searchsorted(last, side="right")
            if after_last < len(dates):
                first_missing = dates[after_last]
                day = min(day, first_missing) if pd.notna(day) else first_missing
            elif pd.isna(day):
                continue
        if pd.isna(day):
            block(np.ones(len(dates), dtype=bool), "unknown_lifecycle_date")
        else:
            block(dates >= day, "unresolved_lifecycle")

    output, segment = [], 0
    previous_value, previous_price, segment_available = math.nan, math.nan, pd.NaT
    for day in dates:
        price, available = prices.at[day], price_available.at[day]
        if not math.isfinite(price) or price <= 0:
            reasons[day].append("missing_or_invalid_raw_close")
        if pd.isna(available):
            reasons[day].append("missing_price_available_at")
        value = math.nan
        if not reasons[day]:
            if pd.notna(segment_available):
                available = max(available, segment_available)
            if day in action_available:
                available = max(available, action_available[day])
            if math.isfinite(previous_value):
                cash, multiplier = terms.get(day, (0., 1.))
                value = previous_value * (price * multiplier + cash) / previous_price
                if not math.isfinite(value) or value <= 0:
                    reasons[day].append("nonfinite_total_return")
                    value = math.nan
            else:
                segment += 1
                value = 100.
        good = not reasons[day]
        output.append(dict(symbol=symbol, trade_date=day, total_return_close=value,
            segment_id=segment if good else pd.NA, status="ok" if good else "blocked",
            reason_codes=tuple(dict.fromkeys(reasons[day])), available_at=available if good else pd.NaT))
        previous_value, previous_price = (value, price) if good else (math.nan, math.nan)
        segment_available = available if good else pd.NaT
    frame = pd.DataFrame(output)
    frame["segment_id"] = pd.array(frame.segment_id, dtype="Int64")
    frame["available_at"] = pd.to_datetime(frame.available_at, utc=True).dt.tz_convert(TIMEZONE)
    audit = dict(symbol=symbol, convention="gross-close-to-close-dividend-reinvestment",
        formula="TRI[t-1]*(raw_close[t]*share_multiplier+cash_per_share)/raw_close[t-1]",
        seed=100., account_return=False, vendor_adjustment_factor_used=False,
        actions_declared_complete_by_caller=True,
        record_break_convention="fresh-post-record-unit-new-segment",
        lifecycle_recovery_assumed=False, segment_count=segment,
        status_counts=dict(Counter(frame.status)), action_audit=action_audit,
        action_status_counts=dict(Counter(row["status"] for row in action_audit)),
        unresolved_record_count=len(unresolved_rows), lifecycle_record_count=len(lifecycle_rows))
    return TotalReturnInputs(frame=frame, source_audit=audit)
