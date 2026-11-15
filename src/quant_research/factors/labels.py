"""有明确时间终点的毛持有标签，与交易账户和特征计算分离。

观察日收盘形成预测，下一交易日开盘买入一个单位，在再过 h 个交易日的
开盘价估值。现金分配不再投资；按有据登记日取得的现金及比例股份计入财富。
付款日不影响经济权益标签。已知尚未上市的新增股份仍可按原价作诊断估值，
但显式标记锁定，不把它称为可执行退出或账户收益。

调用方负责声明 actions 是所需范围内已审计的显式行动集合；空集合表示已确认
没有行动，不是本模块从价格跳变推断无行动。未知经济生效/登记日、数量、归属及
复杂生命周期保留阻断行；仅可卖日期未知不阻断毛财富估值，另记不可证明的可卖
状态。没有自动回收价、填价、股息再投资、整数手、税费或成交容量模型。
"""

from bisect import bisect_right
from collections import Counter
from datetime import date as Date, datetime as DateTime
from itertools import product
import math
import re

import numpy as np
import pandas as pd


LABEL_COLUMNS = [
    "symbol", "forecast_date", "decision_at", "horizon", "label_start", "label_end",
    "as_of", "matured", "status", "reason_codes", "entry_price", "exit_price",
    "ending_shares", "gross_cash_entitlement", "locked_shares_at_exit",
    "unknown_availability_shares",
    "exit_tradability", "conditional_check", "gross_return",
]
ORDINARY_INVESTOR_SCOPE = "ordinary-unaffiliated-secondary-market-no-external-transfers"
_ORDINARY_ACTION_KINDS = {
    "distribution", "cash_dividend", "stock_dividend", "bonus", "split",
    "capital_conversion", "consolidation",
}


def _day(value):
    if isinstance(value, (bool, int, float, np.number)):
        return pd.NaT
    try:
        result = pd.Timestamp(value)
        if pd.isna(result):
            return pd.NaT
        if result.tzinfo is not None:
            result = result.tz_convert("Asia/Shanghai").tz_localize(None)
        return result.normalize()
    except (TypeError, ValueError, OverflowError):
        return pd.NaT


def _symbol(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("symbols must be nonempty strings")
    return value.strip().upper()


def _market_open(day):
    return (day.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=9, minutes=30)
            if pd.notna(day) else pd.NaT)


def _scoring_cutoff(value):
    """ISO纯日期是日终；完整时点保留精度，naive时点采用上海时区。"""
    if isinstance(value, (bool, int, float, np.number)):
        return pd.NaT
    date_only = ((isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip())
                  is not None) or (isinstance(value, Date) and not isinstance(value, DateTime)))
    try:
        stamp = pd.Timestamp(value)
        if pd.isna(stamp):
            return pd.NaT
        stamp = (stamp.tz_localize("Asia/Shanghai") if stamp.tzinfo is None
                 else stamp.tz_convert("Asia/Shanghai"))
        if date_only:
            stamp = stamp.normalize() + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        return stamp
    except (TypeError, ValueError, OverflowError):
        return pd.NaT


def _number(value):
    if isinstance(value, (bool, np.bool_)):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return float("nan")


def _records(table):
    if table is None:
        return []
    if isinstance(table, pd.DataFrame):
        return table.to_dict("records")
    return [dict(row) for row in table]


def _events_by_symbol(table, date_field):
    result = {}
    is_frame = isinstance(table, pd.DataFrame)
    for raw in _records(table):
        row = dict(raw)
        symbol = _symbol(row.get("symbol"))
        if date_field == "ex_date":
            # 逐条字典显式声明但未知的条件不得退化为普通分配；DataFrame中其他
            # 普通行动因稀疏列产生的NaN不代表该行声明条件，显式marker另行保留。
            row["_conditional_window_declared"] = (
                not is_frame and "eligibility_no_acquisition_window" in raw)
        row[date_field] = _day(row.get(date_field))
        result.setdefault(symbol, []).append(row)
    return result


def _quote_lookup(bars, symbols, needed_dates):
    frame = pd.DataFrame(bars)
    if {"symbol", "trade_date", "open"}.difference(frame.columns):
        raise ValueError("bars require symbol, trade_date and raw open")
    frame = frame.loc[:, ["symbol", "trade_date", "open"]].copy()
    frame["symbol"] = frame.symbol.map(_symbol)
    frame["trade_date"] = frame.trade_date.map(_day)
    frame = frame[frame.symbol.isin(symbols) & frame.trade_date.isin(needed_dates)]
    counts = Counter(zip(frame.symbol, frame.trade_date))
    quotes = {(row.symbol, row.trade_date): row.open for row in frame.itertuples(index=False)}
    return quotes, counts


def _price(quotes, counts, symbol, date, side, reasons):
    key = (symbol, date)
    count = counts.get(key, 0)
    if not count:
        reasons.append("missing_" + side + "_price")
        return float("nan")
    if count != 1:
        reasons.append("duplicate_" + side + "_quote")
        return float("nan")
    price = _number(quotes[key])
    if not math.isfinite(price) or price <= 0:
        reasons.append("invalid_" + side + "_price")
        return float("nan")
    return price


def _metadata_present(value):
    if value is None:
        return False
    if isinstance(value, (dict, list, tuple, set, np.ndarray)):
        return True
    if isinstance(value, str):
        return bool(value.strip())
    return not bool(pd.isna(value))


def _conditional(event):
    if event.get("_conditional_window_declared", False):
        return True
    fields = ("eligibility_no_acquisition_window", "eligibility_model_scope",
              "eligibility_additional_conditions", "eligibility_conditions",
              "frozen_schedule_scope_proof", "frozen_scope_proof")
    if any(_metadata_present(event.get(field)) for field in fields):
        return True
    marker = event.get("conditional_entitlement")
    return bool(marker) if isinstance(marker, (bool, np.bool_)) else _metadata_present(marker)


def _conditional_reasons(event, entry, record, investor_scope):
    """仅证明本标签自己的初始单位来源，不读取其他账户的冻结计划证明。"""
    reasons = []
    if not isinstance(investor_scope, str) or investor_scope != ORDINARY_INVESTOR_SCOPE:
        reasons.append("conditional_investor_scope_unproven")
    if any(_metadata_present(event.get(field))
           for field in ("eligibility_additional_conditions", "eligibility_conditions")):
        reasons.append("conditional_terms_unresolved")
    window = event.get("eligibility_no_acquisition_window")
    if not isinstance(window, dict) or set(window) != {"start", "end"}:
        return reasons + ["conditional_window_invalid"]
    lower, upper = _day(window["start"]), _day(window["end"])
    if pd.isna(lower) or pd.isna(upper) or lower > upper or upper > record:
        return reasons + ["conditional_window_invalid"]
    if entry >= lower:
        reasons.append("conditional_entry_not_before_window")
    return reasons


def _unit_wealth(events, lifecycle, start, end, calendar_set, exit_price, investor_scope):
    relevant = [event for event in events if pd.notna(event["ex_date"])
                and start < event["ex_date"] <= end]
    has_conditional = any(_conditional(event) for event in events
                          if pd.isna(event["ex_date"]) or start < event["ex_date"] <= end)
    conditional_check = "not_evaluated" if has_conditional else "not_applicable"

    def blocked(codes):
        return {"conditional_check": "blocked" if has_conditional else "not_applicable"}, codes

    reasons = []
    for event in lifecycle:
        date = event["event_date"]
        if pd.isna(date):
            reasons.append("unknown_lifecycle_date")
        elif date <= end:
            # 旧证券已经历终止/换股时，不假设其随后仍为同一可持有单位。
            reasons.append("unresolved_lifecycle")
    if any(pd.isna(event["ex_date"]) for event in events):
        reasons.append("unknown_action_date")
    duplicate_days = {date for date, count in Counter(event["ex_date"] for event in relevant).items()
                      if count != 1}
    if duplicate_days:
        reasons.append("duplicate_action_date")
    if reasons:
        return blocked(reasons)

    quantity, cash = 1.0, 0.0
    history_dates, history_quantities = [start], [quantity]
    # 每批单位分别保留已知最早解锁边界与“确切可卖日未知”；两者不能互相覆盖。
    lots = [[quantity, start, False]]
    for event in sorted(relevant, key=lambda row: row["ex_date"]):
        ex = event["ex_date"]
        record = _day(event.get("record_date"))
        cash_rate = _number(event.get("cash_per_share"))
        multiplier = _number(event.get("share_multiplier"))
        source = event.get("source_ref")
        kind = event.get("kind", event.get("action_type"))
        kind_missing = kind is None or (not isinstance(kind, (list, dict, tuple)) and bool(pd.isna(kind)))
        if not kind_missing and (not isinstance(kind, str) or kind not in _ORDINARY_ACTION_KINDS):
            reasons.append("unsupported_action_kind")
        if ex not in calendar_set:
            reasons.append("invalid_ex_date")
        if not isinstance(source, str) or not source.strip():
            reasons.append("missing_action_source")
        if not math.isfinite(cash_rate) or cash_rate < 0:
            reasons.append("invalid_cash_term")
        if not math.isfinite(multiplier) or multiplier <= 0:
            reasons.append("invalid_share_term")
        if pd.isna(record):
            reasons.append("missing_record_date")
        elif record >= ex or (record >= start and record not in calendar_set):
            reasons.append("invalid_record_date")
        if reasons:
            return blocked(reasons)
        if _conditional(event):
            reasons.extend(_conditional_reasons(event, start, record, investor_scope))
            if reasons:
                return blocked(reasons)
            conditional_check = "proven_unit_entry_before_window"
        registered = (0.0 if record < start else
                      history_quantities[bisect_right(history_dates, record) - 1])
        if registered:
            cash += registered * cash_rate
            if multiplier != 1:
                available = _day(event.get("share_available_date"))
                availability_unknown = pd.isna(available)
                if not availability_unknown and available < ex:
                    reasons.append("invalid_share_available_date")
                if reasons:
                    return blocked(reasons)
                known_not_before = ex if availability_unknown else available
                if multiplier > 1:
                    lots.append([registered * (multiplier - 1), known_not_before, availability_unknown])
                else:
                    # 简单缩股仅在全部当前单位都参与时能由一个倍率解释。
                    if not math.isclose(registered, quantity, rel_tol=0, abs_tol=1e-12):
                        return blocked(["overlapping_share_entitlements"])
                    lots = [[shares * multiplier, max(unlock, known_not_before),
                             was_unknown or availability_unknown]
                            for shares, unlock, was_unknown in lots]
                quantity = sum(shares for shares, _, _ in lots)
        history_dates.append(ex)
        history_quantities.append(quantity)
    locked = sum(shares for shares, not_before, _ in lots if not_before > end)
    unknown_availability = sum(shares for shares, _, unknown in lots if unknown)
    wealth = quantity * exit_price + cash
    if not all(math.isfinite(value) for value in (quantity, cash, locked, unknown_availability, wealth)):
        return blocked(["nonfinite_label_value"])
    return dict(ending_shares=quantity, gross_cash_entitlement=cash,
                locked_shares_at_exit=locked,
                unknown_availability_shares=unknown_availability,
                exit_tradability=("availability_unknown" if unknown_availability > 0
                                  else "locked_units" if locked > 0 else "price_only"),
                conditional_check=conditional_check, ending_wealth=wealth), []


def build_forward_labels(bars, calendar, observations, symbols, *, horizons=(20, 5, 60),
                         actions=None, lifecycle_events=None, as_of, investor_scope=None):
    """输出全部请求的 symbol × forecast_date × horizon 毛持有标签。

    ``calendar`` 必须唯一、递增，含观察日前后所需交易日；不补自然日交易。
    ``as_of`` 是本次标签可评分的实际时点，不代替每个历史训练时点的成熟性检查。
    ISO纯日期字符串或datetime.date解释为上海该日日终；完整时间戳保留时分秒，
    naive时间戳采用上海时区。只有严格晚于退出开盘才成熟，不把当日开盘提前至零点。
    ``decision_at`` 固定为观察日后下一自然日零点（Asia/Shanghai），执行/标签起点
    则为下一交易日09:30。label_start/end与as_of均带Asia/Shanghai时区，内部
    行情与权益日期仍按交易日键查询。观察日必须本身属于交易日历。

    actions 每行是一个已合并并审计的证券/除权日事件，包含 symbol、ex_date、
    record_date、cash_per_share、share_multiplier、source_ref。现金与倍率须显式
    给出，不能把未知当0或1。share_available_date可缺，新增单位另记为可卖日期
    未知；不把缺失/0填为除权日，已知日期早于生效日的矛盾仍阻断。pay_date可缺，
    因为该标签是经济权益估值而非可用现金账户。entry除权不取得前持有人权益，
    exit除权取得其登记日实际持有单位的权益；现金不再投资，股份允许比例单位。

    条件分配必须保留原件eligibility_no_acquisition_window等元数据，不能只传
    从其他账户投影出的裸倍率。默认无法证明投资者资格，保留blocked。唯一支持的
    investor_scope为ordinary-unaffiliated-secondary-market-no-external-transfers：
    普通非关联二级市场初始单位、无外部过户，且本标签entry必须严格早于排除窗
    start，窗end不晚于登记日。未解生命周期/外部流入或其他未解条件继续阻断。
    其他账户的frozen_schedule_scope_proof不参与证明；不把未证明资格称为不合格。
    字典行显式声明但未知的window仍属条件分配；DataFrame稀疏条件列中的普通NaN
    不代表该行有条件，已知有条件但条款未知时须保留conditional_entitlement=True。

    lifecycle_events 是 symbol/event_date/kind 行表。当前版本对复杂生命期保留
    blocked，不自动换股或按0/末价退出。条款缺失、无精确端点报价等同样保留行。
    status 为 ok/not_matured/blocked；只有 ok 才有 gross_return。matured仅描述
    日期终点，不代表数据有效。exit_tradability=availability_unknown表示部分
    单位的确切可卖日未知；price_only也不证明盘口可成交。locked_shares_at_exit
    记录已知锁定下界，unknown_availability_shares独立记录未知可卖日；缩股跨批次
    时两者可以重叠，不将未知可卖日抵消已知锁定。
    """
    dates = pd.DatetimeIndex([_day(value) for value in calendar])
    if dates.empty or dates.isna().any() or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("calendar must be nonempty, unique and increasing")
    forecasts = [_day(value) for value in observations]
    requested_symbols = [_symbol(value) for value in symbols]
    horizons = list(horizons)
    cutoff = _scoring_cutoff(as_of)
    if pd.isna(cutoff) or any(pd.isna(date) for date in forecasts):
        raise ValueError("as_of and observations must be valid dates")
    if len(set(forecasts)) != len(forecasts) or len(set(requested_symbols)) != len(requested_symbols):
        raise ValueError("requests must have unique symbols and observation dates")
    if (not horizons or any(isinstance(h, (bool, np.bool_)) or not isinstance(h, (int, np.integer))
                            or h <= 0 for h in horizons) or len(set(horizons)) != len(horizons)):
        raise ValueError("horizons must be unique positive integers")
    calendar_set = set(dates)
    positions = {date: number for number, date in enumerate(dates)}
    endpoints = {}
    needed_dates = set()
    for forecast, horizon in product(forecasts, horizons):
        location = positions.get(forecast)
        start_index = None if location is None else location + 1
        end_index = None if start_index is None else start_index + horizon
        start = dates[start_index] if start_index is not None and start_index < len(dates) else pd.NaT
        end = dates[end_index] if end_index is not None and end_index < len(dates) else pd.NaT
        endpoints[(forecast, horizon)] = (start, end)
        if pd.notna(end) and _market_open(end) < cutoff:
            needed_dates.update((start, end))
    quotes, counts = _quote_lookup(bars, requested_symbols, needed_dates)
    action_groups = _events_by_symbol(actions, "ex_date")
    lifecycle_groups = _events_by_symbol(lifecycle_events, "event_date")
    output = []
    for symbol, forecast, horizon in product(requested_symbols, forecasts, horizons):
        start, end = endpoints[(forecast, horizon)]
        matured = bool(pd.notna(end) and _market_open(end) < cutoff)
        row = dict(symbol=symbol, forecast_date=forecast,
                   decision_at=(forecast + pd.Timedelta(days=1)).tz_localize("Asia/Shanghai"),
                   horizon=int(horizon), label_start=_market_open(start),
                   label_end=_market_open(end), as_of=cutoff,
                   matured=matured, status="blocked", reason_codes=(), entry_price=np.nan,
                   exit_price=np.nan, ending_shares=np.nan, gross_cash_entitlement=np.nan,
                   locked_shares_at_exit=np.nan, unknown_availability_shares=np.nan,
                   exit_tradability="not_evaluated",
                   conditional_check="not_evaluated", gross_return=np.nan)
        reasons = []
        if forecast not in positions:
            reasons.append("observation_not_in_calendar")
        elif not matured:
            row["status"] = "not_matured"
            reasons.append("insufficient_future_calendar" if pd.isna(end) else "label_not_matured")
        else:
            row["entry_price"] = _price(quotes, counts, symbol, start, "entry", reasons)
            row["exit_price"] = _price(quotes, counts, symbol, end, "exit", reasons)
            if not reasons:
                wealth, errors = _unit_wealth(action_groups.get(symbol, []),
                    lifecycle_groups.get(symbol, []), start, end, calendar_set, row["exit_price"],
                    investor_scope)
                reasons.extend(errors)
                row["conditional_check"] = wealth.get("conditional_check", "not_evaluated")
                if not reasons:
                    total = wealth.pop("ending_wealth")
                    gross_return = total / row["entry_price"] - 1
                    if math.isfinite(gross_return):
                        row.update(wealth, gross_return=gross_return, status="ok")
                    else:
                        reasons.append("nonfinite_label_value")
        row["reason_codes"] = tuple(dict.fromkeys(reasons))
        output.append(row)
    result = pd.DataFrame(output, columns=LABEL_COLUMNS)
    result.attrs["label_contract"] = {
        "kind": "gross_unit_holdings_mark", "entry": "next-trading-session-open",
        "exit": "entry-plus-horizon-trading-sessions-open", "initial_units": 1.0,
        "cash_reinvestment": False, "cash_basis": "gross-economic-entitlement-not-available-cash",
        "share_units": "proportional-not-integer-account-shares", "costs_and_capacity": "excluded",
        "locked_unit_mark": "raw-exit-open-price-proxy-not-executable-liquidation",
        "unknown_unlock": "economic-wealth-mark-allowed; exit-tradability-unknown; no-assumed-ex-date-unlock",
        "unlock_counts": "known-lock-lower-bound-and-unknown-exact-availability-are-independent; may-overlap-after-consolidation",
        "actions": "caller-declared-audited-explicit-set-no-price-inference",
        "as_of": "current-scoring-cutoff-not-historical-fit-cutoff; ISO-date-only-is-Shanghai-day-end",
        "endpoint_timestamp": "Asia/Shanghai-09:30; scoring-cutoff-strictly-after-exit-open",
        "conditional_entitlements": "retain source conditions; default-unproven; fresh-unit-entry-proof-only",
        "investor_scope": investor_scope,
        "other_account_frozen_scope_proof": "never-used-as-unit-label-evidence",
    }
    return result
