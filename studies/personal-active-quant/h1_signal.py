"""H1 首次定量财务披露与季节盈利增量；只处理给定记录，不读取价格或账户。

输入为逐版本保留的 Tushare 兼容字典，输出日期为 ISO 日期、利润为 CNY。
日内顺序未知，同日按 income > express > forecast 的来源权威选值。
本模块检验时序与数值条件；原件、非标准公告覆盖及供应商 PIT 验收由调用方完成。
"""

from bisect import bisect_left, bisect_right
from copy import deepcopy
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
import math
import re
import statistics


AUTHORITY = {"income": 0, "express": 1, "forecast": 2}
QUARTER_ENDS = ((3, 31), (6, 30), (9, 30), (12, 31))


def _day(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value)
    return (datetime.strptime(text, "%Y%m%d").date() if re.fullmatch(r"\d{8}", text)
            else date.fromisoformat(text))


def _index(period):
    day = _day(period)
    return day.year * 4 + QUARTER_ENDS.index((day.month, day.day))


def _period(index):
    year, quarter = divmod(index, 4)
    month, day = QUARTER_ENDS[quarter]
    return date(year, month, day).isoformat()


def _number(value):
    if isinstance(value, bool):
        raise ValueError("invalid-value-range")
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError("invalid-value-range")
    return number


def _normalize(api, row, row_index, allow_express):
    reasons, published, report_period, first_ann = [], None, None, None
    try:
        report_period = _day(row.get("end_date")).isoformat()
        _index(report_period)
    except (ValueError, TypeError):
        report_period = None
        reasons.append("invalid-report-period")
    symbol = row.get("ts_code")
    if not re.fullmatch(r"\d{6}\.(?:SH|SZ|BJ)", str(symbol)):
        reasons.append("invalid-symbol")
    try:
        dates = [_day(row[k]) for k in (("ann_date", "f_ann_date") if api == "income" else ("ann_date",))
                 if row.get(k) not in (None, "")]
        published = max(dates).isoformat()
    except (ValueError, TypeError):
        reasons.append("invalid-publication-date")
    if api == "forecast" and row.get("first_ann_date") not in (None, ""):
        try:
            first_ann = _day(row["first_ann_date"]).isoformat()
        except (ValueError, TypeError):
            reasons.append("invalid-first-ann-date")
    report_type = str(row.get("report_type", "")) if api == "income" else None
    if api == "income" and report_type not in {"1", "4"}:
        reasons.append("unknown-report-type")
    if api == "income" and published and report_period and published < report_period:
        reasons.append("income-before-period-end")
    if api == "express" and not allow_express:
        reasons.append("express-parent-mapping-unverified")
    lower_key, upper_key = (("net_profit_min", "net_profit_max") if api == "forecast"
                            else ("n_income_attr_p",) * 2 if api == "income" else ("n_income",) * 2)
    lower, upper = row.get(lower_key), row.get(upper_key)
    quantitative = api != "forecast" or lower is not None or upper is not None
    values = (None, None, None)
    try:
        lo, hi = _number(lower), _number(upper)
        if lo > hi:
            raise ValueError("invalid-value-range")
        unit_scale = 10000 if api == "forecast" else 1
        values = tuple(float(x * unit_scale) for x in (lo, hi, (lo + hi) / 2))
        if not all(math.isfinite(v) for v in values):
            raise ValueError("invalid-value-range")
    except (ValueError, TypeError, InvalidOperation, OverflowError):
        values = (None, None, None)
        reasons.append("invalid-value-range")
    return {"symbol": symbol, "report_period": report_period, "source": api,
            "report_type": report_type, "publication_date": published, "first_ann_date": first_ann,
            "value_lower": values[0], "value_upper": values[1], "value_midpoint": values[2],
            "value_unit": "CNY", "raw_unit": "10k-CNY" if api == "forecast" else "CNY",
            "raw": deepcopy(row), "row_index": row_index, "quantitative": quantitative,
            "candidate": quantitative and report_type != "4", "reasons": reasons}


def _prepare(income, forecast, express, allow_express):
    records, same_day = [], {}
    for api, rows in (("income", income), ("forecast", forecast), ("express", express)):
        for index, row in enumerate(rows):
            record = _normalize(api, row, index, allow_express)
            records.append(record)
            key = tuple(record[k] for k in ("symbol", "report_period", "source", "report_type", "publication_date"))
            same_day.setdefault(key, []).append(record)
    for batch in same_day.values():
        if len({(r["value_lower"], r["value_upper"]) for r in batch}) > 1:
            for record in batch:
                record["reasons"].append("version-value-conflict")
    return records


def _snapshot(records, symbol, before, exclusions):
    groups = {}
    for record in records:
        if record["symbol"] == symbol and record["source"] == "income" and record["report_type"] in {"1", "4"}:
            published = record["publication_date"]
            if published is None or published < before:
                groups.setdefault(record["report_period"], []).append(record)
    snapshot = {}
    for period, chain in groups.items():
        blocked = exclusions.get((symbol, period), [])
        if blocked:
            snapshot[period] = (None, "excluded-income:" + str(period) + ":" + ",".join(blocked))
            continue
        if any(r["publication_date"] is None for r in chain):
            snapshot[period] = (None, "unresolved-income-date:" + str(period))
            continue
        latest = max(r["publication_date"] for r in chain)
        batch = [r for r in chain if r["publication_date"] == latest]
        selected_type = "4" if any(r["report_type"] == "4" for r in batch) else "1"
        batch = [r for r in batch if r["report_type"] == selected_type]
        if any(r["reasons"] for r in batch):
            reason = "conflicting-income:" if any("version-value-conflict" in r["reasons"] for r in batch) else "invalid-income:"
            snapshot[period] = (None, reason + str(period))
        else:
            snapshot[period] = (batch[0]["value_midpoint"], None)
    return snapshot


def _cumulative(snapshot, index, errors):
    value, error = snapshot.get(_period(index), (None, "missing-income:" + _period(index)))
    if error:
        errors.append(error)
    return value


def _quarterly(snapshot, index, errors):
    current = _cumulative(snapshot, index, errors)
    previous = _cumulative(snapshot, index - 1, errors) if index % 4 else 0
    value = None if current is None or previous is None else current - previous
    if value is not None and not math.isfinite(value):
        errors.append("nonfinite-quarter-profit:" + _period(index))
        return None
    return value


def _change(snapshot, index, errors):
    current, previous = _quarterly(snapshot, index, errors), _quarterly(snapshot, index - 4, errors)
    value = None if current is None or previous is None else current - previous
    if value is not None and not math.isfinite(value):
        errors.append("nonfinite-seasonal-change:" + _period(index))
        return None
    return value


def _history(snapshot, prior_to=None):
    errors = [error or "invalid-income-period" for period, (_, error) in snapshot.items() if period is None]
    candidates = [_index(p) for p in snapshot if p and (prior_to is None or _index(p) < prior_to)]
    end = max(candidates) if candidates else None
    result = {"eligible": False, "errors": errors, "scale_end": _period(end) if end is not None else None,
              "changes": [], "scale": None}
    if end is None:
        errors.append("missing-scale-history")
        return result
    for quarter in range(end - 7, end + 1):
        result["changes"].append({"report_period": _period(quarter), "change": _change(snapshot, quarter, errors)})
    changes = [item["change"] for item in result["changes"]]
    if None not in changes:
        result["scale"] = statistics.stdev(changes)
        if not math.isfinite(result["scale"]):
            result["scale"] = None
            errors.append("nonfinite-scale")
        elif result["scale"] == 0:
            errors.append("zero-scale")
    result["errors"] = list(dict.fromkeys(errors))
    result["eligible"] = not errors and result["scale"] is not None
    return result


def _features(event, snapshot):
    errors, index = [], _index(event["report_period"])
    previous = _cumulative(snapshot, index - 1, errors) if index % 4 else 0
    event["quarter_profit"] = None if previous is None else event["value_midpoint"] - previous
    if event["quarter_profit"] is not None and not math.isfinite(event["quarter_profit"]):
        event["quarter_profit"] = None
        errors.append("nonfinite-current-quarter-profit")
    event["seasonal_baseline"] = _quarterly(snapshot, index - 4, errors)
    history = _history(snapshot, prior_to=index)
    event.update(scale_end_period=history["scale_end"], scale_changes=history["changes"], scale=history["scale"])
    errors.extend(history["errors"])
    if not errors and event["scale"] is not None:
        event["sue"] = (event["quarter_profit"] - event["seasonal_baseline"]) / event["scale"]
        if not math.isfinite(event["sue"]):
            event["sue"] = None
            errors.append("nonfinite-sue")
        elif event["sue"] <= 0:
            errors.append("nonpositive-sue")
    return errors


class FinancialHistoryIndex:
    """仅检验严格观察日前已披露的八季财务历史，不要求盈利信号或市场资格。

    每个证券只正规化一次，按最新可见披露日复用结果；未知日期记录仍保守阻断，
    不会因未纳入合法日期索引而消失。``status`` 返回独立副本，不含盈利预测分子。
    """

    def __init__(self, income, period_exclusions=None):
        self._rows, self._dates, self._cache = {}, {}, {}
        self._exclusions = {(symbol, _day(period).isoformat()): list(reasons)
                            for (symbol, period), reasons in (period_exclusions or {}).items()}
        for record in _prepare(income, (), (), False):
            self._rows.setdefault(record["symbol"], []).append(record)
        for symbol, records in self._rows.items():
            self._dates[symbol] = sorted({r["publication_date"] for r in records if r["publication_date"]})

    def status(self, symbol, before_date):
        """返回 ``eligible/errors/scale_end/changes/scale``；披露日必须 < before_date。"""
        before = _day(before_date).isoformat()
        dates = self._dates.get(symbol, [])
        position = bisect_left(dates, before)
        key = symbol, dates[position - 1] if position else None
        if key not in self._cache:
            snapshot = _snapshot(self._rows.get(symbol, []), symbol, before, self._exclusions)
            self._cache[key] = _history(snapshot)
        return deepcopy(self._cache[key])


def build_events(*, income=(), forecast=(), express=(), allow_express_parent_mapping=False,
                 period_exclusions=None):
    """每个证券/报告期仅一个首发事件，后续所有版本保留在 ``versions``。

    ``period_exclusions`` 用 ``(ts_code, end_date) -> [reason, ...]`` 传入原件审计
    发现的更早公告、已知回填等阻断；该期也不用于后续信号的财务历史。
    end_date 可为 YYYYMMDD 或 ISO 日期。
    快报归母语义默认未核实，须显式允许才能使用。``eligible`` 还要求 SUE 为正。
    已恢复的更早非定量预告留在审计链；它可能影响市场预期，但不提前定量首发日。
    历史 income 先取严格首发前最新披露日，同日调整报 type4 优先原报 type1；
    所选类型若冲突则阻断，不回退旧类型或旧日。首发 income 候选仍仅为 type1。
    scale 末端固定为首发前最新已披露季度，再取连续八季；坏末端和内部缺口均阻断。
    这些条件通过不代表供应商历史完整性、原件真实性或市场交易资格通过。
    """
    records = _prepare(income, forecast, express, allow_express_parent_mapping)
    exclusions = {(symbol, _day(period).isoformat()): list(reasons)
                  for (symbol, period), reasons in (period_exclusions or {}).items()}
    groups, by_symbol = {}, {}
    for record in records:
        groups.setdefault((record["symbol"], record["report_period"]), []).append(record)
        by_symbol.setdefault(record["symbol"], []).append(record)
    events = []
    for (symbol, period), chain in sorted(groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        chain.sort(key=lambda r: (r["publication_date"] or "9999", AUTHORITY[r["source"]],
                                  r["report_type"] or "", r["row_index"]))
        seen = set()
        for record in chain:
            values = record["value_lower"], record["value_upper"]
            record["status"] = ("repeated-information" if values in seen else
                                "first-information" if not seen else "revised-information")
            if None not in values:
                seen.add(values)
        candidates = [r for r in chain if r["candidate"] and r["publication_date"]]
        first = candidates[0] if candidates else None
        batch = [r for r in candidates if r["publication_date"] == first["publication_date"]] if first else []
        authoritative = [r for r in batch if r["source"] == first["source"]] if first else []
        reasons = list(exclusions.get((symbol, period), []))
        for record in chain:
            if record["candidate"] and record["publication_date"] is None:
                reasons.extend(record["reasons"])
        reasons.extend(first["reasons"] if first else ["missing-initial-disclosure"])
        recovered_dates = {r["publication_date"] for r in chain if r["publication_date"]}
        chain_start = min(recovered_dates) if recovered_dates else None
        if first and any(r["first_ann_date"] and r["first_ann_date"] not in recovered_dates
                         and r["first_ann_date"] < chain_start for r in chain):
            reasons.append("first-version-gap")
        if first and any(r["report_type"] == "4" and r["publication_date"]
                         and r["publication_date"] < first["publication_date"] for r in chain):
            reasons.append("earlier-adjusted-income-without-initial")
        event = {"symbol": symbol, "report_period": period, "metric": "parent_net_profit",
                 "basis": "cumulative", "value_unit": "CNY", "time_precision": "date",
                 "publication_date": first["publication_date"] if first else None,
                 "available_after": ((_day(first["publication_date"]) + timedelta(days=1)).isoformat()
                                     if first else None), "source": first["source"] if first else None,
                 "value_lower": None, "value_upper": None, "value_midpoint": None,
                 "versions": chain, "first_batch": batch, "audit_flags": [], "reasons": reasons,
                 "quarter_profit": None, "seasonal_baseline": None, "scale_end_period": None,
                 "scale_changes": [], "scale": None, "sue": None, "eligible": False}
        if first and any(r["source"] == "forecast" and not r["quantitative"]
                         and r["publication_date"] and r["publication_date"] < first["publication_date"]
                         for r in chain):
            event["audit_flags"].append("earlier-nonquantitative-forecast")
        if (len({r["source"] for r in batch}) > 1
                and len({(r["value_lower"], r["value_upper"]) for r in batch}) > 1):
            event["audit_flags"].append("same-day-source-difference")
        if first and not any("version-value-conflict" in r["reasons"] for r in authoritative):
            for key in ("value_lower", "value_upper", "value_midpoint"):
                event[key] = first[key]
        if not reasons and event["value_midpoint"] is not None:
            reasons.extend(_features(event, _snapshot(by_symbol[symbol], symbol,
                                                      first["publication_date"], exclusions)))
        event["reasons"] = list(dict.fromkeys(reasons))
        event["eligible"] = not event["reasons"] and event["sue"] is not None
        events.append(event)
    return sorted(events, key=lambda e: (e["publication_date"] or "9999", str(e["symbol"]), str(e["report_period"])))


def active_signals(events, calendar, observation_date, max_age=60):
    """返回观察日已可交易的正 SUE，首个严格晚于公告日的交易日龄为 1。

    日历必须完整覆盖首发至观察日且严格递增；函数校验顺序，覆盖由调用方保证。
    观察日可为非交易日，年龄取截至当日的交易时段数。返回副本并按分数/证券排序。
    """
    days, observation = [_day(day) for day in calendar], _day(observation_date)
    if not days or any(a >= b for a, b in zip(days, days[1:])):
        raise ValueError("calendar-must-be-strictly-increasing")
    if type(max_age) is not int or max_age < 1:
        raise ValueError("max-age-must-be-positive-integer")
    active, stop = [], bisect_right(days, observation)
    for event in events:
        if not event.get("eligible") or not event.get("publication_date") or not event.get("sue", 0) > 0:
            continue
        published = _day(event["publication_date"])
        start = bisect_right(days, published)
        age = stop - start
        if published < observation and 1 <= age <= max_age and start < len(days):
            active.append({**deepcopy(event), "first_tradable_date": days[start].isoformat(),
                           "age_sessions": age})
    return sorted(active, key=lambda e: (-e["sue"], e["symbol"], str(e.get("report_period", ""))))
