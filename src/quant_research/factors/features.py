"""观察日收盘批次的单证券因子计算，不读取预测标签或账户收益。

输入字段必须已经按数据合同构建。total_return_close是有据总收益指数点位，
amount单位为元，turnover为成交股数/当时流通股数的比例。财务输入是逐观察日
的点时快照，每个字段有独立__status和__available_at，不以前向填充或整行时间
摘要替代构成TTM和估值的全部输入时点。
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, is_dataclass

import numpy as np
import pandas as pd


TIMEZONE = "Asia/Shanghai"
NAT = np.iinfo(np.int64).min
BAR_FIELDS = frozenset({"total_return_close", "amount", "turnover", "raw_close", "raw_open",
                       "raw_high", "raw_low", "volume", "total_market_cap",
                       "circulating_market_cap", "circulating_shares", "total_shares"})
FINANCIAL_FIELDS = frozenset({"parent_profit_ttm", "net_income_ttm", "revenue_ttm",
                             "operating_profit_ttm", "gross_profit_ttm", "cogs_ttm",
                             "total_market_cap", "total_assets", "book_equity",
                             "operating_cash_flow_ttm", "total_liabilities"})


@dataclass(frozen=True)
class FactorPanel:
    symbol: str
    values: pd.DataFrame
    available_at: pd.DataFrame
    status: pd.DataFrame
    decision_at: pd.Series

    def to_long_frame(self):
        """完整保留缺失/阻断单元格，便于逐证券分区，不默认dropna。"""
        count = len(self.values.columns)
        result = pd.DataFrame({
            "forecast_date": self.values.index.repeat(count),
            "factor_id": np.tile(self.values.columns, len(self.values)),
            "value": self.values.to_numpy().ravel(),
            "available_at": self.available_at.to_numpy().ravel(),
            "status": self.status.to_numpy().ravel(),
        })
        result.insert(0, "symbol", self.symbol)
        result["decision_at"] = result.forecast_date.map(self.decision_at)
        return result


def _dates(values, name):
    result = pd.DatetimeIndex(pd.to_datetime(list(values)))
    if result.tz is not None:
        result = result.tz_convert(TIMEZONE).tz_localize(None)
    if (result.hasnans or result.has_duplicates or not result.is_monotonic_increasing
            or not result.equals(result.normalize())):
        raise ValueError(f"{name} must contain unique increasing date-only values")
    return result


def _timestamps(values, index):
    if any(isinstance(value, (bool, int, float, np.number)) and not pd.isna(value)
           for value in values):
        raise ValueError("availability requires explicit timestamps, not numeric date/epoch guesses")
    try:
        timestamps = pd.DatetimeIndex(pd.to_datetime(values))
        timestamps = (timestamps.tz_localize(TIMEZONE) if timestamps.tz is None
                      else timestamps.tz_convert(TIMEZONE))
    except (TypeError, ValueError) as error:
        raise ValueError("invalid or mixed availability timestamps") from error
    return pd.Series(timestamps, index=index)


def _rolling_available(series, window, shift=0):
    """精确保留时间戳与未知可见日；不经float舍入纳秒边界。"""
    raw = pd.DatetimeIndex(series).as_unit("ns").asi8
    out = np.full(len(raw), NAT, dtype=np.int64)
    queue, missing = deque(), 0
    for index, value in enumerate(raw):
        if value == NAT:
            missing += 1
        else:
            while queue and raw[queue[-1]] <= value:
                queue.pop()
            queue.append(index)
        if index >= window and raw[index - window] == NAT:
            missing -= 1
        while queue and queue[0] <= index - window:
            queue.popleft()
        if index >= window - 1 and not missing:
            out[index] = raw[queue[0]]
    result = pd.Series(pd.to_datetime(out, utc=True).tz_convert(TIMEZONE), index=series.index)
    return result.shift(shift) if shift else result


def _number(frame, field, allowed, *, positive=False, nonnegative=False):
    if field not in allowed:
        raise ValueError(f"field is outside the feature input contract: {field}")
    values = pd.to_numeric(frame.get(field, pd.Series(np.nan, index=frame.index)), errors="coerce")
    values = values.where(np.isfinite(values))
    if positive:
        values = values.where(values.gt(0))
    if nonnegative:
        values = values.where(values.ge(0))
    return values


def compute_symbol_factors(bars, calendar, definitions, *, observations=None, financial=None):
    """按交易日窗口输出values/available_at/status；所有计算只向后看。

    forecast_date为观察交易日，decision_at为其后下一自然日00:00（上海时区）。
    该时间只定义日线信息批次，交易需在更晚的可交易时点进行。calendar缺行保留
    缺失，不把窗口缩成若干条可用行情。financial必须有独立observation_date，
    不从另一日期或未来公开记录填快照。
    """
    dates = _dates(calendar, "calendar")
    selected = dates if observations is None else _dates(observations, "observations")
    if dates.empty or not selected.isin(dates).all():
        raise ValueError("observations must belong to a nonempty calendar")
    frame = pd.DataFrame(bars).copy()
    if {"symbol", "trade_date", "available_at"}.difference(frame):
        raise ValueError("bars require symbol/trade_date/available_at")
    symbols = frame.symbol.astype(str).str.upper().unique()
    if len(symbols) != 1:
        raise ValueError("compute_symbol_factors requires exactly one symbol")
    symbol = symbols[0]
    frame["trade_date"] = pd.to_datetime(frame.trade_date).dt.normalize()
    if frame.trade_date.duplicated().any():
        raise ValueError("duplicate symbol/date bars")
    if not frame.trade_date.isin(dates).all():
        raise ValueError("bars contain dates outside calendar")
    frame = frame.set_index("trade_date").sort_index().reindex(dates)
    bar_available = _timestamps(frame.available_at, dates)
    close_times = pd.Series(dates.tz_localize(TIMEZONE) + pd.Timedelta(hours=15), index=dates)
    if (bar_available.notna() & bar_available.lt(close_times)).any():
        raise ValueError("daily close/amount information cannot be available before observation close")
    snapshots = pd.DataFrame(index=dates)
    if financial is not None:
        snapshots = pd.DataFrame(financial).copy()
        if {"symbol", "observation_date"}.difference(snapshots):
            raise ValueError("financial snapshots require symbol/observation_date")
        if not snapshots.symbol.astype(str).str.upper().eq(symbol).all():
            raise ValueError("financial snapshots contain another symbol")
        snapshots["observation_date"] = pd.to_datetime(snapshots.observation_date).dt.normalize()
        if snapshots.observation_date.duplicated().any():
            raise ValueError("duplicate financial observation snapshots")
        snapshots = snapshots.set_index("observation_date").sort_index().reindex(dates)
    decision = pd.Series(dates.tz_localize(TIMEZONE) + pd.Timedelta(days=1), index=dates,
                         name="decision_at")
    output, availability, statuses, available_cache, financial_cache = {}, {}, {}, {}, {}

    def history_available(window, skip=0):
        key = (window, skip)
        if key not in available_cache:
            available_cache[key] = _rolling_available(bar_available, window, skip)
        return available_cache[key]

    def financial_input(field):
        if field not in financial_cache:
            values = _number(snapshots, field, FINANCIAL_FIELDS)
            status_key, available_key = field + "__status", field + "__available_at"
            if status_key not in snapshots or available_key not in snapshots:
                financial_cache[field] = (values * np.nan,
                    _timestamps([pd.NaT] * len(dates), dates),
                    pd.Series("missing_financial_metadata", index=dates))
            else:
                field_status = snapshots[status_key].fillna("missing_input").astype(str)
                field_available = _timestamps(snapshots[available_key], dates)
                if field == "total_market_cap":
                    early = field_available.notna() & field_available.lt(close_times)
                    field_status = field_status.mask(early, "invalid_cap_timestamp")
                financial_cache[field] = (values.where(field_status.eq("ok")),
                                           field_available, field_status)
        return financial_cache[field]

    for raw_definition in definitions:
        definition = (raw_definition.as_dict() if hasattr(raw_definition, "as_dict") else
                      asdict(raw_definition) if is_dataclass(raw_definition) else dict(raw_definition))
        name = definition["id"]
        if name in output:
            raise ValueError("duplicate factor id; evaluate versions separately")
        if definition.get("status") in {"data-blocked", "data_blocked"}:
            output[name] = pd.Series(np.nan, index=dates)
            availability[name] = _timestamps([pd.NaT] * len(dates), dates)
            statuses[name] = pd.Series("data_blocked", index=dates)
            continue
        implementation = definition["implementation"]
        operator = implementation["operator"] if isinstance(implementation, dict) else implementation
        parameters = dict(definition.get("parameters", {}))
        window, skip, required = parameters.get("window", 1), parameters.get("skip", 0), 1
        input_status = None
        if (not isinstance(window, int) or isinstance(window, bool) or window < 1
                or not isinstance(skip, int) or isinstance(skip, bool) or not 0 <= skip < window):
            raise ValueError("invalid historical window or skip")
        if operator in {"rolling_mean", "rolling_cv"}:
            values = _number(frame, parameters["field"], BAR_FIELDS, nonnegative=True)
            mean = values.rolling(window, min_periods=window).mean()
            computed = (mean if operator == "rolling_mean" else
                        values.rolling(window, min_periods=window).std(ddof=1) / mean.where(mean.gt(0)))
            available, required = history_available(window), window
        elif operator in {"volatility", "cumulative_return", "amihud"}:
            field = parameters.get("return_field", parameters.get("field", "total_return_close"))
            prices = _number(frame, field, BAR_FIELDS, positive=True)
            returns = prices.pct_change(fill_method=None)
            if operator == "volatility":
                annualization = float(parameters.get("annualization", 250))
                if not np.isfinite(annualization) or annualization <= 0:
                    raise ValueError("invalid volatility annualization")
                computed = returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(annualization)
                available, required = history_available(window + 1), window + 1
            elif operator == "cumulative_return":
                # 总回看window，跳过末skip，绝不是先看window天再额外后移skip。
                computed = prices.shift(skip) / prices.shift(window) - 1
                span = window - skip + 1
                complete = prices.rolling(span, min_periods=span).count().shift(skip).eq(span)
                computed = computed.where(complete)
                available, required = history_available(span, skip), window + 1
            else:
                amount = _number(frame, parameters.get("amount_field", "amount"), BAR_FIELDS, positive=True)
                computed = (returns.abs() / amount).rolling(window, min_periods=window).mean()
                available, required = history_available(window + 1), window + 1
        elif operator == "ratio":
            numerator, first_available, first_status = financial_input(parameters["numerator"])
            denominator, second_available, second_status = financial_input(parameters["denominator"])
            computed = numerator / denominator.where(denominator.gt(0))
            left = pd.DatetimeIndex(first_available).as_unit("ns").asi8
            right = pd.DatetimeIndex(second_available).as_unit("ns").asi8
            latest = np.where((left != NAT) & (right != NAT), np.maximum(left, right), NAT)
            available = pd.Series(pd.to_datetime(latest, utc=True).tz_convert(TIMEZONE), index=dates)
            input_status = pd.Series("ok", index=dates)
            missing_states = {"missing_input", "missing_income_history", "missing_component",
                              "missing_field", "missing_market_cap"}
            for field_status in (first_status, second_status):
                mapped = ("financial_" + field_status).mask(field_status.isin(missing_states), "missing_input")
                mapped = mapped.mask(field_status.eq("not_available"), "not_available")
                mapped = mapped.mask(field_status.eq("missing_financial_metadata"), "missing_financial_metadata")
                changed = input_status.eq("ok") & field_status.ne("ok")
                input_status.loc[changed] = mapped.loc[changed]
        else:
            raise ValueError(f"unsupported feature operator: {operator}")
        computed = computed.where(np.isfinite(computed))
        status = pd.Series("ok", index=dates)
        status.loc[computed.isna()] = "missing_input"
        status.loc[computed.notna() & (available.isna() | available.gt(decision))] = "not_available"
        if input_status is not None:
            status.loc[input_status.ne("ok")] = input_status.loc[input_status.ne("ok")]
        if required > 1:
            status.iloc[:required - 1] = "insufficient_history"
        output[name] = computed.where(status.eq("ok"))
        availability[name], statuses[name] = available, status
    values = pd.DataFrame(output, index=dates).reindex(selected)
    available = pd.DataFrame(availability, index=dates).reindex(selected)
    status = pd.DataFrame(statuses, index=dates).reindex(selected)
    for item in (values, available, status):
        item.index.name = "forecast_date"
    decision = decision.reindex(selected).rename_axis("forecast_date")
    return FactorPanel(symbol, values, available, status, decision)
