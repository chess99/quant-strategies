"""S5事前纯多头持仓映射，不下单、不推定卖出成功或可用现金。

调用方仅在已登记的20交易日观察点调用，供应已验收的当期score/资格/行业、
原生账户view.positions()实际股数及因果总收益日收益。观察日后的行情不得进入
风险估计；次日开盘的停牌、涨跌停、成交容量、卖出失败等由原生执行层处理。
这里的cash始终是目标比例，无法卖出的实际持仓仍留在账户中。
"""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np
import pandas as pd


SEATS = 50
BASE_WEIGHT = .02
BUFFER_RANK = 75
INDUSTRY_SEATS = 12
LOOKBACK = 63
MIN_COMMON = 60
ANNUALIZATION = 250
SHRINKAGE = .2
TARGET_VOL = .12
MAX_ALLOCATION = .99
LABEL_FIELDS = frozenset({"gross_return", "label_start", "label_end", "matured", "horizon"})


@dataclass(frozen=True)
class PortfolioTarget:
    observation_date: pd.Timestamp
    execution_date: pd.Timestamp
    weights: dict
    selection: pd.DataFrame
    risk: dict
    target_cash_weight: float
    audit: dict


def _day(value):
    if isinstance(value, (bool, int, float, np.number)):
        raise ValueError("portfolio dates require explicit date-only values")
    result = pd.Timestamp(value)
    if result.tzinfo is not None:
        result = result.tz_convert("Asia/Shanghai").tz_localize(None)
    if pd.isna(result) or result != result.normalize():
        raise ValueError("portfolio dates require valid date-only values")
    return result


def _calendar(values):
    result = pd.DatetimeIndex([_day(value) for value in values])
    if result.empty or result.has_duplicates or not result.is_monotonic_increasing:
        raise ValueError("portfolio calendar must be unique, increasing and nonempty")
    return result


def _symbol(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("portfolio symbol must be a nonempty string")
    return value.strip().upper()


def _true(value):
    return isinstance(value, (bool, np.bool_)) and bool(value)


def _positions(actual_positions):
    if not isinstance(actual_positions, Mapping):
        raise ValueError("actual positions require native symbol/share records")
    held = set()
    for raw, position in actual_positions.items():
        symbol = _symbol(raw)
        if not isinstance(position, Mapping) or "shares" not in position:
            raise ValueError("actual positions require shares, not previous target weights")
        shares = position["shares"]
        if isinstance(shares, (bool, np.bool_)) or not isinstance(shares, Integral) or shares < 0:
            raise ValueError("actual shares must be nonnegative integers")
        if shares:
            if symbol in held:
                raise ValueError("duplicate actual position identity")
            held.add(symbol)
    return held


def _snapshot(source, observed, required):
    frame = pd.DataFrame(source).copy()
    if LABEL_FIELDS.intersection(frame):
        raise ValueError("portfolio mapping cannot accept future label columns")
    if set(["symbol", "forecast_date", *required]).difference(frame):
        raise ValueError("portfolio snapshot lacks required observation fields")
    frame["forecast_date"] = frame.forecast_date.map(_day)
    frame = frame.loc[frame.forecast_date.eq(observed)].copy()
    frame["symbol"] = frame.symbol.map(_symbol)
    if frame.symbol.duplicated().any():
        raise ValueError("duplicate observation symbol in portfolio snapshot")
    return frame


def _industry(value):
    if pd.isna(value):
        return None
    text = str(value).strip()
    return None if text.upper() in {"", "UNKNOWN", "NONE", "NAN", "<NA>", "UNAVAILABLE"} else text


def select_names(scores, context, actual_positions, *, observation_date, use_buffer=True):
    """原始分数全序先排名；实际持仓缓冲优先，行业超限按同一全序解决。"""
    observed = _day(observation_date)
    if not isinstance(use_buffer, (bool, np.bool_)):
        raise ValueError("registered buffer switch must be boolean")
    scores = _snapshot(scores, observed, ["score", "feature_eligible", "prediction_status"])
    context = _snapshot(context, observed, ["industry", "buy_allowed", "is_st"]).set_index("symbol")
    held = _positions(actual_positions)
    scores["score"] = pd.to_numeric(scores.score, errors="coerce")
    scores["score"] = scores.score.where(np.isfinite(scores.score))
    scores = scores.sort_values(["score", "symbol"], ascending=[False, True], na_position="last")
    ranks = {symbol: number for number, symbol in enumerate(scores.loc[scores.score.notna(), "symbol"], 1)}
    records = []
    for row in scores.itertuples(index=False):
        known = context.loc[row.symbol] if row.symbol in context.index else None
        industry = _industry(known.industry) if known is not None else None
        reason = ("missing_score" if pd.isna(row.score) else
                  "unavailable_score" if not _true(row.feature_eligible) or row.prediction_status != "ok" else
                  "missing_context" if known is None else
                  "buy_not_allowed" if not _true(known.buy_allowed) else
                  "outside_cohort" if "cohort_eligible" in known and not _true(known.cohort_eligible) else
                  "known_st" if _true(known.is_st) else
                  "missing_industry" if industry is None else "ok")
        records.append(dict(symbol=row.symbol, score=row.score, rank=ranks.get(row.symbol, np.nan),
            industry=industry, actually_held=row.symbol in held, eligible=reason == "ok",
            eligibility_reason=reason, selected=False, selection_reason="not-selected"))
    present = set(scores.symbol)
    for symbol in sorted(held - present):
        records.append(dict(symbol=symbol, score=np.nan, rank=np.nan, industry=None,
            actually_held=True, eligible=False, eligibility_reason="missing_score", selected=False,
            selection_reason="not-selected"))
    columns = ["symbol", "score", "rank", "industry", "actually_held", "eligible", "eligibility_reason", "selected", "selection_reason"]
    result = pd.DataFrame(records, columns=columns).sort_values(
        ["rank", "symbol"], na_position="last").reset_index(drop=True)
    counts, selected = {}, set()

    def add(index, row, reason):
        if row.industry in counts and counts[row.industry] >= INDUSTRY_SEATS:
            return
        if len(selected) >= SEATS:
            return
        selected.add(row.symbol)
        counts[row.industry] = counts.get(row.industry, 0) + 1
        result.loc[index, ["selected", "selection_reason"]] = [True, reason]

    for index, row in result.iterrows():
        if use_buffer and row.eligible and row.actually_held and row["rank"] <= BUFFER_RANK:
            add(index, row, "buffer")
    for index, row in result.iterrows():
        if row.eligible and row.symbol not in selected:
            add(index, row, "new-fill")
    return result


def _risk_weights(names, base_weights):
    if base_weights is None:
        return {name: BASE_WEIGHT for name in names}
    if not isinstance(base_weights, Mapping):
        raise ValueError("risk base_weights must be an explicit symbol mapping")
    normalized = {}
    for raw, value in base_weights.items():
        name = _symbol(raw)
        if name in normalized:
            raise ValueError("duplicate risk base symbol")
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("risk base weight must be a finite nonnegative number")
        try:
            weight = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("risk base weight must be numeric") from None
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("risk base weight must be finite and nonnegative")
        normalized[name] = weight
    if set(normalized) != set(names) or math.fsum(normalized.values()) > 1.:
        raise ValueError("risk base symbols must match exactly and gross cannot exceed1")
    return normalized


def estimate_risk(returns, calendar, symbols, *, observation_date, base_weights=None):
    """同一63日收缩协方差；股票默认2%基座，登记ETF参考可显式传固定权重。"""
    dates, observed = _calendar(calendar), _day(observation_date)
    if observed not in dates:
        raise ValueError("observation is outside portfolio calendar")
    names = [_symbol(value) for value in symbols]
    if len(names) != len(set(names)) or len(names) > SEATS:
        raise ValueError("risk symbols must be unique within the50-seat book")
    base = _risk_weights(names, base_weights)
    position = dates.get_loc(observed)
    window = dates[max(0, position-LOOKBACK+1):position+1]
    risk = dict(status="empty-selection" if not names else "insufficient-history",
        lookback_sessions=LOOKBACK, min_common_days=MIN_COMMON, common_valid_days=0,
        window_start=window[0], window_end=observed, annualization=ANNUALIZATION,
        shrinkage=SHRINKAGE, base_weight=BASE_WEIGHT if base_weights is None else None,
        base_weights=base, selected_base_gross=math.fsum(base.values()),
        estimated_volatility=None, allocation_multiplier=0., missing_symbols=[])
    if not names:
        return risk
    frame = pd.DataFrame(returns).copy()
    if LABEL_FIELDS.intersection(frame):
        raise ValueError("risk inputs cannot be future label columns")
    frame.index = pd.DatetimeIndex([_day(value) for value in frame.index])
    frame.columns = [_symbol(value) for value in frame.columns]
    if frame.index.has_duplicates or frame.columns.duplicated().any():
        raise ValueError("duplicate daily risk date or symbol")
    risk["missing_symbols"] = sorted(set(names).difference(frame.columns))
    frame = frame.reindex(index=window, columns=names).apply(pd.to_numeric, errors="coerce")
    frame = frame.where(np.isfinite(frame)).dropna(how="any")
    risk["common_valid_days"] = len(frame)
    if len(window) < LOOKBACK or len(frame) < MIN_COMMON:
        return risk
    covariance = np.atleast_2d(np.cov(frame.to_numpy(float), rowvar=False, ddof=1))
    covariance = (1-SHRINKAGE)*covariance + SHRINKAGE*np.diag(np.diag(covariance))
    weights = np.asarray([base[name] for name in names], dtype=float)
    variance = float(ANNUALIZATION * weights @ covariance @ weights)
    if not np.isfinite(variance) or variance < -1e-12:
        risk["status"] = "invalid-covariance"
        return risk
    volatility = float(np.sqrt(max(variance, 0.)))
    risk.update(status="constant-vol" if volatility == 0 else "ok", estimated_volatility=volatility,
        allocation_multiplier=MAX_ALLOCATION if volatility == 0 else min(MAX_ALLOCATION, TARGET_VOL/volatility))
    return risk


def build_target(scores, context, actual_positions, returns, calendar, *, observation_date,
                 use_buffer=True, use_risk_overlay=True):
    """返回意向权重；不读取NAV、可用现金或次日开盘状态，不创建执行订单。

    仅登记的no-buffer/no-risk可关闭对应层：前者取消实际持仓优先，后者保留
    波动率/缺历史诊断但固定最多.99倍配置，不因风险历史不足改为现金。
    """
    dates, observed = _calendar(calendar), _day(observation_date)
    if not isinstance(use_risk_overlay, (bool, np.bool_)):
        raise ValueError("registered risk switch must be boolean")
    if observed not in dates or dates.get_loc(observed) + 1 >= len(dates):
        raise ValueError("known next execution session is required")
    selection = select_names(scores, context, actual_positions, observation_date=observed, use_buffer=use_buffer)
    names = selection.loc[selection.selected, "symbol"].tolist()
    risk = estimate_risk(returns, dates, names, observation_date=observed)
    if not use_risk_overlay:
        # 登记no-risk仅关闭缩放/历史不足现金门，仍保留原始估计与不足原因供对照。
        risk["allocation_multiplier"] = MAX_ALLOCATION if names else 0.
    allocation = risk["allocation_multiplier"]
    weights = {symbol: BASE_WEIGHT*allocation for symbol in names}
    for symbol in sorted(_positions(actual_positions)):
        weights.setdefault(symbol, 0.)
    return PortfolioTarget(observed, dates[dates.get_loc(observed)+1], weights, selection, risk,
        1-float(sum(weights.values())), dict(cash_is_target_only=True, order_execution_performed=False,
            maximum_names=SEATS, industry_name_cap=INDUSTRY_SEATS, buffer_rank=BUFFER_RANK,
            actual_positions_used=True, raw_score_rank_before_buy_gates=True,
            use_buffer=bool(use_buffer), use_risk_overlay=bool(use_risk_overlay),
            unnormalized_base_weights=True, unknown_st_requires_explicit_buy_qualification=True,
            caller_responsibility="Accepted observation-date scores/qualification/industry and causal total-return daily returns; next-open gates and stranded holdings belong to native account."))


def fixed_weight_target(base_weights, actual_positions, returns, calendar, *, observation_date):
    """登记ETF70/30参考的固定基座，共用相同风险层，不套用股票50席/2%映射。

    调用方负责ETF身份及因果收益验收。本函数只构目标，原账户中不属于固定
    基座的实际旧仓给零目标；不足共同历史仍目标现金，不推定旧仓已卖出。
    """
    if not isinstance(base_weights, Mapping):
        raise ValueError("fixed reference requires explicit base_weights mapping")
    names = [_symbol(name) for name in base_weights]
    if len(names) != len(set(names)):
        raise ValueError("duplicate fixed reference symbol")
    base = _risk_weights(names, base_weights)
    held = _positions(actual_positions)
    dates, observed = _calendar(calendar), _day(observation_date)
    if observed not in dates or dates.get_loc(observed)+1 >= len(dates):
        raise ValueError("known next execution session is required")
    risk = estimate_risk(returns, dates, names, observation_date=observed, base_weights=base)
    allocation = risk["allocation_multiplier"]
    weights = {name: base[name]*allocation for name in names}
    for name in sorted(held):
        weights.setdefault(name, 0.)
    ordered = sorted(base, key=lambda name: (-base[name], name))
    rows = [dict(symbol=name, score=base[name], rank=number, base_weight=base[name],
        actually_held=name in held, eligible=True, selected=base[name] > 0,
        selection_reason="registered-fixed-base") for number, name in enumerate(ordered, 1)]
    rows.extend(dict(symbol=name, score=np.nan, rank=np.nan, base_weight=0.,
        actually_held=True, eligible=False, selected=False, selection_reason="outside-fixed-base")
        for name in sorted(held.difference(base)))
    selection = pd.DataFrame(rows, columns=["symbol", "score", "rank", "base_weight",
        "actually_held", "eligible", "selected", "selection_reason"])
    return PortfolioTarget(observed, dates[dates.get_loc(observed)+1], weights, selection, risk,
        1-math.fsum(weights.values()), dict(cash_is_target_only=True, order_execution_performed=False,
            actual_positions_used=True, fixed_base_weights=base, use_risk_overlay=True,
            caller_responsibility="Caller-verified registered ETF reference identity and causal total-return daily returns; native account executes and retains stranded holdings."))
