"""固定H2信号与时序；总收益只用于信号，成交保留原始价格与份额。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = json.loads((HERE / "h2-protocol.json").read_text(encoding="utf-8"))
_spec = importlib.util.spec_from_file_location(
    "personal_active_frozen_epo", ROOT / "strategies/joinquant/multi-asset-etf-momentum-epo/baseline.py"
)
FROZEN_EPO = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FROZEN_EPO)
POOL = tuple(PROTOCOL["pool"])
CORE = {"SH510300": .4, "SH511010": .4, "SH518880": .2}


def normalize_actions(actions):
    if actions is None or actions.empty:
        return pd.DataFrame(columns=["symbol", "ex_date", "cash_per_share", "share_multiplier",
                                     "source_ref"])
    frame = actions.copy()
    if "ex_date" not in frame and "action_date" in frame:
        frame = frame.rename(columns={"action_date": "ex_date"})
    required = {"symbol", "ex_date", "cash_per_share", "share_multiplier", "source_ref"}
    if required - set(frame):
        raise ValueError("corporate actions missing fields: " + str(sorted(required - set(frame))))
    frame["ex_date"] = pd.to_datetime(frame["ex_date"], errors="coerce").dt.normalize()
    frame["cash_per_share"] = pd.to_numeric(frame["cash_per_share"], errors="coerce")
    frame["share_multiplier"] = pd.to_numeric(frame["share_multiplier"], errors="coerce")
    if frame["ex_date"].isna().any() or frame["symbol"].isna().any():
        raise ValueError("corporate action date/symbol is missing")
    if (not np.isfinite(frame["cash_per_share"]).all()
            or frame["cash_per_share"].lt(0).any()
            or not np.isfinite(frame["share_multiplier"]).all()
            or frame["share_multiplier"].le(0).any()):
        raise ValueError("corporate action value is invalid")
    if frame["source_ref"].isna().any() or frame["source_ref"].astype(str).str.strip().eq("").any():
        raise ValueError("corporate action source is missing")
    if frame.duplicated(["symbol", "ex_date"]).any():
        raise ValueError("actions require one verified combined event per symbol/ex-date")
    return frame.sort_values(["symbol", "ex_date"]).reset_index(drop=True)


def _interval_action(actions, previous, current):
    units, cash = 1., 0.
    for event in actions.loc[actions["ex_date"].gt(previous)
                             & actions["ex_date"].le(current)].itertuples(index=False):
        cash += units * event.cash_per_share
        units *= event.share_multiplier
    return units, cash


def total_return_index(bars, actions):
    """拆份停牌日也计入区间权利，不猜拆份，不用未来分红回调过去。"""
    events = normalize_actions(actions)
    frame = bars.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.normalize()
    if frame.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("duplicate raw bar")
    if not np.isfinite(frame["close"]).all() or frame["close"].le(0).any():
        raise ValueError("invalid raw close")
    outputs = []
    for symbol, group in frame.groupby("symbol", sort=True):
        group = group.sort_values("trade_date")
        local_events = events.loc[events["symbol"].eq(symbol)]
        values, previous_date, previous_close, level = [], None, None, 100.
        for row in group.itertuples(index=False):
            if previous_date is not None:
                multiplier, cash = _interval_action(local_events, previous_date, row.trade_date)
                level *= (float(row.close) * multiplier + cash) / previous_close
            values.append(level)
            previous_date, previous_close = row.trade_date, float(row.close)
        outputs.append(pd.Series(values, index=group["trade_date"], name=symbol))
    return pd.concat(outputs, axis=1).sort_index() if outputs else pd.DataFrame()


def target_weights(close, observation_date, method, *, pool=POOL, momentum_days=34, top_k=3):
    observation = pd.Timestamp(observation_date).normalize()
    history = close.loc[close.index <= observation]
    diagnostics = {"observation_date": str(observation.date()), "method": method,
                   "selected": [], "fallback_used": False}
    if history.empty or observation not in history.index:
        return {}, {**diagnostics, "reason": "missing-observation"}
    candidates = tuple(CORE) if method == "core_40_40_20" else tuple(pool)
    eligible = [symbol for symbol in candidates if symbol in history
                and pd.notna(history.loc[observation, symbol])
                and len(history[symbol].dropna()) >= 64]
    if method == "core_40_40_20":
        if set(eligible) != set(CORE):
            return {}, {**diagnostics, "reason": "core-incomplete"}
        raw = dict(CORE)
    elif method == "equal_pool":
        raw = {symbol: 1. / len(eligible) for symbol in eligible} if eligible else {}
    elif method in {"trend_equal", "trend_epo"}:
        scores = {symbol: FROZEN_EPO.momentum_score(history[symbol], momentum_days)
                  for symbol in eligible}
        ranked = sorted(((symbol, score) for symbol, score in scores.items()
                         if np.isfinite(score) and score > 0), key=lambda item: (-item[1], item[0]))
        selected = [symbol for symbol, _ in ranked[:top_k]]
        diagnostics.update(selected=selected, scores={k: float(v) for k, v in scores.items()})
        raw = {symbol: 1. / len(selected) for symbol in selected} if selected else {}
        if selected and method == "trend_epo":
            returns = history[selected].tail(1200).ffill().pct_change(fill_method=None).dropna()
            if len(returns) < 60:
                return {}, {**diagnostics, "reason": "epo-common-history"}
            try:
                raw = FROZEN_EPO.epo_weights(returns, w=.2).to_dict()
            except ValueError as error:
                if str(error) != "EPO produced no positive weights":
                    raise
                diagnostics["fallback_used"] = True
    else:
        raise ValueError("unknown H2 method: " + method)
    if not raw:
        return {}, diagnostics
    symbols = list(raw)
    returns = history[symbols].tail(64).pct_change(fill_method=None).dropna()
    if len(returns) < 60:
        return {}, {**diagnostics, "reason": "risk-common-history"}
    vector = np.array([raw[symbol] for symbol in symbols], dtype=float)
    covariance = returns.cov().to_numpy(dtype=float)
    if not np.isfinite(covariance).all():
        raise ValueError("nonfinite lagged risk covariance")
    volatility = float(np.sqrt(max(0., vector @ covariance @ vector * 250.)))
    scale = min(1., .10 / volatility) if volatility > 0 else 1.
    weights = {symbol: float(raw[symbol] * scale * .995) for symbol in symbols}
    diagnostics.update(risk_forecast=volatility, risk_scale=scale, weights=weights)
    return weights, diagnostics


def build_schedule(close, calendar, method, *, pool=POOL, start="2014-01-02", end="2026-11-12",
                   delay_sessions=0, momentum_days=34, top_k=3):
    dates = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize().sort_values().unique()
    if delay_sessions < 0:
        raise ValueError("execution delay must not be negative")
    first = pd.Series(dates, index=dates.to_period("M")).groupby(level=0).first()
    rows = []
    for scheduled in first:
        if not pd.Timestamp(start) <= scheduled <= pd.Timestamp(end):
            continue
        position = dates.get_loc(scheduled)
        if position == 0 or position + delay_sessions >= len(dates):
            continue
        execution = dates[position + delay_sessions]
        if execution > pd.Timestamp(end):
            continue
        observation = dates[position - 1]
        weights, diagnostics = target_weights(close, observation, method, pool=pool,
                                               momentum_days=momentum_days, top_k=top_k)
        rows.append({"execution_date": execution, "scheduled_date": scheduled,
                     "observation_date": observation, "weights": weights,
                     "diagnostics": diagnostics})
    return rows


def conservative_execution_bars(bars, actions):
    """保守开盘拒单代理，绝不标为精确历史涨跌停规则。"""
    frame = bars.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.normalize()
    frame = frame.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    events = normalize_actions(actions)
    frame["buy_blocked"], frame["sell_blocked"] = True, True
    for symbol, group in frame.groupby("symbol", sort=False):
        local_events = events.loc[events["symbol"].eq(symbol)]
        previous_date, previous_close = None, None
        for index, row in group.iterrows():
            if previous_date is not None:
                multiplier, cash = _interval_action(local_events, previous_date, row["trade_date"])
                reference = (previous_close - cash) / multiplier
                tradable = (np.isfinite(row["open"]) and row["open"] > 0 and reference > 0)
                if tradable:
                    ratio = float(row["open"]) / reference
                    frame.loc[index, "buy_blocked"] = ratio >= 1.095
                    frame.loc[index, "sell_blocked"] = ratio <= .905
            previous_date, previous_close = row["trade_date"], float(row["close"])
    return frame
