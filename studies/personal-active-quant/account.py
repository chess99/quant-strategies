"""本研究专用的原始价 ETF 日频账户；不推断公司行动，不模拟开盘排队。

bars 的 volume 单位为原始份额；buy_blocked/sell_blocked 必须显式为假才允许交易。
actions 的 cash_per_share 统一为除息前每份权益，share_multiplier 为新份额/旧份额。
除息前持仓取得应收款，支付日（非交易日顺延）开盘前转现金；不自动再投资。
目标份额在首个行情完整的执行日冻结，最多重试 retry_days 个后续交易日。
"""

import math

import numpy as np
import pandas as pd

from quant_research.backtest import performance_metrics


def _valid(value):
    return pd.notna(value) and np.isfinite(value) and value > 0


def _prepare_actions(actions):
    columns = ["symbol", "ex_date", "pay_date", "cash_per_share", "share_multiplier",
               "source_ref"]
    if actions is None or len(actions) == 0:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(actions).copy()
    if set(columns).difference(frame):
        raise ValueError("actions must include ex_date/pay_date/cash/share_multiplier/source_ref")
    frame["symbol"] = frame.symbol.str.upper()
    for field in ("ex_date", "pay_date"):
        frame[field] = pd.to_datetime(frame[field]).dt.normalize()
    for field in ("cash_per_share", "share_multiplier"):
        frame[field] = pd.to_numeric(frame[field], errors="raise")
    if (frame.ex_date.isna().any() or frame.source_ref.isna().any()
            or frame.source_ref.astype(str).str.strip().eq("").any()
            or not np.isfinite(frame[["cash_per_share", "share_multiplier"]]).all().all()
            or frame.cash_per_share.lt(0).any() or frame.share_multiplier.le(0).any()):
        raise ValueError("invalid or undocumented corporate action")
    cash = frame.cash_per_share.gt(0)
    if (frame.loc[cash, "pay_date"].isna().any()
            or frame.loc[cash, "pay_date"].lt(frame.loc[cash, "ex_date"]).any()):
        raise ValueError("cash distributions require pay_date >= ex_date")
    if frame.duplicated(columns[:-1]).any():
        raise ValueError("duplicate corporate action")
    # 同一日期的拆并份必须先在适配器合并，避免不明确的现金权益单位。
    if frame.duplicated(["symbol", "ex_date"]).any():
        raise ValueError("combine same-symbol/date actions using pre-action share units")
    return frame.sort_values(["ex_date", "symbol"]).reset_index(drop=True)


def run_account(bars, calendar, target_schedule, actions=None, initial_cash=1_000_000.,
                commission=.0003, min_commission=5., slippage=.001, max_adv=.005,
                retry_days=2, cash_rate=0.):
    """返回 equity/orders/trades/cash/holdings/actions/receivables/plans/metrics。

    target_schedule 是含 execution_date、observation_date、weights(dict) 的行表。
    观察日必须严格早于执行日；新计划显式终止尚未结束的旧计划。账户无杠杆，
    权重合计不超过 .995。所有 ETF 保守按 T+1；卖出未完成则该日不新增买入。
    成交额度来自前20交易日成交份额中位数，已核验拆并份转换到当前份额单位。
    缺20日量、方向状态或开盘价均拒单。滑点为开盘代理，不声称真实排队成交。
    """
    if (not all(np.isfinite(v) for v in (initial_cash, commission, min_commission,
                                       slippage, max_adv, cash_rate, retry_days))
            or not _valid(initial_cash) or not 0 < max_adv <= 1 or not 0 <= slippage < 1
            or commission < 0 or min_commission < 0 or cash_rate <= -1
            or retry_days < 0 or int(retry_days) != retry_days):
        raise ValueError("invalid account parameters")
    dates = pd.DatetimeIndex(pd.to_datetime(list(calendar))).normalize()
    if dates.empty or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("calendar must be nonempty, unique and increasing")
    frame = pd.DataFrame(bars).copy()
    if {"symbol", "trade_date", "open", "close", "volume"}.difference(frame):
        raise ValueError("raw bars must include symbol/trade_date/open/close/volume")
    frame["symbol"] = frame.symbol.str.upper()
    frame["trade_date"] = pd.to_datetime(frame.trade_date).dt.normalize()
    if frame.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("duplicate raw bars")
    events = _prepare_actions(actions)
    schedule_rows = (target_schedule.to_dict("records") if isinstance(target_schedule, pd.DataFrame)
                     else list(target_schedule))
    scheduled = {}
    for row in schedule_rows:
        execution = pd.Timestamp(row["execution_date"]).normalize()
        observation = pd.Timestamp(row["observation_date"]).normalize()
        weights = {symbol.upper(): float(weight) for symbol, weight in row["weights"].items()}
        if (pd.isna(observation) or observation >= execution or execution not in dates
                or execution in scheduled or any(not np.isfinite(w) or w < 0 for w in weights.values())
                or sum(weights.values()) > .995 + 1e-12):
            raise ValueError("noncausal, duplicate or invalid target schedule")
        scheduled[execution] = {"observation_date": observation, "weights": weights}
    # 未来行不会进入历史流动性预算；拆份仅用于把已知历史成交量换到当日单位。
    liquidity = {}
    for symbol, group in frame.groupby("symbol"):
        # 使用此前20条实际可得行情；停牌缺行不伪造为成交量，也不造成恢复后20日锁仓。
        volumes = group.sort_values("trade_date").set_index("trade_date").volume
        factors = pd.Series(1., index=volumes.index)
        for event in events[events.symbol.eq(symbol)].itertuples():
            factors.loc[factors.index >= event.ex_date] *= event.share_multiplier
        valid_volumes = pd.to_numeric(volumes, errors="coerce").where(
            lambda value: np.isfinite(value) & (value >= 0))
        liquidity[symbol] = ((valid_volumes / factors).rolling(20, min_periods=20).median()
                             .shift(1) * factors)
    bar_map = {(row.trade_date, row.symbol): row._asdict() for row in frame.itertuples(index=False)}
    cash = float(initial_cash)
    positions, receivables, applied = {}, [], set()
    logs = {name: [] for name in ("equity", "orders", "trades", "cash", "holdings",
                                 "actions", "plans")}
    logs["cash"].append(dict(trade_date=pd.NaT, event="initial_cash", symbol=None,
                             amount=cash, cash_after=cash))
    plan, previous_date, previous_total = None, None, cash

    def cash_move(date, event, symbol, amount):
        nonlocal cash
        cash += amount
        logs["cash"].append(dict(trade_date=date, event=event, symbol=symbol,
                                 amount=amount, cash_after=cash))

    def bar(date, symbol):
        return bar_map.get((date, symbol), {})

    def value(date, field):
        held = sum(position["shares"] * (bar(date, symbol).get(field)
                   if _valid(bar(date, symbol).get(field, np.nan)) else position["last_price"])
                   for symbol, position in positions.items())
        unpaid = sum(item["amount"] for item in receivables if pd.isna(item["paid_date"]))
        return cash + held + unpaid, held, unpaid

    def order(date, symbol, side, wanted, used):
        quote = bar(date, symbol)
        raw = quote.get("open", np.nan)
        reason, filled, price, fee = "filled", 0, np.nan, 0.
        adv = liquidity.get(symbol, pd.Series(dtype=float)).get(date, np.nan)
        blocked = quote.get("buy_blocked" if side == "buy" else "sell_blocked", None)
        if not _valid(raw):
            reason = "missing_price"
        elif pd.isna(blocked) or blocked is None:
            reason = "missing_state"
        elif pd.isna(quote.get("paused", False)):
            reason = "missing_state"
        elif bool(blocked) or bool(quote.get("paused", False)):
            reason = "buy_blocked" if side == "buy" else "sell_blocked"
        elif not _valid(adv):
            reason = "missing_lag_volume"
        else:
            price = float(raw) * (1 + slippage if side == "buy" else 1 - slippage)
            capacity = max(0, int(adv * max_adv) - used.get(symbol, 0))
            filled = min(wanted, capacity)
            if side == "sell":
                filled = min(filled, positions[symbol]["available"])
                if filled < positions[symbol]["shares"]:
                    filled = filled // 100 * 100
            else:
                filled = filled // 100 * 100
                while filled > 0 and filled * price + max(min_commission, filled * price * commission) > cash + 1e-9:
                    filled -= 100
            if filled:
                fee = max(min_commission, filled * price * commission)
                gross = filled * price
                if side == "sell":
                    positions[symbol]["shares"] -= filled
                    positions[symbol]["available"] -= filled
                    cash_move(date, "sell", symbol, gross - fee)
                    if positions[symbol]["shares"] == 0:
                        del positions[symbol]
                else:
                    position = positions.setdefault(symbol, dict(shares=0, available=0,
                                                                 average_cost=0., last_price=float(raw)))
                    cost = position["average_cost"] * position["shares"] + gross + fee
                    position["shares"] += filled
                    position["average_cost"] = cost / position["shares"]
                    cash_move(date, "buy", symbol, -gross - fee)
                used[symbol] = used.get(symbol, 0) + filled
            if filled < wanted:
                reason = "partial_or_blocked_capacity_cash_t1"
        record = dict(trade_date=date, observation_date=plan["observation_date"], symbol=symbol,
                      side=side, requested_shares=wanted, filled_shares=filled,
                      unfilled_shares=wanted - filled, price=price, commission=fee,
                      gross_value=0. if not filled else price * filled,
                      lag_median_volume=adv, reason=reason)
        logs["orders"].append(record)
        if filled:
            logs["trades"].append(record.copy())

    def finish_plan(date, status):
        nonlocal plan
        logs["plans"].append(dict(execution_date=plan["execution_date"], end_date=date,
                                  observation_date=plan["observation_date"], status=status,
                                  attempts=plan["attempts"]))
        plan = None

    for index, date in enumerate(dates):
        used = {}
        if previous_date is not None and cash_rate:
            interest = cash * ((1 + cash_rate) ** ((date - previous_date).days / 365.25) - 1)
            cash_move(date, "interest", None, interest)
        for position in positions.values():
            position["available"] = position["shares"]
        for event_index, event in events[events.ex_date.le(date)].iterrows():
            if event_index in applied:
                continue
            applied.add(event_index)
            symbol = event.symbol
            position = positions.get(symbol)
            shares = 0 if position is None else position["shares"]
            entitlement = shares * event.cash_per_share
            if entitlement:
                receivables.append(dict(symbol=symbol, ex_date=event.ex_date,
                                         pay_date=event.pay_date, entitled_shares=shares,
                                         amount=entitlement, paid_date=pd.NaT,
                                         source_ref=event.source_ref))
            if position is not None:
                new_shares = shares * event.share_multiplier
                if abs(new_shares - round(new_shares)) > 1e-7:
                    raise ValueError("fractional split entitlement requires documented settlement")
                position["shares"] = int(round(new_shares))
                position["available"] = int(round(position["available"] * event.share_multiplier))
                position["average_cost"] /= event.share_multiplier
                position["last_price"] = (position["last_price"] - event.cash_per_share) / event.share_multiplier
                if not _valid(position["last_price"]):
                    raise ValueError("corporate action inconsistent with last known raw quote")
            if plan is not None and plan["targets"] is not None and symbol in plan["targets"]:
                plan["targets"][symbol] = int(math.floor(plan["targets"][symbol] * event.share_multiplier + 1e-9))
            if event.ex_date >= dates[0]:
                logs["actions"].append(dict(trade_date=date, symbol=symbol, event="ex_date",
                                             ex_date=event.ex_date, pay_date=event.pay_date,
                                             cash_per_share=event.cash_per_share,
                                             share_multiplier=event.share_multiplier,
                                             shares_before=shares,
                                             shares_after=0 if position is None else position["shares"],
                                             receivable_created=entitlement, source_ref=event.source_ref))
        for claim in receivables:
            if pd.isna(claim["paid_date"]) and claim["pay_date"] <= date:
                cash_move(date, "dividend_payment", claim["symbol"], claim["amount"])
                claim["paid_date"] = date
        if date in scheduled:
            if plan is not None:
                finish_plan(date, "superseded")
            plan = dict(scheduled[date], execution_date=date, targets=None,
                        last_index=index + retry_days, attempts=0)
        if plan is not None:
            plan["attempts"] += 1
            if plan["targets"] is None:
                missing = [symbol for symbol, weight in plan["weights"].items()
                           if weight > 0 and not _valid(bar(date, symbol).get("open", np.nan))]
                for symbol in missing:
                    order(date, symbol, "buy", 0, used)
                if not missing:
                    total, _, _ = value(date, "open")
                    plan["targets"] = {symbol: (int(total * weight / bar(date, symbol)["open"] / 100) * 100
                                                if weight > 0 else 0)
                                       for symbol, weight in plan["weights"].items()}
                    for symbol in positions:
                        plan["targets"].setdefault(symbol, 0)
            if plan["targets"] is not None:
                for symbol in sorted(positions):
                    wanted = positions[symbol]["shares"] - plan["targets"].get(symbol, 0)
                    if wanted >= 100 or (wanted > 0 and plan["targets"].get(symbol, 0) == 0):
                        order(date, symbol, "sell", wanted, used)
                sell_incomplete = any(position["shares"] - plan["targets"].get(symbol, 0) >= 100
                                      or (position["shares"] > 0 and plan["targets"].get(symbol, 0) == 0)
                                      for symbol, position in positions.items())
                if not sell_incomplete:
                    for symbol, target in plan["targets"].items():
                        wanted = target - positions.get(symbol, {}).get("shares", 0)
                        if wanted >= 100:
                            order(date, symbol, "buy", wanted // 100 * 100, used)
                complete = all(abs(target - positions.get(symbol, {}).get("shares", 0)) < 100
                               and not (target == 0 and positions.get(symbol, {}).get("shares", 0))
                               for symbol, target in plan["targets"].items())
                if complete:
                    finish_plan(date, "completed")
            if plan is not None and index >= plan["last_index"]:
                finish_plan(date, "expired")
        for symbol, position in positions.items():
            close = bar(date, symbol).get("close", np.nan)
            stale = not _valid(close)
            if not stale:
                position["last_price"] = float(close)
            logs["holdings"].append(dict(trade_date=date, symbol=symbol,
                                         shares=position["shares"], available_shares=position["available"],
                                         average_cost=position["average_cost"], close=position["last_price"],
                                         stale_quote=stale, market_value=position["shares"] * position["last_price"]))
        total, held, unpaid = value(date, "close")
        logs["equity"].append(dict(trade_date=date, cash=cash, positions_value=held,
                                   receivables=unpaid, total_value=total, cash_ratio=cash / total,
                                   daily_return=total / previous_total - 1))
        previous_date, previous_total = date, total
    if plan is not None:
        finish_plan(dates[-1], "unfinished_at_end")
    order_columns = ["trade_date", "observation_date", "symbol", "side", "requested_shares",
                     "filled_shares", "unfilled_shares", "price", "commission", "gross_value",
                     "lag_median_volume", "reason"]
    columns = {
        "orders": order_columns, "trades": order_columns,
        "cash": ["trade_date", "event", "symbol", "amount", "cash_after"],
        "equity": ["trade_date", "cash", "positions_value", "receivables", "total_value",
                   "cash_ratio", "daily_return"],
        "holdings": ["trade_date", "symbol", "shares", "available_shares", "average_cost",
                     "close", "stale_quote", "market_value"],
        "actions": ["trade_date", "symbol", "event", "ex_date", "pay_date", "cash_per_share",
                    "share_multiplier", "shares_before", "shares_after", "receivable_created", "source_ref"],
        "plans": ["execution_date", "end_date", "observation_date", "status", "attempts"],
    }
    result = {name: pd.DataFrame(rows, columns=columns[name]) for name, rows in logs.items()}
    result["receivables"] = pd.DataFrame(receivables, columns=["symbol", "ex_date", "pay_date",
                                        "entitled_shares", "amount", "paid_date", "source_ref"])
    result["metrics"] = performance_metrics(result["equity"], result["trades"], trading_days=250)
    result["metrics"]["annualized_turnover"] = result["metrics"]["turnover"] * 250 / len(dates)
    result["metrics"]["turnover_definition"] = "two-sided gross traded value / average NAV"
    result["metrics"]["accounting"] = "raw-price; ex-date receivable; pay-date cash; zero cash rate by default"
    return result
