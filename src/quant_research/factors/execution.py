"""S5固定预算的原生账户动态回调；不复制现金、持仓或成交账本。

原生view提供真实position反馈及order_target。仅未完成项在初次加两次重试日
按当日raw open和同账户滑点重算整数手；已完成项不漂移。减仓未完成或持有
正预算项无法取得开盘价时，当日不新增买入。未知开盘价不生成虚构股数。
"""

from decimal import Decimal, ROUND_FLOOR
import math
from numbers import Integral

import numpy as np
import pandas as pd

from .portfolio import PortfolioTarget, _calendar, _day, build_target


def _symbol(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("execution symbol must be explicit")
    return value.strip().upper()


def _shares(view, symbol):
    value = view.positions().get(symbol, {}).get("shares", 0)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError("native view must return actual nonnegative integer shares")
    return int(value)


class ScorePortfolioPolicy:
    """预生成score对应独立账户的固定预算计划，供run_account(policy_step=...)。

    slippage必须与本独立原生账户参数一致。calendar用于交易日定位，调用方负责
    登记观察点、合法历史score及因果收益版本；此对象不读取标签或拟合模型。
    logs只有计划输入、整数目标及自身完成/失败状态，实际资金和成交仍以原生
    账户为准。policy_symbols仅申明执行资源范围，不参与任何历史排名。
    两个布尔开关仅供登记no-buffer/no-risk消融。target_builder(observed,view)
    仅供登记参考组合，返回同观察日PortfolioTarget，复用完全相同的执行路径。
    回调返回None仅记录本次不调仓；不替换、延期或清空原有pending计划。
    """

    def __init__(self, scores, context, returns, calendar, *, slippage,
                 score_column="score", delay_sessions=0, use_buffer=True,
                 use_risk_overlay=True, target_builder=None):
        self.calendar = _calendar(calendar)
        if (isinstance(delay_sessions, (bool, np.bool_)) or not isinstance(delay_sessions, Integral)
                or delay_sessions not in (0, 1, 2)):
            raise ValueError("registered execution delay must be0/1/2 sessions")
        if isinstance(slippage, (bool, np.bool_)) or not np.isfinite(slippage) or not 0 <= slippage < 1:
            raise ValueError("execution slippage must match a valid native account rate")
        self.slippage, self.delay_sessions = float(slippage), int(delay_sessions)
        if not all(isinstance(value, (bool, np.bool_)) for value in (use_buffer, use_risk_overlay)):
            raise ValueError("registered ablation switches must be boolean")
        if target_builder is not None and not callable(target_builder):
            raise ValueError("target_builder must be a registered target callback")
        self.use_buffer, self.use_risk_overlay = bool(use_buffer), bool(use_risk_overlay)
        self._target_builder = target_builder
        scores, context = pd.DataFrame(scores).copy(), pd.DataFrame(context).copy()
        required = {"symbol", "forecast_date"}
        if target_builder is not None and context.empty and required.difference(context):
            context = pd.DataFrame(columns=["symbol", "forecast_date"])
        if required.difference(scores) or required.difference(context) or score_column not in scores:
            raise ValueError("execution needs precomputed dated score/context snapshots")
        for frame in (scores, context):
            if {"gross_return", "label_start", "label_end", "matured", "horizon"}.intersection(frame):
                raise ValueError("execution policy cannot consume future labels")
            frame["forecast_date"] = frame.forecast_date.map(_day)
            frame["symbol"] = frame.symbol.map(_symbol)
            if frame.duplicated(["forecast_date", "symbol"]).any():
                raise ValueError("duplicate execution snapshot identity")
        scores["score"] = pd.to_numeric(scores[score_column], errors="coerce")
        scores["score"] = scores.score.where(np.isfinite(scores.score))
        self.policy_symbols = tuple(sorted(set(scores.symbol) | set(context.symbol)))
        self._scores = {day: group.copy() for day, group in scores.groupby("forecast_date", sort=False)}
        self._context = {day: group.copy() for day, group in context.groupby("forecast_date", sort=False)}
        self._returns = pd.DataFrame(returns).copy()
        self._due = {}
        for observed in sorted(self._scores):
            if observed not in self.calendar:
                continue
            start = self.calendar.get_loc(observed) + 1 + self.delay_sessions
            if start < len(self.calendar):
                self._due[self.calendar[start]] = observed
        self.logs = {name: [] for name in ("plans", "targets", "events")}
        self.plan = None
        self._last_session = -1

    def _event(self, day, event, *, symbol=None, reason=None, **values):
        self.logs["events"].append(dict(trade_date=day, plan_id=self.plan["id"] if self.plan else None,
            event=event, symbol=symbol, reason=reason, **values))

    def _close_pending(self, day, status, reason):
        for symbol, item in self.plan["items"].items():
            if item["status"] == "pending":
                item["status"] = status
                self._event(day, "target_failed", symbol=symbol, reason=reason)
        self.plan["row"]["status"] = status
        self.plan["row"]["finished_date"] = day

    def _start(self, day, position, observed, view):
        actual = view.positions()
        if self._target_builder is None and observed not in self._context:
            raise ValueError("observation context missing for scheduled score")
        target = (build_target(self._scores[observed], self._context[observed], actual,
            self._returns, self.calendar, observation_date=observed,
            use_buffer=self.use_buffer, use_risk_overlay=self.use_risk_overlay)
            if self._target_builder is None else self._target_builder(observed, view))
        if self._target_builder is not None and target is None:
            self._event(day, "no_rebalance", observation_date=observed)
            return
        if not isinstance(target, PortfolioTarget):
            raise ValueError("target builder must return PortfolioTarget")
        if _day(target.observation_date) != observed:
            raise ValueError("custom target must retain its scheduled observation date")
        reference = float(view.previous_close_nav)
        if not math.isfinite(reference) or reference < 0:
            raise ValueError("plan requires its own valid prior-close NAV")
        weights = dict(target.weights)
        if set(weights).difference(set(self.policy_symbols) | set(actual)):
            raise ValueError("target symbol lies outside declared or actually held scope")
        for symbol, holding in actual.items():
            if holding["shares"]:
                weights.setdefault(_symbol(symbol), 0.)
        if any(not np.isfinite(weight) or weight < 0 for weight in weights.values()) or sum(weights.values()) > .99 + 1e-12:
            raise ValueError("portfolio execution weights violate long-only cash reserve")
        if not math.isclose(target.target_cash_weight, 1-sum(weights.values()), abs_tol=1e-12):
            raise ValueError("target cash declaration differs from its weights")
        if self.plan is not None and self.plan["row"]["status"] == "active":
            self._close_pending(day, "replaced", "new_observation_plan")
        expiry = position + 2
        identity = observed.strftime("%Y%m%d") + "@" + day.strftime("%Y%m%d")
        row = dict(plan_id=identity, observation_date=observed, execution_start=day,
            expiry_date=self.calendar[expiry] if expiry < len(self.calendar) else pd.NaT,
            reference_nav=reference, target_cash_weight=target.target_cash_weight,
            risk_status=target.risk["status"], status="active", finished_date=pd.NaT,
            delay_sessions=self.delay_sessions, slippage=self.slippage,
            use_buffer=self.use_buffer, use_risk_overlay=self.use_risk_overlay,
            target_kind="score-portfolio" if self._target_builder is None else "registered-view-callback")
        priorities = self._scores[observed].set_index("symbol").score.to_dict()
        items = {symbol: dict(weight=float(weight), budget=reference*float(weight), status="pending")
                 for symbol, weight in weights.items()}
        self.plan = dict(id=identity, observed=observed, expiry_index=expiry,
                         items=items, priorities=priorities, row=row)
        self.logs["plans"].append(row)
        self._event(day, "plan_created")

    @staticmethod
    def _complete(shares, target):
        return shares == 0 if target == 0 else abs(shares-target) < 100

    def _mark_complete(self, day, symbol, item, record, view):
        actual = _shares(view, symbol)
        if record["target_shares"] is not None and self._complete(actual, record["target_shares"]):
            item["status"] = "completed"
            record.update(status="completed", after_shares=actual)
            self._event(day, "target_completed", symbol=symbol,
                        target_shares=record["target_shares"], actual_shares=actual)
            return True
        record["after_shares"] = actual
        return False

    def __call__(self, execution_date, view):
        day = _day(execution_date)
        if day not in self.calendar:
            raise ValueError("native callback date outside execution calendar")
        position = self.calendar.get_loc(day)
        if position < self._last_session:
            raise ValueError("execution callbacks must be chronological")
        if position == self._last_session:
            return
        self._last_session = position
        if day in self._due:
            self._start(day, position, self._due[day], view)
        if self.plan is None or self.plan["row"]["status"] != "active":
            return
        if position > self.plan["expiry_index"]:
            self._close_pending(day, "expired", "retry_budget_exhausted")
            return
        records, unknown_reductions = {}, []
        for symbol, item in self.plan["items"].items():
            if item["status"] != "pending":
                continue
            actual = _shares(view, symbol)
            price, target = None, 0 if item["budget"] == 0 else None
            if target is None:
                raw = view.quote(symbol).get("open")
                try:
                    valid = not isinstance(raw, (bool, np.bool_)) and math.isfinite(float(raw)) and float(raw) > 0
                except (TypeError, ValueError, OverflowError):
                    valid = False
                if valid:
                    price = float(raw)
                    unit_price = Decimal(str(raw)) * (Decimal(1) + Decimal(str(self.slippage)))
                    target = int((Decimal(str(item["budget"]))/unit_price/100).to_integral_value(rounding=ROUND_FLOOR))*100
            record = dict(plan_id=self.plan["id"], observation_date=self.plan["observed"],
                trade_date=day, symbol=symbol, budget=item["budget"], raw_open=price,
                target_shares=target, before_shares=actual, after_shares=actual, status="pending")
            records[symbol] = record
            self.logs["targets"].append(record)
            if target is None:
                self._event(day, "target_pending", symbol=symbol, reason="missing_open")
                if actual:
                    unknown_reductions.append(symbol)
            else:
                self._mark_complete(day, symbol, item, record, view)
        for symbol in sorted(records):
            record, item = records[symbol], self.plan["items"][symbol]
            target = record["target_shares"]
            if item["status"] == "pending" and target is not None and _shares(view, symbol) > target:
                view.order_target(symbol, target, observation_date=self.plan["observed"])
                self._mark_complete(day, symbol, item, record, view)
        unfinished = list(unknown_reductions)
        for symbol, record in records.items():
            target = record["target_shares"]
            if (self.plan["items"][symbol]["status"] == "pending" and target is not None
                    and _shares(view, symbol) > target):
                unfinished.append(symbol)
        if unfinished:
            self._event(day, "buys_blocked", reason="reduction_pending", symbols=sorted(set(unfinished)))
        else:
            def priority(symbol):
                value = self.plan["priorities"].get(symbol)
                return (-float(value) if pd.notna(value) and np.isfinite(value) else np.inf, symbol)

            for symbol in sorted(records, key=priority):
                record, item = records[symbol], self.plan["items"][symbol]
                target = record["target_shares"]
                if item["status"] == "pending" and target is not None and _shares(view, symbol) < target:
                    view.order_target(symbol, target, observation_date=self.plan["observed"])
                    self._mark_complete(day, symbol, item, record, view)
        if all(item["status"] == "completed" for item in self.plan["items"].values()):
            self.plan["row"].update(status="completed", finished_date=day)
            self._event(day, "plan_completed")
        elif position >= self.plan["expiry_index"]:
            self._close_pending(day, "expired", "retry_budget_exhausted")
