"""固定月首20/80的薄共同账户控制器；实际现金、权益和撮合仍由原生账户处理。"""

from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quant_research.data.security_master import normalize_symbol, to_joinquant_symbol
from quant_research.result_export import public_metadata


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


STRICT = _load("satellite_strict_source", HERE / "strict_replay.py")
BOOK = _load("satellite_capital_book", HERE / "satellite_book.py")
CORE_WEIGHTS = {"SH510300": .38, "SH511010": .38, "SH518880": .19}
MARKET_WEIGHTS = {"SH510300": .693, "SH510500": .297}
SMALLCAP_MARKET_WEIGHTS = {"SH512100": .99}
KNOWN_ETFS = frozenset(CORE_WEIGHTS)|frozenset(MARKET_WEIGHTS)|frozenset(SMALLCAP_MARKET_WEIGHTS)
AUDIT_JSON_COLUMNS = {"target_shares","original_target_shares","names","weights","completed","quote_open",
                      "unfinished_reductions","funding_sold","ranking","allowed_interface_reads",
                      "forbidden_interface_reads","owned_at_completion"}
AUDIT_COLUMNS = {
    "target_intents": ["plan_id","trade_date","observation_date","sleeve","symbol","target_shares",
        "owned_before","signed_request","execution_request_shares","stage","planning_nav","source_kind",
        "expected_native_sequence","native_sequence_before","sleeve_cash_sequence_before","dispatch_status","skip_reason"],
    "capital_plans": ["plan_id","trade_date","observation_date","sleeve","planning_nav","weights","quote_open",
        "target_shares","freeze_date","last_index","retry_days","expired","status",
        "native_sequence_before","sleeve_cash_sequence_before"],
    "funding_plans": ["plan_id","trade_date","observation_date","target_satellite_nav",
        "current_satellite_open_nav","donor","donor_cash","H","symbol","q","r","target_sell_shares",
        "native_sequence_before","sleeve_cash_sequence_before","reason"],
    "execution_gates": ["trade_date","month_start","unfinished_reductions","buys_blocked","funding_sold"],
    "stock_signal_targets": ["plan_id","trade_date","observation_date","original_plan_nav","pending","data_ok",
        "active","target_shares","names","weights","completed","last_rebalance","monthly_resize",
        "original_target_shares","execution_day","has_current_targets",
        "native_sequence_before","sleeve_cash_sequence_before"],
    "signal_priming": ["priming_id","trade_date","observation_date","entry","origin","priming_start",
        "nominal_cash","names","ranking","weights","last_rebalance","last_observation",
        "allowed_interface_reads","forbidden_interface_reads","executed_orders","portfolio_pnl_reads"],
}


def _audit_frame(name, rows):
    columns = AUDIT_COLUMNS[name]
    extras = list(dict.fromkeys(key for row in rows for key in row if key not in columns))
    return pd.DataFrame(rows,columns=columns+extras)


def serializable_audit_frames(frames):
    """容器列写标准JSON；CSV读者须保留null文本再解析，或将缺失标量明确还原None。"""
    result = dict(frames)
    for name in AUDIT_COLUMNS:
        if name not in frames:
            continue
        frame = frames[name].copy(deep=True)
        for column in AUDIT_JSON_COLUMNS.intersection(frame.columns):
            # target_intents的target_shares是标量，不改变其整数格式。
            if name == "target_intents" and column == "target_shares":
                continue
            frame[column] = frame[column].map(lambda value: json.dumps(
                public_metadata(value,repo_root=ROOT),sort_keys=True,ensure_ascii=False,allow_nan=False))
        result[name] = frame
    return result


def _positive(value):
    return value is not None and pd.notna(value) and np.isfinite(value) and value > 0


def registered_market_weights(weights=None):
    chosen = dict(MARKET_WEIGHTS) if weights is None else weights
    if not isinstance(chosen,dict) or chosen not in (MARKET_WEIGHTS,SMALLCAP_MARKET_WEIGHTS):
        raise ValueError("unregistered market mapping")
    return dict(chosen)


class PrimingAccessError(AssertionError):
    """名义信号预热不允许读取账户现金、持仓、执行或盈利。"""


class NominalView:
    def __init__(self,value):
        if isinstance(value,bool) or not _positive(value):
            raise ValueError("nominal NAV must be finite and positive")
        object.__setattr__(self,"_nominal",float(value))
        object.__setattr__(self,"_allowed_reads",[])
        object.__setattr__(self,"_forbidden_reads",[])

    def __getattribute__(self,name):
        if name == "total_value":
            object.__getattribute__(self,"_allowed_reads").append(name)
            return object.__getattribute__(self,"_nominal")
        if name == "__class__":
            return object.__getattribute__(self,name)
        object.__getattribute__(self,"_forbidden_reads").append(name)
        raise PrimingAccessError("nominal priming forbids portfolio interface: "+name)


class SleeveView:
    """原股票代码看到的真实股票子账；月首规划预算与真实资金分列。"""
    def __init__(self, native, book, *, planning_nav=None):
        self.native, self.book = native, book
        self.previous_close_nav = (book.last_nav["satellite"] if planning_nav is None else float(planning_nav))

    def positions(self):
        result = {}
        for symbol, row in self.native.positions().items():
            quantity = self.book.owned("satellite", symbol)
            if quantity and symbol in self.book.stock_symbols:
                result[symbol] = dict(row, shares=quantity, available=min(quantity, row["available"]))
        return result

    def cash(self):
        return self.book.cash["satellite"]

    def open_value(self):
        return self.book.open_nav("satellite", self.native)

    def quote(self, symbol):
        return self.native.quote(symbol)

    def order_target(self, symbol, target, *, observation_date):
        # 原execute只产生经济目标；不得把意图收集冒充成交。
        return None


class LowTouchIntents:
    """复用原prepare/execute及g；真实成交后仅回写完成状态。"""
    def __init__(self, market, *, phase=0, initial_cash=200000., slippage_bps=30):
        self.frozen = STRICT.FrozenAmihudPolicy(market, variant="low_touch", phase=phase,
            initial_cash=initial_cash, slippage_bps=slippage_bps)
        self.market, self.phase = market, phase
        self.snapshots, self.signals = [], []
        self.targets, self.plan_id = None, None
        self.priming_rows,self.priming_summary = [],None

    def prime_before(self,entry,origin,nominal_cash=200000.):
        """只预热最近完整30日刷新周期的名义prepare状态，不恢复持仓或历史盈利。"""
        f=self.frozen
        if self.phase != 0 or f.sessions or f.last_date is not None or self.priming_rows or self.priming_summary is not None:
            raise ValueError("signal priming requires a fresh original phase0 adapter")
        if f.model.HOLD_SESSIONS != 30:
            raise ValueError("nominal priming requires the registered 30-session signal clock")
        entry,origin=pd.Timestamp(entry).normalize(),pd.Timestamp(origin).normalize()
        entry_index,origin_index=f.calendar.get_indexer([entry,origin])
        if origin_index <= 0 or entry_index < origin_index:
            raise ValueError("priming entry/origin need ordered source trading sessions and prior observation")
        nominal=NominalView(nominal_cash)
        elapsed=int(entry_index-origin_index)
        start_index=(origin_index+((elapsed-1)//30)*30) if elapsed else entry_index
        start=f.calendar[start_index] if elapsed else None
        priming_id="nominal-"+str(origin.date())+"-before-"+str(entry.date())
        saved_portfolio=f.context.portfolio
        missing=object();saved={};forbidden=[]
        def blocked(name):
            def call(*args,**kwargs):
                forbidden.append(name)
                raise PrimingAccessError("nominal priming forbids module interface: "+name)
            return call
        for name in ("execute","get_current_data","order","order_target","order_target_value",
                     "get_orders","get_trades","cancel_order"):
            saved[name]=getattr(f.model,name,missing)
            setattr(f.model,name,blocked(name))
        f.context.portfolio=nominal
        try:
            for index in range(start_index,entry_index):
                day=f.calendar[index]
                reads=object.__getattribute__(nominal,"_allowed_reads")
                denied=object.__getattribute__(nominal,"_forbidden_reads")
                read_before=len(reads);deny_before=len(denied);module_before=len(forbidden);errors=len(f.errors)
                f.context.current_dt=day+pd.Timedelta(hours=8,minutes=50)
                f.context.previous_date=f.calendar[index-1].date()
                f.model.prepare(f.context)
                if denied[deny_before:] or forbidden[module_before:]:
                    raise PrimingAccessError("nominal prepare touched execution or portfolio state")
                if len(f.errors) != errors:
                    raise STRICT.StrictReplayInputError("nominal-signal-priming-input-failure",trade_date=str(day.date()))
                g=f.model.g
                self.priming_rows.append(dict(priming_id=priming_id,trade_date=day,
                    observation_date=f.calendar[index-1],entry=entry,origin=origin,priming_start=start,
                    nominal_cash=float(nominal_cash),names=list(g.names),ranking=list(g.ranking),
                    weights=dict(g.target_weights),last_rebalance=g.last_rebalance,last_observation=g.last_observation,
                    allowed_interface_reads=list(reads[read_before:]),forbidden_interface_reads=[],
                    executed_orders=0,portfolio_pnl_reads=0))
        finally:
            f.context.portfolio=saved_portfolio
            for name,value in saved.items():
                if value is missing:delattr(f.model,name)
                else:setattr(f.model,name,value)
        f.sessions=elapsed
        f.last_date=f.calendar[entry_index-1] if elapsed else None
        self.priming_summary=dict(priming_id=priming_id,entry=entry,origin=origin,priming_start=start,
            nominal_cash=float(nominal_cash),prepared_sessions=len(self.priming_rows),
            origin_to_entry_sessions=elapsed,executed_orders=0,portfolio_pnl_reads=0,
            state_scope="nominal-prepare-state-only-no-holdings-or-profit-history")
        return deepcopy(self.priming_summary)

    def prepare(self, date, view, *, monthly_budget=None):
        f = self.frozen; date = pd.Timestamp(date).normalize()
        index = f.calendar.get_indexer([date])[0]
        if index <= 0 or f.last_date is not None and date <= f.last_date:
            raise ValueError("stock intent needs increasing dates and a prior observation")
        f.last_date, f.view.account, f.view.phase = date, view, "before_open"
        f.context.current_dt, f.context.previous_date = date + pd.Timedelta(hours=8, minutes=50), f.calendar[index-1].date()
        active = f.sessions >= self.phase; f.sessions += 1
        self.targets = None
        if active:
            prior_rebalance, errors = f.model.g.last_rebalance, len(f.errors)
            f.model.prepare(f.context)
            if len(f.errors) != errors:
                raise STRICT.StrictReplayInputError("original-policy-input-failure", trade_date=str(date.date()))
            g = f.model.g
            if g.last_rebalance != prior_rebalance:
                self.signals.append(dict(trade_date=date, observation_date=pd.Timestamp(f.context.previous_date),
                    names="|".join(g.names), target_weight_sum=sum(g.target_weights.values())))
            if monthly_budget is not None and g.data_ok:
                g.target_weights = f.model.allocation_weights(g.names, g.features, float(monthly_budget))
                g.pending, g.completed, g.plan_nav = True, [], float(monthly_budget)
                g.target_shares = None
            pending = bool(g.pending)
            if pending and g.data_ok:
                self.plan_id = "stock-" + str(date.date())
                completed, blocked = list(g.completed), set(f.blocked_sell_days)
                f.view.phase = "open"; f.context.current_dt = date + pd.Timedelta(hours=9, minutes=30)
                f.model.execute(f.context)
                # dry意图阶段不应用其假定成交后的完成标记。
                g.pending, g.completed, f.blocked_sell_days = pending, completed, blocked
                if g.target_shares is not None and g.execution_day == date.date():
                    self.targets = {normalize_symbol(code): int(quantity) for code, quantity in g.target_shares.items()}
                    for symbol in view.positions():
                        self.targets.setdefault(symbol, 0)
        g = f.model.g
        row = dict(trade_date=date, observation_date=pd.Timestamp(f.context.previous_date),
            plan_id=self.plan_id, original_plan_nav=g.plan_nav, pending=bool(g.pending), data_ok=bool(g.data_ok),
            active=active, target_shares=deepcopy(self.targets), names=list(g.names),
            weights=dict(g.target_weights), completed=list(g.completed), last_rebalance=g.last_rebalance,
            monthly_resize=monthly_budget is not None,
            original_target_shares=None if g.target_shares is None else {
                normalize_symbol(code):int(quantity) for code,quantity in g.target_shares.items()},
            execution_day=g.execution_day,has_current_targets=self.targets is not None)
        self.snapshots.append(row)
        return deepcopy(self.targets)

    def allows(self, symbol, side):
        snapshot = self.frozen._snapshots()[to_joinquant_symbol(symbol)]
        return self.frozen.model.gate(snapshot, side.upper())

    def affordable(self, symbol, cash, native):
        model = self.frozen.model
        price = native.quote(symbol).get("open", np.nan)
        if not _positive(price):
            return 0
        budget = max(0., cash-model.MIN_COMMISSION)
        return int(budget/(price*(1+model.ONE_WAY_SLIPPAGE+model.COMMISSION))/100)*100

    def settle(self, view):
        if self.targets is None:
            return
        g = self.frozen.model.g
        positions = view.positions()
        if any(row["shares"] > self.targets.get(symbol, 0) for symbol, row in positions.items()):
            g.pending = True
            return
        pending = False
        for code, target in g.target_shares.items():
            held = positions.get(normalize_symbol(code), {}).get("shares", 0)
            if target - held >= 100:
                pending = True
            elif code not in g.completed:
                g.completed.append(code)
        g.pending = pending


class JointController:
    """只发原生order_target；筹资预测、目标和真实成交分别留痕。"""
    def __init__(self, calendar, *, full_calendar, book, stock_signal=None, mode="low_touch",market_weights=None):
        if mode not in {"low_touch", "market"} or mode == "low_touch" and stock_signal is None:
            raise ValueError("joint mode requires its registered signal")
        self.calendar = pd.DatetimeIndex(calendar).normalize()
        self.full_calendar = pd.DatetimeIndex(full_calendar).normalize()
        if self.calendar.empty or self.calendar.has_duplicates or not self.calendar.is_monotonic_increasing:
            raise ValueError("joint calendar must be ordered and unique")
        self.book, self.stock_signal, self.mode = book, stock_signal, mode
        if mode != "market" and market_weights is not None:
            raise ValueError("market mapping is only available in market mode")
        self.market_weights=registered_market_weights(market_weights)
        self.smallcap_market=mode == "market" and self.market_weights == SMALLCAP_MARKET_WEIGHTS
        if self.book.stock_symbols.intersection(KNOWN_ETFS):
            raise ValueError("registered ETF cannot belong to stock scope")
        self.etf_plans, self.funding_sold = {}, set()
        self.target_intents, self.capital_plans, self.funding_plans, self.gates = [], [], [], []
        self.date = self.observation = None
        self.stock_targets = None
        self._fallback_stock_gate_model = None

    def observe(self, event):
        self.book.observe(event)
        if event["kind"] == "corporate_action" and event.get("record") is not None:
            row = event["record"]
            for owner,plan in self.etf_plans.items():
                if not plan.get("completed",False) and plan.get("targets") is not None and row["symbol"] in plan["targets"]:
                    plan["targets"][row["symbol"]] = int(math.floor(plan["targets"][row["symbol"]] * row["share_multiplier"] + 1e-9))
                    if self.smallcap_market and owner == "satellite":
                        self.capital_plans.append(dict(trade_date=event["trade_date"],observation_date=self.observation,
                            plan_id=plan["plan_id"],sleeve=owner,planning_nav=plan["planning_nav"],
                            weights=dict(self.market_weights),quote_open=dict(plan.get("quote_open",{})),
                            target_shares=dict(plan["targets"]),freeze_date=plan["freeze_date"],last_index=plan["last_index"],
                            retry_days=None,retry_policy="until-complete-or-next-month",expired=False,status="unit-adjustment",
                            unit_action_symbol=row["symbol"],unit_action_ref=row["source_ref"],
                            unit_share_multiplier=row["share_multiplier"],unit_target_policy="floor-economic-target",
                            native_sequence_before=self.book.native_sequence,sleeve_cash_sequence_before=self.book.sequence))

    def _mark(self, native, symbol):
        opened = native.quote(symbol).get("open", np.nan)
        if _positive(opened):
            return float(opened), "raw-open"
        mark = native.positions().get(symbol, {}).get("last_price", np.nan)
        if not _positive(mark):
            raise ValueError("funding position has no known mark: " + symbol)
        return float(mark), "carried-position-mark"

    def _intent(self, native, symbol, owner, target, stage, planning_nav, source_kind, *, execution_request=0, expected=None):
        before = self.book.owned(owner, symbol)
        target_value=None if target is None else int(target)
        plan_id = (self.stock_signal.plan_id if source_kind == "stock-g" else
                   "funding-"+str(self.date.date()) if source_kind == "capital-funding" else self.etf_plans[owner]["plan_id"])
        self.target_intents.append(dict(plan_id=plan_id,
            trade_date=self.date, observation_date=self.observation, sleeve=owner, symbol=symbol,
            target_shares=target_value, owned_before=before, signed_request=0 if target_value is None else target_value-before,
            execution_request_shares=int(execution_request), stage=stage, planning_nav=planning_nav,
            source_kind=source_kind, expected_native_sequence=expected,
            native_sequence_before=self.book.native_sequence,sleeve_cash_sequence_before=self.book.sequence,
            dispatch_status="submitted" if expected is not None else "not-submitted"))

    def _unresolved_stock_plan(self,native,planning_nav):
        if self.mode != "low_touch" or self.stock_targets is not None:
            return []
        snapshot=self.stock_signal.snapshots[-1]
        if not snapshot.get("pending"):
            return []
        names={normalize_symbol(code) for code in snapshot.get("names",[])}
        unresolved=[]
        for symbol in native.positions():
            quantity=self.book.owned("satellite",symbol)
            if not quantity or symbol not in self.book.stock_symbols:
                continue
            known_exit=bool(snapshot.get("data_ok")) and symbol not in names
            unresolved.append((symbol,"stock-target-unresolved-old-exit" if known_exit
                else "stock-target-unresolved-old-position",quantity))
            # 只有已移出有效名单的旧仓才有已知0目标；保留名单的数量仍然未知。
            self._intent(native,symbol,"satellite",0 if known_exit else None,
                "stock-reductions",planning_nav,"stock-g")
            self.target_intents[-1]["skip_reason"]="stock-plan-price-unresolved" if known_exit else "stock-plan-incomplete"
        return unresolved

    def _send(self, native, symbol, requests, stage, planning_nav, source_kind, *, desired_targets=None):
        requests = {owner: int(quantity) for owner, quantity in requests.items() if quantity}
        if not requests:
            return None
        if min(requests.values()) < 0 < max(requests.values()):
            raise ValueError("physical order must be netted before dispatch")
        buying = min(requests.values()) > 0
        stock_gate_blocked = False
        if source_kind in {"stock-g","capital-funding"} and native.instrument_rule(symbol)["asset_type"] == "stock":
            if hasattr(self.stock_signal,"allows"):
                stock_gate_blocked = not self.stock_signal.allows(symbol,"buy" if buying else "sell")
            else:
                if self._fallback_stock_gate_model is None:
                    self._fallback_stock_gate_model = STRICT.RESEARCH.load_models()["low_touch"]
                self._fallback_stock_gate_model.ONE_WAY_SLIPPAGE = native.instrument_rule(symbol)["slippage"]
                quote=native.quote(symbol)
                known=STRICT._flag(quote.get("state_known"),True)
                snapshot=SimpleNamespace(last_price=STRICT._number(quote.get("open")),
                    paused=STRICT._flag(quote.get("paused"),True) or not known,
                    is_st=STRICT._flag(quote.get("is_st"),True),
                    high_limit=STRICT._number(quote.get("high_limit")),low_limit=STRICT._number(quote.get("low_limit")))
                stock_gate_blocked = not self._fallback_stock_gate_model.gate(snapshot,"BUY" if buying else "SELL")
        if stock_gate_blocked:
            for owner in requests:
                self._intent(native,symbol,owner,desired_targets[owner],stage,planning_nav,source_kind)
                self.target_intents[-1]["skip_reason"] = "original-stock-gate"
            return None
        if not buying and source_kind == "stock-g":
            available = native.positions().get(symbol,{}).get("available",0)
            requested = min(-requests.get("satellite",0),available)
            if not requested:
                self._intent(native,symbol,"satellite",desired_targets["satellite"],stage,planning_nav,source_kind)
                self.target_intents[-1]["skip_reason"] = "stock-shares-unavailable"
                return None
            requests = {"satellite":-requested}
        if buying:
            opened = native.quote(symbol).get("open", np.nan)
            if not _positive(opened):
                for owner in requests:
                    nav = self.etf_plans[owner]["planning_nav"] if source_kind == "monthly-etf" else planning_nav
                    self._intent(native,symbol,owner,desired_targets[owner],stage,nav,source_kind)
                    self.target_intents[-1]["skip_reason"] = "missing-open"
                return None
            price = float(opened) * (1 + native.instrument_rule(symbol)["slippage"])
            wanted = dict(requests)
            if source_kind == "stock-g" and hasattr(self.stock_signal,"affordable"):
                wanted["satellite"] = min(wanted.get("satellite",0),self.stock_signal.affordable(symbol,self.book.cash["satellite"],native))
            while sum(wanted.values()) >= 100:
                total = sum(wanted.values()) // 100 * 100
                allocated = BOOK.apportion_integer(total, wanted)
                fee = native.transaction_fees(symbol, "buy", total * price)["total_fee"]
                bad = [owner for owner, quantity in allocated.items()
                       if quantity * (price + fee/total) > self.book.cash[owner] + 1e-9]
                if not bad:
                    requests = {owner: quantity for owner, quantity in allocated.items() if quantity}
                    break
                for owner in bad:
                    affordable = int(max(0., self.book.cash[owner]) / (price + fee/total))
                    wanted[owner] = min(wanted[owner]-1, affordable)
            else:
                for owner in requests:
                    nav = self.etf_plans[owner]["planning_nav"] if source_kind == "monthly-etf" else planning_nav
                    self._intent(native,symbol,owner,desired_targets[owner],stage,nav,source_kind)
                    self.target_intents[-1]["skip_reason"] = "sleeve-cash"
                return None
        expected = self.book.native_sequence + 1
        for owner, quantity in requests.items():
            target = (desired_targets or {}).get(owner,self.book.owned(owner,symbol)+quantity)
            nav = self.etf_plans[owner]["planning_nav"] if source_kind == "monthly-etf" else planning_nav
            self._intent(native,symbol,owner,target,stage,nav,source_kind,execution_request=quantity,expected=expected)
        self.book.expect_order(symbol, requests)
        held = native.positions().get(symbol, {}).get("shares", 0)
        return native.order_target(symbol, held + sum(requests.values()), observation_date=self.observation)

    def _fund(self, native, target_satellite_nav, *, planning_satellite_nav=None, frozen_gap=None):
        sat_nav = self.book.open_nav("satellite",native) if planning_satellite_nav is None else planning_satellite_nav
        gap = target_satellite_nav-sat_nav if frozen_gap is None else frozen_gap
        donor = "core" if gap >= 0 else "satellite"
        shortfall = max(0., abs(gap)-self.book.cash[donor])
        marker=dict(native_sequence_before=self.book.native_sequence,sleeve_cash_sequence_before=self.book.sequence)
        if not shortfall:
            self.funding_plans.append(dict(plan_id="funding-"+str(self.date.date()),trade_date=self.date,
                observation_date=self.observation,target_satellite_nav=target_satellite_nav,
                current_satellite_open_nav=sat_nav,donor=donor,donor_cash=self.book.cash[donor],H=0.,
                symbol=None,q=0,r=0.,target_sell_shares=0,reason="cash-sufficient",**marker))
            return {}
        rows, denominator, minimum = [], 0., 0.
        for symbol in sorted(self.book.holdings):
            quantity = self.book.owned(donor, symbol)
            if not quantity:
                continue
            mark, source = self._mark(native, symbol); rule = native.instrument_rule(symbol)
            gross = quantity * mark * (1-rule["slippage"])
            fees = native.transaction_fees(symbol, "sell", gross)
            d = gross - (fees["total_fee"]-fees["commission"]) - gross*rule["commission"]
            denominator += d; minimum += rule["min_commission"]
            rows.append(dict(plan_id="funding-" + str(self.date.date()), trade_date=self.date,
                observation_date=self.observation, target_satellite_nav=target_satellite_nav,
                current_satellite_open_nav=sat_nav, donor=donor, donor_cash=self.book.cash[donor],
                H=shortfall, symbol=symbol, q=quantity, mark=mark, mark_source=source,
                declared_type=rule["asset_type"], slippage=rule["slippage"], commission=rule["commission"],
                min_commission=rule["min_commission"], G=gross, D=d, **marker,
                **{"estimated_"+key:value for key,value in fees.items()}))
        if not rows:
            self.funding_plans.append(dict(plan_id="funding-"+str(self.date.date()),trade_date=self.date,
                observation_date=self.observation,target_satellite_nav=target_satellite_nav,
                current_satellite_open_nav=sat_nav,donor=donor,donor_cash=self.book.cash[donor],H=shortfall,
                symbol=None,q=0,r=None,target_sell_shares=0,reason="no-positive-donor-holdings",**marker))
            return {}
        if denominator <= 0 or not np.isfinite(denominator):
            raise ValueError("funding has no positive known net-proceeds base")
        ratio = min(1., (shortfall+minimum)/denominator)
        targets = {}
        # 全部意图在第一笔筹资订单前固定，不按成交挑选较好证券。
        for row in rows:
            quantity = min(row["q"], int(math.ceil(row["q"]*ratio/100.))*100)
            if row["declared_type"] == "stock" and row["symbol"].startswith(("SH688", "SH689")) and 0 < quantity < 200:
                quantity = min(row["q"], 200)
            target = row["q"]-quantity
            row.update(r=ratio, target_sell_shares=quantity, target_shares=target,
                denominator_total=denominator, minimum_commission_total=minimum)
            self.funding_plans.append(row)
            targets.setdefault(row["symbol"], {})[donor] = target
        return targets

    def _remaining_reductions(self, targets, *, strict=False):
        remaining = []
        for symbol, owners in targets.items():
            excess = sum(self.book.owned(owner,symbol)-target for owner,target in owners.items())
            physical_target = sum(owners.values()) + sum(q for owner,q in self.book.holdings.get(symbol,{}).items() if owner not in owners)
            if excess > 0 and (strict or symbol in self.book.stock_symbols or physical_target == 0 or excess >= 100):
                remaining.append((symbol,"master-net",excess))
        return remaining

    def _execute_targets(self, native, targets, *, side, stage, planning_nav, source_kind):
        if source_kind == "stock-g":
            if side == "buy" and hasattr(self.stock_signal,"frozen"):
                ordered = [normalize_symbol(code) for code in self.stock_signal.frozen.model.g.names]
            else:
                ordered = list(native.positions())
            ordered += [symbol for symbol in targets if symbol not in ordered]
        else:
            ordered = sorted(targets) if side == "sell" else list(targets)
        for symbol in ordered:
            if symbol not in targets:
                continue
            owners = targets[symbol]
            deltas = {owner: target-self.book.owned(owner, symbol) for owner,target in owners.items()}
            # 同证券相反经济目标先在真实现金约束下内部交收。
            sellers = [owner for owner,q in deltas.items() if q < 0]
            buyers = [owner for owner,q in deltas.items() if q > 0]
            if side == "buy" and sellers and buyers:
                price = native.quote(symbol).get("open", np.nan)
                if _positive(price):
                    for seller in sorted(sellers):
                        for buyer in sorted(buyers):
                            quantity = min(self.book.owned(seller,symbol)-owners[seller], owners[buyer]-self.book.owned(buyer,symbol))
                            quantity = min(quantity,int(max(0.,self.book.cash[buyer])/float(price)))
                            if quantity > 0:
                                start=len(self.target_intents)
                                for owner,request in ((seller,-quantity),(buyer,quantity)):
                                    self._intent(native,symbol,owner,owners[owner],"internal-cross",
                                        self.etf_plans[owner]["planning_nav"],"monthly-etf",execution_request=request)
                                    self.target_intents[-1]["dispatch_status"]="internal-cross-submitted"
                                actual=self.book.internal_cross(self.date,symbol,seller,buyer,quantity,float(price))
                                if actual != quantity:
                                    raise ValueError("internal ownership fill differs from causal cash-constrained intent")
                                for row in self.target_intents[start:]:
                                    row["internal_cross_id"]=self.book.order_rows[-1]["internal_cross_id"]
                deltas = {owner: target-self.book.owned(owner,symbol) for owner,target in owners.items()}
            net = sum(deltas.values())
            if side == "sell" and net < 0:
                negative = {owner:-q for owner,q in deltas.items() if q < 0}
                allocated = BOOK.apportion_integer(-net, negative)
                self._send(native,symbol,{owner:-q for owner,q in allocated.items()},stage,planning_nav,source_kind,desired_targets=owners)
            elif side == "buy" and net > 0 and symbol not in self.funding_sold:
                if any(q < 0 for q in deltas.values()):
                    continue
                self._send(native,symbol,{owner:q for owner,q in deltas.items() if q > 0},stage,planning_nav,source_kind,desired_targets=owners)
            elif side == "buy" and net > 0 and symbol in self.funding_sold:
                for owner,q in deltas.items():
                    if q > 0:
                        nav = self.etf_plans[owner]["planning_nav"] if source_kind == "monthly-etf" else planning_nav
                        self._intent(native,symbol,owner,owners[owner],stage,nav,source_kind)
                        self.target_intents[-1]["skip_reason"] = "funding-reversal-deferred"

    def _freeze_etf(self, native, owner, weights, index):
        plan = self.etf_plans[owner]
        if plan.get("completed",False) or plan["targets"] is not None or index > plan["last_index"]:
            return
        quotes = {symbol:native.quote(symbol).get("open",np.nan) for symbol in weights}
        if not all(_positive(price) for price in quotes.values()):
            self.capital_plans.append(dict(trade_date=self.date,observation_date=self.observation,
                plan_id=plan["plan_id"],sleeve=owner,planning_nav=None,weights=dict(weights),quote_open=quotes,
                target_shares=None,freeze_date=None,last_index=plan["last_index"],retry_days=plan["retry_days"],
                retry_policy=plan["retry_policy"],
                expired=False,status="waiting-quote",native_sequence_before=self.book.native_sequence,
                sleeve_cash_sequence_before=self.book.sequence))
            return
        nav = self.book.open_nav(owner,native)
        targets = {symbol:int(nav*weight/quotes[symbol]/100)*100 for symbol,weight in weights.items()}
        for symbol in self.book.holdings:
            if self.book.owned(owner,symbol):
                targets.setdefault(symbol,0)
        plan.update(targets=targets,planning_nav=nav,freeze_date=self.date,quote_open=dict(quotes))
        self.capital_plans.append(dict(trade_date=self.date,observation_date=self.observation,
            plan_id=plan["plan_id"],sleeve=owner,planning_nav=nav,weights=dict(weights),
            quote_open=quotes,target_shares=dict(targets),freeze_date=self.date,
            last_index=plan["last_index"],retry_days=plan["retry_days"],retry_policy=plan["retry_policy"],expired=False,status="frozen",
            native_sequence_before=self.book.native_sequence,sleeve_cash_sequence_before=self.book.sequence))

    def __call__(self, date, native):
        self.date = pd.Timestamp(date).normalize()
        index = self.calendar.get_indexer([self.date])[0]
        full_index = self.full_calendar.get_indexer([self.date])[0]
        if index < 0 or full_index <= 0:
            raise ValueError("joint policy needs a known prior trading session")
        self.observation = self.full_calendar[full_index-1]
        month_start = index == 0 or self.calendar[index-1].to_period("M") != self.date.to_period("M")
        self.funding_sold = set()
        target_sat = .2*float(native.previous_close_nav)
        if month_start:
            self.book.monthly_targets = {"satellite":target_sat,"core":.8*float(native.previous_close_nav)}
            for owner in (["core","satellite"] if self.mode == "market" else ["core"]):
                persistent=self.smallcap_market and owner == "satellite"
                if persistent and owner in self.etf_plans and not self.etf_plans[owner].get("completed",False):
                    previous=self.etf_plans[owner]
                    self.capital_plans.append(dict(trade_date=self.date,observation_date=self.observation,
                        plan_id=previous["plan_id"],sleeve=owner,planning_nav=previous["planning_nav"],
                        weights=dict(self.market_weights),quote_open=dict(previous.get("quote_open",{})),
                        target_shares=deepcopy(previous["targets"]),freeze_date=previous["freeze_date"],
                        last_index=previous["last_index"],retry_days=None,retry_policy="until-complete-or-next-month",
                        expired=True,status="superseded",native_sequence_before=self.book.native_sequence,
                        sleeve_cash_sequence_before=self.book.sequence))
                last_index=(int(np.flatnonzero(self.calendar.to_period("M")==self.date.to_period("M"))[-1])
                            if persistent else index+2)
                self.etf_plans[owner] = dict(plan_id=owner+"-"+str(self.date.to_period("M")),
                    targets=None,last_index=last_index,planning_nav=None,freeze_date=None,completed=False,
                    retry_days=None if persistent else 2,
                    retry_policy="until-complete-or-next-month" if persistent else "two-following-sessions")
        planning_satellite_nav = self.book.open_nav("satellite",native)
        planning_sequence = self.book.native_sequence
        frozen_gap = target_sat-planning_satellite_nav
        if self.mode == "low_touch":
            sliced = SleeveView(native,self.book,planning_nav=target_sat if month_start else None)
            marker=dict(native_sequence_before=self.book.native_sequence,sleeve_cash_sequence_before=self.book.sequence)
            self.stock_targets = self.stock_signal.prepare(self.date,sliced,monthly_budget=target_sat if month_start else None)
            self.stock_signal.snapshots[-1].update(marker)
        else:
            self.stock_targets = None
        funding = self._fund(native,target_sat,planning_satellite_nav=planning_satellite_nav,frozen_gap=frozen_gap) if month_start else {}
        if funding:
            self._execute_targets(native,funding,side="sell",stage="funding",planning_nav=target_sat,source_kind="capital-funding")
            self.funding_sold = {row["symbol"] for row in self.funding_plans if row["trade_date"] == self.date
                and row["target_sell_shares"] > 0}
        stock = {symbol:{"satellite":quantity} for symbol,quantity in (self.stock_targets or {}).items()}
        stock_plan_nav = (self.stock_signal.snapshots[-1]["original_plan_nav"] if self.mode == "low_touch" and self.stock_signal.snapshots else None)
        unresolved_stock_exits=self._unresolved_stock_plan(native,stock_plan_nav)
        if stock:
            self._execute_targets(native,stock,side="sell",stage="stock-reductions",planning_nav=stock_plan_nav,source_kind="stock-g")
        if month_start:
            self.book.rebalance(self.date,target_sat,native,month_start=True,frozen_gap=frozen_gap,
                planning_satellite_nav=planning_satellite_nav,planning_sequence=planning_sequence,
                funding_plan_id="funding-"+str(self.date.date()))
        for owner,weights in (("core",CORE_WEIGHTS),("satellite",self.market_weights)):
            if owner in self.etf_plans:
                self._freeze_etf(native,owner,weights,index)
        etf = {}
        for owner,plan in self.etf_plans.items():
            if not plan.get("completed",False) and plan["targets"] is not None and index <= plan["last_index"]:
                for symbol,quantity in plan["targets"].items():
                    etf.setdefault(symbol,{})[owner] = quantity
        if etf:
            self._execute_targets(native,etf,side="sell",stage="etf-reductions",planning_nav=None,source_kind="monthly-etf")
        unfinished = self._remaining_reductions(funding,strict=True)+self._remaining_reductions(stock)+self._remaining_reductions(etf)+unresolved_stock_exits
        self.gates.append(dict(trade_date=self.date,month_start=month_start,
            unfinished_reductions=deepcopy(unfinished),buys_blocked=bool(unfinished),funding_sold=sorted(self.funding_sold)))
        if not unfinished:
            if stock:
                self._execute_targets(native,stock,side="buy",stage="stock-buys",planning_nav=stock_plan_nav,source_kind="stock-g")
            if etf:
                self._execute_targets(native,etf,side="buy",stage="etf-buys",planning_nav=None,source_kind="monthly-etf")
        if self.mode == "low_touch":
            self.stock_signal.settle(SleeveView(native,self.book))
        if self.smallcap_market:
            plan=self.etf_plans.get("satellite")
            if plan is not None and plan["targets"] is not None and not plan["completed"]:
                owned={symbol:self.book.owned("satellite",symbol) for symbol in plan["targets"]}
                complete=all(abs(target-owned[symbol]) < 100 and not (target == 0 and owned[symbol])
                    for symbol,target in plan["targets"].items())
                if complete:
                    plan["completed"]=True
                    self.capital_plans.append(dict(trade_date=self.date,observation_date=self.observation,
                        plan_id=plan["plan_id"],sleeve="satellite",planning_nav=plan["planning_nav"],
                        weights=dict(self.market_weights),quote_open=dict(plan.get("quote_open",{})),
                        target_shares=dict(plan["targets"]),freeze_date=plan["freeze_date"],last_index=plan["last_index"],
                        retry_days=None,retry_policy="until-complete-or-next-month",expired=False,status="completed",
                        owned_at_completion=owned,native_sequence_before=self.book.native_sequence,
                        sleeve_cash_sequence_before=self.book.sequence))
        self.book.assert_state(native.state())

    def frames(self):
        return dict(self.book.frames(),target_intents=_audit_frame("target_intents",self.target_intents),
            capital_plans=_audit_frame("capital_plans",self.capital_plans),funding_plans=_audit_frame("funding_plans",self.funding_plans),
            execution_gates=_audit_frame("execution_gates",self.gates),
            stock_signal_targets=_audit_frame("stock_signal_targets",self.stock_signal.snapshots if self.stock_signal else []),
            signal_priming=_audit_frame("signal_priming",getattr(self.stock_signal,"priming_rows",[])))


class CoreStaticAudit:
    """原static H1的单一core归属；不重写原计划、撮合或重试。"""
    def __init__(self, book, bars, calendar, full_calendar):
        self.book = book
        self.calendar = pd.DatetimeIndex(calendar)
        self.full_calendar = pd.DatetimeIndex(full_calendar)
        self.opens = {(pd.Timestamp(row.trade_date),row.symbol.upper()):row.open
                      for row in pd.DataFrame(bars)[["trade_date","symbol","open"]].itertuples(index=False)}
        self.targets, self.pending_since, self.last_index, self.origin = None, None, None, None
        self.target_intents, self.capital_plans = [], []

    def _intents(self, event):
        if self.targets is None:
            return
        date = pd.Timestamp(event["trade_date"])
        before = {symbol:self.book.owned("core",symbol) for symbol in self.book.holdings}
        sells = [symbol for symbol in sorted(before) if before[symbol]-self.targets.get(symbol,0) >= 100
                 or before[symbol] > 0 and self.targets.get(symbol,0) == 0]
        buys = [symbol for symbol,target in self.targets.items() if target-before.get(symbol,0) >= 100]
        expected = event["sequence"] + 1
        for symbol in sells+buys:
            target, owned = self.targets.get(symbol,0),before.get(symbol,0)
            self.target_intents.append(dict(plan_id=self.origin["plan_id"],trade_date=date,
                observation_date=self.origin["observation_date"],sleeve="core",symbol=symbol,
                target_shares=target,owned_before=owned,signed_request=target-owned,
                execution_request_shares=target-owned,stage="native-static",source_kind="native-static-plan",
                planning_nav=self.origin["planning_nav"],expected_native_sequence=expected,
                native_sequence_before=event["sequence"],sleeve_cash_sequence_before=self.book.sequence,
                dispatch_status="anticipated"))
            expected += 1

    def observe(self,event):
        kind,date = event["kind"],pd.to_datetime(event["trade_date"])
        if kind == "before_policy":
            index = self.calendar.get_loc(date)
            first = index == 0 or self.calendar[index-1].to_period("M") != date.to_period("M")
            if first:
                self.targets,self.pending_since,self.last_index = None,date,index+2
                self.book.monthly_targets={"satellite":0.,"core":float(event["state"]["previous_close_nav"])}
            if self.targets is not None:
                self._intents(event)
            elif self.pending_since is not None:
                missing = [symbol for symbol in CORE_WEIGHTS if not _positive(self.opens.get((date,symbol),np.nan))]
                for offset,symbol in enumerate(missing):
                    self.target_intents.append(dict(plan_id="core-"+str(date.to_period("M")),trade_date=date,
                        observation_date=self.full_calendar[self.full_calendar.get_loc(date)-1],sleeve="core",
                        symbol=symbol,target_shares=None,owned_before=self.book.owned("core",symbol),
                        signed_request=0,execution_request_shares=0,stage="native-static-audit",
                        source_kind="native-static-plan",planning_nav=None,
                        expected_native_sequence=event["sequence"]+offset+1,skip_reason="missing-open",
                        native_sequence_before=event["sequence"],sleeve_cash_sequence_before=self.book.sequence,
                        dispatch_status="anticipated"))
        elif kind == "plan_frozen":
            record = event["record"]
            self.targets = dict(record["targets"])
            self.origin = dict(plan_id="core-"+str(date.to_period("M")),
                observation_date=record["observation_date"],planning_nav=record["planning_nav"])
            self.capital_plans.append(dict(self.origin,trade_date=date,sleeve="core",weights=dict(record["weights"]),
                quote_open={symbol:self.opens[(date,symbol)] for symbol in record["weights"]},
                target_shares=dict(self.targets),freeze_date=date,last_index=record["last_index"],retry_days=2,
                expired=False,status="frozen",native_plan_sequence=event["sequence"],
                native_sequence_before=event["sequence"],sleeve_cash_sequence_before=self.book.sequence))
            self._intents(event)
        elif kind == "corporate_action" and event.get("record") is not None:
            record = event["record"]
            if self.targets is not None and record["symbol"] in self.targets:
                self.targets[record["symbol"]] = int(math.floor(self.targets[record["symbol"]]*record["share_multiplier"]+1e-9))
        elif kind == "order":
            record = event["record"]
            if record["requested_shares"] == 0:
                self.book.expect_audit_order(record["symbol"],"core")
            else:
                sign = 1 if record["side"] == "buy" else -1
                self.book.expect_order(record["symbol"],{"core":sign*int(record["requested_shares"])})
        self.book.observe(event)
        if kind == "session_close" and self.pending_since is not None:
            state = event["state"]
            complete = self.targets is not None and all(abs(target-state["positions"].get(symbol,{}).get("shares",0)) < 100
                and not (target == 0 and state["positions"].get(symbol,{}).get("shares",0)) for symbol,target in self.targets.items())
            if complete or self.calendar.get_loc(date) >= self.last_index:
                self.targets,self.pending_since = None,None

    def frames(self):
        return dict(self.book.frames(),target_intents=_audit_frame("target_intents",self.target_intents),
            capital_plans=_audit_frame("capital_plans",self.capital_plans),funding_plans=_audit_frame("funding_plans",[]),
            execution_gates=_audit_frame("execution_gates",[]),stock_signal_targets=_audit_frame("stock_signal_targets",[]),
            signal_priming=_audit_frame("signal_priming",[]))


def monthly_schedule(calendar, full_calendar, weights):
    dates,full = pd.DatetimeIndex(calendar),pd.DatetimeIndex(full_calendar)
    firsts = dates[~dates.to_period("M").duplicated()]
    result = []
    for day in firsts:
        index = full.get_indexer([day])[0]
        if index <= 0:
            raise ValueError("monthly reference needs a prior source session")
        result.append(dict(execution_date=day,observation_date=full[index-1],weights=dict(weights)))
    return result


def run_joint_account(bars, calendar, *, full_calendar, actions=None, market=None, mode="low_touch",
                      phase=0, stock_slippage_bps=30, initial_cash=1000000., lifecycle_events=None,
                      share_credit_events=None, stock_signal=None,market_weights=None,signal_origin=None):
    """显式调用才运行；仅负责一个注册规格，不选择版本、相位或权重。"""
    dates = pd.DatetimeIndex(calendar)
    if mode != "market" and market_weights is not None:
        raise ValueError("market mapping is only available in market mode")
    chosen_market=registered_market_weights(market_weights)
    if signal_origin is not None and (mode != "low_touch" or phase != 0):
        raise ValueError("nominal priming is only registered for original phase0 stock entry")
    if mode == "core":
        chosen = set(CORE_WEIGHTS)
        selected = pd.DataFrame(bars); selected = selected[selected.symbol.str.upper().isin(chosen)]
        events = None if actions is None or len(actions)==0 else pd.DataFrame(actions)[pd.DataFrame(actions).symbol.str.upper().isin(chosen)]
        book = BOOK.CapitalBook({"satellite":0.,"core":1.})
        audit = CoreStaticAudit(book,selected,dates,full_calendar)
        account = STRICT.ACCOUNT.run_account(selected,dates,monthly_schedule(dates,full_calendar,CORE_WEIGHTS),
            actions=events,initial_cash=initial_cash,asset_type="etf",commission=.0003,min_commission=5.,
            slippage=.001,max_adv=.01,cash_rate=0.,cash_dividend_tax=0.,stock_bonus_tax=0.,retry_days=2,
            event_observer=audit.observe)
        account.update(audit.frames()); account["native_events"] = book.native_rows
        return account
    if mode not in {"low_touch","market"}:
        raise ValueError("unregistered joint account mode")
    etfs = set(KNOWN_ETFS)
    stock_symbols = (set(market.symbols) if market is not None else set(pd.DataFrame(bars).symbol.str.upper()))-etfs
    book = BOOK.CapitalBook({"satellite":.2,"core":.8},stock_symbols=stock_symbols)
    if mode == "low_touch" and stock_signal is None:
        if market is None:
            raise ValueError("stock joint account needs the original signal market")
        stock_signal = LowTouchIntents(market,phase=phase,initial_cash=.2*initial_cash,slippage_bps=stock_slippage_bps)
    if signal_origin is not None:
        stock_signal.prime_before(dates[0],signal_origin,nominal_cash=200000.)
    controller = JointController(dates,full_calendar=full_calendar,book=book,stock_signal=stock_signal,mode=mode,
        market_weights=chosen_market if mode == "market" else None)
    selected = pd.DataFrame(bars)
    if mode == "market":
        selected_etfs=set(CORE_WEIGHTS)|set(chosen_market)
        selected = selected[selected.symbol.str.upper().isin(selected_etfs)]
        actions = None if actions is None or len(actions)==0 else pd.DataFrame(actions)[pd.DataFrame(actions).symbol.str.upper().isin(selected_etfs)]
        lifecycle_events,share_credit_events = None,None
        stock_symbols = set()
    overrides = {symbol:dict(asset_type="etf",slippage=.001,max_adv=.01,cash_dividend_tax=0.,stock_bonus_tax=0.)
                 for symbol in etfs if symbol in set(selected.symbol.str.upper())}
    scope = sorted(set(selected.symbol.str.upper()))
    account = STRICT.ACCOUNT.run_account(selected,dates,[],actions=actions,initial_cash=initial_cash,
        asset_type="stock",commission=.0003,min_commission=5.,slippage=stock_slippage_bps/10000.,
        max_adv=.01,cash_rate=0.,cash_dividend_tax=.2,stock_bonus_tax=.2,lifecycle_events=lifecycle_events,
        share_credit_events=share_credit_events,instrument_overrides=overrides,event_observer=controller.observe,
        policy_step=controller,policy_symbols=scope)
    account.update(controller.frames()); account["native_events"] = book.native_rows
    return account
