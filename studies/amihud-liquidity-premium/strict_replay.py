"""冻结 Amihud 原信号/每日计划，以成熟原始价股票账户回放。

不复制或修改平台 prepare/execute；仅适配其上下文、状态快照与即时目标订单。
调用方须交付经过独立审查的原始行情、公司行动和生命周期输入。本模块的账本
验算不证明来源完整或史实准确，亦不将旧本地账户净值作为新账户的信号预算。
日线仅执行一次开盘代理；平台09:35重试不由日线数据虚构。
"""

import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quant_research.data.security_master import normalize_symbol, to_joinquant_symbol


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


RESEARCH = _load("amihud_strict_signal_sources", HERE / "research.py")
ACCOUNT = _load("amihud_strict_stock_account", ROOT / "studies/personal-active-quant/account.py")
MARKET_AUDIT = _load("amihud_strict_market_audit", ROOT / "studies/personal-active-quant/h1_market.py")
VALIDATE = _load("amihud_strict_account_validation", ROOT / "studies/personal-active-quant/h1_validate.py")
VARIANTS = ("baseline", "low_touch")
PHASES = (0, 5, 10, 15, 20, 25)


class StrictReplayInputError(ValueError):
    """输入/独立验账失败，只携带定位信息，不交付失败账户净值。"""

    def __init__(self, reason, **details):
        self.audit = dict(reason=reason, **details)
        super().__init__(reason)


def frozen_cases():
    """原主比较：两版本各六相位，统一100万元与15bp单边滑点。"""
    return [dict(name=variant + "__phase-" + str(phase), variant=variant, phase=phase)
            for variant in VARIANTS for phase in PHASES]


class _PortfolioView:
    def __init__(self, initial_cash):
        self.initial_cash = initial_cash
        self.account = None
        self.phase = "before_open"

    @property
    def positions(self):
        if self.account is None:
            return {}
        return {to_joinquant_symbol(symbol): SimpleNamespace(
                    total_amount=position["shares"], closeable_amount=position["available"])
                for symbol, position in self.account.positions().items() if position["shares"] > 0}

    @property
    def available_cash(self):
        return self.initial_cash if self.account is None else self.account.cash()

    @property
    def total_value(self):
        if self.account is None:
            return self.initial_cash
        return (self.account.previous_close_nav if self.phase == "before_open"
                else self.account.open_value())


def _number(value):
    return np.nan if value is None or pd.isna(value) else float(value)


def _flag(value, missing):
    return missing if value is None or pd.isna(value) else bool(value)


class FrozenAmihudPolicy:
    """有状态的原策略适配器；每个账户实例有独立 g 与每日补位/未完成计划。"""

    def __init__(self, market, *, variant="baseline", phase=0, initial_cash=1_000_000.,
                 slippage_bps=15, execution_delay_sessions=0):
        if (variant not in VARIANTS or isinstance(phase, (bool, np.bool_))
                or not isinstance(phase, (int, np.integer)) or phase not in PHASES):
            raise ValueError("strict replay requires a registered frozen variant and phase")
        if not np.isfinite(initial_cash) or initial_cash <= 0 or slippage_bps not in (15, 30, 50):
            raise ValueError("invalid capital or unregistered slippage stress")
        if (isinstance(execution_delay_sessions, (bool, np.bool_))
                or not isinstance(execution_delay_sessions, (int, np.integer))
                or execution_delay_sessions not in (0, 1, 2)):
            raise ValueError("execution delay requires a registered integer")
        self.execution_delay_sessions = int(execution_delay_sessions)
        self.first_execution_index = None
        self.market, self.variant, self.phase = market, variant, int(phase)
        self.calendar = pd.DatetimeIndex(market.calendar).normalize()
        if (self.calendar.empty or self.calendar.has_duplicates
                or not self.calendar.is_monotonic_increasing):
            raise ValueError("signal market calendar must be unique and increasing")
        self.model = RESEARCH.load_models()[variant]
        self.model.ONE_WAY_SLIPPAGE = slippage_bps / 10000.
        self.view = _PortfolioView(float(initial_cash))
        self.context = SimpleNamespace(portfolio=self.view, current_dt=None, previous_date=None)
        self.sessions = 0
        self.last_date = None
        self.signals, self.trace, self.target_requests = [], [], []
        self.errors, self.blocked_sell_days = [], set()
        model = self.model
        model.g = SimpleNamespace()
        model.log = SimpleNamespace(info=lambda *args: None, warn=self._warning, error=self._error)
        for name in ("set_option", "set_benchmark", "set_slippage", "run_daily", "cancel_order"):
            setattr(model, name, lambda *args, **kwargs: None)
        model.PriceRelatedSlippage = lambda value: value
        # 日线即时成交代理没有跨时点挂单；原pending/completed仍由原execute管理。
        model.get_open_orders = lambda: {}
        model.record = lambda **kwargs: None
        model.get_trade_days = self._trade_days
        model.load_cross_section = market.cross
        model.daily_status = market.status
        model.get_current_data = self._snapshots
        model.order_target = self._order_target
        model.initialize(self.context)

    def _trade_days(self, start_date=None, end_date=None, count=None):
        dates = self.calendar
        if start_date is not None:
            dates = dates[dates >= pd.Timestamp(start_date)]
        if end_date is not None:
            dates = dates[dates <= pd.Timestamp(end_date)]
        return dates[-count:] if count is not None else dates

    def _warning(self, *args):
        if "减仓尚未完成" in str(args):
            self.blocked_sell_days.add(self.last_date)

    def _error(self, *args):
        # 不将底层异常中可能出现的个人路径写进结果证据。
        self.errors.append(dict(trade_date=self.last_date, error_type=type(args[-1]).__name__))

    def _snapshots(self):
        policy = self

        class Snapshots(dict):
            def __missing__(self, code):
                quote = policy.view.account.quote(normalize_symbol(code))
                known = _flag(quote.get("state_known"), True)
                snapshot = SimpleNamespace(last_price=_number(quote.get("open")),
                    paused=_flag(quote.get("paused"), True) or not known,
                    is_st=_flag(quote.get("is_st"), True),
                    high_limit=_number(quote.get("high_limit")), low_limit=_number(quote.get("low_limit")))
                self[code] = snapshot
                return snapshot

        return Snapshots()

    def _order_target(self, code, target):
        symbol = normalize_symbol(code)
        self.target_requests.append(dict(trade_date=self.last_date,
            observation_date=pd.Timestamp(self.context.previous_date), symbol=symbol,
            target_shares=target, held_before=self.view.account.positions().get(symbol, {}).get("shares", 0)))
        return self.view.account.order_target(symbol, target, observation_date=self.context.previous_date)

    def __call__(self, date, account):
        date = pd.Timestamp(date).normalize()
        index = self.calendar.get_indexer([date])[0]
        if index <= 0 or (self.last_date is not None and date <= self.last_date):
            raise ValueError("strict policy requires increasing sessions with a preceding observation")
        self.last_date, self.view.account = date, account
        self.view.phase = "before_open"
        self.context.current_dt = date + pd.Timedelta(hours=8, minutes=50)
        self.context.previous_date = self.calendar[index - 1].date()
        active = self.sessions >= self.phase
        self.sessions += 1
        if active:
            previous_rebalance = self.model.g.last_rebalance
            previous_names = list(self.model.g.names)
            error_count = len(self.errors)
            self.model.prepare(self.context)
            if len(self.errors) > error_count:
                raise StrictReplayInputError("original-policy-input-failure", variant=self.variant,
                    trade_date=date.date().isoformat(), error_type=self.errors[-1]["error_type"])
            if self.model.g.last_rebalance != previous_rebalance:
                self.signals.append(dict(trade_date=date, observation_date=pd.Timestamp(self.context.previous_date),
                    names="|".join(self.model.g.names), target_weight_sum=sum(self.model.g.target_weights.values())))
            if (self.model.g.last_rebalance != previous_rebalance
                    or self.model.g.names != previous_names):
                self.first_execution_index = index + self.execution_delay_sessions
            self.view.phase = "open"
            self.context.current_dt = date + pd.Timedelta(hours=9, minutes=30)
            if self.first_execution_index is None or index >= self.first_execution_index:
                self.model.execute(self.context)
        state = self.model.g
        self.trace.append(dict(trade_date=date, observation_date=pd.Timestamp(self.context.previous_date),
            active=active, names=list(state.names), ranking=list(state.ranking),
            pending=bool(state.pending), data_ok=bool(state.data_ok), plan_nav=state.plan_nav,
            target_weights=dict(state.target_weights), completed=list(state.completed),
            first_execution_index=self.first_execution_index,
            target_shares=None if state.target_shares is None else dict(state.target_shares)))


def run_strict_replay(market, bars, calendar, *, variant="baseline", phase=0, actions=None,
                      lifecycle_events=None, initial_cash=1_000_000., slippage_bps=15,
                      cash_dividend_tax=0., stock_bonus_tax=.20):
    """原策略、lag20成交容量、严格权益账户及独立验账；不自动选择输入版本。

    market只供原观察日全主板cross/status；bars提供已核验的原始价/股数及开盘状态，
    必须保留执行开始前20条真实行情。actions的现金须为毛额，税由账户独立预留。
    税率/现金/滑点参数属于已登记压力实验，改变参数不替换原主比较结果。
    """
    policy = FrozenAmihudPolicy(market, variant=variant, phase=phase, initial_cash=initial_cash,
                                slippage_bps=slippage_bps)
    parameters = dict(initial_cash=initial_cash, commission=.0003, min_commission=5.,
        slippage=slippage_bps / 10000., max_adv=.01, cash_rate=0., asset_type="stock",
        cash_dividend_tax=cash_dividend_tax, stock_bonus_tax=stock_bonus_tax)
    result = ACCOUNT.run_account(bars, calendar, [], actions=actions, lifecycle_events=lifecycle_events,
        policy_step=policy, policy_symbols=market.symbols, **parameters)
    quote_audit = MARKET_AUDIT.audit_executed_quote_validity(result["trades"], bars)
    if not quote_audit.empty:
        raise StrictReplayInputError("executed-quote-invalid", invalid_fills=len(quote_audit),
                                     reasons=sorted(quote_audit.reason.unique()))
    # 独立验账只读账户导出；不调用撮合函数重算第二条净值。
    with tempfile.TemporaryDirectory(prefix="amihud-account-audit-") as folder:
        for name in ("equity", "trades", "cash", "holdings", "actions", "receivables", "lifecycle"):
            result[name].to_csv(Path(folder) / (name + ".csv"), index=False)
        validation = VALIDATE.validate_account(folder, parameters=parameters,
            expected_metrics=result["metrics"], raw_bars=bars, require_full=True)
    validation["account_id"] = variant + "__phase-" + str(phase)
    if not validation["all_passed"]:
        raise StrictReplayInputError("independent-account-validation-failed", validation=validation)
    result.update(signals=pd.DataFrame(policy.signals, columns=["trade_date", "observation_date", "names", "target_weight_sum"]),
        policy_trace=pd.DataFrame(policy.trace), target_requests=pd.DataFrame(policy.target_requests),
        executed_quote_audit=quote_audit, validation=validation,
        replay_contract=dict(variant=variant, phase=phase, **parameters,
            signal_source=RESEARCH.source_path(variant).relative_to(ROOT).as_posix(),
            signal_functions="original prepare/execute; no signal or holding-parameter overrides",
            signal_observation="execution t uses original cross at t-1; original cap_lag remains t-2",
            daily_fill_max_adv=.01, liquidity_budget="lagged 20-observation raw-volume median in current share units",
            target_money_cap="original 1% of observation median amount; separate from fill cap",
            intraday_executions_per_session=1, source_input_acceptance="caller responsibility; not established by ledger validation"))
    return result
