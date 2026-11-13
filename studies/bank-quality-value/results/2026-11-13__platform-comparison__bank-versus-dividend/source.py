"""512890持有：银行配置研究的聚宽被动对照。"""
# ruff: noqa: F403, F405
import builtins
import math
from jqdata import *

ETF = "512890.XSHG"
EXPOSURE = .98
COMMISSION = .0003
SLIPPAGE = .0005
MIN_FEE = 5.0
RETRY_DAYS = 5


def initialize(context):
    set_option("use_real_price", True)
    set_option("avoid_future_data", True)
    set_benchmark(ETF)
    set_slippage(PriceRelatedSlippage(2 * SLIPPAGE), type="fund")
    set_order_cost(OrderCost(open_tax=0, close_tax=0,
        open_commission=COMMISSION, close_commission=COMMISSION,
        min_commission=MIN_FEE), type="fund")
    g.finished = False
    g.goal = None
    g.attempts = 0
    g.reserve = context.portfolio.total_value * (1 - EXPOSURE)
    run_daily(execute, time="open")
    run_daily(diagnostics, time="after_close")


def affordable_shares(cash, price):
    if not math.isfinite(price) or price <= 0:
        return 0
    execution_price = price * (1 + SLIPPAGE)
    shares = int(max(cash - MIN_FEE, 0) / (execution_price * (1 + COMMISSION)) / 100) * 100
    return shares


def execute(context):
    if g.finished:
        return
    g.attempts += 1
    portfolio = context.portfolio
    current_data = get_current_data()
    snapshot = current_data[ETF]
    price = float(snapshot.last_price)
    valid = (not snapshot.paused and math.isfinite(price) and price > 0
             and math.isfinite(float(snapshot.high_limit)) and price < snapshot.high_limit)
    if valid:
        if g.goal is None:
            g.goal = affordable_shares(portfolio.total_value * EXPOSURE, price)
            if g.goal <= 0:
                raise RuntimeError("初始资金不足以建立整手ETF持仓")
        held = int(portfolio.positions[ETF].total_amount) if ETF in portfolio.positions else 0
        missing = int(max(g.goal - held, 0) / 100) * 100
        available = affordable_shares(max(portfolio.available_cash - g.reserve, 0), price)
        amount = min(missing, available)
        if amount > 0:
            order(ETF, amount)
        held = int(portfolio.positions[ETF].total_amount) if ETF in portfolio.positions else 0
        if held >= g.goal:
            g.finished = True
            log.info("PASSIVE_HOLD %s shares=%s cash=%s" % (context.current_dt, held,
                                                          portfolio.available_cash))
    if g.attempts >= RETRY_DAYS and not g.finished:
        held = int(portfolio.positions[ETF].total_amount) if ETF in portfolio.positions else 0
        if held <= 0:
            raise RuntimeError("五个交易日内未能建立ETF持仓")
        g.finished = True
        log.warn("初始建仓窗口结束，保留实际持仓: %s" % held)


def diagnostics(context):
    portfolio = context.portfolio
    record(exposure=1 - portfolio.available_cash / portfolio.total_value,
           holdings=len(portfolio.positions))
