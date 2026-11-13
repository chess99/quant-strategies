# -*- coding: utf-8 -*-
# ruff: noqa: F403, F405
"""股债黄金 40/40/20：周度偏离检查、有限重试和真实现金预算。"""

import builtins
import math

from jqdata import *


def initialize(context):
    configure(context)


def after_code_changed(context):
    configure(context)


def configure(context):
    set_option('avoid_future_data', True)
    set_option('use_real_price', True)
    # 参数为双边价差，单边约 10bp；限价另限制可接受成交价。
    set_slippage(PriceRelatedSlippage(0.002), type='fund')
    set_order_cost(OrderCost(open_tax=0, close_tax=0,
                            open_commission=0.0003, close_commission=0.0003,
                            close_today_commission=0, min_commission=5), type='fund')
    set_benchmark('000300.XSHG')
    g.weights = {'510300.XSHG': 0.40, '511010.XSHG': 0.40, '518880.XSHG': 0.20}
    g.cash_reserve = 0.005
    g.weight_band = 0.03
    g.min_trade_value = 2000.
    g.commission = 0.0003
    g.minimum_commission = 5.
    g.limit_buffer = 0.002
    defaults = {'first_rebalance': True, 'pending': False, 'targets': {},
                'attempt_date': None, 'attempts': 0, 'seen_callbacks': []}
    schema = 'stock-bond-gold-allocation/1'
    same_strategy = getattr(g, 'allocation_state_schema', None) == schema
    for name, value in defaults.items():
        if not same_strategy or not hasattr(g, name):
            setattr(g, name, value)
    g.allocation_state_schema = schema
    unschedule_all()
    run_daily(rebalance, time='10:30', reference_security='510300.XSHG')
    run_daily(retry_rebalance, time='10:35', reference_security='510300.XSHG')
    run_daily(retry_rebalance, time='10:45', reference_security='510300.XSHG')
    log.info('股债黄金配置已加载；未完成目标和当日回调记录保留')


def finite_positive(value):
    try:
        return math.isfinite(float(value)) and float(value) > 0
    except (ValueError, TypeError):
        return False


def amount(context, code):
    position = context.portfolio.positions.get(code)
    return 0 if position is None else int(position.total_amount)


def snapshot(data, code):
    try:
        return data[code]
    except Exception as error:
        log.error('行情读取失败 %s: %s' % (code, error))
        return None


def first_trading_day_of_week(context):
    today = context.current_dt.date()
    previous = getattr(context, 'previous_date', None)
    if previous is None:
        try:
            days = get_trade_days(end_date=today, count=2)
            previous = days[-2] if len(days) >= 2 else None
        except Exception as error:
            log.error('交易日历读取失败: %s' % error)
    if previous is None:
        return False
    if hasattr(previous, 'date'):
        previous = previous.date()
    return previous.isocalendar()[:2] != today.isocalendar()[:2]


def rebalance(context):
    execute_callback(context, True)


def retry_rebalance(context):
    execute_callback(context, False)


def execute_callback(context, allow_new_plan):
    today = context.current_dt.date()
    if g.attempt_date != today:
        g.attempt_date, g.attempts, g.seen_callbacks = today, 0, []
    slot = context.current_dt.strftime('%H:%M')
    if slot in g.seen_callbacks or g.attempts >= 3:
        return
    g.seen_callbacks.append(slot)
    empty = not builtins.any(int(p.total_amount) > 0
                             for p in context.portfolio.positions.values())
    if not g.pending and not (allow_new_plan and
                              (g.first_rebalance or empty or first_trading_day_of_week(context))):
        return
    g.attempts += 1
    g.pending = True
    try:
        if get_open_orders():
            log.warning('存在未结订单，本次不重复下单')
            return
        data = get_current_data()
        if not g.targets:
            targets = make_targets(context, data)
            if targets is None:
                return
            g.targets = targets
            log.info('冻结本批目标份额: %s' % g.targets)
        if not execute_sells(context, data):
            log.warning('卖出未完成，本次不提交买单')
            return
        if get_open_orders():
            log.warning('卖单仍未结，本次不提交买单')
            return
        execute_buys(context, data)
        g.pending = has_remaining_work(context, data)
        if not g.pending:
            g.targets = {}
            g.first_rebalance = False
            log.info('本批调仓结束；整手、最小金额和现金预算内的尾差保留')
    except Exception as error:
        log.error('调仓失败，保留目标等待后续时段: %s' % error)


def make_targets(context, data):
    total = context.portfolio.total_value
    if not finite_positive(total):
        log.error('组合总资产无效，停止本次调仓')
        return None
    targets = {code: 0 for code, position in context.portfolio.positions.items()
               if int(position.total_amount) > 0 and code not in g.weights}
    force = g.first_rebalance or bool(targets)
    for code, weight in g.weights.items():
        current = snapshot(data, code)
        if current is None or not finite_positive(current.last_price):
            log.warning('目标价格无效，暂不生成本批计划: %s' % code)
            return None
        held = amount(context, code)
        price = float(current.last_price)
        target_value = float(total) * (1 - g.cash_reserve) * weight
        delta_value = target_value - held * price
        drift = abs(delta_value) / float(total)
        if not force and held > 0 and (drift < g.weight_band or
                                      abs(delta_value) < g.min_trade_value):
            targets[code] = held
        else:
            targets[code] = int(target_value / price / 100) * 100
    return targets


def limit_price(data, code, is_buy):
    current = snapshot(data, code)
    if current is None or current.paused or not finite_positive(current.last_price):
        log.warning('暂停交易或价格无效: %s' % code)
        return None
    price = float(current.last_price)
    boundary = current.high_limit if is_buy else current.low_limit
    if not finite_positive(boundary):
        log.warning('涨跌停边界无效: %s' % code)
        return None
    if is_buy and (getattr(current, 'is_st', False) or price >= boundary):
        log.warning('买入受限: %s' % code)
        return None
    if not is_buy and price <= boundary:
        log.warning('卖出受限: %s' % code)
        return None
    # 核心 ETF 最小价位为 0.001；旧仓使用 0.01 的保守有效价位。
    tick = 0.001 if code in g.weights else 0.01
    if is_buy:
        return min(float(boundary), math.ceil(price * (1 + g.limit_buffer) / tick) * tick)
    return max(float(boundary), math.floor(price * (1 - g.limit_buffer) / tick) * tick)


def submit(code, quantity, price):
    result = order(code, quantity, style=LimitOrderStyle(price))
    if result is None:
        log.warning('订单被拒 %s: %d' % (code, quantity))
        return False
    filled = int(getattr(result, 'filled', 0))
    if filled < abs(quantity):
        log.warning('订单未全成 %s: %d/%d' % (code, filled, abs(quantity)))
        return False
    return True


def execute_sells(context, data):
    complete = True
    for code, target in g.targets.items():
        held = amount(context, code)
        if held <= target:
            continue
        if target > 0 and held - target < 100:
            continue
        position = context.portfolio.positions[code]
        price = limit_price(data, code, False)
        if price is None:
            complete = False
            continue
        quantity = min(held - target, int(position.closeable_amount))
        if target > 0:
            quantity = quantity // 100 * 100
        if quantity <= 0:
            log.warning('可卖份额不足: %s' % code)
            complete = False
            continue
        if target > 0 and quantity * float(data[code].last_price) < g.min_trade_value:
            continue
        if not submit(code, -quantity, price) or quantity < held - target:
            complete = False
    return complete


def cash_budget(context):
    total = float(context.portfolio.total_value)
    cash = float(context.portfolio.available_cash)
    if not math.isfinite(total) or not math.isfinite(cash):
        raise ValueError('可用现金或组合资产无效')
    return max(0., cash - total * g.cash_reserve)


def purchase_cost(quantity, price):
    value = quantity * price
    return value + max(g.minimum_commission, value * g.commission)


def minimum_buy_quantity(price):
    return max(100, int(math.ceil(g.min_trade_value / price / 100.)) * 100)


def execute_buys(context, data):
    needs = []
    for code, target in g.targets.items():
        quantity = (target - amount(context, code)) // 100 * 100
        if quantity <= 0:
            continue
        price = limit_price(data, code, True)
        if price is not None and quantity * price >= g.min_trade_value:
            needs.append((code, quantity, price))
    required = builtins.sum(purchase_cost(quantity, price) for _, quantity, price in needs)
    scale = min(1., cash_budget(context) / required) if required > 0 else 0.
    for code, wanted, price in needs:
        quantity = int(wanted * scale / 100) * 100
        # 比例缩量若低于最小金额，允许先完成一笔可负担的合法订单。
        quantity = min(wanted, max(quantity, minimum_buy_quantity(price)))
        budget = cash_budget(context)
        while quantity > 0 and purchase_cost(quantity, price) > budget:
            quantity -= 100
        if quantity * price >= g.min_trade_value:
            submit(code, quantity, price)


def has_remaining_work(context, data):
    if get_open_orders():
        return True
    for code, target in g.targets.items():
        delta = target - amount(context, code)
        if delta == 0:
            continue
        current = snapshot(data, code)
        if current is None or not finite_positive(current.last_price):
            return True
        if delta < 0:
            if target == 0 or (-delta >= 100 and -delta * current.last_price >= g.min_trade_value):
                return True
        elif delta >= 100 and delta * current.last_price >= g.min_trade_value:
            price = limit_price(data, code, True)
            if price is None or (minimum_buy_quantity(price) <= delta and
                                 purchase_cost(minimum_buy_quantity(price), price) <= cash_budget(context)):
                return True
    return False
