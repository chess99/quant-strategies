"""Amihud 流动性溢价：自包含聚宽研究策略。

行情形状处理及订单执行参考 alpha-forge 的聚宽适配；复用记录见研究目录 provenance.json。
当期净值预算、流动性额度、行业资金上限及验证标准由本策略族独立定义。
"""

# ruff: noqa: F403, F405
import builtins
import datetime
import math
import re
import numpy as np
import pandas as pd
from jqdata import *

VARIANT_ID = "momentum_filter"
USE_LOW_TOUCH = True
USE_MOMENTUM_FILTER = True
USE_INDUSTRY_CAP = False
USE_LIQUIDITY_TILT = False
N_HOLDINGS = 10
HOLD_SESSIONS = 30
INVESTED = 0.98
LOOKBACK = 20
MIN_CROSS = 40
MIN_LISTED_SESSIONS = 120
MIN_MEDIAN_MONEY = 20_000_000.0
MAX_POSITION_TO_MEDIAN_AMOUNT = 0.01
MAX_INDUSTRY_SLEEVE_WEIGHT = 0.20
BATCH_SIZE = 150
ONE_WAY_SLIPPAGE = 0.0015
COMMISSION = 0.0003
MIN_COMMISSION = 5
INDUSTRY_K = 2
WEIGHT_RATIO_CAP = 1.5
VERBOSE_LOGS = False


def initialize(context):
    set_option("use_real_price", True)
    set_option("avoid_future_data", True)
    set_benchmark("000905.XSHG")
    set_slippage(PriceRelatedSlippage(2 * ONE_WAY_SLIPPAGE), type="stock")
    g.initial_capital = float(context.portfolio.total_value)
    g.names = []
    g.ranking = []
    g.features = {}
    g.last_rebalance = None
    g.last_observation = None
    g.target_weights = {}
    g.target_shares = None
    g.pending = False
    g.diag = {}
    g.data_ok = False
    g.completed = []
    g.execution_day = None
    g.plan_nav = None
    run_daily(prepare, time="before_open")
    run_daily(execute, time="open")
    run_daily(execute, time="09:35")
    run_daily(report, time="after_close")


def before_trading_start(context):
    # 股票卖出印花税按历史生效日切换；过户费需在平台成交单中单列核验。
    stamp = 0.0005 if context.current_dt.date() >= datetime.date(2023, 8, 28) else 0.001
    set_order_cost(
        OrderCost(
            open_tax=0,
            close_tax=stamp,
            open_commission=COMMISSION,
            close_commission=COMMISSION,
            min_commission=MIN_COMMISSION,
        ),
        type="stock",
    )


def chunks(values):
    for start in range(0, len(values), BATCH_SIZE):
        yield values[start : start + BATCH_SIZE]


def normalize_prices(raw):
    if raw is None or raw.empty:
        raise ValueError("行情批次为空")
    frame = raw.copy()
    if "time" not in frame.columns or "code" not in frame.columns:
        frame = frame.reset_index()
    for name in ("day", "date", "datetime", "index"):
        if "time" not in frame.columns and name in frame.columns:
            frame = frame.rename(columns={name: "time"})
    if not builtins.all(name in frame.columns for name in ("time", "code", "close")):
        raise ValueError(f"行情缺少time/code/close: {list(frame.columns)}")
    frame["time"] = pd.to_datetime(frame["time"]).dt.normalize()
    return frame.sort_values(["code", "time"]).drop_duplicates(["code", "time"], keep="last")


def finite(values):
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def status_frame(raw, observation):
    """只计算每日补位所需状态；窗口仍取最近20行，不用缺值补齐。"""
    frame = normalize_prices(raw)
    on = pd.Timestamp(observation).normalize()
    frame = frame.loc[frame["time"] <= on]
    recent = frame.groupby("code", sort=True).tail(LOOKBACK).copy()
    if recent.empty:
        return pd.DataFrame()
    recent["money"] = finite(recent["money"])
    grouped = recent.groupby("code", sort=True)
    stats = grouped["money"].agg(["size", "count", "median"])
    last = grouped.tail(1).set_index("code").sort_index()
    result = last[["close"]].astype(float).copy()
    result["amount_med20"] = stats["median"]
    result["eligible"] = (
        stats["size"].eq(LOOKBACK)
        & stats["count"].eq(LOOKBACK)
        & stats["median"].ge(MIN_MEDIAN_MONEY)
        & last["money"].gt(0)
        & result["close"].gt(0)
        & ~last["paused"].fillna(True).astype(bool)
    )
    up, down = last["high_limit"].astype(float), last["low_limit"].astype(float)
    result["tradable"] = (
        result["eligible"]
        & up.gt(0)
        & down.gt(0)
        & result["close"].gt(down)
        & result["close"].lt(up)
    )
    return result.loc[last["time"].eq(on)]


def calculate_factors(raw, adjusted, turnover, observation):
    """原始money/触板，与复权收益分开；缺任何窗口值则不凑满指标。"""
    raw = normalize_prices(raw)
    adjusted = normalize_prices(adjusted)
    on = pd.Timestamp(observation).normalize()
    raw = raw[raw["time"] <= on]
    adjusted = adjusted[adjusted["time"] <= on]
    adjusted_groups = {
        code: part.set_index("time")["close"] for code, part in adjusted.groupby("code")
    }
    turn_groups = {}
    if turnover is not None and not turnover.empty:
        turn = turnover.copy()
        if "code" not in turn.columns:
            turn = turn.reset_index()
        time_col = "day" if "day" in turn.columns else "time"
        if time_col not in turn.columns or "turnover_ratio" not in turn.columns:
            raise ValueError(f"历史换手率返回形状不支持: {list(turn.columns)}")
        turn[time_col] = pd.to_datetime(turn[time_col]).dt.normalize()
        turn = turn[turn[time_col] <= on].drop_duplicates(["code", time_col], keep="last")
        turn_groups = {
            code: part.set_index(time_col)["turnover_ratio"] for code, part in turn.groupby("code")
        }
    rows = []
    for code, part in raw.groupby("code", sort=True):
        part = part.sort_values("time").tail(22).set_index("time")
        if part.empty or part.index[-1] != on:
            continue
        last = part.iloc[-1]
        recent = part.tail(LOOKBACK)
        money = finite(recent["money"])
        volume = finite(recent["volume"]) if "volume" in recent else pd.Series(dtype=float)
        adj = finite(adjusted_groups.get(code, pd.Series(dtype=float)).reindex(part.index))
        returns = adj.pct_change(fill_method=None).tail(LOOKBACK)
        turn = finite(turn_groups.get(code, pd.Series(dtype=float)).reindex(recent.index))
        enough = len(recent) == LOOKBACK
        ami = (returns / money.replace(0, np.nan)).abs()
        mean_turn = float(turn.mean()) if enough and turn.notna().all() else np.nan
        mean_volume = float(volume.mean()) if enough and len(volume) == LOOKBACK else np.nan
        upper = finite(recent["high_limit"])
        hits = finite(recent["high"]).ge(upper * 0.999) & upper.gt(0)
        close = float(last["close"])
        up, down = float(last["high_limit"]), float(last["low_limit"])
        paused = pd.isna(last["paused"]) or bool(last["paused"])
        eligible = (
            enough
            and money.notna().all()
            and money.gt(0).all()
            and float(money.median()) >= MIN_MEDIAN_MONEY
            and float(money.iloc[-1]) > 0
            and close > 0
            and not paused
        )
        tradable = eligible and up > 0 and down > 0 and down < close < up
        amihud = float(ami.mean()) if len(ami) == LOOKBACK and ami.notna().all() else np.nan
        turn_cv = float(turn.std(ddof=1) / mean_turn) if mean_turn > 0 else np.nan
        vol_cv = (
            float(volume.std(ddof=1) / mean_volume)
            if mean_volume > 0 and volume.notna().all()
            else np.nan
        )
        if "open" in part.columns:
            adj_open = finite(part["open"]) * adj / finite(part["close"]).replace(0, np.nan)
            overnight = (adj_open / adj.shift(1) - 1).tail(5)
            ovm = (
                float(overnight.mean())
                if len(overnight) == 5 and overnight.notna().all()
                else np.nan
            )
        else:
            ovm = np.nan
        mom21 = (
            float(adj.iloc[-1] / adj.iloc[-22] - 1)
            if len(adj) >= 22 and adj.notna().all()
            else np.nan
        )
        rows.append(
            {
                "code": code,
                "close": close,
                "eligible": bool(eligible),
                "tradable": bool(tradable),
                "amihud": amihud,
                "turn_cv": turn_cv,
                "vol_cv": vol_cv,
                "limit_freq": float(hits.mean())
                if enough
                and upper.notna().all()
                and upper.gt(0).all()
                and finite(recent["high"]).notna().all()
                else np.nan,
                "amount_med20": float(money.median()),
                "ovm": ovm,
                "mom21": mom21,
            }
        )
    return pd.DataFrame(rows).set_index("code") if rows else pd.DataFrame()


def raw_prices(codes, observation, status_only=False):
    frames = []
    fields = ["open", "close", "high", "high_limit", "low_limit", "money", "volume", "paused"]
    if status_only:
        fields = ["close", "high_limit", "low_limit", "money", "paused"]
    for batch in chunks(codes):
        raw = get_price(
            batch,
            end_date=observation,
            count=22,
            frequency="daily",
            fields=fields,
            fq=None,
            panel=False,
            skip_paused=False,
            fill_paused=False,
        )
        frames.append(normalize_prices(raw))
    return pd.concat(frames, ignore_index=True)


def historical_st(codes, observation):
    values = {}
    for batch in chunks(codes):
        frame = get_extras("is_st", batch, end_date=observation, count=1, df=True)
        if frame is None or frame.empty or pd.Timestamp(frame.index[-1]).date() != observation:
            raise ValueError("历史ST批次缺失或日期陈旧")
        for code in batch:
            value = frame[code].iloc[-1] if code in frame.columns else np.nan
            values[code] = None if pd.isna(value) else bool(value)
    return values


def industry_labels(codes, observation):
    labels = {}
    for batch in chunks(codes):
        result = get_industry(batch, date=observation)
        for code in batch:
            label = "UNK"
            for key in ("zjw", "zjw_l2", "zjw_l1"):
                item = result.get(code, {}).get(key, {})
                value = str(item.get("industry_code", "")).upper()
                match = re.match(r"^([A-Z]\d{2})", value)
                if match:
                    label = match.group(1)
                    break
            labels[code] = label
    if builtins.sum(label != "UNK" for label in labels.values()) < 0.95 * len(codes):
        raise ValueError("证监会大类覆盖不足95%，不擅自改用申万；请将日志交回核对接口")
    return labels


def load_cross_section(observation):
    universe = get_all_securities(types=["stock"], date=observation)
    codes = sorted((code for code in universe.index if code.startswith(("60", "00"))))
    if len(codes) < MIN_CROSS:
        raise ValueError("历史主板股票池过小")
    sessions = get_trade_days(end_date=observation, count=MIN_LISTED_SESSIONS)
    if len(sessions) < MIN_LISTED_SESSIONS:
        raise ValueError("上市交易日热身不足")
    cutoff = pd.Timestamp(sessions[0]).date()
    lag_date = pd.Timestamp(get_trade_days(end_date=observation, count=2)[0]).date()
    (caps, turns, adjusted) = ([], [], [])
    for batch in chunks(codes):
        q = query(valuation.code, valuation.circulating_market_cap, valuation.market_cap).filter(
            valuation.code.in_(batch)
        )
        frame = get_fundamentals(q, date=lag_date)
        if frame is None or frame.empty:
            raise ValueError("历史市值批次为空")
        caps.append(frame)
        q_turn = query(valuation.code, valuation.turnover_ratio).filter(valuation.code.in_(batch))
        frame = get_fundamentals_continuously(
            q_turn, end_date=observation, count=LOOKBACK, panel=False
        )
        if frame is None or frame.empty:
            raise ValueError("历史换手率批次为空")
        turns.append(frame)
        frame = get_price(
            batch,
            end_date=observation,
            count=22,
            frequency="daily",
            fields=["close"],
            fq="pre",
            panel=False,
            skip_paused=False,
            fill_paused=False,
        )
        adjusted.append(normalize_prices(frame))
    raw = raw_prices(codes, observation)
    frame = calculate_factors(
        raw,
        pd.concat(adjusted, ignore_index=True),
        pd.concat(turns, ignore_index=True) if turns else None,
        observation,
    )
    if len(frame) < 0.95 * len(codes):
        raise ValueError("当日行情覆盖不足95%，保留旧仓，不清空目标")
    caps = pd.concat(caps, ignore_index=True).drop_duplicates("code").set_index("code")
    cap = finite(caps["circulating_market_cap"]).where(
        finite(caps["circulating_market_cap"]) > 0, finite(caps["market_cap"])
    )
    frame["cap_lag"] = cap.reindex(frame.index) * 100000000.0
    st = historical_st(codes, observation)
    if builtins.sum((value is not None for value in st.values())) < 0.95 * len(codes):
        raise ValueError("历史ST覆盖不足95%")
    listed = {
        code: pd.Timestamp(universe.loc[code, "start_date"]).date() <= cutoff for code in codes
    }
    legal = pd.Series(
        {code: st.get(code) is False and listed.get(code, False) for code in frame.index}
    )
    frame["eligible"] &= legal
    frame["tradable"] &= legal
    frame["code"] = frame.index
    if USE_MOMENTUM_FILTER or USE_INDUSTRY_CAP:
        frame["industry"] = pd.Series(industry_labels(codes, observation))
        count = frame.groupby("industry")["mom21"].transform("count")
        mean = frame.groupby("industry")["mom21"].transform("mean")
        frame["irm"] = (frame["mom21"] - mean).where(count >= 5)
    return frame.reset_index(drop=True)


def rank_amihud(frame):
    required = ["code", "eligible", "tradable", "cap_lag", "amihud", "turn_cv"]
    if not builtins.all(column in frame for column in required):
        raise ValueError("选股截面缺少必需字段")
    if frame["code"].duplicated().any():
        raise ValueError("选股截面证券代码重复")
    cap = finite(frame["cap_lag"])
    legal = frame["eligible"].fillna(False).astype(bool) & cap.gt(0)
    cap_pct = cap.loc[legal].rank(pct=True, method="average")
    base = (
        cap_pct.reindex(frame.index).between(0.1, 0.4)
        & frame["tradable"].fillna(False).astype(bool)
        & finite(frame["amihud"]).notna()
        & finite(frame["turn_cv"]).notna()
    )
    diag = {"base": int(base.sum()), "premium": 0, "kept": 0}
    if diag["base"] < MIN_CROSS:
        return [], diag
    part = frame.loc[base]
    keep = finite(part["turn_cv"]).rank(pct=True, method="average") <= 0.6
    keep &= finite(part["amihud"]).rank(pct=True, method="average").between(0.5, 0.9)
    part = part.loc[keep]
    diag["premium"] = len(part)
    if USE_LOW_TOUCH:
        freq = finite(part["limit_freq"])
        part = part.loc[freq.rank(pct=True, method="average") <= 2.0 / 3]
    if USE_MOMENTUM_FILTER:
        # 两项分位均在相同母集计算，最后求交。
        ovm = finite(part["ovm"]).rank(pct=True, method="average") > 1.0 / 3
        irm = finite(part["irm"]).rank(pct=True, method="average") > 1.0 / 3
        part = part.loc[ovm & irm]
    diag["kept"] = len(part)
    return score_ranking(part, "amihud", 1), diag


def score_ranking(part, column, sign):
    if len(part) < MIN_CROSS:
        return []
    scored = part[["code", column]].copy()
    scored["_score"] = finite(scored[column]) * sign
    scored = scored.dropna(subset=["_score"])
    if len(scored) < MIN_CROSS or scored["_score"].nunique() < 2:
        return []
    # 排序无需标准化；避免绝对方差阈值随成交额单位改变信号。
    return list(
        scored.sort_values(["_score", "code"], ascending=[False, True], kind="mergesort")["code"]
    )


def pick_initial(ranking, prices, n, slot_budget):
    # 只考虑前N名；买不起该名额留现金，不以便宜的第N+1名替换。
    return [
        code
        for code in ranking[:n]
        if prices.get(code, np.nan) > 0 and prices[code] * 100 <= slot_budget + 1e-9
    ]


def bounded_ranking(ranking, features):
    if not USE_INDUSTRY_CAP:
        return list(ranking[:N_HOLDINGS])
    picked, counts = [], {}
    for code in ranking:
        industry = features[code].get("industry", "UNK")
        if counts.get(industry, 0) >= INDUSTRY_K:
            continue
        picked.append(code)
        counts[industry] = counts.get(industry, 0) + 1
        if len(picked) == N_HOLDINGS:
            break
    return picked


def refill_names(current, ranking, features, slot_budget):
    names, counts = [], {}
    for code in current:
        row = features.get(code, {})
        if not row.get("tradable", False):
            continue
        industry = row.get("industry", "UNK")
        if USE_INDUSTRY_CAP and counts.get(industry, 0) >= INDUSTRY_K:
            continue
        names.append(code)
        counts[industry] = counts.get(industry, 0) + 1
    unused = [code for code in ranking if code not in names]
    for _ in range(max(0, N_HOLDINGS - len(names))):
        while unused:
            code = unused.pop(0)
            row = features.get(code, {})
            if not row.get("tradable", False):
                continue
            industry = row.get("industry", "UNK")
            if USE_INDUSTRY_CAP and counts.get(industry, 0) >= INDUSTRY_K:
                continue
            if row["close"] * 100 > slot_budget + 1e-9:
                break
            names.append(code)
            counts[industry] = counts.get(industry, 0) + 1
            break
    return names


def allocation_weights(names, features, nav):
    """返回风险预算内权重；空槽与所有风险削减均留现金。"""
    if not names or not math.isfinite(nav) or nav <= 0:
        return {}
    scores = pd.Series(1.0, index=names)
    if USE_LIQUIDITY_TILT:
        amounts = pd.Series({code: features[code].get("amount_med20", np.nan) for code in names})
        scores = (0.5 + amounts.rank(pct=True, method="average")).fillna(0.5)
        low, high = float(scores.min()), float(scores.max())
        if high > low * WEIGHT_RATIO_CAP:
            scores = low + (scores - low) * (low * (WEIGHT_RATIO_CAP - 1) / (high - low))
    weights = scores / float(scores.sum()) * len(names) / N_HOLDINGS
    for code in names:
        amount = features[code].get("amount_med20", np.nan)
        if not math.isfinite(float(amount)) or amount <= 0:
            raise ValueError("目标缺少有效成交额，暂停生成配置")
        weights.loc[code] = min(
            weights.loc[code], MAX_POSITION_TO_MEDIAN_AMOUNT * amount / (nav * INVESTED)
        )
    if USE_INDUSTRY_CAP:
        groups = {}
        for code in names:
            groups.setdefault(features[code].get("industry", "UNK"), []).append(code)
        for codes in groups.values():
            total = float(weights.loc[codes].sum())
            if total > MAX_INDUSTRY_SLEEVE_WEIGHT:
                weights.loc[codes] *= MAX_INDUSTRY_SLEEVE_WEIGHT / total
    if USE_LIQUIDITY_TILT:
        positive = weights[weights > 0]
        if len(positive):
            weights = weights.clip(upper=float(positive.min()) * WEIGHT_RATIO_CAP)
    return {code: float(weights.loc[code]) for code in names}


def build_plan(frame, nav):
    ranking, diag = rank_amihud(frame)
    features = frame.set_index("code").to_dict("index")
    candidates = bounded_ranking(ranking, features)
    names = pick_initial(
        candidates,
        {c: features[c]["close"] for c in candidates},
        N_HOLDINGS,
        nav * INVESTED / N_HOLDINGS,
    )
    weights = allocation_weights(names, features, nav)
    return {
        "names": names,
        "weights": weights,
        "ranking": ranking,
        "features": features,
        "diagnostics": diag,
    }


def daily_status(codes, observation):
    raw = raw_prices(codes, observation, status_only=True)
    frame = status_frame(raw, observation)
    st = historical_st(codes, observation)
    if not builtins.all(code in frame.index and st.get(code) is not None for code in codes):
        raise ValueError("持有/候选的当日状态缺失，保留目标")
    frame["tradable"] &= pd.Series({code: st[code] is False for code in frame.index})
    if USE_INDUSTRY_CAP:
        frame["industry"] = pd.Series(industry_labels(codes, observation))
    return frame


def prepare(context):
    observation = context.previous_date
    if observation == g.last_observation:
        return
    g.data_ok = False
    try:
        elapsed = (
            len(get_trade_days(start_date=g.last_rebalance, end_date=observation)) - 1
            if g.last_rebalance is not None
            else HOLD_SESSIONS
        )
        rebalance = elapsed >= HOLD_SESSIONS
        nav = float(context.portfolio.total_value)
        if rebalance:
            plan = build_plan(load_cross_section(observation), nav)
            names, ranking, features, diag = (
                plan[k] for k in ("names", "ranking", "features", "diagnostics")
            )
        else:
            ranking = list(g.ranking)
            codes = sorted(set(ranking + g.names))
            if not codes:
                g.last_observation = observation
                g.data_ok = True
                return
            latest = daily_status(codes, observation)
            features = {code: dict(g.features.get(code, {})) for code in codes}
            for code, row in latest.to_dict("index").items():
                features.setdefault(code, {}).update(row)
            names = refill_names(g.names, ranking, features, nav * INVESTED / N_HOLDINGS)
            diag = g.diag
        changed = rebalance or names != g.names
        if changed:
            weights = allocation_weights(names, features, nav)
            for order in get_open_orders().values():
                cancel_order(order)
            g.target_weights, g.target_shares = weights, None
            g.pending, g.completed, g.plan_nav = True, [], nav
        g.names, g.ranking, g.features, g.diag = names, ranking, features, diag
        if rebalance:
            g.last_rebalance = observation
        g.last_observation, g.data_ok = observation, True
        if changed or VERBOSE_LOGS:
            log.info(
                "%s obs=%s rebalance=%s cross=%s names=%s weights=%s",
                VARIANT_ID,
                observation,
                rebalance,
                diag,
                names,
                g.target_weights,
            )
    except Exception as exc:
        g.last_observation = observation
        for order in get_open_orders().values():
            cancel_order(order)
        log.error("%s 数据检查失败，暂停下单并保留已成交持仓: %s", VARIANT_ID, exc)


def gate(snapshot, side):
    price = float(snapshot.last_price)
    if snapshot.paused or not math.isfinite(price) or price <= 0:
        return False
    if side == "BUY":
        return (
            not snapshot.is_st
            and snapshot.high_limit > 0
            and price * (1 + ONE_WAY_SLIPPAGE) < snapshot.high_limit
        )
    return snapshot.low_limit > 0 and price * (1 - ONE_WAY_SLIPPAGE) > snapshot.low_limit


def position_for(context, code):
    # 聚宽Position映射的get对缺失证券也会构造空仓并写警告。
    positions = context.portfolio.positions
    return positions[code] if code in positions else None


def execute(context):
    if not g.pending or not g.data_ok or get_open_orders():
        return
    snapshots = get_current_data()
    today = context.current_dt.date()
    if g.target_shares is None or g.execution_day != today:
        targets = {}
        for code, weight in g.target_weights.items():
            position = position_for(context, code)
            if code in g.completed:
                # 完成仓位不逐日漂移再平衡，也不卖掉平台自动增加的送转股份。
                targets[code] = position.total_amount if position is not None else 0
                continue
            price = float(snapshots[code].last_price)
            if not math.isfinite(price) or price <= 0:
                log.warn("%s 当前价无效，整轮目标等待", code)
                return
            targets[code] = int(g.plan_nav * INVESTED * weight / price / 100) * 100
        g.target_shares = targets
        g.execution_day = today
    for code, pos in list(context.portfolio.positions.items()):
        desired = g.target_shares.get(code, 0)
        if (
            pos.total_amount > desired
            and pos.closeable_amount > 0
            and gate(snapshots[code], "SELL")
        ):
            sell_to = max(desired, pos.total_amount - pos.closeable_amount)
            order_target(code, sell_to)
    if get_open_orders() or builtins.any(
        pos.total_amount > g.target_shares.get(code, 0)
        for code, pos in context.portfolio.positions.items()
    ):
        log.warn("%s 减仓尚未完成，本轮不增加风险，等待下一次执行", VARIANT_ID)
        return
    for code in g.names:
        desired = g.target_shares.get(code, 0)
        position = position_for(context, code)
        held = position.total_amount if position is not None else 0
        if desired <= held or not gate(snapshots[code], "BUY"):
            continue
        price = float(snapshots[code].last_price)
        cash = max(0, context.portfolio.available_cash - MIN_COMMISSION)
        affordable = int(cash / (price * (1 + ONE_WAY_SLIPPAGE + COMMISSION)) / 100) * 100
        qty = min(desired - held, affordable) // 100 * 100
        if qty > 0:
            order_target(code, held + qty)
    remaining = False
    for code, desired in g.target_shares.items():
        position = position_for(context, code)
        held = position.total_amount if position is not None else 0
        if desired - held >= 100:
            remaining = True
        elif code not in g.completed:
            g.completed.append(code)
    g.pending = remaining or bool(get_open_orders())


def report(context):
    nav = context.portfolio.total_value
    record(
        cash_ratio=context.portfolio.available_cash / nav,
        holding_count=builtins.sum(
            pos.total_amount > 0 for pos in context.portfolio.positions.values()
        ),
    )
    if VERBOSE_LOGS:
        log.info(
            "%s nav=%.2f cash=%.2f pending=%s positions=%s",
            VARIANT_ID,
            nav,
            context.portfolio.available_cash,
            g.pending,
            {
                code: pos.total_amount
                for code, pos in context.portfolio.positions.items()
                if pos.total_amount > 0
            },
        )
