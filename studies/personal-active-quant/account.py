"""本研究专用的原始价股票/ETF 日频账户；不推断公司行动，不模拟开盘排队。

bars 的 volume 单位为原始份额；buy_blocked/sell_blocked 必须显式为假才允许交易。
actions 的 cash_per_share 统一为除息前每份权益，share_multiplier 为新份额/旧份额。
股票送转的新增股份须有 share_available_date，除权后入账，到上市日才可出售。
除息前持仓取得税后应收款，支付日（非交易日顺延）开盘前转现金；不自动再投资。
目标份额在首个行情完整的执行日冻结，最多重试 retry_days 个后续交易日。
ETF份额舍入须显式unit_rounding_policy及绑定该动作source_ref的unit_rounding_source_ref；
floor/ceil只作用于个户份额。未声明时继续要求严格整数权益。
"""

import math
from copy import deepcopy
from decimal import Decimal, InvalidOperation, ROUND_FLOOR, ROUND_CEILING, localcontext
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd

from quant_research.backtest import CostModel, performance_metrics
from quant_research.share_credits import normalize_events as normalize_share_credit_events, calculate_credit


# 上交所2019-04-10科创板投教第7问：最低200股，余额不足200须一次卖出。
# https://edu.sse.com.cn/tib/qa/c/4761956.shtml
# 本日频代理继续保守使用100股增量；不将实际可用股数冒充完整持仓余额。
def _star_stock(symbol, asset_type):
    return asset_type == "stock" and symbol.startswith(("SH688", "SH689"))


class EntitlementInputError(ValueError):
    """可定位的实质股票权益输入失败；不携带账户净值或本机文件路径。"""

    def __init__(self, event, reason_code, message):
        def day(value):
            return None if pd.isna(value) else pd.Timestamp(value).date().isoformat()
        self.audit = dict(symbol=event["symbol"], ex_date=day(event["ex_date"]),
                          record_date=day(event.get("record_date", pd.NaT)),
                          source_ref=event["source_ref"], reason_code=reason_code)
        super().__init__(message + ": " + self.audit["symbol"] + " " + str(self.audit["ex_date"]))


class LifecycleInputError(ValueError):
    """换股输入或实际权益无法落实时保留准确事件定位。"""

    def __init__(self, event, reason_code, message):
        day = pd.to_datetime(event.get("exchange_date"), errors="coerce")
        self.audit = dict(symbol=event.get("symbol"), new_symbol=event.get("new_symbol"),
            exchange_date=None if pd.isna(day) else day.date().isoformat(),
            conversion_id=event.get("conversion_id"), source_ref=event.get("source_ref"), reason_code=reason_code)
        super().__init__(message + ": " + str(self.audit["symbol"]) + " " + str(self.audit["exchange_date"]))


class ShareCreditInputError(ValueError):
    """独立非稀释股份信用的资格、估值或模型预留失败。"""

    def __init__(self, event, reason_code, message):
        def day(value):
            value = pd.to_datetime(value, errors="coerce")
            return None if pd.isna(value) else value.date().isoformat()
        self.audit = dict(event_id=event.get("event_id"), symbol=event.get("symbol"),
            record_date=day(event.get("record_date")), credit_date=day(event.get("credit_date")),
            source_ref=event.get("source_ref"), reason_code=reason_code)
        super().__init__(message + ": " + str(self.audit["symbol"]))


SHARE_CREDIT_INPUT_COLUMNS = ["event_id", "kind", "symbol", "record_date", "definitive_terms_publication_date",
    "credit_date", "share_available_date", "quantity_numerator", "quantity_denominator", "eligibility_role",
    "recognition_policy", "settlement_basis", "quantity_rounding", "income_tax_reserve_rate_decimal",
    "income_tax_reserve_basis", "market_price_scale", "share_unit_scale", "recipient_transfer_fee_cny",
    "source_ref", "nav_recognition_date", "nav_receivable_before_credit"]

SHARE_CREDIT_LEDGER_COLUMNS = SHARE_CREDIT_INPUT_COLUMNS + ["executed_date", "eligible_shares",
    "proportional_whole_shares", "proportional_remainder_numerator", "proportional_remainder_denominator",
    "proportional_shares_decimal", "credited_shares", "rounding_difference_shares_decimal",
    "valuation_price", "valuation_price_source", "tax_base_cny", "tax_reserve_cny", "tax_reserve_cny_decimal",
    "cash_reserve_debit_date", "one_share_value_boundary_cny", "shares_before", "shares_after",
    "available_shares_before", "available_shares_after", "average_cost_before", "average_cost_after",
    "last_price_before", "last_price_after", "status"]


LIFECYCLE_COLUMNS = ["conversion_id", "kind", "symbol", "new_symbol", "exchange_date", "executed_date",
    "record_date", "source_publication_date", "share_available_date", "ratio", "old_shares_before", "old_shares_after",
    "new_shares_before", "new_shares_after", "new_shares_issued", "uncredited_fractional_shares",
    "uncredited_fractional_shares_decimal", "fractional_valuation_price", "uncredited_fractional_value_cny",
    "fractional_value_upper_bound_cny", "fractional_policy", "source_ref", "status",
    "new_shares_bought_after_conversion", "new_shares_sold_after_conversion", "new_shares_end_of_day",
    "valuation_price_source", "pre_listing_valuation_policy"]

PRELISTING_VALUATION_POLICY = "carry-old-last-value-through-final-ratio"

COMPONENT_COLUMNS = ["stock_bonus_rate_decimal", "capital_conversion_rate_decimal",
    "bonus_shares_exact_decimal", "bonus_shares_credited", "bonus_uncredited_fraction_decimal",
    "capital_shares_exact_decimal", "capital_shares_credited", "capital_uncredited_fraction_decimal",
    "bonus_taxable_shares", "bonus_tax_rounding_surcharge_cny", "bonus_tax_rounding_upper_bound_cny",
    "fractional_valuation_price", "fractional_valuation_price_source", "uncredited_fractional_value_cny",
    "fractional_value_upper_bound_cny", "fractional_pressure_value_cny", "fractional_pressure_upper_bound_cny",
    "share_fractional_policy"]

ETF_UNIT_COLUMNS = ["unit_rounding_policy", "unit_rounding_source_ref", "unit_multiplier_decimal",
    "unit_shares_exact_decimal", "unit_shares_credited", "unit_rounding_delta_decimal",
    "unit_available_before", "unit_available_exact_decimal", "unit_available_credited",
    "unit_available_rounding_delta_decimal", "unit_rounding_valuation_price",
    "unit_rounding_valuation_price_source", "unit_rounding_value_cny", "unit_rounding_value_boundary_cny"]


def _etf_units(quantity, event):
    try:
        ratio = Decimal(event.unit_multiplier_decimal)
    except InvalidOperation:
        raise ValueError("invalid precise ETF share multiplier") from None
    if not ratio.is_finite() or ratio <= 0 or abs(float(ratio) - event.share_multiplier) > 1e-12:
        raise ValueError("invalid precise ETF share multiplier")
    with localcontext() as context:
        context.prec = max(50, len(str(abs(quantity))) + len(ratio.as_tuple().digits) + 4)
        exact = Decimal(quantity) * ratio
        whole = int(exact.to_integral_value(rounding=ROUND_FLOOR if event.unit_rounding_policy == "floor" else ROUND_CEILING))
        difference = Decimal(whole) - exact
    return exact, whole, difference


def _whole_exchange(shares, ratio):
    with localcontext() as context:
        context.prec = max(50, len(str(abs(shares))) + len(ratio.as_tuple().digits) + 4)
        exact = Decimal(shares) * ratio
        whole = int(exact.to_integral_value(rounding=ROUND_FLOOR))
        return exact, whole, exact - whole


def _prepare_lifecycle(rows, asset_type):
    if rows is None or len(rows) == 0:
        return pd.DataFrame(columns=["exchange_date"])
    if asset_type != "stock":
        raise ValueError("share-exchange lifecycle is stock-only")
    frame = pd.DataFrame(rows).copy()
    required = {"symbol", "new_symbol", "kind", "resolution_status", "exchange_date", "share_available_date",
                "source_publication_date", "ratio", "source_ref"}
    if required.difference(frame):
        raise ValueError("documented share-exchange rows require dated source and terms")
    for field in ("symbol", "new_symbol"):
        frame[field] = frame[field].astype(str).str.upper()
    if "record_date" not in frame:
        frame["record_date"] = pd.NaT
    if "pre_listing_valuation_policy" not in frame:
        frame["pre_listing_valuation_policy"] = None
    if not frame.pre_listing_valuation_policy.map(
            lambda value: pd.isna(value) or value == PRELISTING_VALUATION_POLICY).all():
        raise ValueError("unsupported pre-listing share-exchange valuation policy")
    for field in ("exchange_date", "record_date", "share_available_date", "source_publication_date"):
        frame[field] = pd.to_datetime(frame[field], errors="coerce").dt.normalize()
    frame["ratio"] = frame.ratio.map(str)
    for row in frame.to_dict("records"):
        try:
            ratio = Decimal(row["ratio"])
            valid_ratio = ratio.is_finite() and ratio > 0
        except InvalidOperation:
            valid_ratio = False
        if (not valid_ratio or any(not re.fullmatch(r"(?:SH|SZ)\d{6}", row[f]) for f in ("symbol", "new_symbol"))
                or row["symbol"] == row["new_symbol"] or row["kind"] != "share-exchange"
                or row["resolution_status"] != "documented-share-exchange"
                or pd.isna(row["exchange_date"]) or pd.isna(row["share_available_date"])
                or pd.isna(row["source_publication_date"]) or row["source_publication_date"] >= row["exchange_date"]
                or row["share_available_date"] < row["exchange_date"]
                or (pd.notna(row["record_date"]) and row["record_date"] >= row["exchange_date"])
                or pd.isna(row["source_ref"]) or not str(row["source_ref"]).strip()):
            raise LifecycleInputError(row, "invalid-documented-share-exchange", "invalid documented share-exchange terms")
    if "fractional_policy" not in frame:
        frame["fractional_policy"] = "floor-whole-shares-conservative"
    if not frame.fractional_policy.eq("floor-whole-shares-conservative").all():
        raise ValueError("unsupported share-exchange fractional policy")
    if "conversion_id" not in frame:
        frame["conversion_id"] = [r.symbol + "->" + r.new_symbol + "@" + r.exchange_date.date().isoformat()
                                  for r in frame.itertuples(index=False)]
    if frame.duplicated(["symbol", "exchange_date"]).any() or frame.conversion_id.duplicated().any():
        raise ValueError("duplicate share-exchange identity")
    return frame.sort_values(["exchange_date", "conversion_id"]).reset_index(drop=True)


def _valid(value):
    return pd.notna(value) and np.isfinite(value) and value > 0


def _prepare_actions(actions, asset_type="etf"):
    columns = ["symbol", "ex_date", "pay_date", "cash_per_share", "share_multiplier",
               "source_ref"]
    if actions is None or len(actions) == 0:
        return pd.DataFrame(columns=columns + ["share_available_date"])
    frame = pd.DataFrame(actions).copy()
    required = set(columns) - ({"pay_date"} if asset_type == "stock" else set())
    if required.difference(frame):
        raise ValueError("actions must include ex_date/pay_date/cash/share_multiplier/source_ref")
    if "pay_date" not in frame:
        frame["pay_date"] = pd.NaT
    frame["symbol"] = frame.symbol.str.upper()
    for field in ("ex_date", "pay_date"):
        frame[field] = pd.to_datetime(frame[field], errors="coerce" if asset_type == "stock" and field == "pay_date" else "raise").dt.normalize()
    # 上市日只约束实际取得的股票权益；其他未持有证券缺该日期不废掉全部输入。
    frame["share_available_date"] = pd.to_datetime(
        frame.get("share_available_date", pd.Series(pd.NaT, index=frame.index)),
        errors="coerce").dt.normalize()
    if asset_type == "etf":
        frame["unit_multiplier_decimal"] = frame.share_multiplier.map(str)
        frame["unit_rounding_policy"] = frame.get("unit_rounding_policy", pd.Series(None, index=frame.index, dtype=object))
        frame["unit_rounding_source_ref"] = frame.get("unit_rounding_source_ref", None)
        for event in frame.to_dict("records"):
            policy = event["unit_rounding_policy"]
            if pd.isna(policy):
                continue
            if (policy not in {"floor", "ceil"} or not isinstance(event["unit_rounding_source_ref"], str)
                    or not event["unit_rounding_source_ref"].strip()
                    or event["unit_rounding_source_ref"] != event["source_ref"]):
                raise ValueError("ETF unit rounding requires floor/ceil and its bound action source")
    for field in ("cash_per_share", "share_multiplier"):
        frame[field] = pd.to_numeric(frame[field], errors="raise")
    if (frame.ex_date.isna().any() or frame.source_ref.isna().any()
            or frame.source_ref.astype(str).str.strip().eq("").any()
            or not np.isfinite(frame[["cash_per_share", "share_multiplier"]]).all().all()
            or frame.cash_per_share.lt(0).any() or frame.share_multiplier.le(0).any()):
        raise ValueError("invalid or undocumented corporate action")
    cash = frame.cash_per_share.gt(0)
    if asset_type != "stock" and (frame.loc[cash, "pay_date"].isna().any()
            or frame.loc[cash, "pay_date"].lt(frame.loc[cash, "ex_date"]).any()):
        raise ValueError("cash distributions require pay_date >= ex_date")
    if asset_type == "stock":
        frame["record_date"] = pd.to_datetime(
            frame.get("record_date", pd.Series(pd.NaT, index=frame.index)), errors="coerce").dt.normalize()
        for field in ("stock_bonus_rate", "capital_conversion_rate", "bonus_tax_par_value_per_share"):
            raw = frame.get(field, pd.Series(np.nan, index=frame.index))
            if field in ("stock_bonus_rate", "capital_conversion_rate"):
                precise = frame.get(field + "_decimal", raw.map(str))
                frame[field + "_decimal"] = precise.where(precise.notna(), raw.map(str)).map(str)
            frame[field] = pd.to_numeric(raw, errors="coerce")
        frame["bonus_tax_basis_source_ref"] = frame.get("bonus_tax_basis_source_ref", None)
        raw_tax_date = frame.get("bonus_tax_pay_date", pd.Series(pd.NaT, index=frame.index))
        frame["bonus_tax_pay_date_provided"] = raw_tax_date.notna() & raw_tax_date.astype(str).str.strip().ne("")
        frame["bonus_tax_pay_date"] = pd.to_datetime(raw_tax_date, errors="coerce").dt.normalize()
        frame["action_requires_manual_review"] = frame.get(
            "action_requires_manual_review", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    if frame.duplicated(columns[:-1]).any():
        raise ValueError("duplicate corporate action")
    # 同一日期的拆并份必须先在适配器合并，避免不明确的现金权益单位。
    if frame.duplicated(["symbol", "ex_date"]).any():
        raise ValueError("combine same-symbol/date actions using pre-action share units")
    return frame.sort_values(["ex_date", "symbol"]).reset_index(drop=True)


INSTRUMENT_FIELDS = ("asset_type", "commission", "min_commission", "slippage", "max_adv",
                     "cash_dividend_tax", "stock_bonus_tax")


def _instrument_rules(overrides, symbols, defaults):
    """仅显式混合路径使用；原标量账户不经过此解析器。"""
    if not isinstance(overrides, dict):
        raise ValueError("instrument overrides must be a symbol mapping")
    normalized = {}
    for symbol, values in overrides.items():
        if (not isinstance(symbol, str) or not re.fullmatch(r"(?:SH|SZ)\d{6}", symbol.upper())
                or symbol.upper() in normalized or symbol.upper() not in symbols
                or not isinstance(values, dict) or set(values).difference(INSTRUMENT_FIELDS)):
            raise ValueError("unknown or invalid instrument override")
        normalized[symbol.upper()] = dict(values)
    result = {}
    for symbol in sorted(symbols):
        patch = normalized.get(symbol, {})
        rule = dict(defaults, **patch)
        if rule["asset_type"] not in {"stock", "etf"}:
            raise ValueError("invalid instrument asset type")
        if "asset_type" in patch and patch["asset_type"] != defaults["asset_type"]:
            for field in ("cash_dividend_tax", "stock_bonus_tax"):
                if field not in patch:
                    rule[field] = .2 if rule["asset_type"] == "stock" else 0.
        numbers = [rule[field] for field in INSTRUMENT_FIELDS if field != "asset_type"]
        if (any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
                or not np.isfinite(v) for v in numbers)
                or rule["commission"] < 0 or rule["min_commission"] < 0
                or not 0 <= rule["slippage"] < 1 or not 0 < rule["max_adv"] <= 1
                or not 0 <= rule["cash_dividend_tax"] <= 1 or not 0 <= rule["stock_bonus_tax"] <= 1):
            raise ValueError("invalid instrument numeric terms")
        result[symbol] = rule
    return result


def _mixed_actions(actions, rules):
    if actions is None or len(actions) == 0:
        return _prepare_actions(None, "stock")
    frame = pd.DataFrame(actions).copy()
    frame["symbol"] = frame.symbol.str.upper()
    parts = []
    for kind in ("stock", "etf"):
        part = frame[frame.symbol.map(lambda symbol: rules[symbol]["asset_type"]).eq(kind)]
        if len(part):
            prepared = _prepare_actions(part, kind)
            prepared["instrument_type"] = kind
            parts.append(prepared)
    return pd.concat(parts, ignore_index=True).sort_values(["ex_date", "symbol"]).reset_index(drop=True)


def run_account(bars, calendar, target_schedule, actions=None, initial_cash=1_000_000.,
                commission=.0003, min_commission=5., slippage=.001, max_adv=.005,
                retry_days=2, cash_rate=0., asset_type="etf", cash_dividend_tax=None,
                stock_bonus_tax=None, lifecycle_events=None, policy_step=None, policy_symbols=None,
                share_credit_events=None, instrument_overrides=None, event_observer=None):
    """返回 equity/orders/trades/cash/holdings/actions/receivables/plans/metrics。

    target_schedule 是含 execution_date、observation_date、weights(dict) 的行表。
    观察日必须严格早于执行日；新计划显式终止尚未结束的旧计划。账户无杠杆，
    权重合计不超过 .995。股票和 ETF 保守按 T+1；卖出未完成则该日不新增买入。
    成交额度来自前20交易日成交份额中位数，已核验拆并份转换到当前份额单位。
    缺20日量、方向状态或开盘价均拒单。滑点为开盘代理，不声称真实排队成交。
    asset_type 为全账户的 etf（默认）或 stock。股票采用历史印花税与双边过户费。
    cash_dividend_tax 默认股票 .20、ETF 0，是固定税率的保守研究模型；不模拟个人
    券商持有期补税。receivables 的 amount 为净额，gross_amount/tax_amount 留存毛额与预留税。
    stock 送转份额从除权日起计入净值；只有除权前实际持仓取得新增权益时才要求
    share_available_date，未到日期不可出售。ETF 维持原有拆份处理。
    stock_bonus_tax 默认股票 .20、ETF 0；仅送红股按有据面值计税，资本转增不计。
    stock现金/新增股权益按record_date收盘持仓登记，之后卖出不取消；起始资金为全现金，
    起始日前登记的权益为0，不要求更早持仓。曾持有而登记日未知则阻断可能的权益。
    股票新增股须有 stock_bonus_rate/capital_conversion_rate 分拆；送红股另须
    bonus_tax_par_value_per_share/bonus_tax_basis_source_ref，不默认面值1元。
    送股税在除权日记负应收，默认新增股上市日扣现金；可用 bonus_tax_pay_date
    显式指定压力扣税日。该日现金不足则阻断账户，不透支或自行卖股。
    科创股票SH688/SH689最低成交代理数量为200股，仍保守取100股增量；仅完整
    持仓不足200股且全部可卖时允许一次卖光。现金/历史量不足时不填非法100股。
    lifecycle_events只接已文档化换股。旧股全可卖才注销，按Decimal精确乘法后向下
    取整承接新股；不足一股不补未知现金，另记权益与当日原始开盘价的损耗上界。
    未上市新股仅在显式pre_listing_valuation_policy授权、尚无已有持仓、缺开盘价且
    仍未到可卖日时按旧股最后已知估值/最终换股率作非成交估值；不取未来首日价。
    冻结中的目标仅承接本周期旧股经济目标，下一次原定调仓照常重算，不新增调仓日。
    普通stock送红股/资本转增按登记权益分别Decimal floor；BO税按ceil(exact BO)
    的有据面值计保守税。个户不足整股及额外税只记事件时价格压力，不冒充CSDC实际
    分配或未来损失上界。行情/量的全市场倍率及冻结计划经济单位不按个户floor改。
    policy_step(date, view) 是可选动态目标入口，与非空 target_schedule 互斥，必须显式
    声明 policy_symbols。每天已知权益及支付处理后调用一次；view 只给前收NAV、实时
    cash()/positions()/open_value()、开盘 quote() 及原生 order_target()。quote 不含当日
    收盘价或完整日量；动态计划的保留/重定价由调用方负责，撮合与权益仍走本账户。
    share_credit_events是可选的第三方存量股份补偿；None维持既有全部输出。登记日收盘
    只存资格，公告排程信用日才入模型股份并锁至可卖日；不提前记NAV应收、不缩放旧价
    或行情股数单位。floor/ceil及0/20%市场值预留为显式会计假设，非真实税/派股断言。
    """
    if cash_dividend_tax is None:
        cash_dividend_tax = .20 if asset_type == "stock" else 0.
    if stock_bonus_tax is None:
        stock_bonus_tax = .20 if asset_type == "stock" else 0.
    if (not all(np.isfinite(v) for v in (initial_cash, commission, min_commission,
                                       slippage, max_adv, cash_rate, retry_days, cash_dividend_tax, stock_bonus_tax))
            or not _valid(initial_cash) or not 0 < max_adv <= 1 or not 0 <= slippage < 1
            or commission < 0 or min_commission < 0 or cash_rate <= -1
            or asset_type not in ("etf", "stock") or not 0 <= cash_dividend_tax <= 1
            or not 0 <= stock_bonus_tax <= 1
            or retry_days < 0 or int(retry_days) != retry_days):
        raise ValueError("invalid account parameters")
    cost_model = CostModel(buy_commission=commission, sell_commission=commission,
                           minimum_commission=min_commission)
    if event_observer is not None and not callable(event_observer):
        raise ValueError("event observer must be callable")
    mixed = instrument_overrides is not None
    defaults = dict(asset_type=asset_type, commission=commission, min_commission=min_commission,
        slippage=slippage, max_adv=max_adv, cash_dividend_tax=cash_dividend_tax, stock_bonus_tax=stock_bonus_tax)
    declared_symbols = set()
    if mixed:
        declared_symbols = set(pd.DataFrame(bars).symbol.str.upper())
        for extra in (actions, lifecycle_events, share_credit_events):
            if extra is not None and len(extra):
                extra = pd.DataFrame(extra)
                declared_symbols.update(extra.symbol.str.upper())
                if "new_symbol" in extra:
                    declared_symbols.update(extra.new_symbol.str.upper())
    rules = _instrument_rules(instrument_overrides, declared_symbols, defaults) if mixed else None
    def instrument(symbol):
        return rules[symbol] if mixed else defaults
    dates = pd.DatetimeIndex(pd.to_datetime(list(calendar))).normalize()
    if dates.empty or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("calendar must be nonempty, unique and increasing")
    credit_rows = normalize_share_credit_events(share_credit_events, dates)
    if credit_rows and any(instrument(row["symbol"])["asset_type"] != "stock" for row in credit_rows):
        raise ValueError("non-dilutive compensation share credits are stock-only")
    has_share_credits = bool(credit_rows)
    credit_inputs = pd.DataFrame(credit_rows, columns=SHARE_CREDIT_INPUT_COLUMNS)
    frame = pd.DataFrame(bars)
    if {"symbol", "trade_date", "open", "close", "volume"}.difference(frame):
        raise ValueError("raw bars must include symbol/trade_date/open/close/volume")
    # 研究特征不参与账户撮合，避免为每个账户复制整套市场因子与来源字段。
    account_fields = ("symbol", "trade_date", "open", "close", "volume", "paused",
                      "buy_blocked", "sell_blocked")
    if policy_step is not None:
        account_fields += ("is_st", "high_limit", "low_limit", "state_known", "no_price_limit")
    frame = frame.loc[:, [field for field in account_fields if field in frame]].copy()
    frame["symbol"] = frame.symbol.str.upper()
    frame["trade_date"] = pd.to_datetime(frame.trade_date).dt.normalize()
    if frame.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("duplicate raw bars")
    events = _mixed_actions(actions, rules) if mixed else _prepare_actions(actions, asset_type=asset_type)
    etf_unit_logging = ((asset_type == "etf" or mixed) and "unit_rounding_policy" in events
                       and events.unit_rounding_policy.notna().any())
    exchanges = _prepare_lifecycle(lifecycle_events, "stock" if mixed else asset_type)
    if mixed and len(exchanges) and any(instrument(symbol)["asset_type"] != "stock"
            for symbol in set(exchanges.symbol) | set(exchanges.new_symbol)):
        raise ValueError("instrument lifecycle requires stock endpoints")
    schedule_rows = (target_schedule.to_dict("records") if isinstance(target_schedule, pd.DataFrame)
                     else list(target_schedule))
    if policy_step is None:
        if policy_symbols is not None:
            raise ValueError("policy_symbols requires policy_step")
        policy_scope = None
    else:
        if (not callable(policy_step) or policy_symbols is None
                or isinstance(policy_symbols, (str, bytes)) or schedule_rows):
            raise ValueError("policy requires callable step, explicit symbols and empty static schedule")
        policy_scope = set(policy_symbols)
        if any(not isinstance(symbol, str) or not symbol.strip() for symbol in policy_scope):
            raise ValueError("policy symbols must be nonempty strings")
        policy_scope = {symbol.upper() for symbol in policy_scope}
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
    # 全现金起点下，持仓只来自正权重买入及其换股后继。未来目标仅裁剪计算资源，
    # 不参与信号、当期成交额度或日期选择；全量输入已校验，行动与登记日志仍全保留。
    possible_symbols = (set(policy_scope) if policy_scope is not None else
                        {symbol for plan in scheduled.values()
                         for symbol, weight in plan["weights"].items() if weight > 0})
    while True:
        expanded = possible_symbols | {event.new_symbol for event in exchanges.itertuples(index=False)
                                       if event.symbol in possible_symbols}
        if expanded == possible_symbols:
            break
        possible_symbols = expanded
    frame = frame.loc[frame.symbol.isin(possible_symbols)]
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
    # 全市场动态策略不能按未来持仓路径裁剪。只为当日物化行情字典，避免把多年
    # 数百万行行情再复制为全量Python对象；静态计划保留既有存储及执行路径。
    if policy_step is None:
        bar_map = {(row.trade_date, row.symbol): row._asdict() for row in frame.itertuples(index=False)}
        day_rows = None
    else:
        bar_map = None
        day_rows = frame.groupby("trade_date", sort=False).indices
    quote_cache_date, quote_cache = None, {}
    # 每个行动在首个不早于其生效日的账户交易日处理一次；保留原排序与Series语义。
    # 避免每个交易日再次扫描所有已处理的历史行动。
    def event_sessions(table, field):
        result = {}
        for event_index, event in table.iterrows():
            session = int(dates.searchsorted(event[field], side="left"))
            if session < len(dates):
                result.setdefault(session, []).append((event_index, event))
        return result
    action_sessions = event_sessions(events, "ex_date")
    exchange_sessions = event_sessions(exchanges, "exchange_date")
    credit_sessions = event_sessions(credit_inputs, "credit_date") if has_share_credits else {}
    cash = float(initial_cash)
    positions, receivables, applied, ever_held, registrations = {}, [], set(), set(), {}
    record_days = {}
    if asset_type == "stock" or mixed:
        for event_index, event in events.iterrows():
            if instrument(event.symbol)["asset_type"] == "stock" and pd.notna(event.get("record_date")):
                record_days.setdefault(event.record_date, []).append((event_index, event.symbol))
    logs = {name: [] for name in ("equity", "orders", "trades", "cash", "holdings",
                                 "actions", "plans")}
    logs["cash"].append(dict(trade_date=pd.NaT, event="initial_cash", symbol=None,
                             amount=cash, cash_after=cash))
    plan, previous_date, previous_total = None, None, cash
    lifecycle_logs, applied_exchanges = [], set()
    credit_logs, credit_registrations, credit_record_days = [], {}, {}
    if has_share_credits:
        for event in credit_inputs.itertuples(index=False):
            credit_record_days.setdefault(event.record_date, []).append((event.event_id, event.symbol))

    observer_sequence = 0
    order_active = False
    settlement_active = False

    def state():
        return dict(cash=cash, positions=deepcopy(positions), receivables=deepcopy(receivables),
                    previous_close_nav=previous_total)

    def notify(kind, date, **payload):
        nonlocal observer_sequence
        if event_observer is not None:
            observer_sequence += 1
            if callable(payload.get("state")):
                payload["state"] = payload["state"]()
            event_observer(deepcopy(dict(sequence=observer_sequence, kind=kind, trade_date=date, **payload)))

    def cash_move(date, event, symbol, amount):
        nonlocal cash
        cash += amount
        logs["cash"].append(dict(trade_date=date, event=event, symbol=symbol,
                                 amount=amount, cash_after=cash))
        if not order_active and not settlement_active:
            notify("cash_flow", date, record=logs["cash"][-1])

    def bar(date, symbol):
        nonlocal quote_cache_date, quote_cache
        if bar_map is not None:
            return bar_map.get((date, symbol), {})
        if quote_cache_date != date:
            current = frame.iloc[day_rows.get(date, [])]
            quote_cache = {row.symbol: row._asdict() for row in current.itertuples(index=False)}
            quote_cache_date = date
        return quote_cache.get(symbol, {})

    def fees(date, side, gross, symbol):
        rule = instrument(symbol)
        model = (CostModel(buy_commission=rule["commission"], sell_commission=rule["commission"],
                           minimum_commission=rule["min_commission"]) if mixed else cost_model)
        commission_fee, stamp_tax = model.fees(rule["asset_type"], side, gross, date)
        transfer_rate = 0.
        if rule["asset_type"] == "stock":
            transfer_rate = .00002 if date < pd.Timestamp("2022-04-29") else .00001
        transfer_fee = gross * transfer_rate
        return commission_fee, stamp_tax, transfer_fee, commission_fee + stamp_tax + transfer_fee

    def value(date, field):
        held = sum(position["shares"] * (bar(date, symbol).get(field)
                   if _valid(bar(date, symbol).get(field, np.nan)) else position["last_price"])
                   for symbol, position in positions.items())
        unpaid = sum(item["amount"] for item in receivables if pd.isna(item["paid_date"]))
        return cash + held + unpaid, held, unpaid

    def order(date, symbol, side, wanted, used, observation_date=None):
        nonlocal order_active
        cash_start = len(logs["cash"])
        rule = instrument(symbol)
        quote = bar(date, symbol)
        raw = quote.get("open", np.nan)
        reason, filled, price = "filled", 0, np.nan
        commission_fee, stamp_tax, transfer_fee, total_fee = 0., 0., 0., 0.
        adv = liquidity.get(symbol, pd.Series(dtype=float)).get(date, np.nan)
        position_before = positions.get(symbol, {})
        shares_before, available_before = position_before.get("shares", 0), position_before.get("available", 0)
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
            price = float(raw) * (1 + rule["slippage"] if side == "buy" else 1 - rule["slippage"])
            capacity = max(0, int(adv * rule["max_adv"]) - used.get(symbol, 0))
            filled = min(wanted, capacity)
            if side == "sell":
                filled = min(filled, positions[symbol]["available"])
                if filled < positions[symbol]["shares"]:
                    filled = filled // 100 * 100
            else:
                filled = filled // 100 * 100
                while filled > 0 and filled * price + fees(date, side, filled * price, symbol)[3] > cash + 1e-9:
                    filled -= 100
            if _star_stock(symbol, rule["asset_type"]) and 0 < filled < 200:
                full_small_exit = (side == "sell" and filled == shares_before == available_before
                                   and shares_before < 200)
                if not full_small_exit:
                    filled, reason = 0, "below_star_minimum_quantity"
            if filled:
                gross = filled * price
                commission_fee, stamp_tax, transfer_fee, total_fee = fees(date, side, gross, symbol)
                order_active = True
                if side == "sell":
                    positions[symbol]["shares"] -= filled
                    positions[symbol]["available"] -= filled
                    cash_move(date, "sell", symbol, gross - total_fee)
                    if positions[symbol]["shares"] == 0:
                        del positions[symbol]
                else:
                    position = positions.setdefault(symbol, dict(shares=0, available=0,
                                                                 average_cost=0., last_price=float(raw)))
                    cost = position["average_cost"] * position["shares"] + gross + total_fee
                    position["shares"] += filled
                    ever_held.add(symbol)
                    position["average_cost"] = cost / position["shares"]
                    cash_move(date, "buy", symbol, -gross - total_fee)
                used[symbol] = used.get(symbol, 0) + filled
                order_active = False
            if filled < wanted and reason == "filled":
                reason = "partial_or_blocked_capacity_cash_t1"
        record = dict(trade_date=date, observation_date=(plan["observation_date"]
                      if observation_date is None else observation_date), symbol=symbol,
                      side=side, requested_shares=wanted, filled_shares=filled,
                      unfilled_shares=wanted - filled, price=price, commission=commission_fee,
                      stamp_tax=stamp_tax, transfer_fee=transfer_fee, total_fee=total_fee,
                      gross_value=0. if not filled else price * filled,
                      lag_median_volume=adv, reason=reason)
        if asset_type == "stock" or mixed:
            record.update(position_shares_before=shares_before, available_shares_before=available_before)
        logs["orders"].append(record)
        if filled:
            logs["trades"].append(record.copy())
        notify("order", date, record=record, cash_flows=logs["cash"][cash_start:], state=state)
        if mixed or event_observer is not None:
            return deepcopy(record)

    def policy_view(date, used):
        def checked_symbol(symbol):
            if not isinstance(symbol, str) or symbol.upper() not in possible_symbols:
                raise ValueError("policy symbol is outside declared execution scope")
            return symbol.upper()

        def quote(symbol):
            symbol = checked_symbol(symbol)
            raw = bar(date, symbol)
            # 完整日量仅进入日后流动性历史；当日close/volume不提供给决策回调。
            fields = ("open", "paused", "is_st", "high_limit", "low_limit", "state_known",
                      "buy_blocked", "sell_blocked", "no_price_limit")
            result = {field: raw[field] for field in fields if field in raw}
            result["lag_median_volume"] = liquidity.get(symbol, pd.Series(dtype=float)).get(date, np.nan)
            return result

        def order_target(symbol, target, *, observation_date):
            symbol = checked_symbol(symbol)
            if (isinstance(target, (bool, np.bool_)) or not isinstance(target, (int, np.integer))
                    or target < 0):
                raise ValueError("policy target must be a nonnegative integer share count")
            observed = pd.Timestamp(observation_date)
            if pd.isna(observed) or observed.tzinfo is not None:
                raise ValueError("policy observation requires a known local date")
            observed = observed.normalize()
            if observed >= date:
                raise ValueError("policy observation must strictly precede execution")
            difference = int(target) - positions.get(symbol, {}).get("shares", 0)
            if difference:
                outcome = order(date, symbol, "buy" if difference > 0 else "sell", abs(difference), used,
                                observation_date=observed)
                if mixed or event_observer is not None:
                    return outcome

        view = SimpleNamespace(previous_close_nav=previous_total, cash=lambda: cash,
            positions=lambda: {symbol: {field: position[field] for field in
                ("shares", "available", "average_cost", "last_price")} for symbol, position in positions.items()},
            open_value=lambda: value(date, "open")[0], quote=quote, order_target=order_target)
        if mixed or event_observer is not None:
            view.state = state
            view.instrument_rule = lambda symbol: deepcopy(instrument(checked_symbol(symbol)))
            def transaction_fees(symbol, side, gross):
                symbol = checked_symbol(symbol)
                if (side not in {"buy", "sell"} or isinstance(gross, (bool, np.bool_))
                        or not np.isfinite(gross) or gross < 0):
                    raise ValueError("invalid read-only transaction fee request")
                values = fees(date, side, float(gross), symbol) if gross else (0., 0., 0., 0.)
                return dict(zip(("commission", "stamp_tax", "transfer_fee", "total_fee"), values))
            view.transaction_fees = transaction_fees
        return view

    def finish_plan(date, status):
        nonlocal plan
        logs["plans"].append(dict(execution_date=plan["execution_date"], end_date=date,
                                  observation_date=plan["observation_date"], status=status,
                                  attempts=plan["attempts"]))
        plan = None

    notify("initial", pd.NaT, state=state, record=logs["cash"][0])
    for index, date in enumerate(dates):
        used = {}
        day_trade_start = len(logs["trades"])
        notify("session_start", date, state=state)
        if previous_date is not None and cash_rate:
            interest = cash * ((1 + cash_rate) ** ((date - previous_date).days / 365.25) - 1)
            cash_move(date, "interest", None, interest)
        for position in positions.values():
            if (position.get("locked_shares", 0)
                    and date >= position["share_available_date"]):
                position["locked_shares"] = 0
            position["exchange_locks"] = [(release, quantity) for release, quantity in position.get("exchange_locks", []) if release > date]
            position["available"] = (position["shares"] - position.get("locked_shares", 0)
                                     - sum(quantity for _, quantity in position["exchange_locks"]))
            if has_share_credits:
                position["share_credit_locks"] = [(release, quantity) for release, quantity in position.get("share_credit_locks", []) if release > date]
                position["available"] -= sum(quantity for _, quantity in position["share_credit_locks"])
        for event_index, event in action_sessions.get(index, ()):
            if event_index in applied:
                continue
            applied.add(event_index)
            symbol = event.symbol
            rule = instrument(symbol)
            event_type = rule["asset_type"]
            event_bonus_tax = rule["stock_bonus_tax"]
            position = positions.get(symbol)
            shares = 0 if position is None else position["shares"]
            rights_shares, registered_price = shares, np.nan
            bonus_shares = bonus_taxable_amount = bonus_tax_amount = 0.
            bonus_tax_date = pd.NaT
            component = dict(bonus_shares_exact_decimal="0", bonus_shares_credited=0,
                bonus_uncredited_fraction_decimal="0", capital_shares_exact_decimal="0", capital_shares_credited=0,
                capital_uncredited_fraction_decimal="0", bonus_taxable_shares=0, bonus_tax_rounding_surcharge_cny=0.,
                bonus_tax_rounding_upper_bound_cny=0., fractional_valuation_price=np.nan,
                fractional_valuation_price_source="not-needed", uncredited_fractional_value_cny=0.,
                fractional_value_upper_bound_cny=0., fractional_pressure_value_cny=0.,
                fractional_pressure_upper_bound_cny=0., share_fractional_policy="component-floor-bonus-tax-ceil-conservative")
            bonus_fraction = capital_fraction = Decimal(0)
            unit = {}
            unit_policy = (event.get("unit_rounding_policy") if event_type == "etf" else None)
            explicit_unit = unit_policy is not None and pd.notna(unit_policy)
            if explicit_unit:
                exact_units, credited_units, unit_difference = _etf_units(shares, event)
                old_available = 0 if position is None else position["available"]
                exact_available, credited_available, available_difference = _etf_units(old_available, event)
                unit = dict(unit_rounding_policy=unit_policy, unit_rounding_source_ref=event.unit_rounding_source_ref,
                    unit_multiplier_decimal=event.unit_multiplier_decimal, unit_shares_exact_decimal=format(exact_units, "f"),
                    unit_shares_credited=credited_units, unit_rounding_delta_decimal=format(unit_difference, "f"),
                    unit_available_before=old_available, unit_available_exact_decimal=format(exact_available, "f"),
                    unit_available_credited=credited_available, unit_available_rounding_delta_decimal=format(available_difference, "f"),
                    unit_rounding_valuation_price=np.nan, unit_rounding_valuation_price_source="not-needed",
                    unit_rounding_value_cny=0., unit_rounding_value_boundary_cny=0.)
                if unit_difference:
                    opened = bar(date, symbol).get("open", np.nan)
                    reference = (position["last_price"] - event.cash_per_share) / event.share_multiplier
                    mark = opened if _valid(opened) else reference
                    if not _valid(mark):
                        raise ValueError("ETF unit rounding requires raw open or known ex-reference")
                    unit.update(unit_rounding_valuation_price=float(mark),
                        unit_rounding_valuation_price_source="raw-open" if _valid(opened) else "known-ex-reference",
                        unit_rounding_value_cny=float(unit_difference) * float(mark),
                        unit_rounding_value_boundary_cny=float(mark))
            if event_type == "stock":
                action_has_rights = event.cash_per_share > 0 or event.share_multiplier != 1
                potential = shares > 0 or symbol in ever_held
                if (pd.isna(event.record_date) or event.record_date >= event.ex_date):
                    if action_has_rights and potential:
                        raise EntitlementInputError(event, "record-date-missing-or-invalid",
                                                    "stock entitlement requires documented record_date < ex_date")
                    rights_shares = 0
                elif event.record_date < dates[0]:
                    rights_shares = 0  # 本账户开始时只有现金，无开始日前的股份权益。
                elif event_index not in registrations:
                    if action_has_rights and potential:
                        raise EntitlementInputError(event, "record-date-not-observed",
                                                    "stock record_date must be an observed account session")
                    rights_shares = 0
                else:
                    rights_shares, registered_price = registrations[event_index]
            if event_type == "stock" and rights_shares:
                material = event.cash_per_share > 0 or event.share_multiplier != 1
                if material and event.action_requires_manual_review:
                    raise EntitlementInputError(event, "corporate-action-manual-review",
                                                "material stock action requires manual review")
                if event.cash_per_share > 0 and (pd.isna(event.pay_date) or event.pay_date < event.ex_date):
                    raise EntitlementInputError(event, "cash-pay-date-missing-or-invalid",
                                                "stock cash entitlement requires pay_date >= ex_date")
                if event.share_multiplier < 1:
                    raise EntitlementInputError(event, "stock-consolidation-unresolved",
                                                "stock share consolidation requires documented settlement")
                if event.share_multiplier > 1:
                    if (pd.isna(event.share_available_date)
                            or event.share_available_date < event.ex_date):
                        raise EntitlementInputError(event, "share-available-date-missing-or-invalid",
                                                    "stock bonus entitlement requires share_available_date >= ex_date")
                    if position is not None and (position.get("locked_shares", 0) or position.get("exchange_locks", [])):
                        raise EntitlementInputError(event, "overlapping-unreleased-shares",
                                                    "overlapping unreleased stock bonus requires documented settlement")
                    components = (event.stock_bonus_rate, event.capital_conversion_rate)
                    if (not all(np.isfinite(v) and v >= 0 for v in components)
                            or abs(1 + sum(components) - event.share_multiplier) > 1e-8):
                        raise EntitlementInputError(event, "share-components-missing-or-conflicting",
                                                    "stock share increase requires verified bonus/conversion components")
                    try:
                        bonus_rate, capital_rate = Decimal(event.stock_bonus_rate_decimal), Decimal(event.capital_conversion_rate_decimal)
                        valid_precise = all(v.is_finite() and v >= 0 for v in (bonus_rate, capital_rate))
                        valid_precise &= abs(float(bonus_rate) - event.stock_bonus_rate) <= 1e-12
                        valid_precise &= abs(float(capital_rate) - event.capital_conversion_rate) <= 1e-12
                    except InvalidOperation:
                        valid_precise = False
                    if not valid_precise:
                        raise EntitlementInputError(event, "share-components-missing-or-conflicting", "invalid precise share components")
                    exact_bonus, credited_bonus, bonus_fraction = _whole_exchange(rights_shares, bonus_rate)
                    exact_capital, credited_capital, capital_fraction = _whole_exchange(rights_shares, capital_rate)
                    component.update(bonus_shares_exact_decimal=format(exact_bonus, "f"), bonus_shares_credited=credited_bonus,
                        bonus_uncredited_fraction_decimal=format(bonus_fraction, "f"), capital_shares_exact_decimal=format(exact_capital, "f"),
                        capital_shares_credited=credited_capital, capital_uncredited_fraction_decimal=format(capital_fraction, "f"))
                    bonus_shares = float(exact_bonus)
                    if exact_bonus > 0:
                        if not _valid(event.bonus_tax_par_value_per_share):
                            raise EntitlementInputError(event, "bonus-tax-par-value-missing",
                                                        "stock bonus tax requires documented par_value")
                        if (pd.isna(event.bonus_tax_basis_source_ref)
                                or not str(event.bonus_tax_basis_source_ref).strip()):
                            raise EntitlementInputError(event, "bonus-tax-source-missing",
                                                        "stock bonus tax requires basis_source_ref")
                        taxed_bonus = credited_bonus + int(bool(bonus_fraction))
                        component["bonus_taxable_shares"] = taxed_bonus
                        component["bonus_tax_rounding_surcharge_cny"] = float(Decimal(taxed_bonus) - exact_bonus) * event.bonus_tax_par_value_per_share * event_bonus_tax
                        component["bonus_tax_rounding_upper_bound_cny"] = event.bonus_tax_par_value_per_share * event_bonus_tax if bonus_fraction else 0.
                        bonus_taxable_amount = taxed_bonus * event.bonus_tax_par_value_per_share
                        bonus_tax_amount = bonus_taxable_amount * event_bonus_tax
                        bonus_tax_date = (event.bonus_tax_pay_date if event.bonus_tax_pay_date_provided
                                          else event.share_available_date)
                        if pd.isna(bonus_tax_date) or bonus_tax_date < event.ex_date:
                            raise EntitlementInputError(event, "bonus-tax-date-missing-or-invalid",
                                                        "stock bonus requires bonus_tax_pay_date >= ex_date")
            if bonus_fraction or capital_fraction:
                raw_price = bar(date, symbol).get("open", np.nan)
                base_price = position["last_price"] if position is not None else registered_price
                reference_price = (base_price - event.cash_per_share) / event.share_multiplier
                mark = raw_price if _valid(raw_price) else reference_price
                if not _valid(mark):
                    raise EntitlementInputError(event, "fraction-valuation-price-missing", "fractional rights require raw open or known ex-reference")
                lost = float(bonus_fraction + capital_fraction) * float(mark)
                bound = (int(bool(bonus_fraction)) + int(bool(capital_fraction))) * float(mark)
                component.update(fractional_valuation_price=float(mark),
                    fractional_valuation_price_source="raw-open" if _valid(raw_price) else "known-ex-reference",
                    uncredited_fractional_value_cny=lost, fractional_value_upper_bound_cny=bound,
                    fractional_pressure_value_cny=lost + component["bonus_tax_rounding_surcharge_cny"],
                    fractional_pressure_upper_bound_cny=bound + component["bonus_tax_rounding_upper_bound_cny"])
            entitlement = rights_shares * event.cash_per_share
            tax_amount = entitlement * rule["cash_dividend_tax"]
            net_entitlement = entitlement - tax_amount
            if entitlement:
                receivables.append(dict(symbol=symbol, ex_date=event.ex_date,
                                         record_date=event.record_date if event_type == "stock" else pd.NaT,
                                         pay_date=event.pay_date, entitled_shares=rights_shares,
                                         gross_amount=entitlement, tax_amount=tax_amount,
                                         amount=net_entitlement, paid_date=pd.NaT,
                                         claim_kind="cash_dividend",
                                         source_ref=event.source_ref))
            if bonus_tax_amount:
                receivables.append(dict(symbol=symbol, ex_date=event.ex_date, pay_date=bonus_tax_date,
                    record_date=event.record_date,
                    entitled_shares=rights_shares, gross_amount=0., tax_amount=bonus_tax_amount,
                    amount=-bonus_tax_amount, paid_date=pd.NaT, claim_kind="stock_bonus_tax",
                    bonus_shares=bonus_shares, taxable_amount=bonus_taxable_amount,
                    bonus_shares_exact_decimal=component["bonus_shares_exact_decimal"], bonus_shares_credited=component["bonus_shares_credited"],
                    bonus_taxable_shares=component["bonus_taxable_shares"], bonus_tax_rounding_surcharge_cny=component["bonus_tax_rounding_surcharge_cny"],
                    bonus_tax_rounding_upper_bound_cny=component["bonus_tax_rounding_upper_bound_cny"],
                    bonus_tax_par_value_per_share=event.bonus_tax_par_value_per_share,
                    bonus_tax_basis_source_ref=event.bonus_tax_basis_source_ref, source_ref=event.source_ref))
            delivered = component["bonus_shares_credited"] + component["capital_shares_credited"] if event_type == "stock" else 0
            if position is None and delivered > 0:
                position = positions.setdefault(symbol, dict(shares=0, available=0, average_cost=0.,
                                                             last_price=registered_price))
            if position is not None:
                new_shares = (shares + delivered if event_type == "stock" else
                              credited_units if explicit_unit else shares * event.share_multiplier)
                if explicit_unit and new_shares <= 0:
                    raise ValueError("ETF rounding to zero units requires separate documented settlement")
                if abs(new_shares - round(new_shares)) > 1e-7:
                    if event_type == "stock":
                        raise EntitlementInputError(event, "fractional-entitlement-unresolved",
                                                    "fractional split entitlement requires documented settlement")
                    raise ValueError("fractional split entitlement requires documented settlement")
                position["shares"] = int(round(new_shares))
                if (event_type == "stock" and delivered > 0
                        and event.share_available_date > date):
                    position["locked_shares"] = position["shares"] - shares
                    position["share_available_date"] = event.share_available_date
                else:
                    position["available"] = (position["available"] + int(round(delivered)) if event_type == "stock"
                                             else credited_available if explicit_unit
                                             else int(round(position["available"] * event.share_multiplier)))
                position["average_cost"] = (position["average_cost"] * shares / new_shares if event_type == "stock"
                                            or explicit_unit else position["average_cost"] / event.share_multiplier)
                position["last_price"] = (position["last_price"] - event.cash_per_share) / event.share_multiplier
                if not _valid(position["last_price"]):
                    if event_type == "stock":
                        raise EntitlementInputError(event, "corporate-action-price-inconsistent",
                                                    "corporate action inconsistent with last known raw quote")
                    raise ValueError("corporate action inconsistent with last known raw quote")
            if plan is not None and plan["targets"] is not None and symbol in plan["targets"]:
                plan["targets"][symbol] = int(math.floor(plan["targets"][symbol] * event.share_multiplier + 1e-9))
            if event.ex_date >= dates[0]:
                logs["actions"].append(dict(trade_date=date, symbol=symbol, event="ex_date",
                                             ex_date=event.ex_date, pay_date=event.pay_date,
                                             cash_per_share=event.cash_per_share,
                                             share_multiplier=event.share_multiplier,
                                             shares_before=shares,
                                             entitled_shares=rights_shares,
                                             record_date=event.record_date if event_type == "stock" else pd.NaT,
                                             share_available_date=event.share_available_date,
                                             stock_bonus_rate=event.get("stock_bonus_rate", np.nan),
                                             capital_conversion_rate=event.get("capital_conversion_rate", np.nan),
                                             shares_after=0 if position is None else position["shares"],
                                             receivable_created=net_entitlement - bonus_tax_amount,
                                             bonus_shares=bonus_shares, bonus_taxable_amount=bonus_taxable_amount,
                                             bonus_tax_amount=bonus_tax_amount, bonus_tax_pay_date=bonus_tax_date,
                                             **component,
                                             **unit,
                                             stock_bonus_rate_decimal=event.get("stock_bonus_rate_decimal", None),
                                             capital_conversion_rate_decimal=event.get("capital_conversion_rate_decimal", None),
                                             source_ref=event.source_ref))
            notify("corporate_action", date, record=logs["actions"][-1] if event.ex_date >= dates[0] else None, state=state)
        for event_index, event in exchange_sessions.get(index, ()):
            if event_index in applied_exchanges:
                continue
            applied_exchanges.add(event_index)
            old = positions.get(event.symbol)
            if old is None or old["shares"] == 0:
                continue
            if old["available"] != old["shares"]:
                raise LifecycleInputError(event, "old-unreleased-rights", "old share-exchange position has unreleased rights")
            ratio = Decimal(event.ratio)
            new = positions.get(event.new_symbol)
            new_before = 0 if new is None else new["shares"]
            price = bar(date, event.new_symbol).get("open", np.nan)
            valuation_source = "raw-open"
            if not _valid(price):
                permitted = (isinstance(event.pre_listing_valuation_policy, str)
                    and event.pre_listing_valuation_policy == PRELISTING_VALUATION_POLICY
                    and date < event.share_available_date and new_before == 0
                    and pd.isna(price) and _valid(old["last_price"]))
                if not permitted:
                    raise LifecycleInputError(event, "new-open-missing-or-invalid", "share-exchange new raw open is missing or invalid")
                with localcontext() as context:
                    context.prec = max(50, len(ratio.as_tuple().digits) + 20)
                    price = float(Decimal(str(old["last_price"])) / ratio)
                if not _valid(price):
                    raise LifecycleInputError(event, "new-open-missing-or-invalid", "share-exchange known reference is invalid")
                valuation_source = "known-old-last-over-final-ratio"
            exact, issued, fraction = _whole_exchange(old["shares"], ratio)
            if issued:
                new = positions.setdefault(event.new_symbol, dict(shares=0, available=0, average_cost=0., last_price=float(price)))
                cost = new["average_cost"] * new_before + old["average_cost"] * old["shares"] * float(Decimal(issued) / exact)
                new["shares"] += issued
                new["average_cost"] = cost / new["shares"]
                new["last_price"] = float(price)
                if event.share_available_date > date:
                    new.setdefault("exchange_locks", []).append((event.share_available_date, issued))
                else:
                    new["available"] += issued
                ever_held.add(event.new_symbol)
            lifecycle_logs.append(dict(conversion_id=event.conversion_id, kind=event.kind,
                symbol=event.symbol, new_symbol=event.new_symbol, exchange_date=event.exchange_date,
                executed_date=date, record_date=event.record_date, source_publication_date=event.source_publication_date,
                share_available_date=event.share_available_date, ratio=event.ratio,
                old_shares_before=old["shares"], old_shares_after=0, new_shares_before=new_before,
                new_shares_after=new_before + issued, new_shares_issued=issued,
                uncredited_fractional_shares=float(fraction), uncredited_fractional_shares_decimal=format(fraction, "f"),
                fractional_valuation_price=float(price), uncredited_fractional_value_cny=float(fraction * Decimal(str(price))),
                fractional_value_upper_bound_cny=float(price) if fraction else 0., fractional_policy=event.fractional_policy,
                source_ref=event.source_ref, status="executed", valuation_price_source=valuation_source,
                pre_listing_valuation_policy=event.pre_listing_valuation_policy))
            del positions[event.symbol]
            notify("lifecycle", date, record=lifecycle_logs[-1], state=state)
            if plan is not None:
                if event.symbol in plan["weights"]:
                    plan["weights"][event.new_symbol] = plan["weights"].get(event.new_symbol, 0.) + plan["weights"].pop(event.symbol)
                if plan["targets"] is not None and event.symbol in plan["targets"]:
                    old_target = plan["targets"].pop(event.symbol)
                    mapped = _whole_exchange(old_target, ratio)[1]
                    plan["targets"][event.new_symbol] = plan["targets"].get(event.new_symbol, 0) + mapped
        # 同日先到账现金分红，再支付已确认的送股税；不从未来支付垫付现金。
        for claim in sorted(receivables, key=lambda row: row["claim_kind"] == "stock_bonus_tax"):
            if pd.isna(claim["paid_date"]) and claim["pay_date"] <= date:
                settlement_cash_start = len(logs["cash"])
                settlement_active = True
                if claim["claim_kind"] == "stock_bonus_tax":
                    if cash + 1e-9 < claim["tax_amount"]:
                        raise EntitlementInputError(claim, "insufficient-cash-for-bonus-tax",
                                                    "insufficient cash to settle stock bonus tax")
                    cash_move(date, "stock_bonus_tax", claim["symbol"], -claim["tax_amount"])
                else:
                    cash_move(date, "dividend_payment", claim["symbol"], claim["gross_amount"])
                if claim["claim_kind"] == "cash_dividend" and claim["tax_amount"]:
                    cash_move(date, "dividend_tax", claim["symbol"], -claim["tax_amount"])
                claim["paid_date"] = date
                settlement_active = False
                notify("payment", date, record=claim,
                       cash_flows=logs["cash"][settlement_cash_start:], state=state)
        for _, event in credit_sessions.get(index, ()):
            symbol = event.symbol
            if event.record_date < dates[0]:
                eligible = 0
            elif event.event_id in credit_registrations:
                eligible = credit_registrations[event.event_id]
            else:
                raise ShareCreditInputError(event, "missing-record-snapshot", "share credit requires record-date closing shares")
            position = positions.get(symbol)
            before_shares = 0 if position is None else position["shares"]
            before_available = 0 if position is None else position["available"]
            before_cost = 0. if position is None else position["average_cost"]
            before_price = np.nan if position is None else position["last_price"]
            mark, mark_source = None, "not-needed"
            if eligible:
                mark = bar(date, symbol).get("open", np.nan)
                mark_source = "raw-open"
                if not _valid(mark) and _valid(before_price):
                    mark, mark_source = before_price, "carried-position-price"
                if not _valid(mark):
                    prior = frame.loc[frame.symbol.eq(symbol) & frame.trade_date.lt(date), ["trade_date", "close"]]
                    prior = prior.loc[prior.close.map(_valid)].sort_values("trade_date")
                    if len(prior):
                        prior_date, mark = prior.iloc[-1][["trade_date", "close"]]
                        # 无原仓估值可承接时，不猜跨普通除权的旧报价单位。
                        intervening = events[events.symbol.eq(symbol) & events.ex_date.gt(prior_date) & events.ex_date.le(date)]
                        if len(intervening):
                            raise ShareCreditInputError(event, "prior-mark-unit-unresolved", "share credit prior mark crosses an ordinary action")
                        mark_source = "prior-observed-close"
                if not _valid(mark):
                    raise ShareCreditInputError(event, "credit-mark-missing", "share credit has no usable known mark")
            terms = calculate_credit(int(eligible), int(event.quantity_numerator), int(event.quantity_denominator),
                rounding=event.quantity_rounding, mark_price=mark,
                tax_reserve_rate=event.income_tax_reserve_rate_decimal)
            reserve, quantity = terms["tax_reserve_cny"], terms["credited_shares"]
            if reserve > cash + 1e-9:
                raise ShareCreditInputError(event, "insufficient-cash-for-model-reserve", "share credit model reserve requires available cash")
            if quantity:
                position = positions.setdefault(symbol, dict(shares=0, available=0, average_cost=0., last_price=float(mark)))
                old_cost = position["average_cost"] * position["shares"]
                position["shares"] += quantity
                position["average_cost"] = old_cost / position["shares"]
                position.setdefault("share_credit_locks", []).append((event.share_available_date, quantity))
                ever_held.add(symbol)
            debit_date = pd.NaT
            if reserve:
                cash_move(date, "share_credit_tax_reserve:" + event.event_id, symbol, -reserve)
                debit_date = date
            after = positions.get(symbol)
            terms.pop("tax_reserve_rate_decimal", None)
            terms.pop("rounding_and_tax_are_model_assumptions", None)
            credit_logs.append(dict(event.to_dict(), executed_date=date, **terms,
                valuation_price_source=mark_source, cash_reserve_debit_date=debit_date,
                shares_before=before_shares, shares_after=0 if after is None else after["shares"],
                available_shares_before=before_available, available_shares_after=0 if after is None else after["available"],
                average_cost_before=before_cost, average_cost_after=0. if after is None else after["average_cost"],
                last_price_before=before_price, last_price_after=np.nan if after is None else after["last_price"],
                status="credited" if eligible else "no-entitlement"))
            notify("share_credit", date, record=credit_logs[-1], state=state)
        notify("before_policy", date, state=state)
        if policy_step is not None:
            policy_step(date, policy_view(date, used))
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
                    notify("plan_frozen", date, record=dict(execution_date=plan["execution_date"],
                        observation_date=plan["observation_date"], planning_nav=total,
                        targets=plan["targets"], weights=plan["weights"], last_index=plan["last_index"]))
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
        day_trades = logs["trades"][day_trade_start:]
        for receipt in lifecycle_logs:
            if receipt["executed_date"] == date:
                for side, field in (("buy", "new_shares_bought_after_conversion"), ("sell", "new_shares_sold_after_conversion")):
                    receipt[field] = sum(t["filled_shares"] for t in day_trades if t["symbol"] == receipt["new_symbol"] and t["side"] == side)
                receipt["new_shares_end_of_day"] = positions.get(receipt["new_symbol"], {}).get("shares", 0)
        for event_index, symbol in record_days.get(date, []):
            registered = positions.get(symbol, {})
            registrations[event_index] = (registered.get("shares", 0), registered.get("last_price", np.nan))
        if has_share_credits:
            for event_id, symbol in credit_record_days.get(date, []):
                credit_registrations[event_id] = positions.get(symbol, {}).get("shares", 0)
        total, held, unpaid = value(date, "close")
        logs["equity"].append(dict(trade_date=date, cash=cash, positions_value=held,
                                   receivables=unpaid, total_value=total, cash_ratio=cash / total,
                                   daily_return=total / previous_total - 1))
        notify("session_close", date, record=logs["equity"][-1], state=state)
        previous_date, previous_total = date, total
    if plan is not None:
        finish_plan(dates[-1], "unfinished_at_end")
    order_columns = ["trade_date", "observation_date", "symbol", "side", "requested_shares",
                     "filled_shares", "unfilled_shares", "price", "commission", "stamp_tax",
                     "transfer_fee", "total_fee", "gross_value",
                     "lag_median_volume", "reason"]
    if asset_type == "stock" or mixed:
        order_columns += ["position_shares_before", "available_shares_before"]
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
    if asset_type == "stock" or mixed:
        columns["actions"] += ["record_date", "share_available_date", "entitled_shares", "stock_bonus_rate",
                               "capital_conversion_rate", "bonus_shares", "bonus_taxable_amount",
                               "bonus_tax_amount", "bonus_tax_pay_date"]
        columns["actions"] += COMPONENT_COLUMNS
    if etf_unit_logging:
        columns["actions"] += ETF_UNIT_COLUMNS
    result = {name: pd.DataFrame(rows, columns=columns[name]) for name, rows in logs.items()}
    claim_columns = ["symbol", "ex_date", "pay_date", "entitled_shares", "gross_amount", "tax_amount",
                     "amount", "paid_date", "source_ref"]
    if asset_type == "stock" or mixed:
        claim_columns += ["record_date", "claim_kind", "bonus_shares", "taxable_amount",
                          "bonus_tax_par_value_per_share", "bonus_tax_basis_source_ref"]
        claim_columns += ["bonus_shares_exact_decimal", "bonus_shares_credited", "bonus_taxable_shares",
                          "bonus_tax_rounding_surcharge_cny", "bonus_tax_rounding_upper_bound_cny"]
    result["receivables"] = pd.DataFrame(receivables, columns=claim_columns)
    if asset_type == "stock" or mixed:
        result["lifecycle"] = pd.DataFrame(lifecycle_logs, columns=LIFECYCLE_COLUMNS)
    if mixed:
        result["instrument_rules"] = pd.DataFrame([dict(symbol=symbol, **rules[symbol])
            for symbol in sorted(rules)], columns=["symbol", *INSTRUMENT_FIELDS])
    if has_share_credits:
        result["share_credit_inputs"] = credit_inputs
        result["share_credits"] = pd.DataFrame(credit_logs, columns=SHARE_CREDIT_LEDGER_COLUMNS)
    result["metrics"] = performance_metrics(result["equity"], result["trades"], trading_days=250)
    result["metrics"]["annualized_turnover"] = result["metrics"]["turnover"] * 250 / len(dates)
    result["metrics"]["turnover_definition"] = "two-sided gross traded value / average NAV"
    result["metrics"]["accounting"] = "raw-price; ex-date receivable; pay-date cash; zero cash rate by default"
    if asset_type == "stock" or cash_dividend_tax:
        result["metrics"]["accounting"] += (
            "; historical transaction taxes; conservative fixed-rate dividend tax reserve "
            + format(cash_dividend_tax, ".6g"))
    if asset_type == "stock":
        result["metrics"]["accounting"] += (
            "; sourced-face-value stock-bonus tax reserve " + format(stock_bonus_tax, ".6g")
            + "; bonus tax cash on explicit date or share listing; conversion excluded")
    if has_share_credits:
        result["metrics"]["accounting"] += (
            "; non-dilutive compensation shares; credit-date recognition; input-declared whole-share and market-value reserve scenarios")
    if mixed:
        result["metrics"]["accounting"] += "; explicit per-instrument costs, taxes and corporate-action types; see instrument_rules"
    return result
