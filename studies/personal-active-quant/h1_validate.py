"""独立核对H1已导出的账本；不运行策略/账户，不生成替代净值。

完整账户核对现金、股份、登记权益、净应收和总资产；其余账户明确仅核对指标及
成交费用。holdings.close是导出的估值值，只有另传raw_bars才核对独立开收盘来源。
"""

import argparse
from collections import defaultdict
from decimal import Decimal, InvalidOperation, ROUND_FLOOR, ROUND_CEILING, localcontext
import json
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ("annualized_return", "sharpe", "maximum_drawdown", "longest_underwater_trading_days")
FULL = ("cash", "holdings", "receivables", "actions")
PRELISTING_VALUATION_POLICY = "carry-old-last-value-through-final-ratio"
PRELISTING_PRICE_SOURCE = "known-old-last-over-final-ratio"


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _read(folder, name, required=True):
    paths = [p for p in (folder / (name + ".csv"), folder / (name + ".csv.gz")) if p.exists()]
    if len(paths) != 1:
        if not paths and not required:
            return None
        raise ValueError("missing-or-ambiguous-table:" + name)
    precise = ("ratio", "uncredited_fractional_shares_decimal", "stock_bonus_rate_decimal", "capital_conversion_rate_decimal",
               "bonus_shares_exact_decimal", "bonus_uncredited_fraction_decimal", "capital_shares_exact_decimal",
               "capital_uncredited_fraction_decimal", "unit_multiplier_decimal", "unit_shares_exact_decimal",
               "unit_rounding_delta_decimal", "unit_available_exact_decimal", "unit_available_rounding_delta_decimal")
    frame = pd.read_csv(paths[0], dtype={field: "string" for field in precise})
    for column in frame:
        if column.endswith("_date"):
            original = frame[column]
            frame[column] = pd.to_datetime(original, errors="coerce").dt.normalize()
            if (original.notna() & frame[column].isna()).any():
                raise ValueError("invalid-date:" + name + "." + column)
    return frame


def _require(frame, columns, name):
    if set(columns).difference(frame):
        raise ValueError("missing-fields:" + name)


def _numbers(frame, columns):
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise")


def _error(left, right):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.size == 0:
        return 0.
    return float(np.max(np.abs(a - b))) if np.isfinite(a).all() and np.isfinite(b).all() else float("inf")


def _metrics(values, initial, trades, dates):
    returns = values / np.r_[initial, values[:-1]] - 1
    curve = np.r_[initial, values]
    peaks = np.maximum.accumulate(curve)
    drawdown = 1 - curve / peaks
    longest = run = 0
    for value, peak in zip(curve, peaks):
        run = run + 1 if value < peak - 1e-8 else 0
        longest = max(longest, run)
    deviation = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.
    return dict(annualized_return=float((values[-1] / initial) ** (250 / len(values)) - 1),
                sharpe=float(returns.mean() / deviation * np.sqrt(250)) if deviation else None,
                maximum_drawdown=float(drawdown.max()), longest_underwater_trading_days=longest,
                annualized_volatility=deviation * np.sqrt(250),
                total_return=float(values[-1] / initial - 1),
                turnover=float(trades.gross_value.sum() / values.mean()),
                yearly_returns={str(year): float(np.prod(1 + returns[np.asarray(dates.year) == year]) - 1)
                                for year in sorted(set(dates.year))})


def _metric_issues(actual, expected):
    issues = []
    for key in METRICS:
        if key not in expected:
            issues.append(dict(code="missing-reported-metric", metric=key))
            continue
        left, right = actual[key], expected[key]
        right = None if right is None or pd.isna(right) else right
        same = left is None and right is None
        if left is not None and right is not None:
            same = bool(np.isclose(float(left), float(right), atol=1e-9, rtol=1e-8))
        if not same:
            issues.append(dict(code="reported-metric", metric=key, recomputed=left, reported=right))
    return issues


def _quantity_rules(trades, parameters, check, full_context=False):
    """数量约束独立于price字段；不足200的卖出必须有完整余额证据。

    SSE 2019-04-10第7问：https://edu.sse.com.cn/tib/qa/c/4761956.shtml
    完整账本稍后重建股份与可卖数量；精简账本只能核对显式导出的订单前快照。
    """
    _require(trades, ["symbol", "side", "filled_shares"], "trade-quantities")
    _numbers(trades, ["filled_shares"])
    if parameters.get("asset_type", "stock") != "stock":
        return
    star = trades.symbol.astype(str).str.upper().str.startswith(("SH688", "SH689"))
    check("star-buy-minimum", trades.loc[star & trades.side.eq("buy"), "filled_shares"].ge(200).all())
    small = trades[star & trades.side.eq("sell") & trades.filled_shares.lt(200)]
    fields = ["position_shares_before", "available_shares_before"]
    if small.empty:
        return
    if set(fields).difference(small):
        if not full_context:
            check("star-small-exit-unverified", False, reason="missing full-position and available-position snapshots")
        return
    context = small[fields].apply(pd.to_numeric, errors="coerce")
    known = np.isfinite(context).all().all()
    if not known:
        if not full_context:
            check("star-small-exit-unverified", False, reason="nonfinite position snapshots")
        return
    check("star-sell-minimum", (context.position_shares_before.lt(200)
          & small.filled_shares.eq(context.position_shares_before)
          & context.available_shares_before.eq(context.position_shares_before)).all())


def _fees(trades, parameters, check, tolerance):
    required = ["trade_date", "symbol", "side", "filled_shares", "price", "gross_value",
                "commission", "stamp_tax", "transfer_fee", "total_fee"]
    _require(trades, required, "trades")
    _numbers(trades, required[3:])
    check("duplicate-trade", not trades.duplicated(["trade_date", "symbol", "side"]).any())
    check("trade-side", trades.side.isin(["buy", "sell"]).all())
    check("trade-gross", _error(trades.gross_value, trades.filled_shares * trades.price) <= tolerance)
    check("trade-quantity", (trades.filled_shares.gt(0) & trades.filled_shares.mod(1).eq(0)).all())
    check("trade-price", np.isfinite(trades.price).all() and trades.price.gt(0).all() and trades.gross_value.gt(0).all())
    check("buy-round-lots", trades.loc[trades.side.eq("buy"), "filled_shares"].mod(100).eq(0).all())
    gross = trades.gross_value.to_numpy(float)
    commission = np.maximum(parameters.get("min_commission", 5.), gross * parameters.get("commission", .0003))
    stamp = np.where(trades.side.eq("sell"), gross * np.where(trades.trade_date.lt("2023-08-28"), .001, .0005), 0.)
    transfer = gross * np.where(trades.trade_date.lt("2022-04-29"), .00002, .00001)
    if parameters.get("asset_type", "stock") == "etf":
        stamp, transfer = np.zeros(len(trades)), np.zeros(len(trades))
    errors = [_error(trades.commission, commission), _error(trades.stamp_tax, stamp),
              _error(trades.transfer_fee, transfer), _error(trades.total_fee, commission + stamp + transfer)]
    check("transaction-fees", max(errors) <= tolerance, max_error_cny=max(errors))
    return {name: float(trades[name].sum()) for name in ("commission", "stamp_tax", "transfer_fee", "total_fee")}


def _exchange_price_source(receipt):
    value = receipt.get("valuation_price_source")
    return "raw-open" if value is None or pd.isna(value) else value


def _prelisting_reference(receipt, holdings, dates):
    """从转换前一账户日的旧股持仓估值重推，不读取未来新股报价。"""
    try:
        day = pd.Timestamp(receipt["executed_date"])
        sessions = pd.DatetimeIndex(dates)
        previous = sessions.searchsorted(day, side="left") - 1
        if previous < 0:
            return np.nan
        old = holdings[holdings.symbol.eq(receipt["symbol"])
                       & holdings.trade_date.eq(sessions[previous]) & holdings.shares.gt(0)]
        ratio = Decimal(str(receipt["ratio"]))
        if len(old) != 1 or not ratio.is_finite() or ratio <= 0 or not np.isfinite(old.iloc[0].close) or old.iloc[0].close <= 0:
            return np.nan
        with localcontext() as context:
            context.prec = max(50, len(ratio.as_tuple().digits) + 20)
            return float(Decimal(str(old.iloc[0].close)) / ratio)
    except (ValueError, TypeError, KeyError, InvalidOperation):
        return np.nan


def _prelisting_permitted(receipt):
    return (isinstance(receipt.get("pre_listing_valuation_policy"), str)
            and receipt.get("pre_listing_valuation_policy") == PRELISTING_VALUATION_POLICY
            and receipt["executed_date"] < receipt["share_available_date"]
            and receipt["new_shares_before"] == 0)


def _source_prices(raw_bars, holdings, trades, parameters, check, tolerance, lifecycle=None, actions=None, calendar=None, source_actions=None):
    if raw_bars is None:
        return dict(status="unavailable", reason="no independent raw bars supplied; exported marks are ledger evidence only")
    raw = (pd.read_parquet(raw_bars) if str(raw_bars).endswith(".parquet") else pd.read_csv(raw_bars)) if isinstance(raw_bars, (str, Path)) else pd.DataFrame(raw_bars).copy()
    _require(raw, ["symbol", "trade_date", "open", "close"], "raw-bars")
    raw["trade_date"] = pd.to_datetime(raw.trade_date).dt.normalize()
    if raw.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("duplicate-raw-bars")
    if holdings.empty:
        marks = pd.DataFrame({"close_source": pd.Series(dtype=float), "close_ledger": pd.Series(dtype=float)})
    else:
        marks = holdings.merge(raw[["symbol", "trade_date", "close"]], on=["symbol", "trade_date"],
                           how="left", suffixes=("_ledger", "_source"), validate="many_to_one")
    valid = np.isfinite(marks.close_source) & marks.close_source.gt(0)
    check("raw-close", _error(marks.loc[valid, "close_ledger"], marks.loc[valid, "close_source"]) <= tolerance)
    fills = trades.merge(raw[["symbol", "trade_date", "open"]], on=["symbol", "trade_date"], how="left", validate="many_to_one")
    expected = fills.open * np.where(fills.side.eq("buy"), 1 + parameters.get("slippage", .002), 1 - parameters.get("slippage", .002))
    check("raw-open-slippage", _error(fills.price, expected) <= tolerance and fills.open.gt(0).all())
    lifecycle_count, prelisting_count, carried_keys = 0, 0, set()
    if lifecycle is not None and not lifecycle.empty:
        converted = lifecycle.merge(raw[["symbol", "trade_date", "open"]].rename(
            columns={"symbol": "new_symbol", "trade_date": "executed_date", "open": "conversion_open"}),
            on=["new_symbol", "executed_date"], how="left", validate="many_to_one")
        sessions = pd.DatetimeIndex(calendar) if calendar is not None else pd.DatetimeIndex(sorted(raw.trade_date.unique()))
        source_close = {(r.symbol, r.trade_date): r.close for r in raw.itertuples(index=False)}
        for receipt in converted.to_dict("records"):
            source = _exchange_price_source(receipt)
            opened = receipt["conversion_open"]
            if source != PRELISTING_PRICE_SOURCE:
                check("lifecycle-raw-open", source == "raw-open" and np.isfinite(opened) and opened > 0
                      and abs(receipt["fractional_valuation_price"] - opened) <= tolerance)
                continue
            prelisting_count += 1
            reference = _prelisting_reference(receipt, holdings, sessions)
            permitted = _prelisting_permitted(receipt) and pd.isna(opened)
            check("lifecycle-prelisting-policy", permitted)
            check("lifecycle-raw-open", pd.isna(opened))
            check("lifecycle-prelisting-reference", np.isfinite(reference) and reference > 0
                  and abs(receipt["fractional_valuation_price"] - reference) <= tolerance)
            old_quotes = raw[raw.symbol.eq(receipt["symbol"]) & raw.trade_date.lt(receipt["executed_date"])
                             & np.isfinite(raw.close) & raw.close.gt(0)].sort_values("trade_date")
            known = np.nan
            if len(old_quotes):
                last = old_quotes.iloc[-1]
                known = float(last.close)
                if actions is not None and len(actions):
                    intervening = actions[actions.symbol.eq(receipt["symbol"])
                        & actions.trade_date.gt(last.trade_date) & actions.trade_date.lt(receipt["executed_date"])]
                    for action in intervening.sort_values("trade_date").itertuples(index=False):
                        known = (known - action.cash_per_share) / action.share_multiplier
                try:
                    with localcontext() as context:
                        ratio = Decimal(str(receipt["ratio"]))
                        context.prec = max(50, len(ratio.as_tuple().digits) + 20)
                        known = float(Decimal(str(known)) / ratio)
                except (InvalidOperation, ValueError):
                    known = np.nan
            known_valid = np.isfinite(known) and known > 0 and abs(known - reference) <= tolerance
            check("lifecycle-prelisting-raw-old-reference", known_valid)
            carry = reference
            selected = holdings[holdings.symbol.eq(receipt["new_symbol"])
                & holdings.trade_date.ge(receipt["executed_date"])
                & holdings.trade_date.lt(receipt["share_available_date"])].sort_values("trade_date")
            for held in selected.itertuples(index=False):
                quoted = source_close.get((held.symbol, held.trade_date), np.nan)
                if pd.notna(quoted) and np.isfinite(quoted) and quoted > 0:
                    carry = quoted
                else:
                    if actions is not None and len(actions) and held.trade_date > receipt["executed_date"]:
                        for action in actions[actions.symbol.eq(held.symbol)
                                & actions.trade_date.eq(held.trade_date)].itertuples(index=False):
                            carry = (carry - action.cash_per_share) / action.share_multiplier
                    correct = (permitted and known_valid and np.isfinite(carry)
                        and abs(held.close - carry) <= tolerance
                        and getattr(held, "stale_quote", False) == True)
                    check("lifecycle-prelisting-carried-mark", correct)
                    if correct:
                        carried_keys.add((held.symbol, held.trade_date))
        lifecycle_count = len(converted)
    component_count = 0
    if actions is not None and "share_fractional_policy" in actions:
        source_open = {(r.symbol, r.trade_date): r.open for r in raw.itertuples(index=False)}
        close_lookup = {(r.symbol, r.trade_date): r.close for r in holdings.itertuples(index=False)}
        for action in actions.to_dict("records"):
            contract = _component_quantities(action, action["entitled_shares"])
            if not contract["fractional"]:
                continue
            component_count += 1
            opening = source_open.get((action["symbol"], action["trade_date"]), np.nan)
            if pd.notna(opening) and np.isfinite(opening) and opening > 0:
                check("component-source-price", action.get("fractional_valuation_price_source") == "raw-open"
                      and abs(action["fractional_valuation_price"] - opening) <= tolerance)
            else:
                sessions = pd.DatetimeIndex(calendar) if calendar is not None else pd.DatetimeIndex(sorted(raw.trade_date.unique()))
                previous = sessions.searchsorted(action["trade_date"], side="left") - 1
                base = close_lookup.get((action["symbol"], sessions[previous]), np.nan) if previous >= 0 else np.nan
                if pd.isna(base) or not np.isfinite(base):
                    base = close_lookup.get((action["symbol"], action["record_date"]), np.nan)
                reference = (base - action["cash_per_share"]) / action["share_multiplier"]
                check("component-source-price", action.get("fractional_valuation_price_source") == "known-ex-reference"
                      and np.isfinite(reference) and reference > 0 and abs(action["fractional_valuation_price"] - reference) <= tolerance)
    if actions is not None and "unit_rounding_policy" in actions:
        for action in actions[actions.unit_rounding_policy.notna()].to_dict("records"):
            unit = _etf_unit_contract(action, action["shares_before"], action["unit_available_before"], source_actions)
            if not unit["difference"]:
                continue
            opened = raw.loc[raw.symbol.eq(action["symbol"]) & raw.trade_date.eq(action["trade_date"]), "open"]
            mark = float(opened.iloc[0]) if len(opened) else np.nan
            source = "raw-open"
            if not np.isfinite(mark) or mark <= 0:
                previous = raw[raw.symbol.eq(action["symbol"]) & raw.trade_date.lt(action["trade_date"])
                    & np.isfinite(raw.close) & raw.close.gt(0)].sort_values("trade_date")
                mark = float(previous.close.iloc[-1]) if len(previous) else np.nan
                if len(previous):
                    between = actions[actions.symbol.eq(action["symbol"]) & actions.trade_date.gt(previous.trade_date.iloc[-1])
                                      & actions.trade_date.le(action["trade_date"])].sort_values("trade_date")
                    for adjustment in between.itertuples(index=False):
                        mark = (mark - adjustment.cash_per_share) / adjustment.share_multiplier
                source = "known-ex-reference"
            check("etf-unit-source-price", np.isfinite(mark) and mark > 0
                  and action["unit_rounding_valuation_price_source"] == source
                  and abs(action["unit_rounding_valuation_price"] - mark) <= tolerance)
    carried = pd.Series([(row.symbol, row.trade_date) in carried_keys for row in marks.itertuples(index=False)], index=marks.index, dtype=bool)
    return dict(status="verified" if (valid | carried).all() else "partial", checked_holding_rows=int(valid.sum()),
                checked_trade_rows=len(fills), checked_lifecycle_rows=lifecycle_count,
                checked_lifecycle_prelisting_rows=prelisting_count, checked_carried_reference_holding_rows=int(carried.sum()),
                unverified_carried_mark_rows=int((~(valid | carried)).sum()),
                checked_component_pressure_rows=component_count,
                limitation="pre-listing references are reconstructed non-trade marks; other carried stale marks are not independently source-verified")


def _etf_entitlement_tables(tables, dates):
    """沿现有ETF模型取ex前最后交易日，不应用股票record_date/送红股税规则。"""
    actions, claims, holdings = (tables[name].copy() for name in ("actions", "receivables", "holdings"))
    quantities = {(row.trade_date, row.symbol): row.shares for row in holdings.itertuples(index=False)}
    actions["record_date"] = [dates[i] if (i := dates.searchsorted(day, side="left") - 1) >= 0
                              else pd.NaT for day in actions.ex_date]
    actions["entitled_shares"] = [quantities.get((row.record_date, row.symbol), 0.) for row in actions.itertuples(index=False)]
    actions["stock_bonus_rate"] = 0.
    actions["capital_conversion_rate"] = actions.share_multiplier - 1
    records = {(row.symbol, row.ex_date): row.record_date for row in actions.itertuples(index=False)}
    claims["claim_kind"] = "cash_dividend"
    claims["record_date"] = [records.get((row.symbol, row.ex_date), pd.NaT) for row in claims.itertuples(index=False)]
    return dict(tables, actions=actions, receivables=claims)


def _etf_unit_contract(action, quantity, available, source_actions):
    """只从独立输入取政策和精确倍率；credit由重放持仓计算，不信日志申报。"""
    if source_actions is None:
        raise ValueError("ETF unit rounding requires independent source_actions")
    source = pd.DataFrame(source_actions).copy()
    required = {"symbol", "ex_date", "share_multiplier", "source_ref", "unit_rounding_policy", "unit_rounding_source_ref"}
    if required.difference(source):
        raise ValueError("ETF unit rounding source fields missing")
    chosen = source[source.symbol.eq(action["symbol"]) & pd.to_datetime(source.ex_date).eq(action["ex_date"])]
    if len(chosen) != 1:
        raise ValueError("ETF unit rounding source identity ambiguous")
    src = chosen.iloc[0]
    policy = src.unit_rounding_policy
    if (policy not in {"floor", "ceil"} or not isinstance(src.unit_rounding_source_ref, str)
            or not src.unit_rounding_source_ref.strip() or src.unit_rounding_source_ref != src.source_ref
            or action.get("unit_rounding_policy") != policy
            or action.get("unit_rounding_source_ref") != src.unit_rounding_source_ref
            or action["source_ref"] != src.source_ref):
        raise ValueError("ETF unit rounding policy/source mismatch")
    try:
        ratio = Decimal(str(src.share_multiplier))
        if (not ratio.is_finite() or ratio <= 0 or abs(float(ratio) - action["share_multiplier"]) > 1e-12
                or Decimal(str(action.get("unit_multiplier_decimal"))) != ratio):
            raise ValueError("ETF precise multiplier mismatch")
        with localcontext() as context:
            context.prec = max(50, len(str(abs(int(quantity)))) + len(ratio.as_tuple().digits) + 4)
            exact, exact_available = Decimal(int(quantity)) * ratio, Decimal(int(available)) * ratio
            mode = ROUND_FLOOR if policy == "floor" else ROUND_CEILING
            credited = int(exact.to_integral_value(rounding=mode))
            can_sell = int(exact_available.to_integral_value(rounding=mode))
            difference, available_difference = Decimal(credited) - exact, Decimal(can_sell) - exact_available
        return dict(exact=exact, credited=credited, difference=difference,
                    available_exact=exact_available, available_credited=can_sell,
                    available_difference=available_difference)
    except InvalidOperation:
        raise ValueError("invalid ETF precise unit terms") from None


def _lifecycle_rows(frame, dates, check):
    if frame is None or frame.empty:
        return []
    _require(frame, ["conversion_id", "kind", "symbol", "new_symbol", "executed_date", "exchange_date",
        "share_available_date", "source_publication_date", "ratio", "old_shares_before", "old_shares_after",
        "new_shares_before", "new_shares_after", "new_shares_issued", "uncredited_fractional_shares",
        "fractional_valuation_price", "uncredited_fractional_value_cny", "fractional_value_upper_bound_cny",
        "fractional_policy", "source_ref", "status", "new_shares_bought_after_conversion",
        "new_shares_sold_after_conversion", "new_shares_end_of_day"], "lifecycle")
    check("lifecycle-identity", not frame.conversion_id.duplicated().any()
          and not frame.duplicated(["symbol", "exchange_date"]).any() and frame.status.eq("executed").all()
          and frame.kind.eq("share-exchange").all() and frame.symbol.ne(frame.new_symbol).all()
          and frame.fractional_policy.eq("floor-whole-shares-conservative").all())
    expected_dates = [dates[i] if (i := dates.searchsorted(day, side="left")) < len(dates) else pd.NaT for day in frame.exchange_date]
    check("lifecycle-dates", frame.executed_date.isin(dates).all()
          and frame.executed_date.reset_index(drop=True).eq(pd.Series(expected_dates)).all()
          and frame.share_available_date.ge(frame.exchange_date).all()
          and frame.source_publication_date.lt(frame.exchange_date).all())
    check("lifecycle-source", frame.source_ref.notna().all() and frame.source_ref.astype(str).str.strip().ne("").all())
    for row in frame.to_dict("records"):
        check("lifecycle-valuation-source", _exchange_price_source(row) in {"raw-open", PRELISTING_PRICE_SOURCE})
        policy = row.get("pre_listing_valuation_policy")
        check("lifecycle-prelisting-policy", policy is None or pd.isna(policy) or policy == PRELISTING_VALUATION_POLICY)
    return frame.sort_values(["executed_date", "conversion_id"]).to_dict("records")


def _component_quantities(action, registered):
    zero = dict(bonus=Decimal(0), capital=Decimal(0), credited_bonus=0, credited_capital=0,
                bonus_fraction=Decimal(0), capital_fraction=Decimal(0), taxed_bonus=0, fractional=False)
    if not registered or action["share_multiplier"] <= 1:
        return zero
    result = {}
    try:
        for field, prefix in (("stock_bonus_rate", "bonus"), ("capital_conversion_rate", "capital")):
            raw = action.get(field + "_decimal")
            rate = Decimal(str(action.get(field) if raw is None or pd.isna(raw) else raw))
            if not rate.is_finite() or rate < 0 or abs(float(rate) - float(action[field])) > 1e-12:
                raise ValueError("invalid-share-components")
            with localcontext() as context:
                context.prec = max(50, len(str(int(registered))) + len(rate.as_tuple().digits) + 4)
                exact = Decimal(str(int(registered))) * rate
                credited = int(exact)
                result[prefix] = exact
                result["credited_" + prefix] = credited
                result[prefix + "_fraction"] = exact - Decimal(credited)
    except InvalidOperation as error:
        raise ValueError("invalid-share-components") from error
    result["taxed_bonus"] = result["credited_bonus"] + int(bool(result["bonus_fraction"]))
    result["fractional"] = bool(result["bonus_fraction"] or result["capital_fraction"])
    return result


def _full_ledger(tables, equity, trades, initial, parameters, check, audit, tolerance, lifecycle=None, source_actions=None):
    cash, holdings, claims, actions = (tables[name] for name in FULL)
    dates = pd.DatetimeIndex(equity.trade_date)
    _require(cash, ["trade_date", "event", "symbol", "amount", "cash_after"], "cash")
    _require(holdings, ["trade_date", "symbol", "shares", "close", "market_value"], "holdings")
    _require(claims, ["symbol", "ex_date", "pay_date", "paid_date", "entitled_shares", "gross_amount", "tax_amount", "amount", "claim_kind"], "receivables")
    _require(actions, ["trade_date", "symbol", "ex_date", "record_date", "cash_per_share", "share_multiplier", "shares_before", "shares_after", "entitled_shares"], "actions")
    _numbers(cash, ["amount", "cash_after"])
    _numbers(holdings, ["shares", "close", "market_value"])
    _numbers(claims, ["entitled_shares", "gross_amount", "tax_amount", "amount"])
    _numbers(actions, ["cash_per_share", "share_multiplier", "shares_before", "shares_after", "entitled_shares"])
    check("duplicate-holdings", not holdings.duplicated(["trade_date", "symbol"]).any())
    check("duplicate-action", not actions.duplicated(["symbol", "ex_date"]).any())
    check("duplicate-claim", not claims.duplicated(["symbol", "ex_date", "claim_kind"]).any())
    check("action-dates", actions.ex_date.notna().all() and actions.ex_date.le(actions.trade_date).all())
    check("claim-dates", claims.ex_date.notna().all() and claims.pay_date.notna().all()
          and claims.pay_date.ge(claims.ex_date).all())
    check("claim-gross-tax", np.isfinite(claims[["gross_amount", "tax_amount", "amount"]]).all().all()
          and claims.gross_amount.ge(0).all() and claims.tax_amount.ge(0).all())
    check("holding-quantity-and-price", (np.isfinite(holdings.shares).all() and holdings.shares.ge(0).all()
                                         and holdings.shares.mod(1).eq(0).all()
                                         and np.isfinite(holdings.close).all() and holdings.close.gt(0).all()))
    check("ledger-dates", all(frame.trade_date.isin(dates).all() for frame in (holdings, trades, actions)))
    opening = cash.event.eq("initial_cash")
    check("initial-cash", int(opening.sum()) == 1 and _error(cash.loc[opening, "amount"], [initial]) <= tolerance)
    check("cash-dates", cash.loc[~opening, "trade_date"].isin(dates).all() and cash.loc[opening, "trade_date"].isna().all())
    running_error = _error(cash.cash_after, cash.amount.cumsum())
    audit["max_cash_ledger_error_cny"] = running_error
    check("cash-running-balance", running_error <= tolerance)
    dated = cash.loc[~opening].groupby("trade_date").amount.sum().reindex(dates, fill_value=0.)
    reconstructed_cash = initial + dated.cumsum().to_numpy()
    check("cash-daily-balance", _error(equity.cash, reconstructed_cash) <= tolerance)
    check("cash-nonnegative", cash.cash_after.ge(-tolerance).all() and equity.cash.ge(-tolerance).all())
    expected_moves = defaultdict(float)
    for trade in trades.itertuples(index=False):
        expected_moves[(trade.trade_date, trade.symbol, trade.side)] += (-trade.gross_value - trade.total_fee if trade.side == "buy" else trade.gross_value - trade.total_fee)
    shares = {(row.trade_date, row.symbol): float(row.shares) for row in holdings.itertuples(index=False)}
    expected_claims = {}
    component_contracts = {}
    audit["component_fraction_events_checked"] = 0
    audit["component_bonus_tax_rounding_surcharge_cny"] = 0.
    audit["component_fractional_pressure_value_cny"] = 0.
    audit["component_fractional_pressure_upper_bound_cny"] = 0.
    bonus_claims = {(r["symbol"], r["ex_date"]): r for r in claims.to_dict("records") if r["claim_kind"] == "stock_bonus_tax"}
    for action in actions.to_dict("records"):
        record = action["record_date"]
        registered = shares.get((record, action["symbol"]), 0.) if pd.notna(record) else 0.
        check("record-entitlement", abs(action["entitled_shares"] - registered) <= tolerance)
        key = (action["symbol"], action["ex_date"])
        gross = registered * action["cash_per_share"]
        if gross:
            expected_claims[(*key, "cash_dividend")] = dict(gross=gross, tax=gross * parameters.get("cash_dividend_tax", .2),
                registered=registered, record_date=record, pay_date=action["pay_date"])
        contract = (_component_quantities(action, registered) if parameters.get("asset_type", "stock") == "stock" else None)
        if contract is not None:
            component_contracts[key] = contract
            if contract["fractional"] or action.get("share_fractional_policy") == "component-floor-bonus-tax-ceil-conservative":
                required_components = ("bonus_shares_exact_decimal", "bonus_shares_credited", "bonus_uncredited_fraction_decimal",
                    "capital_shares_exact_decimal", "capital_shares_credited", "capital_uncredited_fraction_decimal")
                known = all(field in action and pd.notna(action[field]) for field in required_components)
                check("component-credit", known and action["bonus_shares_credited"] == contract["credited_bonus"]
                      and action["capital_shares_credited"] == contract["credited_capital"]
                      and Decimal(str(action["bonus_shares_exact_decimal"])) == contract["bonus"]
                      and Decimal(str(action["capital_shares_exact_decimal"])) == contract["capital"]
                      and Decimal(str(action["bonus_uncredited_fraction_decimal"])) == contract["bonus_fraction"]
                      and Decimal(str(action["capital_uncredited_fraction_decimal"])) == contract["capital_fraction"])
            if contract["fractional"] or action.get("share_fractional_policy") == "component-floor-bonus-tax-ceil-conservative":
                audit["component_fraction_events_checked"] += int(contract["fractional"])
                price = action.get("fractional_valuation_price", np.nan) if contract["fractional"] else 0.
                price_valid = not contract["fractional"] or np.isfinite(price) and price > 0
                bo_claim = bonus_claims.get(key, {})
                par = bo_claim.get("bonus_tax_par_value_per_share", np.nan)
                tax_rate = parameters.get("stock_bonus_tax", .2)
                tax_extra = (float(Decimal(contract["taxed_bonus"]) - contract["bonus"]) * par * tax_rate
                             if contract["bonus_fraction"] and tax_rate else 0.)
                tax_bound = par * tax_rate if contract["bonus_fraction"] and tax_rate else 0.
                loss = float(contract["bonus_fraction"] + contract["capital_fraction"]) * price
                bound = (int(bool(contract["bonus_fraction"])) + int(bool(contract["capital_fraction"]))) * price
                pairs = {"uncredited_fractional_value_cny": loss, "fractional_value_upper_bound_cny": bound,
                    "bonus_tax_rounding_surcharge_cny": tax_extra, "bonus_tax_rounding_upper_bound_cny": tax_bound,
                    "fractional_pressure_value_cny": loss + tax_extra, "fractional_pressure_upper_bound_cny": bound + tax_bound}
                check("component-fraction-pressure", price_valid and action.get("share_fractional_policy") == "component-floor-bonus-tax-ceil-conservative"
                      and all(abs(action.get(field, np.nan) - value) <= tolerance for field, value in pairs.items()))
                audit["component_bonus_tax_rounding_surcharge_cny"] += tax_extra
                audit["component_fractional_pressure_value_cny"] += loss + tax_extra
                audit["component_fractional_pressure_upper_bound_cny"] += bound + tax_bound
        bonus = float(contract["bonus"]) if contract is not None else 0.
        if registered and action["share_multiplier"] > 1:
            components = (action.get("stock_bonus_rate", np.nan), action.get("capital_conversion_rate", np.nan))
            check("share-components", all(np.isfinite(v) and v >= 0 for v in components)
                  and abs(1 + sum(components) - action["share_multiplier"]) <= 1e-8)
        if bonus > 0 and parameters.get("stock_bonus_tax", .2):
            expected_claims[(*key, "stock_bonus_tax")] = dict(gross=0., tax=None, bonus=bonus,
                taxed_bonus=contract["taxed_bonus"], credited_bonus=contract["credited_bonus"],
                registered=registered, record_date=record, pay_date=action.get("bonus_tax_pay_date", pd.NaT))
    check("action-claim-coverage", set(expected_claims) == {(r.symbol, r.ex_date, r.claim_kind) for r in claims.itertuples(index=False)})
    outstanding = np.zeros(len(dates))
    for claim in claims.to_dict("records"):
        key = (claim["symbol"], claim["ex_date"], claim["claim_kind"])
        check("claim-net-amount", abs(claim["amount"] - claim["gross_amount"] + claim["tax_amount"]) <= tolerance)
        expected = expected_claims.get(key)
        if expected is not None:
            gross, tax = expected["gross"], expected["tax"]
            record = claim.get("record_date", pd.NaT)
            check("claim-action-terms", claim["pay_date"] == expected["pay_date"]
                  and record == expected["record_date"] and abs(claim["entitled_shares"] - expected["registered"]) <= tolerance)
            if claim["claim_kind"] == "stock_bonus_tax":
                par, source = claim.get("bonus_tax_par_value_per_share"), claim.get("bonus_tax_basis_source_ref")
                valid = pd.notna(par) and np.isfinite(par) and par > 0 and pd.notna(source) and bool(str(source).strip())
                check("bonus-tax-basis", valid)
                check("bonus-share-entitlement", abs(claim.get("bonus_shares", np.nan) - expected["bonus"]) <= tolerance)
                taxed = expected["taxed_bonus"]
                check("bonus-taxable-shares", claim.get("bonus_taxable_shares", taxed if taxed == expected["bonus"] else np.nan) == taxed)
                check("bonus-taxable-amount", valid and abs(claim.get("taxable_amount", np.nan) - taxed * par) <= tolerance)
                tax = taxed * par * parameters.get("stock_bonus_tax", .2) if valid else np.nan
            check("claim-tax", _error([claim["gross_amount"], claim["tax_amount"]], [gross, tax]) <= tolerance)
        pay_index = dates.searchsorted(claim["pay_date"], side="left") if pd.notna(claim["pay_date"]) else len(dates)
        expected_paid = dates[pay_index] if pay_index < len(dates) else pd.NaT
        paid = claim["paid_date"]
        check("claim-payment-date", (pd.isna(paid) and pd.isna(expected_paid)) or paid == expected_paid)
        if pd.notna(paid):
            if claim["claim_kind"] == "cash_dividend":
                expected_moves[(paid, claim["symbol"], "dividend_payment")] += claim["gross_amount"]
                if claim["tax_amount"]:
                    expected_moves[(paid, claim["symbol"], "dividend_tax")] -= claim["tax_amount"]
            else:
                expected_moves[(paid, claim["symbol"], "stock_bonus_tax")] -= claim["tax_amount"]
        active = (dates >= claim["ex_date"]) & (True if pd.isna(paid) else dates < paid)
        outstanding[active] += claim["amount"]
    actual_moves = cash.loc[~opening].groupby(["trade_date", "symbol", "event"], dropna=False).amount.sum().to_dict()
    check("cash-event-coverage", set(actual_moves) == set(expected_moves))
    check("cash-trade-and-tax-flows", all(abs(actual_moves.get(key, np.nan) - value) <= tolerance for key, value in expected_moves.items()))
    check("claim-outstanding", _error(equity.receivables, outstanding) <= tolerance)
    changes, action_changes = defaultdict(list), defaultdict(list)
    exchange_changes = defaultdict(list)
    receipts = _lifecycle_rows(lifecycle, dates, check)
    audit["lifecycle_events_checked"] = len(receipts)
    audit["uncredited_fractional_value_cny"] = audit["fractional_value_upper_bound_cny"] = 0.
    etf_unit_active = (parameters.get("asset_type") == "etf" and "unit_rounding_policy" in actions
                       and actions.unit_rounding_policy.notna().any())
    if etf_unit_active:
        _require(holdings, ["average_cost", "available_shares"], "ETF holdings")
        audit["etf_unit_rounding_events_checked"] = 0
    for receipt in receipts:
        exchange_changes[receipt["executed_date"]].append(receipt)
        retained = holdings.symbol.eq(receipt["symbol"]) & holdings.trade_date.ge(receipt["executed_date"]) & holdings.shares.gt(0)
        check("lifecycle-old-post-exchange-position", not retained.any())
    for trade in trades.itertuples(index=False):
        changes[trade.trade_date].append(trade)
    for action in actions.itertuples(index=False):
        contract = component_contracts.get((action.symbol, action.ex_date))
        policy = getattr(action, "unit_rounding_policy", None)
        if etf_unit_active and pd.notna(policy):
            units = _etf_unit_contract(action._asdict(), action.entitled_shares, action.entitled_shares, source_actions)
            delta = units["credited"] - action.entitled_shares
        else:
            delta = (contract["credited_bonus"] + contract["credited_capital"] if contract is not None
                     else action.entitled_shares * (action.share_multiplier - 1))
        check("action-share-change", abs(action.shares_after - action.shares_before - delta) <= tolerance)
        check("action-whole-shares", np.isfinite(delta) and abs(delta - round(delta)) <= 1e-7)
        delta = round(delta)
        action_changes[action.trade_date].append((action, delta))
    positions, locks, max_share_error = defaultdict(float), defaultdict(list), 0.
    average_costs = defaultdict(float)
    holdings_by_day = defaultdict(dict)
    for (day, symbol), quantity in shares.items():
        holdings_by_day[day][symbol] = quantity
    for day in dates:
        available = {symbol: quantity - sum(qty for release, qty in locks[symbol] if release > day)
                     for symbol, quantity in positions.items()}
        for action, delta in action_changes[day]:
            symbol = action.symbol
            check("action-prior-shares", abs(action.shares_before - positions[symbol]) <= tolerance)
            before = positions[symbol]
            policy = getattr(action, "unit_rounding_policy", None)
            if etf_unit_active and pd.notna(policy):
                can_sell = available.get(symbol, 0.)
                unit = _etf_unit_contract(action._asdict(), before, can_sell, source_actions)
                check("etf-unit-credit", action.shares_after == unit["credited"]
                      and action.unit_shares_credited == unit["credited"]
                      and Decimal(str(action.unit_shares_exact_decimal)) == unit["exact"]
                      and Decimal(str(action.unit_rounding_delta_decimal)) == unit["difference"]
                      and abs(unit["difference"]) < 1)
                check("etf-unit-available", action.unit_available_before == can_sell
                      and action.unit_available_credited == unit["available_credited"]
                      and Decimal(str(action.unit_available_exact_decimal)) == unit["available_exact"]
                      and Decimal(str(action.unit_available_rounding_delta_decimal)) == unit["available_difference"])
                mark = action.unit_rounding_valuation_price if unit["difference"] else 0.
                check("etf-unit-pressure", np.isfinite(mark) and (mark > 0 or not unit["difference"])
                      and abs(action.unit_rounding_value_cny - float(unit["difference"]) * mark) <= tolerance
                      and abs(action.unit_rounding_value_boundary_cny - (mark if unit["difference"] else 0.)) <= tolerance)
                delta = unit["credited"] - before
                available[symbol] = unit["available_credited"] - delta
                audit["etf_unit_rounding_events_checked"] += 1
            positions[symbol] += delta
            if etf_unit_active and positions[symbol] > 0:
                average_costs[symbol] = average_costs[symbol] * before / positions[symbol]
            release = getattr(action, "share_available_date", pd.NaT)
            if parameters.get("asset_type", "stock") == "stock" and delta > 0 and pd.notna(release) and release > day:
                locks[symbol].append((release, delta))
            else:
                available[symbol] = available.get(symbol, 0.) + delta
        new_after_exchanges = {}
        for receipt in exchange_changes[day]:
            old_symbol, new_symbol = receipt["symbol"], receipt["new_symbol"]
            old, new = positions[old_symbol], positions[new_symbol]
            old_integer = int(round(old))
            try:
                ratio = Decimal(str(receipt["ratio"]))
                if not ratio.is_finite() or ratio <= 0:
                    raise ValueError("invalid-lifecycle-ratio")
            except InvalidOperation as error:
                raise ValueError("invalid-lifecycle-ratio") from error
            with localcontext() as context:
                context.prec = max(50, len(str(abs(old_integer))) + len(ratio.as_tuple().digits) + 4)
                exact = Decimal(old_integer) * ratio
                issued = int(exact)  # 正数截断即floor；不加epsilon，不信ledger申报数量。
                fraction = exact - Decimal(issued)
            check("lifecycle-old-unreleased", abs(available.get(old_symbol, 0.) - old) <= tolerance)
            check("lifecycle-issued", receipt["new_shares_issued"] == issued)
            check("lifecycle-share-conservation", old > 0 and abs(old - old_integer) <= tolerance
                  and abs(receipt["old_shares_before"] - old) <= tolerance and receipt["old_shares_after"] == 0
                  and abs(receipt["new_shares_before"] - new) <= tolerance
                  and abs(receipt["new_shares_after"] - new - issued) <= tolerance)
            precise_fraction = receipt.get("uncredited_fractional_shares_decimal")
            check("lifecycle-fraction", abs(receipt["uncredited_fractional_shares"] - float(fraction)) <= 1e-12
                  and (pd.isna(precise_fraction) or Decimal(str(precise_fraction)) == fraction))
            price = receipt["fractional_valuation_price"]
            if _exchange_price_source(receipt) == PRELISTING_PRICE_SOURCE:
                reference = _prelisting_reference(receipt, holdings, dates)
                check("lifecycle-prelisting-policy", _prelisting_permitted(receipt) and new == 0)
                check("lifecycle-prelisting-reference", np.isfinite(reference) and reference > 0
                      and abs(price - reference) <= tolerance)
                carry = reference
                for held in holdings[holdings.symbol.eq(new_symbol)
                        & holdings.trade_date.ge(day)
                        & holdings.trade_date.lt(receipt["share_available_date"])].sort_values("trade_date").itertuples(index=False):
                    if getattr(held, "stale_quote", False) == True:
                        check("lifecycle-prelisting-carried-mark", np.isfinite(carry)
                              and abs(held.close - carry) <= tolerance)
                    else:
                        carry = held.close  # 声明的原价仍须由独立raw-bars分支核对。
            loss = float(fraction * Decimal(str(price)))
            bound = float(price) if fraction else 0.
            check("lifecycle-fraction-valuation", np.isfinite(price) and price > 0
                  and abs(receipt["uncredited_fractional_value_cny"] - loss) <= tolerance
                  and abs(receipt["fractional_value_upper_bound_cny"] - bound) <= tolerance)
            audit["uncredited_fractional_value_cny"] += loss
            audit["fractional_value_upper_bound_cny"] += bound
            positions[old_symbol], available[old_symbol] = 0., 0.
            positions[new_symbol] += issued
            if receipt["share_available_date"] > day:
                locks[new_symbol].append((receipt["share_available_date"], issued))
            else:
                available[new_symbol] = available.get(new_symbol, 0.) + issued
            new_after_exchanges[new_symbol] = positions[new_symbol]
        for trade in changes[day]:
            symbol, quantity = trade.symbol, trade.filled_shares
            before, can_sell = positions[symbol], available.get(symbol, 0.)
            if hasattr(trade, "position_shares_before"):
                check("trade-position-context", abs(trade.position_shares_before - before) <= tolerance)
            if hasattr(trade, "available_shares_before"):
                check("trade-available-context", abs(trade.available_shares_before - can_sell) <= tolerance)
            if trade.side == "sell":
                check("sell-available-shares", quantity <= can_sell + tolerance)
                if parameters.get("asset_type", "stock") == "stock" and symbol.startswith(("SH688", "SH689")) and quantity < 200:
                    check("star-sell-minimum", before < 200 and abs(quantity - before) <= tolerance
                          and abs(can_sell - before) <= tolerance)
                positions[symbol] -= quantity
                available[symbol] = can_sell - quantity
            else:
                if etf_unit_active:
                    average_costs[symbol] = (average_costs[symbol] * before + trade.gross_value + trade.total_fee) / (before + quantity)
                positions[symbol] += quantity  # 当日买入不增加可卖数；下一交易日才解锁。
        actual = holdings_by_day.get(day, {})
        if "available_shares" in holdings:
            for held in holdings[holdings.trade_date.eq(day)].itertuples(index=False):
                check("holding-available-shares", np.isfinite(held.available_shares)
                      and abs(held.available_shares - available.get(held.symbol, 0.)) <= tolerance)
                if etf_unit_active:
                    check("etf-unit-cost-conservation", abs(held.average_cost - average_costs[held.symbol]) <= tolerance)
        for receipt in exchange_changes[day]:
            new_symbol = receipt["new_symbol"]
            bought = sum(t.filled_shares for t in changes[day] if t.symbol == new_symbol and t.side == "buy")
            sold = sum(t.filled_shares for t in changes[day] if t.symbol == new_symbol and t.side == "sell")
            closing = new_after_exchanges[new_symbol] + bought - sold
            check("lifecycle-closing-shares", receipt["new_shares_bought_after_conversion"] == bought
                  and receipt["new_shares_sold_after_conversion"] == sold
                  and abs(receipt["new_shares_end_of_day"] - closing) <= tolerance
                  and abs(actual.get(new_symbol, 0.) - closing) <= tolerance)
        max_share_error = max(max_share_error, max((abs(positions[s] - actual.get(s, 0.)) for s in set(positions) | set(actual)), default=0.))
    check("share-ledger", max_share_error <= tolerance, max_share_error=max_share_error)
    check("holding-value", _error(holdings.market_value, holdings.shares * holdings.close) <= tolerance)
    marked = (holdings.shares * holdings.close).groupby(holdings.trade_date).sum().reindex(dates, fill_value=0.).to_numpy()
    check("positions-value", _error(equity.positions_value, marked) <= tolerance)
    reconstructed = reconstructed_cash + marked + outstanding
    error = _error(equity.total_value, reconstructed)
    audit["max_account_identity_error_cny"] = error
    check("account-identity", error <= tolerance)
    return reconstructed, holdings


def validate_account(directory, *, parameters=None, expected_metrics=None, raw_bars=None,
                     require_full=False, tolerance=1e-6, source_actions=None):
    """返回审计，不覆盖输入。显式ETF份额舍入须另传已核source_actions绑定政策/倍率；
    raw_bars另核事件时点的估值参考，舍入差只记该时点压力，不推断未来损失上界。
    """
    audit = dict(account_id=Path(directory).name, all_passed=False, scope="unavailable", issues=[], checks={},
                 not_checked=[], independent_price_check={"status": "unavailable"})
    def check(code, passed, **detail):
        audit["checks"][code] = audit["checks"].get(code, True) and bool(passed)
        if not passed:
            audit["issues"].append(dict(code=code, **detail))
    try:
        folder, parameters = Path(directory), dict(parameters or {})
        parameters.setdefault("asset_type", "stock")
        if parameters["asset_type"] not in {"stock", "etf"}:
            raise ValueError("unsupported-asset-type")
        parameters.setdefault("cash_dividend_tax", 0. if parameters["asset_type"] == "etf" else .2)
        parameters.setdefault("stock_bonus_tax", 0. if parameters["asset_type"] == "etf" else .2)
        audit["asset_type"] = parameters["asset_type"]
        equity, trades = _read(folder, "equity"), _read(folder, "trades")
        _require(equity, ["trade_date", "total_value", "daily_return"], "equity")
        if equity.empty or equity.trade_date.isna().any() or equity.trade_date.duplicated().any() or not equity.trade_date.is_monotonic_increasing:
            raise ValueError("equity-calendar")
        if not np.isfinite(equity.total_value).all() or not equity.total_value.gt(0).all():
            raise ValueError("equity-value")
        tables = {name: _read(folder, name, required=False) for name in FULL}
        lifecycle = _read(folder, "lifecycle", required=False) if parameters["asset_type"] == "stock" else None
        full = all(frame is not None for frame in tables.values())
        audit["scope"] = "full-ledger" if full else "metrics-only"
        check("required-full-ledger", full or not require_full)
        initial = float(parameters.get("initial_cash", tables["cash"].loc[tables["cash"].event.eq("initial_cash"), "amount"].sum()
                         if full else equity.total_value.iloc[0] / (1 + equity.daily_return.iloc[0])))
        if not np.isfinite(initial) or initial <= 0:
            raise ValueError("initial-cash")
        _quantity_rules(trades, parameters, check, full_context=full)
        audit["fee_totals"] = _fees(trades, parameters, check, tolerance)
        values, holdings = equity.total_value.to_numpy(float), pd.DataFrame(columns=["symbol", "trade_date", "close"])
        if full:
            _require(equity, ["cash", "positions_value", "receivables"], "equity")
            if parameters["asset_type"] == "etf":
                tables = _etf_entitlement_tables(tables, pd.DatetimeIndex(equity.trade_date))
            values, holdings = _full_ledger(tables, equity, trades, initial, parameters, check, audit, tolerance, lifecycle, source_actions)
        else:
            audit["not_checked"] = ["cash-ledger", "share-ledger", "record-entitlements", "claims", "account-identity",
                                    "lifecycle-share-conservation", "lifecycle-availability", "component-fractional-pressure"]
        audit["independent_price_check"] = _source_prices(raw_bars, holdings, trades, parameters, check, tolerance,
                                                        lifecycle if full else None, tables["actions"] if full else None,
                                                        equity.trade_date, source_actions)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("reconstructed-value")
        returns = values / np.r_[initial, values[:-1]] - 1
        check("daily-return", _error(equity.daily_return, returns) <= 1e-10)
        audit["equity_sessions"], audit["filled_orders"] = len(equity), len(trades)
        audit["metrics_recomputed"] = _metrics(values, initial, trades, pd.DatetimeIndex(equity.trade_date))
        audit["reported_metrics_checked"] = expected_metrics is not None
        if expected_metrics is not None:
            audit["issues"].extend(_metric_issues(audit["metrics_recomputed"], expected_metrics))
        audit["all_passed"] = not audit["issues"]
    except (ValueError, KeyError, TypeError, OSError) as error:
        audit["issues"].append(dict(code="input-contract", reason=str(error) if not isinstance(error, OSError) else "unreadable-ledger-file"))
    return _clean(audit)


def validate_result(directory, *, output=None, raw_bars=None, tolerance=1e-6, scope="stock"):
    """按registry去重核验；主账户及股票清单声明账户须完整账本，只写审计JSON。"""
    root = Path(directory)
    registry = json.loads((root / "registry.json").read_text())
    analysis = json.loads((root / "analysis.json").read_text()) if (root / "analysis.json").exists() else None
    if scope == "reference":
        summaries = [dict(value, case_id=key) for key, value in analysis["references"].items()]
        reference_metadata = (json.loads((root / "manifest.json").read_text()).get("references", {})
                              if (root / "manifest.json").exists() else {})
        if raw_bars is None:
            raw_bars = next((p for p in (root / "raw/source-bars.csv.gz", root / "raw/source-bars.csv") if p.exists()), None)
    elif scope == "stock":
        summaries = analysis["cases"] if analysis is not None else pd.read_csv(root / "case-summary.csv").to_dict("records")
    else:
        raise ValueError("unknown-validation-scope")
    expected = {row["case_id"]: row for row in summaries}
    main_case = "core_40_40_20" if scope == "reference" else "base__primary"
    main = [row["account_id"] for row in registry if row["case_id"] == main_case]
    result = dict(schema_version=1, validation_kind="h1-independent-ledger", scope="independent exported-ledger and metric reconciliation; no account/runner execution", all_passed=False,
                  study_scope=scope, case_labels=len(registry), full_account_ids=main, accounts=[], issues=[])
    if len(main) != 1:
        result["issues"].append(dict(code="missing-or-duplicate-base-primary"))
    required_full = list(main)
    if scope == "stock" and (root / "manifest.json").exists():
        metadata = json.loads((root / "manifest.json").read_text())
        if "full_account_ids" in metadata:
            declared = metadata["full_account_ids"]
            known = {row["account_id"] for row in registry}
            valid = (isinstance(declared, list) and all(isinstance(value, str) for value in declared)
                and len(set(declared)) == len(declared) and set(main).issubset(declared)
                and set(declared).issubset(known))
            if not valid:
                result["issues"].append(dict(code="manifest-full-account-ids",
                    reason="declaration must be unique registry account ids and include the base primary"))
            else:
                required_full = list(dict.fromkeys([*main, *declared]))
    result["full_account_ids"] = required_full
    groups = defaultdict(list)
    for row in registry:
        groups[row["account_id"]].append(row)
    for account_id, cases in groups.items():
        if not isinstance(account_id, str) or Path(account_id).name != account_id or account_id in {".", ".."}:
            result["issues"].append(dict(code="invalid-account-id"))
            continue
        case = cases[0]
        if scope == "reference":
            parameters = dict(initial_cash=1000000., commission=.0003, min_commission=5., slippage=.001)
            parameters.update(reference_metadata.get(case["case_id"], {}).get("account", {}))
            parameters.update(case)
            parameters.update(asset_type="etf", cash_dividend_tax=0., stock_bonus_tax=0.)
        else:
            parameters = case
        audit = validate_account(root / "raw" / account_id, parameters=parameters,
            expected_metrics=expected.get(case["case_id"], {}), raw_bars=raw_bars,
            require_full=account_id in required_full, tolerance=tolerance)
        audit["case_ids"] = [row["case_id"] for row in cases]
        if audit.get("metrics_recomputed"):
            for alias in cases[1:]:
                audit["issues"].extend(dict(issue, case_id=alias["case_id"]) for issue in
                    _metric_issues(audit["metrics_recomputed"], expected.get(alias["case_id"], {})))
        audit["all_passed"] = not audit["issues"]
        result["accounts"].append(audit)
    result["all_passed"] = not result["issues"] and all(a["all_passed"] for a in result["accounts"])
    result = _clean(result)
    if output is not None:
        target = Path(output)
        if target.resolve() == root.resolve() or target.suffix.lower() != ".json":
            raise ValueError("audit output must be a separate JSON file")
        if target.exists():
            previous = json.loads(target.read_text())
            if not isinstance(previous, dict) or previous.get("validation_kind") != "h1-independent-ledger":
                raise ValueError("audit output cannot overwrite an input or unrelated file")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return result


def validate_reference_study(directory, *, output=None, raw_bars=None, tolerance=1e-6):
    """ETF参考core完整账本、equity ETF仅指标；独立于股票登记权益和税模型。"""
    return validate_result(directory, output=output, raw_bars=raw_bars, tolerance=tolerance, scope="reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--raw-bars", type=Path)
    parser.add_argument("--scope", choices=["stock", "reference"], default="stock")
    args = parser.parse_args()
    result = validate_result(args.directory, output=args.output or args.directory / "validation.json", raw_bars=args.raw_bars, scope=args.scope)
    print(json.dumps({"all_passed": result["all_passed"], "accounts": len(result["accounts"])}, ensure_ascii=False))
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
