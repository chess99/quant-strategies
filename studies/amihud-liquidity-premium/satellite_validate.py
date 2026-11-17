"""独立重放主账户事件的袖套归属；不调用book/controller或重新撮合。"""

from collections import defaultdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


MASTER_TABLES = ("cash", "orders", "trades", "actions", "holdings", "receivables", "lifecycle", "share_credits", "equity")
SLEEVE_TABLES = ("sleeve_cash", "sleeve_orders", "sleeve_claims", "capital_transfers", "sleeve_equity", "sleeve_holdings")
OWNERS = ("core", "satellite")
CORE_WEIGHTS = {"SH510300": .38, "SH511010": .38, "SH518880": .19}
MARKET_WEIGHTS = {"SH510300": .693, "SH510500": .297}
SMALL_MARKET_WEIGHTS = {"SH512100": .99}
ETF_SYMBOLS = set(CORE_WEIGHTS)|set(MARKET_WEIGHTS)|set(SMALL_MARKET_WEIGHTS)
PLAN_NAMES = ("target_intents", "stock_signal_targets", "capital_plans", "funding_plans", "execution_gates", "signal_priming")
JSON_FIELDS = {"target_shares", "original_target_shares", "names", "weights", "completed", "quote_open",
               "unfinished_reductions", "funding_sold", "owned_at_completion", "ranking", "allowed_interface_reads", "forbidden_interface_reads"}
PRECISE_FIELDS = ("ratio", "uncredited_fractional_shares_decimal", "stock_bonus_rate_decimal", "capital_conversion_rate_decimal",
    "bonus_shares_exact_decimal", "bonus_uncredited_fraction_decimal", "capital_shares_exact_decimal", "capital_uncredited_fraction_decimal",
    "unit_multiplier_decimal", "unit_shares_exact_decimal", "unit_rounding_delta_decimal", "unit_available_exact_decimal",
    "unit_available_rounding_delta_decimal", "income_tax_reserve_rate_decimal", "proportional_shares_decimal",
    "rounding_difference_shares_decimal", "tax_reserve_cny_decimal")
INTEGER_TEXT_FIELDS = ("quantity_numerator", "quantity_denominator", "eligible_shares", "proportional_whole_shares",
    "proportional_remainder_numerator", "proportional_remainder_denominator", "credited_shares")
OPTIONAL_SOURCE_RATE_FIELDS = frozenset(("stock_bonus_rate_decimal","capital_conversion_rate_decimal"))


def _frame(source, name):
    if isinstance(source, dict):
        return pd.DataFrame(source.get(name, [])).copy(deep=True)
    paths = [path for path in (Path(source)/(name+".csv"), Path(source)/(name+".csv.gz")) if path.exists()]
    if len(paths) > 1:
        raise ValueError("ambiguous-table:"+name)
    if not paths:
        return pd.DataFrame()
    try:
        return pd.read_csv(paths[0], float_precision="round_trip",
            dtype={field: "string" for field in (*PRECISE_FIELDS, *INTEGER_TEXT_FIELDS, "event_id", "conversion_id")})
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _day(value):
    if value is None or pd.isna(value):
        return None
    parsed = pd.Timestamp(value)
    return None if pd.isna(parsed) else parsed.normalize()


def _scalar(value):
    if isinstance(value, (dict, list, tuple)):
        return value
    if value is None or pd.isna(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def _equal(left, right, field, tolerance):
    if field.endswith("_date") or field in {"recorded_on", "freeze_date", "entry", "origin", "priming_start", "last_observation", "last_rebalance", "execution_day"}:
        return _day(left) == _day(right)
    left, right = _scalar(left), _scalar(right)
    if field in OPTIONAL_SOURCE_RATE_FIELDS:
        # 原生宽表仅这两列以str(np.nan)保留未知率；CSV默认NA读回仍是未知，绝不补0。
        left = None if isinstance(left,str) and left == "nan" else left
        right = None if isinstance(right,str) and right == "nan" else right
    if left is None or right is None:
        return left is None and right is None
    if field in PRECISE_FIELDS or field in INTEGER_TEXT_FIELDS:
        try:
            return Decimal(str(left)) == Decimal(str(right))
        except InvalidOperation:
            return False
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return np.isfinite(left) and np.isfinite(right) and abs(left-right) <= tolerance
    return left == right


def _rows(frame):
    return frame.to_dict("records")


def _raw_frame(source):
    if source is None:
        return None
    if isinstance(source, (str, Path)):
        return pd.read_parquet(source) if str(source).endswith(".parquet") else pd.read_csv(source)
    return source if isinstance(source, pd.DataFrame) else pd.DataFrame(source)


def _plans(source, name, explicit=None):
    frame = _frame({name: explicit}, name) if explicit is not None else _frame(source, name)
    for field in JSON_FIELDS.intersection(frame.columns):
        if name == "target_intents" and field == "target_shares":
            continue
        def decode(value):
            value = _scalar(value)
            return json.loads(value) if isinstance(value, str) else value
        frame[field] = frame[field].map(decode)
    return frame


def _symbol(value):
    if value.endswith(".XSHG"):
        return "SH"+value[:6]
    if value.endswith(".XSHE"):
        return "SZ"+value[:6]
    return value


def _quote_positive(value):
    return value is not None and pd.notna(value) and np.isfinite(value) and value > 0


def _declared_rules(parameters, overrides, explicit):
    if explicit is not None:
        rows = _rows(explicit) if isinstance(explicit, pd.DataFrame) else [dict(row, symbol=symbol) for symbol, row in explicit.items()]
        table = {row["symbol"]: dict(row) for row in rows}
    else:
        table = {}
    base = dict(parameters or {})
    changes = dict(overrides or {})
    def rule(symbol):
        if symbol in table:
            value = table[symbol]
        else:
            value = dict(asset_type=base.get("asset_type", "stock"), commission=base.get("commission", .0003),
                min_commission=base.get("min_commission", 5.), slippage=base.get("slippage", .003), max_adv=base.get("max_adv", .01))
            value.update(changes.get(symbol, {}))
        if value["asset_type"] not in {"stock", "etf"} or any(not np.isfinite(value[key]) for key in ("commission", "min_commission", "slippage", "max_adv")):
            raise ValueError("invalid-declared-instrument-rule")
        return value
    return rule


def _fees(day, rule, gross, side):
    """法定历史税率直接计算，不调用执行器费用模型。"""
    commission = max(rule["min_commission"], gross*rule["commission"])
    stock = rule["asset_type"] == "stock"
    stamp = gross*(.001 if day < pd.Timestamp("2023-08-28") else .0005) if stock and side == "sell" else 0.
    transfer = gross*(.00002 if day < pd.Timestamp("2022-04-29") else .00001) if stock else 0.
    return dict(commission=commission, stamp_tax=stamp, transfer_fee=transfer, total_fee=commission+stamp+transfer)


def _claim_id(row):
    return (row["symbol"], _day(row["ex_date"]), _day(row["pay_date"]), row.get("claim_kind", "cash_dividend"), row["source_ref"])


def _integer(value):
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value < 0 or int(value) != value:
        raise ValueError("invalid-integer-ownership")
    return int(value)


def _quantity_split(quantity, weights):
    """用有理数直接整除，最大余数与名称顺序决定唯一整数归属。"""
    quantity = _integer(quantity)
    positive = {key: Fraction(str(value)) for key, value in weights.items() if value > 0}
    if not positive:
        if quantity:
            raise ValueError("shares-have-no-qualified-owner")
        return {key: 0 for key in weights}
    denominator = sum(positive.values())
    fractions = {key: quantity*value/denominator for key, value in positive.items()}
    amounts = {key: value.numerator//value.denominator for key, value in fractions.items()}
    remaining = quantity-sum(amounts.values())
    order = sorted(fractions, key=lambda key: (-(fractions[key]-amounts[key]), key))
    for key in order[:remaining]:
        amounts[key] += 1
    return {key: amounts.get(key, 0) for key in weights}


def _money_split(amount, weights):
    keys = sorted(key for key, value in weights.items() if value > 0)
    if not keys:
        if abs(amount) > 1e-9:
            raise ValueError("money-has-no-qualified-owner")
        return {}
    total = sum(weights[key] for key in keys)
    answer = {key: float(amount)*weights[key]/total for key in keys[:-1]}
    answer[keys[-1]] = float(amount)-sum(answer.values())
    return answer


class _Replay:
    def __init__(self, master, sleeves, events, raw, weights, stock_symbols, check, audit, tolerance, plans=None):
        self.master, self.sleeves, self.events = master, sleeves, events
        self.weights, self.check, self.audit, self.tolerance = weights, check, audit, tolerance
        self.cash = dict.fromkeys(OWNERS, 0.)
        self.positions = defaultdict(lambda: dict.fromkeys(OWNERS, 0))
        self.claims, self.qualifications, self.carry = {}, {}, {}
        self.stock_symbols = set(stock_symbols)
        self.expected_cash, self.expected_orders, self.expected_equity, self.expected_holdings = [], [], [], []
        self.dates = pd.DatetimeIndex(pd.to_datetime(master["equity"].trade_date)).normalize()
        self.month_first = set(self.dates[~self.dates.to_period("M").duplicated()])
        self.initial = float(master["cash"].loc[master["cash"].event.eq("initial_cash"), "amount"].sum())
        self.equity_by_day = {_day(row["trade_date"]): row for row in _rows(master["equity"])}
        # 原纯ETF公开应收合同为9列，省略kind即现金股息；主键与待比对行须同一规范。
        # 只补缺列的ETF类型，不替代显式未知类型，不改金额、实权或支付日期。
        self.master_claims = {_claim_id(row): (dict(row,claim_kind="cash_dividend")
            if row["symbol"] in ETF_SYMBOLS and "claim_kind" not in row else row)
            for row in _rows(master["receivables"])}
        self.holdings_by_day = defaultdict(dict)
        for row in _rows(master["holdings"]):
            self.holdings_by_day[_day(row["trade_date"])][row["symbol"]] = row
        self.opens, self.quotes = {}, {}
        if raw is not None:
            raw = _raw_frame(raw)
            relevant = set(master["holdings"].get("symbol", [])) | set(master["orders"].get("symbol", [])) | ETF_SYMBOLS
            pairs = {(_day(row["trade_date"]), row["symbol"]) for name in ("holdings", "orders") for row in _rows(master[name])}
            pairs.update((day, symbol) for day in self.dates for symbol in ETF_SYMBOLS)
            for name, frame in (plans or {}).items():
                if "symbol" in frame:
                    relevant.update(frame.symbol.dropna())
                    pairs.update((_day(row["trade_date"]), row["symbol"]) for row in _rows(frame) if _scalar(row.get("symbol")) is not None)
                if name == "stock_signal_targets":
                    for row in _rows(frame):
                        relevant.update(_symbol(code) for code in (row.get("names") or []))
                        relevant.update((row.get("target_shares") or {}).keys())
                        pairs.update((_day(row["trade_date"]), _symbol(code)) for code in (row.get("names") or []))
                        pairs.update((_day(row["trade_date"]), code) for code in (row.get("target_shares") or {}))
            raw = raw[raw.symbol.isin(relevant)]
            if raw.duplicated(["symbol", "trade_date"]).any():
                raise ValueError("duplicate-independent-open")
            index = pd.MultiIndex.from_arrays([pd.to_datetime(raw.trade_date).dt.normalize(), raw.symbol])
            raw = raw[index.isin(pd.MultiIndex.from_tuples(list(pairs)))]
            self.opens = {(_day(row["trade_date"]), row["symbol"]): row["open"] for row in _rows(raw)}
            fields = [field for field in ("symbol", "trade_date", "open", "paused", "is_st", "high_limit", "low_limit", "state_known", "buy_blocked", "sell_blocked") if field in raw]
            self.quotes = {(_day(row["trade_date"]), row["symbol"]): row for row in _rows(raw[fields])}
        self.native_sequence, self.date, self.kind = 0, None, None
        self.checkpoints, self.point_checkpoints = {}, {}
        self.capture_native = {int(row["planning_sequence"]) for row in _rows(sleeves["capital_transfers"])
            if _scalar(row.get("planning_sequence")) is not None}
        self.capture_points = set()
        for frame in (plans or {}).values():
            if {"native_sequence_before", "sleeve_cash_sequence_before"}.issubset(frame):
                self.capture_points.update((int(row["native_sequence_before"]), int(row["sleeve_cash_sequence_before"]))
                    for row in _rows(frame) if _scalar(row["native_sequence_before"]) is not None and _scalar(row["sleeve_cash_sequence_before"]) is not None)
        self.pre_orders, self.pre_crosses, self.pre_closes, self.before_policies = {}, [], {}, {}
        self.locks, self.available = defaultdict(list), {}
        self.operations = defaultdict(list)
        self.external_allocations = defaultdict(list)
        crosses = defaultdict(list)
        cash_rows = _rows(sleeves["sleeve_cash"])
        for row in _rows(sleeves["sleeve_orders"]):
            cross = _scalar(row.get("internal_cross_id"))
            if cross is None:
                self.external_allocations[int(row["native_sequence"])].append(row)
            else:
                crosses[cross].append(row)
        for row in _rows(sleeves["capital_transfers"]):
            identifier = row["transfer_id"]
            cash_sequence = min([int(c["sequence"]) for c in cash_rows
                if _scalar(c.get("transfer_id")) == identifier], default=10**15)
            self.operations[int(row["native_sequence"])].append((cash_sequence, "transfer", row))
        for identifier, rows in crosses.items():
            cash_sequence = min([int(c["sequence"]) for c in cash_rows if c.get("cross_id") == identifier], default=10**15)
            if not rows:
                raise ValueError("empty-internal-cross")
            self.operations[int(rows[0]["native_sequence"])].append((cash_sequence, "cross", rows))
        self.monthly_targets = {}

    def same(self, code, observed, expected, fields=None):
        fields = list(expected) if fields is None else fields
        valid = all(_equal(observed.get(field), expected.get(field), field, self.tolerance) for field in fields)
        self.check(code, valid, native_sequence=self.native_sequence)
        return valid

    def cash_move(self, owner, amount, event, symbol=None, **extra):
        self.cash[owner] += float(amount)
        self.check("sleeve-no-borrowing", self.cash[owner] >= -self.tolerance, sleeve=owner, native_sequence=self.native_sequence)
        self.expected_cash.append(dict(sequence=len(self.expected_cash)+1, native_sequence=self.native_sequence,
            trade_date=self.date, sleeve=owner, event=event, symbol=symbol, amount=float(amount),
            cash_after=self.cash[owner], **extra))

    def outstanding(self, owner):
        return sum(row["amount"] for by_owner in self.claims.values() for key, row in by_owner.items()
                   if key == owner and row["paid_date"] is None)

    def mark(self, symbol):
        value = self.opens.get((self.date, symbol), np.nan)
        if pd.notna(value) and np.isfinite(value) and value > 0:
            return float(value)
        value = self.carry.get(symbol, np.nan)
        if not np.isfinite(value) or value <= 0:
            raise ValueError("missing-known-open-or-carried-mark:"+symbol)
        return value

    def open_nav(self, owner):
        return self.cash[owner]+self.outstanding(owner)+sum(owners.get(owner, 0)*self.mark(symbol)
            for symbol, owners in self.positions.items() if owners.get(owner, 0))

    def capture(self):
        marker = (self.native_sequence, len(self.expected_cash))
        if self.native_sequence not in self.capture_native and marker not in self.capture_points:
            return
        state = self.snapshot()
        if self.native_sequence in self.capture_native and self.native_sequence not in self.checkpoints:
            self.checkpoints[self.native_sequence] = state
        if marker in self.capture_points:
            self.point_checkpoints[marker] = state

    def snapshot(self):
        return dict(trade_date=self.date, kind=self.kind, cash=dict(self.cash),
            positions={symbol: dict(owners) for symbol, owners in self.positions.items()},
            open_nav={owner: self.open_nav(owner) for owner in OWNERS}, cash_sequence=len(self.expected_cash),
            marks={symbol: self.mark(symbol) for symbol, owners in self.positions.items() if any(owners.values())},
            available=dict(self.available), native_sequence=self.native_sequence)

    def transfer(self, row):
        self.check("capital-month-start", self.date in self.month_first and _day(row["trade_date"]) == self.date)
        self.check("capital-before-close", self.kind != "session_close")
        index = self.dates.get_loc(self.date)
        reference = self.initial if index == 0 else self.equity_by_day[self.dates[index-1]]["total_value"]
        target = float(reference)*self.weights["satellite"]
        current_nav = self.open_nav("satellite")
        planning_sequence = row.get("planning_sequence")
        if _scalar(planning_sequence) is not None:
            planning = self.checkpoints.get(int(planning_sequence))
            self.check("capital-planning-causality", planning is not None and int(planning_sequence) <= self.native_sequence
                       and planning["trade_date"] == self.date)
            planning_nav = current_nav if planning is None else planning["open_nav"]["satellite"]
            gap = target-planning_nav
            self.same("capital-frozen-request", row, dict(frozen_gap=gap, planning_satellite_nav=planning_nav,
                execution_satellite_nav=current_nav))
        else:
            gap = target-current_nav
        donor, receiver = ("core", "satellite") if gap >= 0 else ("satellite", "core")
        amount = min(abs(gap), max(0., self.cash[donor]))
        self.same("capital-transfer-rule", row, dict(donor=donor, receiver=receiver, amount=amount,
            requested_amount=abs(gap), unfunded_gap=abs(gap)-amount, target_satellite_nav=target))
        if amount:
            self.cash_move(donor, -amount, "capital-transfer-out", transfer_id=row["transfer_id"])
            self.cash_move(receiver, amount, "capital-transfer-in", transfer_id=row["transfer_id"])

    def cross(self, rows):
        self.pre_crosses.append(dict(state=self.snapshot(), rows=rows))
        self.check("internal-cross-shape", len(rows) == 2 and {row["side"] for row in rows} == {"buy", "sell"})
        if len(rows) != 2 or {row["side"] for row in rows} != {"buy", "sell"}:
            return
        buy = next(row for row in rows if row["side"] == "buy")
        sell = next(row for row in rows if row["side"] == "sell")
        symbol, buyer, seller = buy["symbol"], buy["sleeve"], sell["sleeve"]
        quantity = _integer(buy["filled_shares"])
        price = self.mark(symbol)
        self.check("internal-cross-eligible", symbol == "SH510300" and buyer != seller and symbol not in self.stock_symbols
            and _day(buy["trade_date"]) == self.date and self.kind != "session_close"
            and _quote_positive(self.opens.get((self.date, symbol))))
        self.check("internal-cross-funding", quantity <= self.positions[symbol].get(seller, 0)
            and quantity*price <= self.cash[buyer]+self.tolerance)
        for row, owner, side in ((buy, buyer, "buy"), (sell, seller, "sell")):
            expected = dict(native_sequence=self.native_sequence, trade_date=self.date, symbol=symbol, sleeve=owner,
                side=side, requested_shares=quantity, filled_shares=quantity, price=price, fee_cny=0.,
                gross_value=quantity*price, internal_cross_id=buy["internal_cross_id"])
            self.same("internal-cross-attribution", row, expected)
            self.expected_orders.append(expected)
        self.cash_move(buyer, -quantity*price, "internal-cross-buy", symbol, cross_id=buy["internal_cross_id"])
        self.cash_move(seller, quantity*price, "internal-cross-sell", symbol, cross_id=buy["internal_cross_id"])
        self.positions[symbol][seller] = self.positions[symbol].get(seller, 0)-quantity
        self.positions[symbol][buyer] = self.positions[symbol].get(buyer, 0)+quantity

    def order(self, event):
        self.pre_orders[self.native_sequence] = self.snapshot()
        record = event["record"]
        symbol, side = record["symbol"], record["side"]
        rows = self.external_allocations.get(self.native_sequence, [])
        self.check("order-owner-coverage", bool(rows) and len({row["sleeve"] for row in rows}) == len(rows))
        requests = {row["sleeve"]: _integer(row["requested_shares"]) for row in rows}
        self.check("order-request-conservation", all(owner in OWNERS and value >= 0 and (value > 0 or record["requested_shares"] == 0)
            for owner, value in requests.items())
            and sum(requests.values()) == record["requested_shares"])
        self.check("stock-owner-eligibility", symbol not in self.stock_symbols or not requests.get("core", 0))
        shares = _quantity_split(record["filled_shares"], requests)
        for owner, requested in requests.items():
            quantity = shares[owner]
            fraction = quantity/record["filled_shares"] if record["filled_shares"] else 0.
            expected = dict(native_sequence=self.native_sequence, trade_date=self.date, symbol=symbol, sleeve=owner,
                side=side, requested_shares=requested, filled_shares=quantity, price=record["price"],
                fee_cny=record["total_fee"]*fraction, gross_value=record["gross_value"]*fraction, internal_cross_id=None)
            self.expected_orders.append(expected)
            self.positions[symbol][owner] = self.positions[symbol].get(owner, 0)+(quantity if side == "buy" else -quantity)
            self.check("owned-share-nonnegative", self.positions[symbol][owner] >= 0)
        for flow in event.get("cash_flows", []):
            for owner, amount in _money_split(flow["amount"], shares).items():
                self.cash_move(owner, amount, flow["event"], symbol)
        if side == "buy" and record["filled_shares"]:
            self.carry[symbol] = self.mark(symbol)
        if side == "sell":
            self.available[symbol] = self.available.get(symbol, 0)-record["filled_shares"]

    def corporate_action(self, record):
        if record is None:
            return
        symbol = record["symbol"]
        before = dict(self.positions[symbol])
        self.check("action-prior-ownership", sum(before.values()) == record["shares_before"])
        if symbol in self.stock_symbols:
            qualified = self.qualifications.get((_day(record["record_date"]), symbol), {})
            self.check("stock-owner-qualification", sum(qualified.values()) == record["entitled_shares"])
            extra = _quantity_split(record["shares_after"]-record["shares_before"], qualified)
            self.positions[symbol] = {owner: before.get(owner, 0)+extra.get(owner, 0) for owner in OWNERS}
            issued = record["shares_after"]-record["shares_before"]
            release = _day(record.get("share_available_date"))
            if issued and release is not None and release > self.date:
                self.locks[symbol].append((release, issued))
            else:
                self.available[symbol] = self.available.get(symbol, 0)+issued
        else:
            qualified = before
            self.positions[symbol] = _quantity_split(record["shares_after"], before)
            credited = record.get("unit_available_credited")
            self.available[symbol] = credited if _scalar(credited) is not None else self.available.get(symbol, 0)*record["share_multiplier"]
        prior = self.carry.get(symbol, np.nan)
        if (not np.isfinite(prior) or prior <= 0) and symbol in self.stock_symbols:
            registered = self.holdings_by_day.get(_day(record.get("record_date")), {}).get(symbol, {})
            prior = registered.get("close", np.nan)
        if np.isfinite(prior) and prior > 0:
            self.carry[symbol] = (prior-record["cash_per_share"])/record["share_multiplier"]
        for key, claim in self.master_claims.items():
            if key in self.claims or claim["symbol"] != symbol or _day(claim["ex_date"]) != _day(record["ex_date"]):
                continue
            portions = {field: _money_split(claim[field], qualified) for field in ("amount", "gross_amount", "tax_amount")}
            self.check("claim-source-binding", claim["source_ref"] == record["source_ref"])
            self.claims[key] = {owner: dict(claim, sleeve=owner, recorded_on=self.date,
                qualification_weight=qualified[owner], paid_date=None,
                **{field: portions[field][owner] for field in portions}) for owner in portions["amount"]}

    def close(self, record):
        physical = self.holdings_by_day[self.date]
        for receipt in _rows(self.master["lifecycle"]):
            if _day(receipt["executed_date"]) != self.date:
                continue
            symbol = receipt["new_symbol"]
            trades = [row for row in _rows(self.master["trades"]) if _day(row["trade_date"]) == self.date and row["symbol"] == symbol]
            bought = sum(row["filled_shares"] for row in trades if row["side"] == "buy")
            sold = sum(row["filled_shares"] for row in trades if row["side"] == "sell")
            self.same("lifecycle-closing-event-binding", receipt, dict(new_shares_bought_after_conversion=bought,
                new_shares_sold_after_conversion=sold, new_shares_end_of_day=physical.get(symbol, {}).get("shares", 0)))
        for symbol in set(self.positions) | set(physical):
            self.check("daily-owned-share-conservation", sum(self.positions[symbol].values()) == physical.get(symbol, {}).get("shares", 0))
        index = self.dates.get_loc(self.date)
        if self.date in self.month_first:
            reference = self.initial if index == 0 else self.equity_by_day[self.dates[index-1]]["total_value"]
            self.monthly_targets = {owner: reference*self.weights[owner] for owner in OWNERS}
        for owner in OWNERS:
            held = 0.
            for symbol, by_owner in self.positions.items():
                quantity = by_owner.get(owner, 0)
                if quantity:
                    mark = physical[symbol]["close"]
                    held += quantity*mark
                    self.expected_holdings.append(dict(trade_date=self.date, sleeve=owner, symbol=symbol,
                        shares=quantity, close=mark, market_value=quantity*mark))
            claim = self.outstanding(owner)
            value = self.cash[owner]+held+claim
            self.expected_equity.append(dict(trade_date=self.date, sleeve=owner, cash=self.cash[owner], positions_value=held,
                receivables=claim, total_value=value, joint_value=record["total_value"],
                actual_nav_weight=value/record["total_value"], target_nav=self.monthly_targets[owner]))
        self.check("daily-owned-cash-conservation", abs(sum(self.cash.values())-record["cash"]) <= self.tolerance)
        self.check("daily-owned-claim-conservation", abs(sum(self.outstanding(o) for o in OWNERS)-record["receivables"]) <= self.tolerance)
        self.check("daily-owned-nav-conservation", abs(sum(row["total_value"] for row in self.expected_equity[-2:])-record["total_value"]) <= self.tolerance)
        for symbol, row in physical.items():
            self.carry[symbol] = row["close"]
        self.positions = defaultdict(lambda: dict.fromkeys(OWNERS, 0),
            {symbol: {owner: quantity for owner, quantity in owners.items() if quantity}
             for symbol, owners in self.positions.items() if any(owners.values())})
        for symbol, owners in self.positions.items():
            self.qualifications[(self.date, symbol)] = dict(owners)

    def run(self):
        for event in self.events:
            self.native_sequence, self.date, self.kind = int(event["sequence"]), _day(event["trade_date"]), event["kind"]
            record = event.get("record")
            if self.kind == "initial":
                for owner, amount in _money_split(record["amount"], self.weights).items():
                    self.cash_move(owner, amount, "initial-cash")
            elif self.kind == "session_start":
                self.available = {symbol: sum(owners.values())-sum(q for release, q in self.locks[symbol] if release > self.date)
                    for symbol, owners in self.positions.items()}
            elif self.kind == "order":
                self.order(event)
            elif self.kind == "corporate_action":
                self.corporate_action(record)
            elif self.kind == "lifecycle":
                old, new = record["symbol"], record["new_symbol"]
                self.check("lifecycle-prior-ownership", sum(self.positions[old].values()) == record["old_shares_before"])
                pieces = _quantity_split(record["new_shares_issued"], self.positions[old])
                self.positions[old] = dict.fromkeys(OWNERS, 0)
                for owner, quantity in pieces.items():
                    self.positions[new][owner] = self.positions[new].get(owner, 0)+quantity
                self.carry[new] = record["fractional_valuation_price"]
                self.stock_symbols.add(new)
                self.available[old] = 0
                issued = record["new_shares_issued"]
                if _day(record["share_available_date"]) > self.date:
                    self.locks[new].append((_day(record["share_available_date"]), issued))
                else:
                    self.available[new] = self.available.get(new, 0)+issued
            elif self.kind == "cash_flow":
                self.check("nontrade-flow-owner", record["symbol"] in self.stock_symbols)
                self.cash_move("satellite", record["amount"], record["event"], record["symbol"])
            elif self.kind == "share_credit":
                owners = self.qualifications.get((_day(record["record_date"]), record["symbol"]), {})
                self.check("credit-owner-qualification", sum(owners.values()) == record["eligible_shares"])
                pieces = _quantity_split(record["credited_shares"], owners)
                for owner, quantity in pieces.items():
                    owners_now = self.positions[record["symbol"]]
                    owners_now[owner] = owners_now.get(owner, 0)+quantity
                if record["shares_after"]:
                    self.carry[record["symbol"]] = record["last_price_after"]
                if record["credited_shares"]:
                    self.locks[record["symbol"]].append((_day(record["share_available_date"]), record["credited_shares"]))
            elif self.kind == "payment":
                owners = self.claims[_claim_id(record)]
                weights = {owner: row["qualification_weight"] for owner, row in owners.items()}
                for flow in event.get("cash_flows", []):
                    for owner, amount in _money_split(flow["amount"], weights).items():
                        self.cash_move(owner, amount, flow["event"], flow["symbol"])
                for row in owners.values():
                    row["paid_date"] = self.date
            elif self.kind == "session_close":
                self.pre_closes[self.date] = self.snapshot()
                self.close(record)
            elif self.kind == "before_policy":
                self.before_policies[self.date] = self.snapshot()
            elif self.kind not in {"session_start", "before_policy", "plan_frozen"}:
                self.check("native-kind", False, kind=self.kind)
            self.positions = defaultdict(lambda: dict.fromkeys(OWNERS, 0),
                {symbol: {owner: quantity for owner, quantity in owners.items() if quantity}
                 for symbol, owners in self.positions.items() if any(owners.values())})
            self.capture()
            for _, kind, operation in sorted(self.operations.get(self.native_sequence, []), key=lambda item: item[0]):
                self.transfer(operation) if kind == "transfer" else self.cross(operation)
                self.capture()
        self.check("internal-operation-native-coverage", set(self.operations).issubset({int(e["sequence"]) for e in self.events}))


def _compare_tables(observed, expected, keys, fields, code, check, tolerance):
    def key(row):
        return tuple(_day(row.get(k)) if k.endswith("_date") else _scalar(row.get(k)) for k in keys)
    observed_rows, expected_rows = _rows(observed), list(expected)
    actual = {key(row): row for row in observed_rows}
    desired = {key(row): row for row in expected_rows}
    check(code, len(actual) == len(observed_rows) and len(desired) == len(expected_rows) and set(actual) == set(desired))
    for identity, row in desired.items():
        if identity in actual:
            check(code, all(_equal(actual[identity].get(field), row.get(field), field, tolerance) for field in fields))


def _native_coverage(master, events, check, tolerance):
    check("native-sequence", [event.get("sequence") for event in events] == list(range(1, len(events)+1)))
    check("native-without-private-state", all("state" not in event for event in events))
    cash, orders, trades, actions, lifecycle, credits, equity = [], [], [], [], [], [], []
    payment_keys = []
    phase, active_day = None, None
    for event in events:
        record = event.get("record")
        kind = event["kind"]
        day = _day(event["trade_date"])
        if kind == "initial":
            check("native-session-order", phase is None and event["sequence"] == 1 and day is None)
        elif kind == "session_start":
            check("native-session-order", phase in {None, "closed"} and day is not None)
            phase, active_day = "pre-policy", day
        elif kind == "before_policy":
            check("native-session-order", phase == "pre-policy" and day == active_day)
            phase = "policy"
        elif kind == "session_close":
            check("native-session-order", phase == "policy" and day == active_day)
            phase = "closed"
        elif kind in {"order", "plan_frozen"}:
            check("native-session-order", phase == "policy" and day == active_day)
        else:
            check("native-session-order", phase == "pre-policy" and day == active_day)
        if kind == "initial":
            cash.append(record)
        elif kind == "cash_flow":
            cash.append(record)
        elif kind in {"order", "payment"}:
            cash.extend(event.get("cash_flows", []))
            if kind == "order":
                orders.append(record)
                if record["filled_shares"]:
                    trades.append(record)
            else:
                payment_keys.append(_claim_id(record))
                claims = [row for row in _rows(master["receivables"]) if _claim_id(row) == _claim_id(record)]
                check("native-payment-record-binding", len(claims) == 1 and all(_equal(claims[0].get(field), record.get(field), field, tolerance)
                    for field in master["receivables"]))
        elif kind == "corporate_action" and record is not None:
            actions.append(record)
        elif kind == "lifecycle":
            lifecycle.append(record)
        elif kind == "share_credit":
            credits.append(record)
        elif kind == "session_close":
            equity.append(record)
    for name, records in (("cash", cash), ("orders", orders), ("trades", trades), ("actions", actions),
                          ("lifecycle", lifecycle), ("share_credits", credits), ("equity", equity)):
        rows = _rows(master[name])
        check("native-"+name+"-coverage", len(rows) == len(records))
        for row, record in zip(rows, records):
            fields = list(master[name])
            if name == "lifecycle":
                fields = [field for field in fields if field not in {"new_shares_bought_after_conversion", "new_shares_sold_after_conversion", "new_shares_end_of_day"}]
            different=[field for field in fields if not _equal(row.get(field),record.get(field),field,tolerance)]
            details={}
            if different:
                field=different[0]
                def diagnostic(value):
                    value=_scalar(value)
                    if isinstance(value,str):return value[:160]
                    if isinstance(value,(int,float,bool)) or value is None:return value
                    return str(value)[:160]
                details=dict(trade_date=str(_day(row.get("trade_date")) or _day(row.get("ex_date"))),
                    symbol=diagnostic(row.get("symbol")),field=field,
                    left=diagnostic(row.get(field)),right=diagnostic(record.get(field)))
            check("native-"+name+"-coverage",not different,**details)
    claims_paid = [_claim_id(row) for row in _rows(master["receivables"]) if _day(row.get("paid_date")) is not None]
    check("native-payment-coverage", len(set(payment_keys)) == len(payment_keys) and set(payment_keys) == set(claims_paid))


class _Plans:
    """固定规则的独立计划核对；只读原生事实与上游输入，不调用控制器。"""
    def __init__(self, replay, plans, mode, rule, full_calendar, check, tolerance, phase, market_weights, signal_origin):
        self.r, self.p, self.mode, self.rule, self.check, self.tol = replay, plans, mode, rule, check, tolerance
        self.calendar = pd.DatetimeIndex(pd.to_datetime(full_calendar)).normalize()
        self.rows = {name: _rows(frame) for name, frame in plans.items()}
        self.funding_targets, self.funding_days, self.capital = {}, {}, {}
        self.stock = {_day(row["trade_date"]): row for row in self.rows["stock_signal_targets"]}
        self.native_orders = {event["sequence"]: event for event in replay.events if event["kind"] == "order"}
        self.phase = phase
        self.bound_orders = {}
        self.derived_unfinished = {}
        self.market_weights = dict(market_weights or MARKET_WEIGHTS)
        self.smallcap_market = self.mode == "market" and self.market_weights == SMALL_MARKET_WEIGHTS
        self.signal_origin = None if signal_origin is None else _day(signal_origin)
        self.unit_events = defaultdict(list)
        for event in replay.events:
            if event["kind"] == "corporate_action" and event.get("record") is not None:
                self.unit_events[event["record"]["symbol"]].append(event)
        self.expected_completion = {}
        self.check("registered-market-mapping", self.market_weights in (MARKET_WEIGHTS, SMALL_MARKET_WEIGHTS)
            and (self.mode == "market" or market_weights is None))

    def same(self, code, observed, expected):
        self.check(code, all(_equal(observed.get(field), value, field, self.tol) for field, value in expected.items()))

    def previous(self, day):
        index = self.calendar.get_indexer([day])[0]
        if index <= 0:
            raise ValueError("plan-has-no-independent-prior-session")
        return self.calendar[index-1]

    def stock_allows(self, day, symbol, side):
        row = self.r.quotes.get((day, symbol), {})
        def flag(name, missing):
            value = row.get(name)
            return missing if _scalar(value) is None else bool(value)
        price = row.get("open", np.nan)
        if not _quote_positive(price) or flag("paused", True) or not flag("state_known", True):
            return False
        slip = self.rule(symbol)["slippage"]
        if side == "buy":
            limit = row.get("high_limit", np.nan)
            return not flag("is_st", True) and _quote_positive(limit) and price*(1+slip) < limit
        limit = row.get("low_limit", np.nan)
        return _quote_positive(limit) and price*(1-slip) > limit

    def affordable_requests(self, day, symbol, desired, cash, stock):
        wanted = {owner: int(quantity) for owner, quantity in desired.items() if quantity > 0}
        opened = self.r.opens.get((day, symbol), np.nan)
        if not _quote_positive(opened):
            return {}
        rule = self.rule(symbol)
        price = opened*(1+rule["slippage"])
        if stock:
            old_budget = max(0., cash["satellite"]-5.)
            old_quantity = int(old_budget/(opened*(1+rule["slippage"]+.0003))/100)*100
            wanted["satellite"] = min(wanted.get("satellite", 0), old_quantity)
        while sum(wanted.values()) >= 100:
            quantity = sum(wanted.values())//100*100
            allocation = _quantity_split(quantity, wanted)
            fee = _fees(day, rule, quantity*price, "buy")["total_fee"]
            unit_cost = price+fee/quantity
            bad = [owner for owner, amount in allocation.items() if amount*unit_cost > cash[owner]+1e-9]
            if not bad:
                return {owner: amount for owner, amount in allocation.items() if amount}
            for owner in bad:
                wanted[owner] = min(wanted[owner]-1, int(max(0., cash[owner])/unit_cost))
        return {}

    def point(self, row):
        n, c = _scalar(row.get("native_sequence_before")), _scalar(row.get("sleeve_cash_sequence_before"))
        if n is None or c is None or n != int(n) or c != int(c):
            self.check("plan-causal-cursor", False)
            return None
        state = self.r.point_checkpoints.get((int(n), int(c)))
        kinds = {"before_policy", "order", "plan_frozen"}
        if row.get("status") == "unit-adjustment":
            kinds.add("corporate_action")
        self.check("plan-causal-cursor", state is not None and state["trade_date"] == _day(row["trade_date"])
            and state["kind"] in kinds)
        return state

    def owned(self, state, owner, symbol):
        return state["positions"].get(symbol, {}).get(owner, 0)

    def month_reference(self, day):
        index = self.r.dates.get_loc(day)
        return self.r.initial if index == 0 else self.r.equity_by_day[self.r.dates[index-1]]["total_value"]

    def funding(self):
        grouped = defaultdict(list)
        for row in self.rows["funding_plans"]:
            grouped[_day(row["trade_date"])].append(row)
        expected_days = set() if self.mode == "core" else self.r.month_first
        self.check("funding-month-coverage", set(grouped) == expected_days)
        for day, rows in grouped.items():
            state = self.point(rows[0])
            if state is None:
                continue
            self.check("funding-before-policy-orders", state["kind"] == "before_policy")
            target = .2*self.month_reference(day)
            gap = target-state["open_nav"]["satellite"]
            donor = "core" if gap >= 0 else "satellite"
            cash = state["cash"][donor]
            h = max(0., abs(gap)-cash)
            base = dict(plan_id="funding-"+str(day.date()), trade_date=day, observation_date=self.previous(day),
                target_satellite_nav=target, current_satellite_open_nav=state["open_nav"]["satellite"], donor=donor,
                donor_cash=cash, H=h, native_sequence_before=rows[0]["native_sequence_before"],
                sleeve_cash_sequence_before=rows[0]["sleeve_cash_sequence_before"])
            for row in rows:
                self.same("funding-plan-binding", row, base)
            positions = {symbol: owners.get(donor, 0) for symbol, owners in state["positions"].items() if owners.get(donor, 0) > 0}
            targets, details = {}, []
            if not h or not positions:
                self.check("funding-summary-shape", len(rows) == 1 and _scalar(rows[0].get("symbol")) is None)
                self.same("funding-summary-rule", rows[0], dict(q=0, target_sell_shares=0,
                    reason="cash-sufficient" if not h else "no-positive-donor-holdings"))
            else:
                self.check("funding-all-donors", [row.get("symbol") for row in rows] == sorted(positions))
                denominator, minimum = 0., 0.
                for symbol, quantity in sorted(positions.items()):
                    rule = self.rule(symbol)
                    quote = self.r.opens.get((day, symbol), np.nan)
                    mark = state["marks"][symbol]
                    gross = quantity*mark*(1-rule["slippage"])
                    fees = _fees(day, rule, gross, "sell")
                    d = gross-(fees["total_fee"]-fees["commission"])-gross*rule["commission"]
                    denominator += d; minimum += rule["min_commission"]
                    details.append(dict(symbol=symbol, q=quantity, mark=mark,
                        mark_source="raw-open" if _quote_positive(quote) else "carried-position-mark",
                        declared_type=rule["asset_type"], slippage=rule["slippage"], commission=rule["commission"],
                        min_commission=rule["min_commission"], G=gross, D=d,
                        **{"estimated_"+key: value for key, value in fees.items()}))
                if denominator <= 0 or not np.isfinite(denominator):
                    raise ValueError("funding-positive-net-proceeds-required")
                ratio = min(1., (h+minimum)/denominator)
                for expected, actual in zip(details, rows):
                    quantity = min(expected["q"], int(math.ceil(expected["q"]*ratio/100.))*100)
                    if expected["declared_type"] == "stock" and expected["symbol"].startswith(("SH688", "SH689")) and 0 < quantity < 200:
                        quantity = min(expected["q"], 200)
                    expected.update(r=ratio, target_sell_shares=quantity, target_shares=expected["q"]-quantity,
                        denominator_total=denominator, minimum_commission_total=minimum)
                    self.same("funding-formula", actual, expected)
                    targets[expected["symbol"]] = {donor: expected["target_shares"]}
            self.funding_targets[day] = targets
            self.funding_days[day] = dict(state=state, rows=rows, gap=gap, donor=donor)
        transfers = _rows(self.r.sleeves["capital_transfers"])
        self.check("monthly-transfer-complete", {_day(row["trade_date"]) for row in transfers} == expected_days)
        for transfer in transfers:
            day = _day(transfer["trade_date"])
            if day in self.funding_days:
                source = self.funding_days[day]
                self.same("transfer-prefunding-binding", transfer, dict(funding_plan_id=source["rows"][0]["plan_id"],
                    planning_sequence=source["rows"][0]["native_sequence_before"], frozen_gap=source["gap"],
                    planning_satellite_nav=source["state"]["open_nav"]["satellite"]))

    def etf(self):
        for row in self.rows["capital_plans"]:
            if row["status"] in {"completed", "unit-adjustment", "superseded"}:
                continue
            day, owner = _day(row["trade_date"]), row["sleeve"]
            self.check("etf-owner", owner == "core" or self.mode == "market" and owner == "satellite")
            weights = CORE_WEIGHTS if owner == "core" else self.market_weights
            self.check("etf-fixed-weights", row["weights"] == weights)
            state = self.point(row)
            if state is None:
                continue
            origin = next(first for first in reversed(sorted(self.r.month_first)) if first <= day)
            persistent = self.smallcap_market and owner == "satellite"
            last_index = int(np.flatnonzero(self.r.dates.to_period("M") == day.to_period("M"))[-1]) if persistent else self.r.dates.get_loc(origin)+2
            self.same("etf-retry-contract", row, dict(plan_id=owner+"-"+str(day.to_period("M")), last_index=last_index,
                retry_days=None if persistent else 2, expired=False))
            policy = "until-complete-or-next-month" if persistent else "two-following-sessions"
            self.check("etf-declared-retry-policy", row.get("retry_policy") == policy if persistent else _scalar(row.get("retry_policy")) in {None, policy})
            self.check("etf-within-retry-window", self.r.dates.get_loc(day) <= last_index)
            prices = {symbol: self.r.opens.get((day, symbol), np.nan) for symbol in weights}
            self.check("etf-quote-binding", isinstance(row.get("quote_open"), dict)
                and set(row["quote_open"]) == set(prices)
                and all(_equal(row["quote_open"][s], p, "open", self.tol) for s, p in prices.items()))
            valid_prices = all(_quote_positive(price) for price in prices.values())
            if row["status"] == "waiting-quote":
                self.check("etf-waiting-quote", not valid_prices and row["target_shares"] is None and _scalar(row.get("planning_nav")) is None)
                continue
            self.check("etf-freeze-status", row["status"] == "frozen" and valid_prices)
            if not valid_prices:
                continue
            nav = state["open_nav"][owner]
            targets = {symbol: int(nav*weight/prices[symbol]/100)*100 for symbol, weight in weights.items()}
            for symbol, owners in state["positions"].items():
                if owners.get(owner, 0):
                    targets.setdefault(symbol, 0)
            self.same("etf-funded-open-nav", row, dict(planning_nav=nav, freeze_date=day))
            self.check("etf-target-formula", row["target_shares"] == targets)
            self.check("etf-single-freeze", row["plan_id"] not in self.capital)
            self.capital[row["plan_id"]] = row
            native_plan = row.get("native_plan_sequence")
            if _scalar(native_plan) is not None:
                event = self.r.events[int(native_plan)-1]
                self.check("etf-native-plan-binding", event["kind"] == "plan_frozen" and event["record"]["targets"] == targets
                    and event["record"]["weights"] == weights and abs(event["record"]["planning_nav"]-nav) <= self.tol)
        owners = {"core"} | ({"satellite"} if self.mode == "market" else set())
        for origin in self.r.month_first:
            for owner in owners:
                self.check("etf-month-coverage", any(row["plan_id"] == owner+"-"+str(origin.to_period("M")) for row in self.rows["capital_plans"]))
        self.persistent_lifecycle()

    def etf_targets(self, row, sequence, *, stop_at_completion=True):
        targets = dict(row["target_shares"])
        complete = self.expected_completion.get(row["plan_id"])
        limit = min(sequence, complete["sequence"]) if stop_at_completion and complete is not None else sequence
        for symbol in targets:
            for event in self.unit_events[symbol]:
                if row["native_sequence_before"] < event["sequence"] <= limit:
                    targets[symbol] = int(math.floor(targets[symbol]*event["record"]["share_multiplier"]+1e-9))
        return targets

    def active_plan(self, plan, day, sequence):
        complete = self.expected_completion.get(plan["plan_id"])
        return (_day(plan["freeze_date"]) <= day and self.r.dates.get_loc(day) <= plan["last_index"]
            and day.to_period("M") == _day(plan["freeze_date"]).to_period("M")
            and (complete is None or sequence <= complete["sequence"]))

    def persistent_lifecycle(self):
        life_rows = [row for row in self.rows["capital_plans"] if row["status"] in {"completed", "unit-adjustment", "superseded"}]
        self.check("persistent-lifecycle-mode", not life_rows or self.smallcap_market and all(row["sleeve"] == "satellite" for row in life_rows))
        if not self.smallcap_market:
            return
        known = {row["plan_id"] for row in self.rows["capital_plans"] if row["status"] in {"waiting-quote", "frozen"}}
        self.check("persistent-known-plan-coverage", all(row["plan_id"] in known for row in life_rows))
        for row in life_rows:
            self.check("persistent-lifecycle-contract", row.get("weights") == self.market_weights
                and row.get("retry_policy") == "until-complete-or-next-month" and _scalar(row.get("retry_days")) is None)
        waiting_ids = known-set(self.capital)
        for identifier in waiting_ids:
            waiting = [row for row in self.rows["capital_plans"] if row["plan_id"] == identifier and row["status"] == "waiting-quote"]
            if not waiting:
                continue
            last_index = waiting[0]["last_index"]
            next_month = next((day for day in sorted(self.r.month_first) if day > self.r.dates[int(last_index)]), None)
            related = [row for row in life_rows if row["plan_id"] == identifier]
            self.check("unfrozen-persistent-lifecycle", len(related) == int(next_month is not None)
                and all(row["status"] == "superseded" for row in related))
            for row in related:
                self.point(row)
                self.same("unfrozen-persistent-supersede", row, dict(trade_date=next_month, planning_nav=None, target_shares=None,
                    freeze_date=None, last_index=last_index, expired=True))
        held = defaultdict(dict)
        for row in self.r.expected_holdings:
            if row["sleeve"] == "satellite":
                held[_day(row["trade_date"])][row["symbol"]] = row["shares"]
        for plan in self.capital.values():
            if plan["sleeve"] != "satellite":
                continue
            for day in self.r.dates:
                if not _day(plan["freeze_date"]) <= day <= self.r.dates[plan["last_index"]]:
                    continue
                close = self.r.pre_closes[day]
                targets = self.etf_targets(plan, close["native_sequence"], stop_at_completion=False)
                current = {symbol: held[day].get(symbol, 0) for symbol in targets}
                if all(abs(target-current[symbol]) < 100 and not (target == 0 and current[symbol]) for symbol, target in targets.items()):
                    self.expected_completion[plan["plan_id"]] = dict(day=day, sequence=close["native_sequence"]-1,
                        cash_sequence=close["cash_sequence"], targets=targets, owned=current)
                    break
        for plan in self.capital.values():
            if plan["sleeve"] != "satellite":
                continue
            related = [row for row in life_rows if row["plan_id"] == plan["plan_id"]]
            completed = [row for row in related if row["status"] == "completed"]
            expected = self.expected_completion.get(plan["plan_id"])
            self.check("persistent-completion-coverage", len(completed) == int(expected is not None))
            if expected is not None and len(completed) == 1:
                row = completed[0]
                self.point(row)
                self.same("persistent-completion-causality", row, dict(trade_date=expected["day"], native_sequence_before=expected["sequence"],
                    sleeve_cash_sequence_before=expected["cash_sequence"], planning_nav=plan["planning_nav"], freeze_date=plan["freeze_date"],
                    retry_policy="until-complete-or-next-month", retry_days=None, last_index=plan["last_index"], expired=False))
                self.check("persistent-completion-state", row.get("owned_at_completion") == expected["owned"] and row["target_shares"] == expected["targets"])
            next_month = next((day for day in sorted(self.r.month_first) if day > self.r.dates[plan["last_index"]]), None)
            superseded = [row for row in related if row["status"] == "superseded"]
            self.check("persistent-supersede-coverage", len(superseded) == int(expected is None and next_month is not None))
            if superseded:
                row = superseded[0]
                self.point(row)
                self.same("persistent-supersede-state", row, dict(trade_date=next_month, planning_nav=plan["planning_nav"],
                    freeze_date=plan["freeze_date"], last_index=plan["last_index"], retry_days=None,
                    retry_policy="until-complete-or-next-month", expired=True))
                self.check("persistent-supersede-target", row["target_shares"] == self.etf_targets(plan, row["native_sequence_before"]))
            stop = expected["sequence"] if expected is not None else next((event["sequence"] for event in self.r.events
                if event["kind"] == "before_policy" and next_month is not None and _day(event["trade_date"]) == next_month), len(self.r.events))
            actions = [event for symbol in plan["target_shares"] for event in self.unit_events[symbol]
                if plan["native_sequence_before"] < event["sequence"] <= stop]
            adjusted = [row for row in related if row["status"] == "unit-adjustment"]
            self.check("persistent-unit-event-coverage", sorted(row["native_sequence_before"] for row in adjusted) == sorted(event["sequence"] for event in actions))
            for row in adjusted:
                self.point(row)
                event = self.r.events[int(row["native_sequence_before"])-1]
                record = event.get("record", {})
                self.same("persistent-unit-source", row, dict(unit_action_symbol=record.get("symbol"), unit_action_ref=record.get("source_ref"),
                    unit_share_multiplier=record.get("share_multiplier"), unit_target_policy="floor-economic-target",
                    planning_nav=plan["planning_nav"], freeze_date=plan["freeze_date"], last_index=plan["last_index"], expired=False))
                self.check("persistent-unit-economic-target", row["target_shares"] == self.etf_targets(plan, event["sequence"]))

    def stock_targets(self):
        self.check("stock-snapshot-coverage", set(self.stock) == set(self.r.dates) if self.mode == "low_touch" else not self.stock)
        previous = None
        equity = {(_day(row["trade_date"]), row["sleeve"]): row for row in self.r.expected_equity}
        if self.mode == "low_touch":
            self.check("declared-stock-phase", self.phase in (0, 5, 10, 15, 20, 25))
        held_by_day = defaultdict(dict)
        for held in self.r.expected_holdings:
            if held["sleeve"] == "satellite" and held["symbol"] in self.r.stock_symbols:
                held_by_day[_day(held["trade_date"])][held["symbol"]] = held["shares"]
        settled_completed, settled_pending = set(), False
        for day, row in sorted(self.stock.items()):
            state = self.point(row)
            if state is None:
                continue
            self.same("stock-observation", row, dict(observation_date=self.previous(day)))
            active = self.r.dates.get_loc(day) >= self.phase if self.phase is not None else False
            self.check("stock-activation-phase", bool(row.get("active")) == active)
            changed = previous is None or row.get("names") != previous.get("names") or _day(row.get("last_rebalance")) != _day(previous.get("last_rebalance"))
            if active and row.get("data_ok"):
                observation = self.previous(day)
                if self.signal_origin is not None:
                    anchor = self.calendar.get_loc(self.signal_origin)
                    refresh_index = anchor+(self.calendar.get_loc(day)-anchor)//30*30
                    expected_rebalance = self.calendar[refresh_index-1]
                else:
                    previous_rebalance = None if previous is None else _day(previous.get("last_rebalance"))
                    refresh = previous_rebalance is None or self.calendar.get_loc(observation)-self.calendar.get_loc(previous_rebalance) >= 30
                    expected_rebalance = observation if refresh else previous_rebalance
                self.check("stock-source-rebalance-clock", _day(row.get("last_rebalance")) == expected_rebalance)
                reset = changed or day in self.r.month_first
                self.check("stock-pending-state", bool(row.get("pending")) == (True if reset else settled_pending))
                self.check("stock-completed-state", {_symbol(code) for code in row.get("completed", [])} == (set() if reset else settled_completed))
            if active:
                if day in self.r.month_first and row.get("data_ok"):
                    expected_nav = .2*self.month_reference(day)
                elif changed:
                    index = self.r.dates.get_loc(day)
                    expected_nav = self.r.initial*self.r.weights["satellite"] if index == 0 else equity[(self.r.dates[index-1], "satellite")]["total_value"]
                else:
                    expected_nav = previous.get("original_plan_nav")
                self.same("stock-plan-budget-source", row, dict(original_plan_nav=expected_nav))
            self.check("stock-slot-and-weight-bounds", len(row.get("names") or []) <= 10
                and all(np.isfinite(weight) and weight >= 0 for weight in (row.get("weights") or {}).values())
                and sum((row.get("weights") or {}).values()) <= 1.+1e-10)
            previous = row
            targets = row.get("target_shares")
            settled_completed = {_symbol(code) for code in row.get("completed", [])}
            settled_pending = bool(row.get("pending"))
            if targets is None:
                self.check("stock-empty-current-target", not row.get("has_current_targets", False))
                if active and row.get("pending") and row.get("data_ok"):
                    weights = {_symbol(code): weight for code, weight in (row.get("weights") or {}).items()}
                    self.check("stock-unpriced-target-reason", any(code not in settled_completed
                        and not _quote_positive(self.r.opens.get((day, code), np.nan)) for code in weights))
                continue
            self.check("stock-active-target", row.get("pending") and row.get("data_ok") and row.get("active", True))
            weights = {_symbol(symbol): weight for symbol, weight in (row.get("weights") or {}).items()}
            complete = {_symbol(symbol) for symbol in (row.get("completed") or [])}
            expected = {}
            for symbol, weight in weights.items():
                price = self.r.opens.get((day, symbol), np.nan)
                if symbol in complete:
                    expected[symbol] = self.owned(state, "satellite", symbol)
                elif _quote_positive(price):
                    expected[symbol] = int(row["original_plan_nav"]*.98*weight/price/100)*100
                else:
                    self.check("stock-target-open-known", False)
            original = row.get("original_target_shares")
            self.check("stock-original-target-formula", original == expected)
            self.check("stock-current-target-day", _day(row.get("execution_day")) == day)
            expanded = dict(expected)
            for symbol, owners in state["positions"].items():
                if symbol in self.r.stock_symbols and owners.get("satellite", 0):
                    expanded.setdefault(symbol, 0)
            self.check("stock-target-old-exits", targets == expanded)
            closing = held_by_day[day]
            if any(quantity > targets.get(symbol, 0) for symbol, quantity in closing.items()):
                settled_pending = True
            else:
                settled_pending = False
                for symbol, quantity in expected.items():
                    if quantity-closing.get(symbol, 0) >= 100:
                        settled_pending = True
                    else:
                        settled_completed.add(symbol)
            if row.get("monthly_resize"):
                self.check("stock-monthly-budget", day in self.r.month_first
                    and abs(row["original_plan_nav"]-.2*self.month_reference(day)) <= self.tol)

    def _incomplete_stock_inventory(self,signal,state):
        """完整目标未定时，现存股票不能被名单或data_ok标记默认为无需减仓。"""
        if signal.get("target_shares") is not None or not signal.get("pending"):
            return []
        names={_symbol(code) for code in signal.get("names",[])}
        return [(symbol,owners["satellite"],bool(signal.get("data_ok")) and symbol not in names)
            for symbol,owners in state["positions"].items()
            if symbol in self.r.stock_symbols and owners.get("satellite",0)>0]

    def _source_target(self, row, sequence):
        day, symbol, owner = _day(row["trade_date"]), row["symbol"], row["sleeve"]
        source = row["source_kind"]
        if source == "capital-funding":
            targets = self.funding_targets.get(day, {})
            return targets.get(symbol, {}).get(owner)
        if source == "stock-g":
            stock = self.stock.get(day)
            if stock is None:
                return None
            self.check("stock-intent-plan", row["plan_id"] == stock["plan_id"] and owner == "satellite")
            if stock.get("target_shares") is None:
                names = {_symbol(symbol) for symbol in stock.get("names", [])}
                return 0 if stock.get("pending") and stock.get("data_ok") and symbol not in names else None
            self.same("stock-intent-budget", row, dict(planning_nav=stock["original_plan_nav"]))
            return stock["target_shares"].get(symbol, 0)
        if source in {"monthly-etf", "native-static-plan"}:
            plan = self.capital.get(row["plan_id"])
            if plan is None:
                return None
            self.check("etf-intent-source", owner == plan["sleeve"] and self.active_plan(plan, day, int(row["native_sequence_before"]))
                and int(row["native_sequence_before"]) >= plan["native_sequence_before"])
            self.same("etf-intent-budget", row, dict(planning_nav=plan["planning_nav"]))
            return self.etf_targets(plan, sequence).get(symbol, 0)
        self.check("intent-source-kind", False)
        return None

    def intents(self):
        physical = defaultdict(list)
        crossing = defaultdict(list)
        for row in self.rows["target_intents"]:
            day, symbol, owner = _day(row["trade_date"]), row["symbol"], row["sleeve"]
            state = self.point(row)
            if state is None:
                continue
            self.check("intent-owner", owner in OWNERS)
            before = self.owned(state, owner, symbol)
            quantity, target = row.get("execution_request_shares", 0), _scalar(row.get("target_shares"))
            self.same("intent-owned-before", row, dict(owned_before=before))
            self.check("intent-causal-observation", _day(row["observation_date"]) is not None and _day(row["observation_date"]) < day)
            if target is None:
                self.check("intent-empty-audit-only", row.get("skip_reason") in {"missing-open","stock-plan-incomplete"} and quantity == 0)
            else:
                self.check("intent-target-source", self._source_target(row, int(row["native_sequence_before"])) == target)
                self.same("intent-request-derivation", row, dict(signed_request=target-before))
                self.check("intent-request-bound", np.isfinite(quantity) and quantity == int(quantity)
                    and abs(quantity) <= abs(target-before) and (not quantity or quantity*(target-before) > 0))
            status = row.get("dispatch_status")
            expected_n = _scalar(row.get("expected_native_sequence"))
            if status == "internal-cross-submitted":
                crossing[row["internal_cross_id"]].append(row)
            elif status in {"submitted", "anticipated"} and expected_n is not None:
                if status == "submitted":
                    self.check("intent-immediate-dispatch", int(expected_n) == int(row["native_sequence_before"])+1)
                physical[int(expected_n)].append(row)
            elif status != "not-submitted":
                self.check("intent-dispatch-status", False)
            if status == "not-submitted":
                reason = row.get("skip_reason")
                side = "buy" if row.get("signed_request", 0) > 0 else "sell"
                if reason == "original-stock-gate":
                    self.check("intent-stock-gate-reason", row["source_kind"] in {"stock-g", "capital-funding"}
                        and self.rule(symbol)["asset_type"] == "stock" and not self.stock_allows(day, symbol, side))
                elif reason == "funding-stock-gate":
                    self.check("intent-stock-gate-reason", row["source_kind"] == "capital-funding" and self.rule(symbol)["asset_type"] == "stock"
                        and side == "sell" and not self.stock_allows(day, symbol, side))
                elif reason == "stock-shares-unavailable":
                    self.check("intent-unavailable-reason", row["source_kind"] == "stock-g" and side == "sell" and state["available"].get(symbol, 0) <= 0)
                elif reason == "missing-open":
                    self.check("intent-missing-open-reason", not _quote_positive(self.r.opens.get((day, symbol), np.nan)))
                elif reason == "funding-reversal-deferred":
                    self.check("intent-funding-reversal-reason", symbol in self.funding_targets.get(day, {}) and row.get("signed_request", 0) > 0)
                elif reason == "stock-plan-price-unresolved":
                    signal = self.stock.get(day, {})
                    self.check("intent-unresolved-stock-reason", signal.get("target_shares") is None and signal.get("pending") and signal.get("data_ok")
                        and symbol not in {_symbol(code) for code in signal.get("names", [])} and before > 0 and target == 0)
                elif reason == "stock-plan-incomplete":
                    signal=self.stock.get(day,{})
                    inventory={code:(q,known_exit) for code,q,known_exit in self._incomplete_stock_inventory(signal,state)}
                    self.check("intent-incomplete-stock-reason", row["source_kind"] == "stock-g" and owner == "satellite"
                        and symbol in inventory and not inventory[symbol][1] and before>0 and target is None
                        and quantity == 0 and _scalar(row.get("signed_request")) == 0 and expected_n is None)
                    self.same("stock-intent-budget",row,dict(planning_nav=signal.get("original_plan_nav")))
                elif reason != "sleeve-cash":
                    self.check("intent-known-skip-reason", False)
        for sequence, event in self.native_orders.items():
            record = event["record"]
            selected = [row for row in physical.get(sequence, []) if row["symbol"] == record["symbol"]
                and _day(row["trade_date"]) == _day(record["trade_date"])]
            self.check("order-intent-coverage", bool(selected) and len({row["sleeve"] for row in selected}) == len(selected))
            self.bound_orders[sequence] = selected
            side = 1 if record["side"] == "buy" else -1
            self.check("order-intent-quantity", sum(row["execution_request_shares"] for row in selected) == side*record["requested_shares"])
            actual = {row["sleeve"]: row for row in self.r.external_allocations.get(sequence, [])}
            self.check("order-owner-intent-coverage", set(actual) == {row["sleeve"] for row in selected})
            for row in selected:
                if row["sleeve"] in actual:
                    self.same("order-owner-intent-binding", actual[row["sleeve"]], dict(requested_shares=abs(row["execution_request_shares"])))
            self.check("order-funding-stage", all(row["stage"] == "funding" for row in selected)
                if any(row["source_kind"] == "capital-funding" for row in selected) else True)
        for sequence, rows in physical.items():
            submitted = [row for row in rows if row["dispatch_status"] == "submitted"]
            event = self.native_orders.get(sequence)
            self.check("submitted-order-coverage", not submitted or event is not None and all(row["symbol"] == event["record"]["symbol"]
                and _day(row["trade_date"]) == _day(event["record"]["trade_date"])
                and row["execution_request_shares"]*(1 if event["record"]["side"] == "buy" else -1) > 0 for row in submitted))
        for day, targets in self.funding_targets.items():
            dispatched = []
            for sequence, event in self.native_orders.items():
                selected = [row for row in physical.get(sequence, []) if row["source_kind"] == "capital-funding"
                    and _day(row["trade_date"]) == day and row["symbol"] == event["record"]["symbol"]]
                if selected:
                    dispatched.append((sequence, selected[0]["symbol"], selected))
            expected_dispatch = []
            for symbol in sorted(targets):
                if self.rule(symbol)["asset_type"] == "stock" and not self.stock_allows(day, symbol, "sell"):
                    skipped = [row for row in self.rows["target_intents"] if _day(row["trade_date"]) == day and row["symbol"] == symbol
                        and row["stage"] == "funding" and row["source_kind"] == "capital-funding" and row["dispatch_status"] == "not-submitted"]
                    self.check("funding-stock-gate-coverage", len(skipped) == 1 and skipped[0].get("skip_reason") in {"original-stock-gate", "funding-stock-gate"})
                else:
                    expected_dispatch.append(symbol)
            self.check("funding-dispatch-all-donors", [symbol for _, symbol, _ in sorted(dispatched)] == expected_dispatch)
            for _, symbol, selected in dispatched:
                self.check("funding-dispatch-quantity", len(selected) == 1 and selected[0]["execution_request_shares"] ==
                    targets[symbol][selected[0]["sleeve"]]-self.owned(self.funding_days[day]["state"], selected[0]["sleeve"], symbol))
        for item in self.r.pre_crosses:
            rows = item["rows"]
            identifier = rows[0]["internal_cross_id"]
            source = crossing.get(identifier, [])
            self.check("cross-intent-coverage", len(source) == 2 and {row["sleeve"] for row in source} == {row["sleeve"] for row in rows})
            for row in rows:
                candidates = [intent for intent in source if intent["sleeve"] == row["sleeve"]]
                if len(candidates) == 1:
                    sign = 1 if row["side"] == "buy" else -1
                    self.check("cross-intent-quantity", candidates[0]["execution_request_shares"] == sign*row["filled_shares"])

    def _desired(self, day, sequence):
        etf = {}
        for plan in self.capital.values():
            if self.active_plan(plan, day, sequence):
                for symbol, quantity in self.etf_targets(plan, sequence).items():
                    etf.setdefault(symbol, {})[plan["sleeve"]] = quantity
        stock = {symbol: {"satellite": quantity} for symbol, quantity in (self.stock.get(day, {}).get("target_shares") or {}).items()}
        return stock, etf

    def reductions(self):
        """从计划前持仓和真实筹资结果推未发/已发减仓，不信gate结论。"""
        for day in self.r.dates:
            initial = self.r.before_policies[day]
            owned = {symbol: dict(owners) for symbol, owners in initial["positions"].items()}
            available = dict(initial["available"])
            by_stage = defaultdict(list)
            for n, event in sorted(self.native_orders.items()):
                if _day(event["trade_date"]) == day and self.bound_orders.get(n):
                    by_stage[self.bound_orders[n][0]["stage"]].append((n, event, self.bound_orders[n]))
            for _, event, rows in by_stage["funding"]:
                record = event["record"]
                donor = self.funding_days[day]["donor"]
                owned.setdefault(record["symbol"], {})[donor] -= record["filled_shares"]
                available[record["symbol"]] = available.get(record["symbol"], 0)-record["filled_shares"]
            stock, etf = self._desired(day, initial["native_sequence"])
            desired_stock = self.stock.get(day, {}).get("target_shares")
            expected_stock = []
            if desired_stock is not None:
                for symbol, owners in owned.items():
                    quantity = owners.get("satellite", 0)
                    if symbol not in self.r.stock_symbols or quantity <= desired_stock.get(symbol, 0):
                        continue
                    target = desired_stock.get(symbol, 0)
                    skips = [row for row in self.rows["target_intents"] if _day(row["trade_date"]) == day and row["symbol"] == symbol
                        and row["stage"] == "stock-reductions" and row["dispatch_status"] == "not-submitted"]
                    if not self.stock_allows(day, symbol, "sell"):
                        self.check("stock-sell-skip-coverage", len(skips) == 1 and skips[0].get("skip_reason") == "original-stock-gate")
                    elif available.get(symbol, 0) <= 0:
                        self.check("stock-sell-skip-coverage", len(skips) == 1 and skips[0].get("skip_reason") == "stock-shares-unavailable")
                    else:
                        expected_stock.append((symbol, {"satellite": min(quantity-target, available[symbol])}))
            else:
                signal = self.stock.get(day, {})
                for symbol,quantity,known_exit in self._incomplete_stock_inventory(signal,{"positions":owned}):
                    reason="stock-plan-price-unresolved" if known_exit else "stock-plan-incomplete"
                    skips=[row for row in self.rows["target_intents"] if _day(row["trade_date"])==day and row["symbol"]==symbol
                        and row["stage"]=="stock-reductions" and row.get("skip_reason")==reason]
                    self.check("unpriced-old-exit-intent" if known_exit else "unpriced-retained-inventory-intent",
                        len(skips)==1 and _scalar(skips[0]["target_shares"]) == (0 if known_exit else None))
            actual_stock = by_stage["stock-reductions"]
            self.check("stock-reduction-dispatch-order", [event["record"]["symbol"] for _, event, _ in actual_stock] == [symbol for symbol, _ in expected_stock])
            for (_, event, intents), (symbol, request) in zip(actual_stock, expected_stock):
                self.check("stock-reduction-dispatch-quantity", {row["sleeve"]: -row["execution_request_shares"] for row in intents} == request
                    and event["record"]["requested_shares"] == sum(request.values()))
                filled = _quantity_split(event["record"]["filled_shares"], request)
                for owner, amount in filled.items():
                    owned[symbol][owner] -= amount
            expected_etf = []
            for symbol, targets in sorted(etf.items()):
                gaps = {owner: owned.get(symbol, {}).get(owner, 0)-target for owner, target in targets.items()}
                net = sum(gaps.values())
                total_target = sum(targets.values())+sum(q for owner, q in owned.get(symbol, {}).items() if owner not in targets)
                if net > 0 and (self.mode != "core" or net >= 100 or total_target == 0):
                    request = _quantity_split(net, {owner: value for owner, value in gaps.items() if value > 0})
                    expected_etf.append((symbol, request))
            stage = "native-static" if self.mode == "core" else "etf-reductions"
            actual_etf = [(n, event, rows) for n, event, rows in by_stage[stage] if event["record"]["side"] == "sell"]
            self.check("etf-reduction-dispatch-order", [event["record"]["symbol"] for _, event, _ in actual_etf] == [symbol for symbol, _ in expected_etf])
            for (_, event, intents), (_, request) in zip(actual_etf, expected_etf):
                self.check("etf-reduction-dispatch-quantity", {row["sleeve"]: -row["execution_request_shares"] for row in intents} == request
                    and event["record"]["requested_shares"] == sum(request.values()))
            order_stages = [self.bound_orders[n][0]["stage"] for n in sorted(self.native_orders) if _day(self.native_orders[n]["trade_date"]) == day and self.bound_orders.get(n)]
            rank = {"funding":0, "stock-reductions":1, "etf-reductions":2, "stock-buys":3, "etf-buys":4, "native-static":0, "native-static-audit":0}
            values = [rank.get(stage, -1) for stage in order_stages]
            self.check("execution-stage-order", values == sorted(values))

    def gates(self):
        rows = {_day(row["trade_date"]): row for row in self.rows["execution_gates"]}
        self.check("execution-gate-coverage", set(rows) == (set() if self.mode == "core" else set(self.r.dates)))
        for day in self.r.dates:
            buys = [(n, self.r.pre_orders[n]) for n, event in self.native_orders.items()
                if _day(event["trade_date"]) == day and event["record"]["side"] == "buy" and event["record"]["requested_shares"] > 0]
            crosses = [item["state"] for item in self.r.pre_crosses if item["state"]["trade_date"] == day]
            states = [state for _, state in buys] + crosses
            state = min(states, key=lambda state: (state["native_sequence"], state["cash_sequence"])) if states else self.r.pre_closes[day]
            sequence = state["native_sequence"]
            stock, etf = self._desired(day, sequence)
            unresolved = []
            for targets, strict in ((self.funding_targets.get(day, {}), True), (stock, True), (etf, False)):
                for symbol, owners in targets.items():
                    excess = sum(self.owned(state, owner, symbol)-quantity for owner, quantity in owners.items())
                    total_target = sum(owners.values())+sum(q for owner, q in state["positions"].get(symbol, {}).items() if owner not in owners)
                    if excess > 0 and (strict or total_target == 0 or excess >= 100):
                        unresolved.append((symbol, "master-net", excess))
            signal = self.stock.get(day, {})
            for symbol,quantity,known_exit in self._incomplete_stock_inventory(signal,state):
                unresolved.append((symbol,"stock-target-unresolved-old-exit" if known_exit
                    else "stock-target-unresolved-old-position",quantity))
            if self.mode != "core":
                row = rows.get(day, {})
                reported = [tuple(value) for value in (row.get("unfinished_reductions") or [])]
                self.check("execution-gate-derived", sorted(reported) == sorted(unresolved) and bool(row.get("buys_blocked")) == bool(unresolved))
                self.same("execution-gate-calendar", row, dict(month_start=day in self.r.month_first))
            self.check("global-failed-sell-no-buys", not unresolved or not buys and not crosses)
            self.derived_unfinished[day] = unresolved
            funding_codes = {symbol for symbol in self.funding_targets.get(day, {})}
            # 禁真实主账反买；内部交收不增加主账持份，仍受实cash/持份/计划和上面的全局停买门。
            self.check("funding-no-same-day-reversal", all(self.native_orders[n]["record"]["symbol"] not in funding_codes for n, _ in buys))
            if self.mode != "core":
                self.check("funding-sold-binding", sorted(rows.get(day, {}).get("funding_sold") or []) == sorted(funding_codes))
            if not unresolved:
                self.buy_sequence(day, state, stock, etf, funding_codes)

    def buy_sequence(self, day, state, stock, etf, funding_codes):
        """按固定优先序逐票重推买单，防删意图后声称现金不足。"""
        cash = dict(state["cash"])
        owned = {symbol: dict(owners) for symbol, owners in state["positions"].items()}
        actual = [(n, event) for n, event in sorted(self.native_orders.items()) if _day(event["trade_date"]) == day
            and event["record"]["side"] == "buy" and event["record"]["requested_shares"] > 0]
        cursor = 0
        ordered = []
        signal = self.stock.get(day, {})
        for code in signal.get("names") or []:
            symbol = _symbol(code)
            if symbol in stock:
                ordered.append((symbol, stock[symbol], True))
        etf_order = []
        for owner, weights in (("core", CORE_WEIGHTS), ("satellite", self.market_weights)):
            if any(plan["sleeve"] == owner and self.active_plan(plan, day, state["native_sequence"])
                   for plan in self.capital.values()):
                etf_order += [symbol for symbol in weights if symbol not in etf_order]
        ordered += [(symbol, etf[symbol], False) for symbol in etf_order if symbol in etf]
        expected_crosses = []
        for symbol, targets, stock_leg in ordered:
            positions = owned.setdefault(symbol, {})
            deltas = {owner: target-positions.get(owner, 0) for owner, target in targets.items()}
            sellers = sorted(owner for owner, value in deltas.items() if value < 0)
            buyers = sorted(owner for owner, value in deltas.items() if value > 0)
            price = self.r.opens.get((day, symbol), np.nan)
            if not stock_leg and sellers and buyers and _quote_positive(price):
                for seller in sellers:
                    for buyer in buyers:
                        amount = min(positions.get(seller, 0)-targets[seller], targets[buyer]-positions.get(buyer, 0),
                                     int(max(0., cash[buyer])/price))
                        if amount > 0:
                            expected_crosses.append((symbol, seller, buyer, amount, price))
                            positions[seller] -= amount; positions[buyer] = positions.get(buyer, 0)+amount
                            cash[seller] += amount*price; cash[buyer] -= amount*price
            deltas = {owner: target-positions.get(owner, 0) for owner, target in targets.items()}
            net = sum(deltas.values())
            if net <= 0 or symbol in funding_codes or any(value < 0 for value in deltas.values()):
                continue
            if stock_leg and not self.stock_allows(day, symbol, "buy"):
                continue
            if self.mode == "core":
                requests = {"core": net//100*100} if net >= 100 else {}
            else:
                requests = self.affordable_requests(day, symbol, deltas, cash, stock_leg)
            if not requests:
                continue
            if cursor >= len(actual):
                self.check("buy-dispatch-complete", False, symbol=symbol, trade_date=str(day.date()))
                continue
            sequence, event = actual[cursor]
            record = event["record"]
            self.check("buy-dispatch-order", record["symbol"] == symbol)
            self.check("buy-dispatch-request", record["requested_shares"] == sum(requests.values()))
            rows = self.r.external_allocations.get(sequence, [])
            self.check("buy-owner-requests", {row["sleeve"]: row["requested_shares"] for row in rows} == requests)
            filled = _quantity_split(record["filled_shares"], requests)
            for owner, amount in filled.items():
                positions[owner] = positions.get(owner, 0)+amount
            for flow in event.get("cash_flows", []):
                for owner, amount in _money_split(flow["amount"], filled).items():
                    cash[owner] += amount
            cursor += 1
        self.check("buy-no-extra-dispatch", cursor == len(actual))
        actual_crosses = []
        for item in self.r.pre_crosses:
            if item["state"]["trade_date"] != day:
                continue
            buy = next(row for row in item["rows"] if row["side"] == "buy")
            sell = next(row for row in item["rows"] if row["side"] == "sell")
            actual_crosses.append((buy["symbol"], sell["sleeve"], buy["sleeve"], buy["filled_shares"], buy["price"]))
        self.check("cross-dispatch-complete", actual_crosses == expected_crosses)

    def run(self):
        self.priming(); self.funding(); self.etf(); self.stock_targets(); self.intents(); self.reductions(); self.gates()
        for row in self.rows["target_intents"]:
            if row.get("dispatch_status") != "anticipated":
                continue
            sequence = _scalar(row.get("expected_native_sequence"))
            event = self.native_orders.get(int(sequence)) if sequence is not None else None
            matched = event is not None and event["record"]["symbol"] == row["symbol"] and _day(event["trade_date"]) == _day(row["trade_date"])
            self.check("anticipated-not-falsely-executed", matched or self.mode == "core" and row.get("execution_request_shares", 0) > 0
                and bool(self.derived_unfinished.get(_day(row["trade_date"]))))

    def priming(self):
        rows = self.rows["signal_priming"]
        if self.signal_origin is None:
            self.check("undeclared-signal-priming", not rows)
            return
        self.check("priming-fixed-phase0", self.mode == "low_touch" and self.phase == 0)
        entry = self.r.dates[0]
        entry_index, origin_index = self.calendar.get_indexer([entry, self.signal_origin])
        if origin_index <= 0 or entry_index < origin_index:
            raise ValueError("signal-origin-entry-calendar")
        elapsed = entry_index-origin_index
        start_index = origin_index+((elapsed-1)//30)*30 if elapsed else entry_index
        expected_dates = list(self.calendar[start_index:entry_index])
        start = self.calendar[start_index] if elapsed else None
        self.check("priming-calendar-coverage", [_day(row["trade_date"]) for row in rows] == expected_dates and len(rows) <= 30)
        identifier = "nominal-"+str(self.signal_origin.date())+"-before-"+str(entry.date())
        ranking = rows[0].get("ranking") if rows else None
        for row in rows:
            day = _day(row["trade_date"])
            observation = self.previous(day)
            refresh = origin_index+(self.calendar.get_loc(day)-origin_index)//30*30
            self.same("priming-nominal-source", row, dict(priming_id=identifier, entry=entry, origin=self.signal_origin,
                priming_start=start, nominal_cash=200000., observation_date=observation,
                last_observation=observation, last_rebalance=self.calendar[refresh-1], executed_orders=0, portfolio_pnl_reads=0))
            self.check("priming-tripwire-evidence", row.get("allowed_interface_reads") == ["total_value"] and row.get("forbidden_interface_reads") == [])
            self.check("priming-refresh-state", row.get("ranking") == ranking and len(row.get("names") or []) <= 10
                and set(row.get("names") or []).issubset(set(row.get("ranking") or []))
                and set(row.get("weights") or {}).issubset(set(row.get("names") or []))
                and all(np.isfinite(value) and value >= 0 for value in (row.get("weights") or {}).values())
                and sum((row.get("weights") or {}).values()) <= 1.+1e-10)


def _physical_gate(master, raw, source_actions, physical_audit, mode, rule, profile_table, check, tolerance):
    physical_audit = physical_audit or {}
    price_audit = physical_audit.get("independent_price_check", {})
    check("physical-full-independent-audit", physical_audit.get("all_passed") is True and physical_audit.get("scope") == "full-ledger"
        and physical_audit.get("checks", {}).get("raw-open-slippage") is True
        and physical_audit.get("checks", {}).get("raw-close") is True)
    initial = master["cash"].loc[master["cash"].event.eq("initial_cash"), "amount"].sum()
    reported = physical_audit.get("metrics_recomputed", {}).get("total_return")
    check("physical-audit-ledger-binding", physical_audit.get("equity_sessions") == len(master["equity"])
        and physical_audit.get("filled_orders") == len(master["trades"])
        and reported is not None and abs(reported-(master["equity"].total_value.iloc[-1]/initial-1)) <= 1e-9
        and physical_audit.get("asset_type") == ("etf" if mode == "core" else "mixed"))
    if mode != "core":
        check("physical-h1-participation", price_audit.get("participation_check", {}).get("status") == "verified")
    if raw is None or "volume" not in raw or source_actions is None:
        check("physical-independent-participation", False)
        return dict(status="unavailable")
    trades = master["trades"]
    symbols = set(trades.get("symbol", []))
    all_symbols = symbols | set(master["holdings"].get("symbol", [])) | set(master["orders"].get("symbol", []))
    for symbol in all_symbols:
        profile = rule(symbol)
        is_etf = symbol in ETF_SYMBOLS
        check("physical-registered-instrument-contract", profile["asset_type"] == ("etf" if is_etf else "stock")
            and profile["commission"] == .0003 and profile["min_commission"] == 5. and profile["max_adv"] == .01
            and (profile["slippage"] == .001 if is_etf else profile["slippage"] in {.0015, .003, .005}))
    chosen = raw[raw.symbol.isin(symbols)].copy()
    chosen["trade_date"] = pd.to_datetime(chosen.trade_date).dt.normalize()
    actions = pd.DataFrame(source_actions).copy()
    if len(actions):
        if {"symbol", "ex_date", "share_multiplier"}.difference(actions):
            raise ValueError("independent-volume-action-fields")
        actions["ex_date"] = pd.to_datetime(actions.ex_date).dt.normalize()
        if actions.duplicated(["symbol", "ex_date"]).any():
            raise ValueError("duplicate-independent-volume-actions")
    medians, opened = {}, {}
    for symbol, group in chosen.groupby("symbol", sort=False):
        group = group.sort_values("trade_date")
        factor = np.ones(len(group))
        if len(actions):
            for action in actions[actions.symbol.eq(symbol)].sort_values("ex_date").itertuples(index=False):
                if not _quote_positive(action.share_multiplier):
                    raise ValueError("invalid-independent-share-multiplier")
                factor[np.asarray(group.trade_date.ge(action.ex_date))] *= action.share_multiplier
        volume = pd.to_numeric(group.volume, errors="coerce")
        volume = volume.where(np.isfinite(volume) & volume.ge(0)).to_numpy()
        budget = pd.Series(volume/factor).rolling(20, min_periods=20).median().shift(1).to_numpy()*factor
        medians.update({(_day(day), symbol): amount for day, amount in zip(group.trade_date, budget)})
        opened.update({(_day(day), symbol): price for day, price in zip(group.trade_date, group.open)})
    for row in _rows(trades):
        day, symbol = _day(row["trade_date"]), row["symbol"]
        profile = rule(symbol)
        source = opened.get((day, symbol), np.nan)
        expected_price = source*(1+profile["slippage"] if row["side"] == "buy" else 1-profile["slippage"])
        check("physical-price-profile", _quote_positive(source) and abs(row["price"]-expected_price) <= tolerance)
        fees = _fees(day, profile, row["gross_value"], row["side"])
        check("physical-fees-per-real-order", all(abs(row[field]-value) <= tolerance for field, value in fees.items()))
    if len(profile_table):
        by_symbol = {row["symbol"]: row for row in _rows(profile_table)}
        for symbol in symbols:
            expected = rule(symbol)
            actual = by_symbol.get(symbol, {})
            check("physical-profile-source-binding", all(_equal(actual.get(field), expected[field], field, tolerance)
                for field in ("asset_type", "commission", "min_commission", "slippage", "max_adv")))
    for (day, symbol), quantity in trades.groupby(["trade_date", "symbol"]).filled_shares.sum().items() if len(trades) else []:
        median = medians.get((_day(day), symbol), np.nan)
        limit = int(median*rule(symbol)["max_adv"]) if _quote_positive(median) else 0
        check("physical-independent-participation", quantity <= limit)
    return dict(status="verified", checked_fills=len(trades), shared_across_all_stages=True,
                pure_core_legacy_none_completed_independently=mode == "core")


def validate_satellite(master, sleeves, native_events, *, initial_weights=None, stock_symbols=(), raw_bars=None,
                       target_intents=None, stock_signal_targets=None, capital_plans=None, funding_plans=None,
                       execution_gates=None, signal_priming=None, mode=None, parameters=None, instrument_overrides=None, instrument_rules=None,
                       physical_audit=None, source_actions=None, full_calendar=None, phase=None, market_weights=None,
                       signal_origin=None, require_intents=True, tolerance=1e-6):
    """只返回独立审计。生产须提供上游意图，基础归属测试可显式降低为partial scope。"""
    audit = dict(all_passed=False, scope="ownership-ledger", checks={}, issues=[],issue_counts={}, not_checked=[])
    def check(code, passed, **details):
        audit["checks"][code] = audit["checks"].get(code, True) and bool(passed)
        if not passed:
            audit["issue_counts"][code]=audit["issue_counts"].get(code,0)+1
            if audit["issue_counts"][code]<=5:
                audit["issues"].append(dict(code=code, **details))
    try:
        source_master, source_sleeves = master, sleeves
        profile_table = _frame(source_master, "instrument_rules")
        master = {name: _frame(master, name) for name in MASTER_TABLES}
        sleeves = {name: _frame(sleeves, name) for name in SLEEVE_TABLES}
        if isinstance(native_events, (str, Path)):
            path = Path(native_events)
            with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
                events = json.load(stream)
        else:
            events = list(native_events)
        weights = dict(initial_weights or {"satellite": .2, "core": .8})
        if (set(weights) != set(OWNERS) or not all(np.isfinite(w) and w >= 0 for w in weights.values())
                or abs(sum(weights.values())-1.) > 1e-12):
            raise ValueError("invalid-initial-sleeve-weights")
        if master["equity"].empty or master["cash"].empty:
            raise ValueError("missing-master-equity-or-cash")
        _native_coverage(master, events, check, tolerance)
        _compare_tables(sleeves["capital_transfers"], _rows(sleeves["capital_transfers"]), ["trade_date"],
            ["trade_date"], "one-transfer-per-month-first", check, tolerance)
        explicit = dict(target_intents=target_intents, stock_signal_targets=stock_signal_targets,
            capital_plans=capital_plans, funding_plans=funding_plans, execution_gates=execution_gates, signal_priming=signal_priming)
        plan_frames = {name: _plans(source_sleeves, name, explicit[name]) for name in PLAN_NAMES} if require_intents or any(value is not None for value in explicit.values()) else {}
        plans_present = bool(plan_frames) and all(name in source_sleeves if isinstance(source_sleeves, dict) else
            any((Path(source_sleeves)/(name+suffix)).is_file() for suffix in (".csv", ".csv.gz"))
            for name in PLAN_NAMES if explicit[name] is None)
        if not plans_present or not require_intents:
            audit["scope"] = "ownership-ledger-without-plans"
            audit["not_checked"] += ["target-intents", "stock-signal-binding", "capital-plans", "funding-intents", "unsubmitted-sell-global-gate"]
            if require_intents:
                check("upstream-intent-coverage", False)
        elif require_intents:
            check("declared-joint-mode", mode in {"core", "market", "low_touch"})
            check("registered-capital-weights", weights == ({"core": 1., "satellite": 0.} if mode == "core" else {"core": .8, "satellite": .2}))
            check("declared-instrument-source", parameters is not None or instrument_rules is not None)
            if full_calendar is None:
                raise ValueError("production-plan-audit-requires-full-calendar")
        rule = _declared_rules(parameters, instrument_overrides, instrument_rules) if plans_present and require_intents else None
        declared_stock = set(stock_symbols)
        if rule is not None:
            for frame in master.values():
                if "symbol" in frame:
                    declared_stock.update(symbol for symbol in frame.symbol.dropna().unique() if rule(symbol)["asset_type"] == "stock")
                if "new_symbol" in frame:
                    declared_stock.update(symbol for symbol in frame.new_symbol.dropna().unique() if rule(symbol)["asset_type"] == "stock")
        replay = _Replay(master, sleeves, events, raw_bars, weights, declared_stock, check, audit, tolerance, plan_frames)
        replay.run()
        if plans_present and require_intents:
            raw = _raw_frame(raw_bars)
            audit["physical_participation"] = _physical_gate(master, raw, source_actions, physical_audit, mode, rule, profile_table, check, tolerance)
            plan_audit = _Plans(replay, plan_frames, mode, rule, full_calendar, check, tolerance, phase, market_weights, signal_origin)
            plan_audit.run()
            check("upstream-intent-validation", True)
        _compare_tables(sleeves["sleeve_cash"], replay.expected_cash, ["sequence"],
            ["sequence", "native_sequence", "trade_date", "sleeve", "event", "symbol", "amount", "cash_after", "transfer_id", "cross_id"],
            "cash-attribution", check, tolerance)
        _compare_tables(sleeves["sleeve_orders"], replay.expected_orders,
            ["native_sequence", "internal_cross_id", "symbol", "sleeve", "side"],
            ["native_sequence", "trade_date", "symbol", "sleeve", "side", "requested_shares", "filled_shares", "price", "fee_cny", "gross_value", "internal_cross_id"],
            "order-attribution", check, tolerance)
        expected_claims = [row for owners in replay.claims.values() for row in owners.values()]
        claim_fields = sorted(set().union(*(row.keys() for row in expected_claims))) if expected_claims else []
        _compare_tables(sleeves["sleeve_claims"], expected_claims,
            ["symbol", "ex_date", "pay_date", "claim_kind", "source_ref", "sleeve"], claim_fields, "claim-attribution", check, tolerance)
        _compare_tables(sleeves["sleeve_equity"], replay.expected_equity, ["trade_date", "sleeve"],
            ["trade_date", "sleeve", "cash", "positions_value", "receivables", "total_value", "joint_value", "actual_nav_weight", "target_nav"],
            "equity-attribution", check, tolerance)
        _compare_tables(sleeves["sleeve_holdings"], replay.expected_holdings, ["trade_date", "sleeve", "symbol"],
            ["trade_date", "sleeve", "symbol", "shares", "close", "market_value"], "holding-attribution", check, tolerance)
        audit.update(native_events_checked=len(events), slave_cash_rows_checked=len(replay.expected_cash),
            independent_integer_and_cash_allocation=True, replacement_wealth_written=False)
        audit["all_passed"] = not audit["issues"]
    except (ValueError, TypeError, KeyError, OSError, IndexError) as error:
        audit["issues"].append(dict(code="input-contract", reason=str(error) if not isinstance(error, OSError) else "unreadable-input"))
    return audit
