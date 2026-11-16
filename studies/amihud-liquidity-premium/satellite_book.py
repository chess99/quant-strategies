"""唯一原生账户内的袖套现金、整数份与应收归属；不撮合或创造现金。"""

from collections import defaultdict
from copy import deepcopy
from decimal import Decimal, ROUND_FLOOR

import numpy as np
import pandas as pd


class SleeveFundingError(ValueError):
    """内部资金无法支付已发生流量；不得向其他袖套隐含借款。"""


def apportion_integer(total, weights):
    """物理整数份只分配一次；尾数相同按袖套名称稳定排序。"""
    positive = {key: Decimal(str(value)) for key, value in weights.items() if value > 0}
    if total == 0:
        return {key: 0 for key in weights}
    if total < 0 or int(total) != total or not positive:
        raise ValueError("integer allocation requires nonnegative quantity and ownership")
    denominator = sum(positive.values())
    exact = {key: Decimal(int(total)) * weight / denominator for key, weight in positive.items()}
    result = {key: int(value.to_integral_value(rounding=ROUND_FLOOR)) for key, value in exact.items()}
    remainder = int(total) - sum(result.values())
    for key in sorted(exact, key=lambda key: (-(exact[key] - result[key]), key))[:remainder]:
        result[key] += 1
    return {key: result.get(key, 0) for key in weights}


def split_cash(amount, weights):
    keys = sorted(key for key, value in weights.items() if value > 0)
    if not keys:
        if abs(amount) > 1e-9:
            raise ValueError("cash flow has no qualified owner")
        return {}
    total = sum(weights[key] for key in keys)
    result = {key: float(amount) * weights[key] / total for key in keys[:-1]}
    result[keys[-1]] = float(amount) - sum(result.values())
    return result


def claim_key(row):
    return (row["symbol"], str(pd.Timestamp(row["ex_date"])), str(pd.Timestamp(row["pay_date"])),
            row.get("claim_kind", "cash_dividend"), row["source_ref"])


class CapitalBook:
    def __init__(self, weights, *, stock_symbols=()):
        if set(weights) != {"satellite", "core"} or any(value < 0 for value in weights.values()) or abs(sum(weights.values()) - 1.) > 1e-12:
            raise ValueError("capital weights require two fully allocated sleeves")
        self.weights = dict(weights)
        self.stock_symbols = set(stock_symbols)
        self.cash = {key: 0. for key in weights}
        self.holdings = {}
        self.claims, self.qualifications = {}, {}
        self.last_nav = dict(self.cash)
        self.pending_orders = {}
        self.cash_rows, self.order_rows, self.claim_rows = [], [], []
        self.transfer_rows, self.equity_rows, self.holding_rows, self.native_rows = [], [], [], []
        self.sequence, self.native_sequence = 0, 0
        self.monthly_targets = {}

    def owned(self, sleeve, symbol):
        return self.holdings.get(symbol, {}).get(sleeve, 0)

    def _cash(self, sleeve, amount, date, event, symbol=None, **fields):
        self.cash[sleeve] += float(amount)
        if self.cash[sleeve] < -1e-7:
            raise SleeveFundingError("sleeve cash cannot borrow from another sleeve: " + sleeve)
        self.sequence += 1
        self.cash_rows.append(dict(sequence=self.sequence, native_sequence=self.native_sequence,
            trade_date=date, sleeve=sleeve, event=event, symbol=symbol, amount=float(amount),
            cash_after=self.cash[sleeve], **fields))

    def expect_order(self, symbol, signed_quantities):
        values = {key: int(value) for key, value in signed_quantities.items() if value}
        if (symbol in self.pending_orders or not values or any(key not in self.cash for key in values)
                or min(values.values()) < 0 < max(values.values())):
            raise ValueError("master order requires one net direction and declared owners")
        self.pending_orders[symbol] = values

    def expect_audit_order(self, symbol, sleeve):
        """原static计划缺报价时的零数量审计单；不构造可成交意图。"""
        if symbol in self.pending_orders or sleeve not in self.cash:
            raise ValueError("invalid zero-quantity audit owner")
        self.pending_orders[symbol] = {sleeve: 0}

    def outstanding(self, sleeve):
        return sum(row["amount"] for records in self.claims.values() for owner, row in records.items()
                   if owner == sleeve and pd.isna(row["paid_date"]))

    def open_nav(self, sleeve, view):
        positions = view.positions()
        held = 0.
        for symbol, owners in self.holdings.items():
            quantity = owners.get(sleeve, 0)
            if not quantity:
                continue
            price = view.quote(symbol).get("open", np.nan)
            if not np.isfinite(price) or price <= 0:
                price = positions[symbol]["last_price"]
            held += quantity * price
        return self.cash[sleeve] + held + self.outstanding(sleeve)

    def rebalance(self, date, target_satellite_nav, view, *, month_start, frozen_gap=None,
                  planning_satellite_nav=None, planning_sequence=None, funding_plan_id=None):
        if not month_start:
            raise ValueError("capital transfer is month-start only")
        actual_nav = self.open_nav("satellite", view)
        if frozen_gap is None:
            gap = float(target_satellite_nav) - actual_nav
            planning_satellite_nav = actual_nav
            planning_sequence = self.native_sequence
        else:
            if (planning_satellite_nav is None or planning_sequence is None
                    or not np.isfinite(frozen_gap) or not np.isfinite(planning_satellite_nav)
                    or int(planning_sequence) != planning_sequence or not 0 <= planning_sequence <= self.native_sequence
                    or abs(float(target_satellite_nav) - planning_satellite_nav - frozen_gap) > 1e-6):
                raise ValueError("frozen capital request has no causal planning basis")
            gap = float(frozen_gap)
        donor, receiver = ("core", "satellite") if gap >= 0 else ("satellite", "core")
        amount = min(abs(gap), max(0., self.cash[donor]))
        transfer_id = len(self.transfer_rows)
        if amount:
            self._cash(donor, -amount, date, "capital-transfer-out", transfer_id=transfer_id)
            self._cash(receiver, amount, date, "capital-transfer-in", transfer_id=transfer_id)
        self.transfer_rows.append(dict(transfer_id=transfer_id, trade_date=date, donor=donor,
            receiver=receiver, amount=amount, requested_amount=abs(gap), unfunded_gap=abs(gap)-amount,
            target_satellite_nav=float(target_satellite_nav), native_sequence=self.native_sequence,
            frozen_gap=gap, planning_satellite_nav=float(planning_satellite_nav),
            execution_satellite_nav=actual_nav, planning_sequence=int(planning_sequence), funding_plan_id=funding_plan_id))

    def internal_cross(self, date, symbol, seller, buyer, quantity, price):
        """同证券相反目标的内部成交：须真有现金，主账零交易/零费用。"""
        if isinstance(quantity, bool) or int(quantity) != quantity:
            raise ValueError("internal ownership quantity must be an integer")
        quantity = int(quantity)
        if (seller == buyer or seller not in self.cash or buyer not in self.cash
                or quantity < 0 or quantity > self.owned(seller, symbol) or not np.isfinite(price) or price <= 0):
            raise ValueError("invalid internally crossed ownership")
        quantity = min(quantity, int(max(0., self.cash[buyer]) / price))
        if not quantity:
            return 0
        value = quantity * price
        cross_id = "cross-" + str(len(self.order_rows))
        self._cash(buyer, -value, date, "internal-cross-buy", symbol, cross_id=cross_id)
        self._cash(seller, value, date, "internal-cross-sell", symbol, cross_id=cross_id)
        self.holdings[symbol][seller] -= quantity
        self.holdings[symbol][buyer] = self.owned(buyer, symbol) + quantity
        self.order_rows.extend(dict(native_sequence=self.native_sequence, trade_date=date, symbol=symbol,
            sleeve=owner, side=side, requested_shares=quantity, filled_shares=quantity, price=price,
            fee_cny=0., gross_value=value, internal_cross_id=cross_id)
            for owner, side in ((seller, "sell"), (buyer, "buy")))
        return quantity

    def assert_state(self, state):
        if abs(sum(self.cash.values()) - state["cash"]) > 1e-6:
            raise ValueError("sleeve/master cash conservation failed")
        for symbol in set(self.holdings) | set(state["positions"]):
            if sum(self.holdings.get(symbol, {}).values()) != state["positions"].get(symbol, {}).get("shares", 0):
                raise ValueError("sleeve/master integer shares failed: " + symbol)
        master_claims = sum(row["amount"] for row in state["receivables"] if pd.isna(row["paid_date"]))
        if abs(sum(self.outstanding(owner) for owner in self.cash) - master_claims) > 1e-6:
            raise ValueError("sleeve/master receivables failed")

    def _new_claims(self, state, record, weights, date):
        for claim in state["receivables"]:
            key = claim_key(claim)
            if key in self.claims:
                continue
            if claim["symbol"] != record["symbol"] or claim["ex_date"] != record["ex_date"]:
                raise ValueError("unexpected undeclared owner claim")
            rows = {}
            gross, tax, amounts = (split_cash(claim[field], weights) for field in ("gross_amount", "tax_amount", "amount"))
            for owner in amounts:
                row = dict(claim, sleeve=owner, recorded_on=date, amount=amounts[owner],
                    gross_amount=gross[owner], tax_amount=tax[owner], qualification_weight=weights[owner])
                self.claim_rows.append(row); rows[owner] = row
            self.claims[key] = rows

    def observe(self, event):
        kind, date = event["kind"], event["trade_date"]
        self.native_sequence = event["sequence"]
        # 原事件只存真实流量/事件原件；不把未来数据或整套逐事件状态复制进档案。
        self.native_rows.append({key: deepcopy(value) for key, value in event.items() if key != "state"})
        state = event.get("state")
        record = event.get("record", {})
        if kind == "initial":
            for owner, amount in split_cash(state["cash"], self.weights).items():
                self._cash(owner, amount, date, "initial-cash")
                self.last_nav[owner] = amount
        elif kind == "order":
            symbol = record["symbol"]
            request = self.pending_orders.pop(symbol, None)
            if request is None:
                raise ValueError("master order has no sleeve intent")
            if not any(request.values()) and (record["requested_shares"] or record["filled_shares"]):
                raise ValueError("zero-quantity audit intent cannot trade")
            weights = {owner: abs(value) for owner, value in request.items()}
            filled = apportion_integer(int(record["filled_shares"]), weights)
            for owner, quantity in filled.items():
                sign = 1 if record["side"] == "buy" else -1
                owners = self.holdings.setdefault(symbol, {})
                owners[owner] = owners.get(owner, 0) + sign * quantity
                if owners[owner] < 0:
                    raise ValueError("owner sold unowned physical shares")
                fraction = quantity / record["filled_shares"] if record["filled_shares"] else 0.
                self.order_rows.append(dict(native_sequence=self.native_sequence, trade_date=date, symbol=symbol,
                    sleeve=owner, side=record["side"], requested_shares=weights[owner], filled_shares=quantity,
                    price=record["price"], fee_cny=record["total_fee"] * fraction,
                    gross_value=record["gross_value"] * fraction, internal_cross_id=None))
            if record["filled_shares"]:
                for flow in event["cash_flows"]:
                    for owner, amount in split_cash(flow["amount"], filled).items():
                        self._cash(owner, amount, date, flow["event"], symbol)
        elif kind == "corporate_action" and record is not None:
            symbol = record["symbol"]
            before = dict(self.holdings.get(symbol, {}))
            if sum(before.values()) != record["shares_before"]:
                raise ValueError("corporate action prior ownership mismatch")
            if symbol in self.stock_symbols:
                qualified = self.qualifications.get((str(pd.Timestamp(record["record_date"])), symbol), {})
                if record["entitled_shares"] and not qualified:
                    raise ValueError("missing stock owner registration")
                issued = int(record["shares_after"] - record["shares_before"])
                additions = apportion_integer(issued, qualified) if issued else {}
                self.holdings[symbol] = {owner: before.get(owner, 0) + additions.get(owner, 0) for owner in self.cash}
            else:
                qualified = before
                self.holdings[symbol] = apportion_integer(int(record["shares_after"]), before) if record["shares_after"] else {}
            self._new_claims(state, record, qualified, date)
        elif kind == "lifecycle":
            symbol, new = record["symbol"], record["new_symbol"]
            old = self.holdings.pop(symbol, {})
            additions = apportion_integer(int(record["new_shares_issued"]), old)
            owners = self.holdings.setdefault(new, {})
            for owner, quantity in additions.items():
                owners[owner] = owners.get(owner, 0) + quantity
            self.stock_symbols.add(new)
        elif kind == "cash_flow":
            symbol = record["symbol"]
            if symbol not in self.stock_symbols:
                raise ValueError("nontrade cash flow needs an explicit owner event")
            self._cash("satellite", record["amount"], date, record["event"], symbol)
        elif kind == "share_credit":
            symbol = record["symbol"]
            qualified = self.qualifications.get((str(pd.Timestamp(record["record_date"])), symbol), {})
            additions = apportion_integer(int(record["credited_shares"]), qualified) if record["credited_shares"] else {}
            owners = self.holdings.setdefault(symbol, {})
            for owner, quantity in additions.items():
                owners[owner] = owners.get(owner, 0) + quantity
        elif kind == "payment":
            rows = self.claims[claim_key(record)]
            weights = {owner: row["qualification_weight"] for owner, row in rows.items()}
            for flow in event["cash_flows"]:
                for owner, amount in split_cash(flow["amount"], weights).items():
                    self._cash(owner, amount, date, flow["event"], flow["symbol"])
            for row in rows.values():
                row["paid_date"] = date
        self.holdings = {symbol: {owner: quantity for owner, quantity in owners.items() if quantity}
                         for symbol, owners in self.holdings.items() if any(owners.values())}
        if state is not None:
            self.assert_state(state)
        if kind == "session_close":
            navs = {}
            for owner in self.cash:
                held = 0.
                for symbol, owners in self.holdings.items():
                    quantity = owners.get(owner, 0)
                    if quantity:
                        price = state["positions"][symbol]["last_price"]
                        held += quantity * price
                        self.holding_rows.append(dict(trade_date=date, sleeve=owner, symbol=symbol,
                            shares=quantity, close=price, market_value=quantity * price))
                claims = self.outstanding(owner)
                nav = self.cash[owner] + held + claims
                navs[owner] = nav
                self.equity_rows.append(dict(trade_date=date, sleeve=owner, cash=self.cash[owner],
                    positions_value=held, receivables=claims, total_value=nav,
                    joint_value=record["total_value"], actual_nav_weight=nav/record["total_value"],
                    target_nav=self.monthly_targets.get(owner, np.nan)))
            if abs(sum(navs.values()) - record["total_value"]) > 1e-6:
                raise ValueError("sleeve/master closing NAV failed")
            self.last_nav = navs
            for symbol, owners in self.holdings.items():
                self.qualifications[(str(pd.Timestamp(date)), symbol)] = dict(owners)

    def frames(self):
        required = {
            "sleeve_cash": ["sequence", "native_sequence", "trade_date", "sleeve", "event", "symbol", "amount", "cash_after", "transfer_id", "cross_id"],
            "sleeve_orders": ["native_sequence", "trade_date", "symbol", "sleeve", "side", "requested_shares", "filled_shares", "price", "fee_cny", "gross_value", "internal_cross_id"],
            "sleeve_claims": ["symbol", "ex_date", "record_date", "pay_date", "paid_date", "source_ref", "claim_kind", "sleeve", "recorded_on", "entitled_shares", "qualification_weight", "gross_amount", "tax_amount", "amount"],
            "capital_transfers": ["transfer_id", "trade_date", "donor", "receiver", "amount", "requested_amount", "unfunded_gap", "target_satellite_nav", "native_sequence", "frozen_gap", "planning_satellite_nav", "execution_satellite_nav", "planning_sequence", "funding_plan_id"],
            "sleeve_equity": ["trade_date", "sleeve", "cash", "positions_value", "receivables", "total_value", "joint_value", "actual_nav_weight", "target_nav"],
            "sleeve_holdings": ["trade_date", "sleeve", "symbol", "shares", "close", "market_value"],
        }
        result = {}
        for name, rows in (
            ("sleeve_cash", self.cash_rows), ("sleeve_orders", self.order_rows),
            ("sleeve_claims", self.claim_rows), ("capital_transfers", self.transfer_rows),
            ("sleeve_equity", self.equity_rows), ("sleeve_holdings", self.holding_rows)):
            frame = pd.DataFrame(rows)
            result[name] = frame.reindex(columns=required[name]+[field for field in frame if field not in required[name]])
        return result
