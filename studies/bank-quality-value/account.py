"""原始价账户：股息应收、FIFO股息税及滞后成交容量。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from quant_research.backtest import DailyBacktester


@lru_cache(maxsize=4096)
def _holding_period_limits(acquired):
    return acquired+pd.DateOffset(years=1),acquired+pd.DateOffset(months=1)


def dividend_tax_rate(acquired, sold):
    acquired, sold = pd.Timestamp(acquired), pd.Timestamp(sold)
    year,month=_holding_period_limits(acquired)
    if sold > year:
        return 0.0
    return .2 if sold <= month else .1


@dataclass
class Lot:
    acquired: pd.Timestamp
    shares: int
    dividends_per_share: float = 0.0


class BankAccount(DailyBacktester):
    def __init__(self, bars, market_state, *, calendar, payment_lag=10, tax_mode="fifo", **kwargs):
        if tax_mode not in {"fifo", "none", "flat20"}:
            raise ValueError("unknown dividend tax mode")
        actions = kwargs.pop("corporate_actions", None)
        if actions is None or actions.empty:
            actions = pd.DataFrame(columns=["symbol", "action_date", "action_type"])
        actions = actions.copy()
        actions["action_date"] = pd.to_datetime(actions.action_date).dt.normalize()
        cash = actions[actions.action_type.eq("cash_dividend")].copy()
        noncash = actions[~actions.action_type.eq("cash_dividend")].copy()
        super().__init__(bars, market_state, corporate_actions=noncash, **kwargs)
        self.calendar = pd.DatetimeIndex(calendar)
        self.payment_lag = payment_lag
        self.tax_mode = tax_mode
        self.lots = {}
        self.receivables = []
        self.dividend_tax_paid = 0.0
        self.gross_dividends = 0.0
        self._cash_actions = {day: group for day, group in cash.groupby("action_date")}
        self._bars_lookup = {key: row.to_dict() for key, row in self.bars.iterrows()}
        self._states_lookup = {key: row.to_dict() for key, row in self.market_state.iterrows()}

    def _bar(self, trade_date, symbol):
        return self._bars_lookup.get((pd.Timestamp(trade_date).normalize(), symbol))

    def _state(self, trade_date, symbol):
        return self._states_lookup.get((pd.Timestamp(trade_date).normalize(), symbol))

    def _maximum_fill(self, trade_date, symbol, bar, requested_shares):
        if not np.isfinite(bar.get("volume",np.nan)) or bar["volume"]<=0:
            return 0
        return super()._maximum_fill(trade_date,symbol,bar,requested_shares)

    def _apply_corporate_actions(self, trade_date):
        # 股权在除息开盘前确定；买入当日不取得已除息权利。
        for action in self._cash_actions.get(trade_date, pd.DataFrame()).to_dict("records"):
            symbol = action["symbol"]
            position = self.positions.get(symbol)
            if position is None:
                continue
            dps = float(action["cash_per_share"])
            stock_dps = action.get("taxable_stock_dividend_per_old_share",0.0)
            stock_dps = 0.0 if pd.isna(stock_dps) else float(stock_dps)
            gross = position.shares * dps
            self.gross_dividends += gross
            if self.tax_mode == "fifo":
                for lot in self.lots.get(symbol, []):
                    lot.dividends_per_share += dps+stock_dps
            tax = position.shares*(dps+stock_dps)*.2 if self.tax_mode == "flat20" else 0.0
            self.dividend_tax_paid += tax
            pay = action.get("payment_date")
            if pd.isna(pay):
                i = self.calendar.searchsorted(trade_date) + self.payment_lag
                pay = self.calendar[i] if i < len(self.calendar) else pd.Timestamp.max.normalize()
            else:
                pay = max(trade_date, pd.Timestamp(pay))
            self.receivables.append({"payment_date": pay, "symbol": symbol, "amount": gross-tax})
            self.corporate_action_records.append({
                "trade_date": trade_date, "symbol": symbol, "action_type": "cash_dividend",
                "shares_before": position.shares, "shares_after": position.shares,
                "cash_change": 0.0, "receivable": gross-tax, "payment_date": pay,
                "status": "entitled"})
        before = {symbol: position.shares for symbol, position in self.positions.items()}
        super()._apply_corporate_actions(trade_date)
        for symbol, shares in before.items():
            after = self.positions.get(symbol)
            if after is None:
                if self.lots.get(symbol):
                    raise ValueError("unmodelled security termination: " + symbol)
                continue
            if after.shares != shares:
                ratio = after.shares / shares
                lots = self.lots.get(symbol, [])
                assigned = 0
                for number, lot in enumerate(lots):
                    new = after.shares-assigned if number == len(lots)-1 else int(lot.shares*ratio)
                    old = lot.shares
                    lot.shares = new
                    lot.dividends_per_share *= old / new
                    assigned += new
        for due in self.receivables:
            if due["payment_date"] <= trade_date and due["amount"]:
                self._record_cash(trade_date, "dividend_payment", due["symbol"], due["amount"])
                due["amount"] = 0.0

    def _execute(self, trade_date, symbol, side, requested_shares, execution):
        # 父类先处理当日公司行动，再成交。只根据实际成交更新FIFO批次。
        result = super()._execute(trade_date, symbol, side, requested_shares, execution)
        if result <= 0:
            return result
        date = pd.Timestamp(trade_date).normalize()
        if side == "buy":
            self.lots.setdefault(symbol, []).append(Lot(date, result))
        else:
            remaining, tax = result, 0.0
            lots = self.lots.get(symbol, [])
            while remaining:
                if not lots:
                    raise ValueError("FIFO position mismatch")
                lot = lots[0]
                used = min(remaining, lot.shares)
                if self.tax_mode == "fifo":
                    tax += used * lot.dividends_per_share * dividend_tax_rate(lot.acquired, date)
                lot.shares -= used
                remaining -= used
                if not lot.shares:
                    lots.pop(0)
            if tax:
                self._record_cash(date, "dividend_tax", symbol, -tax)
                self.dividend_tax_paid += tax
        return result

    def tax_liability(self, date):
        if self.tax_mode != "fifo":
            return 0.0
        return sum(lot.shares * lot.dividends_per_share * dividend_tax_rate(lot.acquired, date)
                   for lots in self.lots.values() for lot in lots)

    def receivable_value(self):
        return sum(item["amount"] for item in self.receivables)

    def total_value(self, trade_date, field="open"):
        return (super().total_value(trade_date, field) + self.receivable_value()
                - self.tax_liability(trade_date))

    def mark_close(self, trade_date):
        record = super().mark_close(trade_date)
        record["dividend_receivable"] = self.receivable_value()
        record["dividend_tax_liability"] = self.tax_liability(pd.Timestamp(trade_date))
        record["total_value"] += record["dividend_receivable"]-record["dividend_tax_liability"]
        previous = self.equity_records[-2]["total_value"] if len(self.equity_records)>1 else self.config.initial_cash
        record["daily_return"] = record["total_value"] / previous-1
        record["cash_ratio"] = self.cash / record["total_value"]
        return record
