"""Replay the frozen entry screen and the one triggered tender's two cash legs."""
from decimal import Decimal as D, ROUND_DOWN
from pathlib import Path
import sys

import pandas as pd

from quant_research.result_export import write_local_result_manifest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path.insert(0, str(HERE.parents[2]))
from h1_market import _raw_prices

CASES = (
    ("科林电气", "SH603050", "2024-05-14", "2024-06-08", "2024-06-26", "27.17"),
    ("万里股份", "SH600847", "2024-07-03", "2024-08-02", "2024-09-04", "7.00"),
    ("恒通股份", "SH603223", "2024-07-31", "2024-09-07", "2024-09-19", "8.72"),
    ("ST新潮", "SH600777", "2024-08-24", None, None, "3.10"),
    ("浩欧博", "SH688656", "2024-10-31", "2024-12-20", "2025-01-22", "33.74"),
    ("交大昂立", "SH600530", "2024-12-27", "2025-01-13", "2025-02-13", "4.50"),
)
SLIP = D("0.0015")
BUDGET = D("10000")
TRANSFER = D("0.00001")
STAMP = D("0.0005")


def commission(value):
    return max(D("5"), value * D("0.0003"))


def entry_shares(symbol, price):
    star_board = symbol.startswith("SH688")
    increment = 1 if star_board else 100
    shares = int(BUDGET / price) // increment * increment
    while shares and price * shares + commission(price * shares) > BUDGET:
        shares -= increment
    return shares if shares >= (200 if star_board else 100) else 0


def opening_limit(offer):
    return (offer * D("0.95")).quantize(D("0.01"), rounding=ROUND_DOWN)


def decision(symbol, offer, opening, upper, paused):
    if paused:
        return "停牌", 0
    if opening is None or upper is None or paused is None:
        return "缺开盘或交易状态", 0
    if opening >= upper:
        return "开盘涨停", 0
    price = opening * (1 + SLIP)
    limit = opening_limit(offer)
    if price > limit:
        return "滑点后未达折让", 0
    shares = entry_shares(symbol, limit)
    return ("触发" if shares else "预算不足最低申报"), shares


def allocation(quantity):
    numerator = quantity * 54_502_594
    denominator = 62_200_351
    floor, remainder = divmod(numerator, denominator)
    return [floor, min(quantity, floor + bool(remainder))]


def run():
    root = REPO / "data/qlib/cn_data"
    sessions = pd.DatetimeIndex(pd.to_datetime((root / "calendars/day.txt").read_text().split()))
    reports = []
    for name, symbol, abstract, terms, last, offer in CASES:
        offer = D(offer)
        row = dict(name=name, symbol=symbol, abstract=abstract, terms_public=terms,
                   deadline=last, offer=offer, decision="正式报告前终止", quantity=0)
        reports.append(row)
        if last is None:
            continue
        day = sessions[sessions.get_loc(last) - 2]
        assert pd.Timestamp(terms) < day
        bars = _raw_prices(root, symbol, sessions, pd.Timestamp(last))
        state_path = REPO / f"data/quant-research/normalized/daily_market_state/symbol={symbol}/data.parquet"
        state = pd.read_parquet(state_path).set_index("trade_date")
        opening = bars.open.get(day)
        upper = state.high_limit.get(day)
        paused = state.paused.get(day)
        opening = None if pd.isna(opening) else D(str(opening))
        upper = None if pd.isna(upper) else D(str(upper))
        paused = None if pd.isna(paused) else bool(paused)
        status, quantity = decision(symbol, offer, opening, upper, paused)
        row.update(decision_day=str(day.date()), opening=opening, price_ceiling=offer * D("0.95"),
                   order_limit=opening_limit(offer),
                   open_upper_limit=upper, paused=paused, decision=status, quantity=quantity)
        if opening is not None:
            buy = opening * (1 + SLIP)
            row.update(model_buy_price=buy, raw_discount=1-opening/offer, effective_discount=1-buy/offer)
        if quantity:
            assert symbol == "SH603050", "new triggered case has no audited cash-leg inputs"
            row.update(cash_legs=kelin_cash_legs(root, sessions, symbol, state, offer, buy, quantity))
    return reports


def kelin_cash_legs(root, sessions, symbol, state, offer, buy, quantity):
    from_date = sessions[sessions.get_loc("2024-07-03") + 1]
    end = pd.Timestamp("2026-10-23")
    bars = _raw_prices(root, symbol, sessions, end)
    purchase = quantity * buy + commission(quantity * buy)
    buy_transfer = quantity * buy * TRANSFER
    for date in sessions[(sessions >= from_date) & (sessions <= end)]:
        opening = bars.open.get(date)
        lower = state.low_limit.get(date)
        paused = state.paused.get(date)
        if pd.notna(opening) and pd.notna(lower) and pd.notna(paused) and not paused and opening > lower:
            break
    else:
        return dict(status="余股退出待核", purchase=purchase)
    residual_sale_price = D(str(opening)) * (1 - SLIP)
    scenarios = []
    for accepted in allocation(quantity):
        residual = quantity - accepted
        gross_sale = residual * residual_sale_price
        tender_gross = accepted * offer
        proceeds = tender_gross + gross_sale - commission(gross_sale)
        model_tax_and_transfer = buy_transfer + (tender_gross + gross_sale) * (TRANSFER + STAMP)
        pnl_after_tax_and_transfer = proceeds - purchase - model_tax_and_transfer
        scenarios.append(dict(accepted=accepted, residual=residual, tender_gross=accepted * offer,
                              residual_sale_gross=gross_sale, cash_before_unverified_fees=proceeds,
                              pnl_before_unverified_fees=proceeds-purchase,
                              model_tax_and_transfer=model_tax_and_transfer,
                              pnl_after_model_fees_tender_commission_0=pnl_after_tax_and_transfer,
                              pnl_after_model_fees_tender_commission_5=pnl_after_tax_and_transfer-D("5")))
    return dict(status="按公开税费和要约佣金0/5元建模，非账户实结", purchase=purchase,
                clearing_as_of="2024-07-02", clearing_disclosed="2024-07-03",
                residual_exit=str(date.date()), residual_open=D(str(opening)),
                residual_sale_price=residual_sale_price, cases=scenarios)


def public(value):
    if isinstance(value, D):
        return str(value)
    if isinstance(value, dict):
        return {key: public(item) for key, item in value.items()}
    if isinstance(value, list):
        return [public(item) for item in value]
    return value


if __name__ == "__main__":
    write_local_result_manifest(HERE, public(dict(
        experiment="2024-shanghai-cash-tender-entry-pilot",
        inputs=[dict(dataset="Qlib daily bars and normalized trading state",
                     start="2024-06-24", end="2025-02-11")],
        cases=run(),
    )), source_paths=[Path(__file__), HERE.parents[2] / "h1_market.py"], repo_root=REPO)
