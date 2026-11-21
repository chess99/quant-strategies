"""Evaluate the fixed LOF opening pilot from archived public event, market, and NAV data."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "src"))

from quant_research.data.store import sha256_file
from quant_research.paths import data_path
from quant_research.result_export import (
    input_summary, prepare_result_directory, write_local_result_manifest,
)

SHANGHAI = ZoneInfo("Asia/Shanghai")
BUDGET = Decimal("10000")
MIN_COMMISSION = Decimal("5")
BUY_COMMISSION_RATE = Decimal("0.0003")
SLIPPAGE_FACTOR = Decimal("1.001")
NAV_THRESHOLD = Decimal("0.975")
STRESS_FEE = Decimal("0.015")
LOT = 100
ZERO = Decimal("0")
NEXT_DAY = timedelta(days=1)
SSE_LOF_RULE = "https://www.sse.com.cn/lawandrules/sselawsrules2025/fund/trading/c/c_20250519_10779392.shtml"
SSE_LOF_GUIDE = "https://www.westleadfund.com/upload/fck/userfiles/file/1673512794973-20%20%20%E4%B8%8A%E6%B5%B7%E8%AF%81%E5%88%B8%E4%BA%A4%E6%98%93%E6%89%80%E4%B8%8A%E5%B8%82%E5%BC%80%E6%94%BE%E5%BC%8F%E5%9F%BA%E9%87%91%E4%B8%9A%E5%8A%A1%E6%8C%87%E5%BC%95.pdf"
SZSE_FUND_RULE = "https://docs.static.szse.cn/www/disclosure/notice/general/W020201204583453961510.pdf"
UNRESOLVED_ORDERS = {
    "missing_event_dates", "missing_market_archive", "missing_nav_archive",
    "missing_point_in_time_nav", "invalid_open", "insufficient_entry_day_volume",
    "missing_lagged_volume",
}


@dataclass(frozen=True)
class Event:
    code: str
    name: str
    notice_date: date | None
    redemption_date: date | None
    contract_start: str
    closed_end: str
    fee_verified: bool
    notice_published_at: datetime | None = None
    fee_source: str = ""
    fee_tiers: tuple = ()


@dataclass(frozen=True)
class MarketBar:
    open: Decimal | None
    close: Decimal | None
    high: Decimal | None
    low: Decimal | None
    volume_lots: Decimal | None
    paused: bool = False

    @property
    def volume_shares(self):
        return None if self.volume_lots is None else self.volume_lots * LOT


@dataclass(frozen=True)
class NetAssetValue:
    nav_date: date
    nav: Decimal
    accumulated_nav: Decimal
    published_at: datetime | None = None
    published_date: date | None = None
    notice_only: bool = False


@dataclass(frozen=True)
class Distribution:
    record_date: date
    cash_per_share: Decimal
    entitled_if_redeemed_on_record_date: bool | None
    source_url: str


def end_of_day(day):
    return datetime.combine(day, time.max, tzinfo=SHANGHAI)


def latest_nav(navs, event, next_open):
    candidates = []
    notice_date = event.notice_published_at or end_of_day(event.notice_date)
    for nav in navs:
        available = nav.published_at
        if available is None:
            available = end_of_day(nav.nav_date + NEXT_DAY)
            if nav.published_date is not None:
                available = max(available, end_of_day(nav.published_date))
        if nav.notice_only:
            available = max(available, notice_date)
        if nav.nav_date < next_open.date() and available < next_open:
            candidates.append((nav, available))
    return max(candidates, key=lambda item: item[0].nav_date, default=(None, None))


def buy_commission(trade_amount):
    return max(MIN_COMMISSION, trade_amount * BUY_COMMISSION_RATE)


def position_size(price, lagged_capacity_shares):
    max_notional = min(BUDGET - MIN_COMMISSION, BUDGET / (1 + BUY_COMMISSION_RATE))
    lots = min(int(max_notional / (price * LOT)), int(lagged_capacity_shares / LOT))
    return lots * LOT


def fee_rate(holding_days, tiers):
    return next((rate for end, rate in tiers if holding_days < end), None)


def relative_change(final, initial):
    if final is None or initial is None or initial <= ZERO:
        return None
    return final / initial - 1


def price_limit_flags(previous, current):
    flags = dict(
        prior_close=previous.close if previous else None, limit_up=None, limit_down=None,
        open_limit=None, close_limit=None, day_touch_upper=None, day_touch_lower=None,
        all_day_at_limit=None,
    )
    if previous is None or previous.close is None or previous.close <= ZERO or current is None:
        return flags
    tick = Decimal("0.001")
    upper = (previous.close * Decimal("1.10")).quantize(tick, rounding=ROUND_HALF_UP)
    lower = (previous.close * Decimal("0.90")).quantize(tick, rounding=ROUND_HALF_UP)
    for name, value in (("open", current.open), ("close", current.close)):
        flags[f"{name}_limit"] = (
            "upper" if value == upper else "lower" if value == lower
            else "neither" if value is not None else None
        )
    flags.update(
        limit_up=upper, limit_down=lower, day_touch_upper=current.high == upper,
        day_touch_lower=current.low == lower,
        all_day_at_limit=current.high == current.low and current.high in (upper, lower),
    )
    return flags


def cash_entitlement(distributions, entry, redemption, shares, has_distribution_signature):
    if shares == 0:
        return ZERO
    relevant = [item for item in distributions if entry <= item.record_date <= redemption]
    if not relevant and has_distribution_signature:
        return None
    if any(item.record_date == redemption and item.entitled_if_redeemed_on_record_date is None
           for item in relevant):
        return None
    return shares * sum(
        item.cash_per_share for item in relevant
        if item.record_date < redemption or item.entitled_if_redeemed_on_record_date
    )


def assess(event, sessions, market, navs, distributions=()):
    identity = dict(
        code=event.code, fund_name=event.name, contract_start=event.contract_start,
        closed_end=event.closed_end, notice_date=event.notice_date,
        redemption_date=event.redemption_date, fee_source=event.fee_source,
    )
    if event.notice_date is None or event.redemption_date is None:
        return dict(**identity, status="missing_event_dates", filled_shares=0,
                    rejection_reasons="missing_event_dates", cash_receipt_status="not_evaluated")
    entry_index = bisect_right(sessions, event.notice_date)
    if entry_index == 0 or entry_index == len(sessions):
        raise ValueError(f"Trading calendar does not cover {event.code}.")
    entry = sessions[entry_index]
    previous = sessions[entry_index - 1]
    if event.redemption_date not in sessions:
        raise ValueError(f"First on-exchange redemption is not a trading date for {event.code}.")
    prior = market.get(previous)
    opening = market.get(entry)
    redemption_index = sessions.index(event.redemption_date)
    redemption_prior = market.get(sessions[redemption_index - 1])
    redemption = market.get(event.redemption_date)

    opening_time = datetime.combine(entry, time(9, 30), tzinfo=SHANGHAI)
    notice_at = event.notice_published_at or end_of_day(event.notice_date)
    known, known_at = latest_nav(navs, event, opening_time)
    known_nav = known.nav if known is not None else None
    nav_by_date = {item.nav_date: item.nav for item in navs}
    entry_nav = nav_by_date.get(entry)
    redemption_nav = nav_by_date.get(event.redemption_date)
    nav_gaps = {
        item.accumulated_nav - item.nav
        for item in navs if previous <= item.nav_date <= event.redemption_date
    }
    has_distribution_signature = len(nav_gaps) > 1
    opening_price = opening.open if opening else None
    modeled_price = opening_price * SLIPPAGE_FACTOR if opening_price else None
    volume_shares = opening.volume_shares if opening else None
    lagged_shares = prior.volume_shares if prior else None
    capacity = lagged_shares / 100 if lagged_shares is not None else None
    threshold = known_nav * NAV_THRESHOLD if known_nav is not None else None
    days = (event.redemption_date - entry).days
    verified_fee = fee_rate(days, event.fee_tiers) if event.fee_verified and days > 0 else None
    fee = verified_fee if verified_fee is not None else STRESS_FEE

    eligible_quotes = opening_price is not None and opening_price > ZERO and not opening.paused
    quantity = position_size(threshold, capacity) if threshold and capacity else 0
    preopen_checks = {
        "no_eligible_session_before_redemption": entry >= event.redemption_date,
        "notice_not_yet_available": notice_at >= opening_time,
        "missing_market_archive": prior is None,
        "missing_nav_archive": not navs,
        "missing_point_in_time_nav": known_nav is None,
        "missing_lagged_volume": lagged_shares is None,
        "no_lagged_capacity": lagged_shares is not None and not quantity,
    }
    opening_checks = {
        "missing_market_archive": opening is None,
        "paused_open": opening is not None and opening.paused,
        "invalid_open": not eligible_quotes,
        "price_above_threshold": (
            modeled_price is not None and threshold is not None and modeled_price > threshold
        ),
    }
    rejections = [reason for reason, rejected in preopen_checks.items() if rejected]
    eligible_to_submit_order = not rejections
    if eligible_to_submit_order:
        rejections.extend(reason for reason, rejected in opening_checks.items() if rejected)
    order_triggered = not rejections
    if order_triggered and (volume_shares is None or volume_shares < quantity):
        rejections.append("insufficient_entry_day_volume")
    status = rejections[0] if rejections else "modeled_fill"
    filled = quantity if status == "modeled_fill" else 0
    notional = filled * modeled_price if filled else ZERO
    commission = buy_commission(notional) if filled else ZERO
    invested = notional + commission

    gross_redeem = ZERO if not filled else None if redemption_nav is None else filled * redemption_nav
    redemption_fee = gross_redeem * fee if gross_redeem is not None else None
    redeem_net = gross_redeem - redemption_fee if gross_redeem is not None else None
    cash_distribution = cash_entitlement(
        distributions, entry, event.redemption_date, filled, has_distribution_signature
    )
    unresolved_order = status in UNRESOLVED_ORDERS
    pnl = (
        redeem_net + cash_distribution - invested
        if not unresolved_order and redeem_net is not None and cash_distribution is not None
        else None
    )
    return dict(
        **identity,
        notice_at=notice_at,
        candidate_entry_date=entry,
        candidate_entry_at=opening_time, holding_calendar_days=days,
        known_nav_date=known.nav_date if known else None, known_nav_available_at=known_at,
        known_unit_nav=known_nav, high_buy_threshold=threshold,
        prior_session=previous, raw_open=opening_price, modeled_buy_price=modeled_price,
        entry_close=opening.close if opening else None, previous_volume_shares=lagged_shares,
        prior_volume_capacity_shares=capacity, entry_volume_shares=volume_shares,
        **price_limit_flags(prior, opening),
        **{f"redemption_{key}": value
           for key, value in price_limit_flags(redemption_prior, redemption).items()},
        redemption_market_open=redemption.open if redemption else None,
        redemption_market_close=redemption.close if redemption else None,
        entry_nav=entry_nav, redemption_nav=redemption_nav,
        underlying_nav_return=relative_change(redemption_nav, entry_nav),
        known_nav_to_redemption_change=relative_change(redemption_nav, known_nav),
        price_to_redemption_nav_gross_return=relative_change(redemption_nav, opening_price),
        fee_rate=fee,
        fee_basis="verified_schedule" if verified_fee is not None else "stress_1_5_percent",
        modeled_quantity_if_allowed=quantity, filled_shares=filled,
        status=status, eligible_to_submit_order=eligible_to_submit_order,
        order_triggered=order_triggered,
        rejection_reasons="|".join(rejections),
        gross_buy_cny=None if unresolved_order else notional,
        buy_commission_cny=None if unresolved_order else commission,
        invested_cny=None if unresolved_order else invested,
        distribution_evidence=(
            "dated_cash_entitlements_archived" if distributions
            else "difference_needs_rights_review" if has_distribution_signature
            else "no_change_in_unit_accumulated_nav_difference_observed" if nav_gaps
            else "missing_nav_archive"
        ),
        modeled_distribution_cny=None if unresolved_order else cash_distribution,
        redemption_gross_cny=None if unresolved_order else gross_redeem,
        redemption_fee_cny=None if unresolved_order else redemption_fee,
        modeled_redemption_cash_cny=None if unresolved_order else redeem_net,
        net_pnl_cny=pnl, holding_net_return=pnl / invested if pnl is not None and filled else None,
        cash_receipt_status=(
            "unverified" if filled else "not_evaluated" if unresolved_order
            else "not_applicable"
        ),
    )


def parse_number(source):
    return Decimal(source) if source else None


def parse_time(source):
    if not source:
        return None
    stamp = datetime.fromisoformat(source)
    if stamp.tzinfo is None:
        return stamp.replace(tzinfo=SHANGHAI)
    return stamp.astimezone(SHANGHAI)


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_date(value):
    return date.fromisoformat(value) if value else None


def parse_fee_tiers(value):
    tiers = []
    for tier in filter(None, value.split(";")):
        end, rate = tier.split(":")
        tiers.append((float("inf") if end == "*" else int(end), Decimal(rate)))
    if list(sorted(set(end for end, _ in tiers))) != [end for end, _ in tiers]:
        raise ValueError("Fee tiers must use strictly increasing exclusive holding-day bounds.")
    return tuple(tiers)


def load_inputs(directory, evidence_path):
    evidence = {row["code"]: row for row in csv_rows(evidence_path)}
    events = [
        Event(
            row["code"], row["fund_name"], parse_date(row["notice_date"]),
            parse_date(row["first_redemption"]), row["contract_start"], row["closed_end"],
            evidence.get(row["code"], {}).get("historical_fee_verified") == "true",
            parse_time(row.get("notice_published_at")),
            evidence.get(row["code"], {}).get("source_url", ""),
            parse_fee_tiers(evidence.get(row["code"], {}).get("tiers", "")),
        )
        for row in csv_rows(directory / "events.csv")
    ]
    market = defaultdict(dict)
    for row in csv_rows(directory / "market.csv"):
        session = date.fromisoformat(row["trade_date"])
        if session in market[row["code"]]:
            raise ValueError(f"Duplicate market date: {row['code']} {session}.")
        market[row["code"]][session] = MarketBar(
            *(parse_number(row[field]) for field in ("open", "close", "high", "low", "volume_lots")),
            paused=row.get("paused") == "true",
        )
    navs = defaultdict(dict)
    for row in csv_rows(directory / "nav.csv"):
        value_date = date.fromisoformat(row["nav_date"])
        if value_date in navs[row["code"]]:
            raise ValueError(f"Duplicate NAV date: {row['code']} {value_date}.")
        navs[row["code"]][value_date] = NetAssetValue(
            value_date, Decimal(row["unit_nav"]), Decimal(row["accumulated_nav"]),
            parse_time(row.get("published_at")),
            date.fromisoformat(row["published_date"]) if row.get("published_date") else None,
            notice_only=row.get("notice_only") == "true",
        )
    distributions = defaultdict(list)
    distribution_path = directory / "distributions.csv"
    if distribution_path.exists():
        entitlement = {"true": True, "false": False, "": None}
        for row in csv_rows(distribution_path):
            if not row["source_url"]:
                raise ValueError("An archived distribution requires an evidence URL.")
            distributions[row["code"]].append(Distribution(
                date.fromisoformat(row["record_date"]), Decimal(row["cash_per_share"]),
                entitlement[row["entitled_if_redeemed_on_record_date"]], row["source_url"],
            ))
    return events, market, navs, distributions


def summarize(results):
    included = [row for row in results if row["filled_shares"]]
    unresolved = [row for row in results if row["status"] in UNRESOLVED_ORDERS]
    out = dict(
        candidate_count=len(results), modeled_fill_count=len(included),
        rejected_count=len(results) - len(included) - len(unresolved),
        unresolved_candidate_count=len(unresolved),
        by_status=dict(Counter(row["status"] for row in results)),
        invested_cny=sum(row["invested_cny"] for row in included),
        estimated_net_pnl_cny=(
            sum(row["net_pnl_cny"] for row in included)
            if all(row["net_pnl_cny"] is not None for row in included) else None
        ),
        fee_basis={},
    )
    for basis in ("verified_schedule", "stress_1_5_percent"):
        legs = [row for row in included if row["fee_basis"] == basis]
        out["fee_basis"][basis] = dict(
            filled=len(legs), invested_cny=sum(row["invested_cny"] for row in legs),
            pnl_cny=sum(row["net_pnl_cny"] for row in legs)
            if all(row["net_pnl_cny"] is not None for row in legs) else None,
        )
    return out


def dataset_scope(rows, field):
    values = [row[field] for row in rows if row[field]]
    return dict(start=min(values, default=None), end=max(values, default=None), row_count=len(rows),
                symbol_count=len({row["code"] for row in rows}))


def run(directory, output, calendar, evidence_path, experiment, expected_funds):
    sessions = [date.fromisoformat(day) for day in calendar.read_text().splitlines()]
    events, market, navs, distributions = load_inputs(directory, evidence_path)
    codes = {event.code for event in events}
    if len(events) != expected_funds or len(codes) != expected_funds:
        raise ValueError("Event list does not match the registered cohort size.")
    if (set(market) | set(navs) | set(distributions)) - codes:
        raise ValueError("Input data contain securities outside the cohort.")
    if sessions != sorted(set(sessions)):
        raise ValueError("Expected ordered, unique trading sessions.")
    results = [
        assess(event, sessions, market[event.code], list(navs[event.code].values()),
               distributions[event.code])
        for event in events
    ]
    output = prepare_result_directory(output, experiment=experiment, repo_root=ROOT)
    raw = output / "raw"
    raw.mkdir(exist_ok=True)
    with (raw / "per-fund.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = list(dict.fromkeys(key for row in results for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    period_start = min((row["candidate_entry_date"] for row in results
                        if row.get("candidate_entry_date")), default=None)
    period_end = max((row["redemption_date"] for row in results if row["redemption_date"]),
                     default=None)
    inputs = [
        input_summary(dataset, dict(
            provider=provider, version=sha256_file(directory / file),
            **dataset_scope(csv_rows(directory / file), key),
        ))
        for dataset, file, provider, key in (
            ("LOF opening notices", "events.csv", "Fund-manager public announcements", "notice_date"),
            ("LOF unadjusted daily bars", "market.csv", "Eastmoney public daily quote archive", "trade_date"),
            ("LOF unit and accumulated NAVs", "nav.csv", "Eastmoney fund public NAV history", "nav_date"),
        )
    ]
    if period_start is not None and period_end is not None:
        inputs.append(input_summary("Qlib China exchange sessions", dict(
            provider="Qlib China data", version=sha256_file(calendar),
            start=str(period_start), end=str(period_end),
            session_count=sum(period_start <= day <= period_end for day in sessions),
        )))
    inputs.append(input_summary("LOF fee evidence", dict(
        provider="Fund-manager contemporaneous public filings and later corroboration",
        version=sha256_file(evidence_path), row_count=len(csv_rows(evidence_path)),
    )))
    distribution_path = directory / "distributions.csv"
    if distribution_path.exists():
        inputs.append(input_summary("LOF cash distributions", dict(
            provider="Fund-manager public distributions",
            version=sha256_file(distribution_path),
            **dataset_scope(csv_rows(distribution_path), "record_date"),
        )))
    summary = summarize(results)
    manifest = write_local_result_manifest(
        output,
        {
            "experiment": experiment,
            "platform": "Listed Chinese LOF local historical reconstruction",
            "baseline": "unconditional raw candidate entry open to redemption day unit NAV, gross",
            "costs": "10 bp buy slippage, 0.03% or CNY 5 minimum commission, historical redemption fee or stress 1.5%",
            "calendar_period": {"start": period_start, "end": period_end},
            "cluster_count": 1,
            "cash_receipt_dates_verified": False,
            "parameters": {
                "budget_cny_per_fund": float(BUDGET), "max_buy_nav_ratio": float(NAV_THRESHOLD),
                "lagged_volume_fraction": 0.01, "minimum_commission_cny": float(MIN_COMMISSION),
                "buy_commission_rate": float(BUY_COMMISSION_RATE), "buy_slippage_basis_points": 10,
                "shares_per_lot": LOT, "fallback_redemption_fee": float(STRESS_FEE),
            },
            "results": json.loads(json.dumps(summary, default=float)),
            "inputs": inputs,
            "references": {
                "specification": "studies/personal-active-quant/discovery/fund-opening/pilot/protocol.md",
                "SSE_LOF_rules": SSE_LOF_RULE,
                "SSE_LOF_rules_full_text_copy": SSE_LOF_GUIDE,
                "SZSE_fund_rules": SZSE_FUND_RULE,
            },
            "artifacts": {"per_fund": "raw/per-fund.csv"},
        },
        source_paths=[__file__], repo_root=ROOT,
    )
    print(json.dumps(json.loads(manifest.read_text())["results"], ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE.parent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fee-evidence", type=Path)
    parser.add_argument("--expected-funds", type=int, default=5)
    parser.add_argument("--experiment", default="fund-opening-innovation-lofs-pilot")
    parser.add_argument("--calendar", type=Path, default=data_path("qlib/cn_data/calendars/day.txt"))
    args = parser.parse_args()
    fee_evidence = args.fee_evidence
    if fee_evidence is None:
        fee_evidence = HERE / "fee-evidence.csv" if args.input.resolve() == HERE.parent else (
            args.input / "fee-evidence.csv"
        )
    run(args.input, args.output, args.calendar, fee_evidence, args.experiment, args.expected_funds)


if __name__ == "__main__":
    main()
