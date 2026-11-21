from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fund_opening_screen import (
    Distribution, Event, MarketBar, NetAssetValue, SHANGHAI, assess, cash_entitlement, latest_nav,
    parse_fee_tiers, position_size,
)

D = Decimal


def test_net_asset_value_needs_next_natural_day_and_notice_availability():
    event = Event(
        "501203", "基金", date(2022, 3, 25), date(2022, 3, 29), "", "", True,
    )
    navs = [
        NetAssetValue(date(2022, 3, 25), D("1.02"), D("1.02")),
        NetAssetValue(date(2022, 3, 24), D("1.01"), D("1.01"),
                      datetime(2022, 3, 28, 12, tzinfo=SHANGHAI)),
        NetAssetValue(date(2022, 3, 28), D("1.03"), D("1.03")),
    ]
    latest, available = latest_nav(
        navs, event, datetime(2022, 3, 28, 9, 30, tzinfo=SHANGHAI)
    )
    assert latest.nav_date == date(2022, 3, 25)
    assert available.date() == date(2022, 3, 26)
    assert available.hour == 23


def test_budget_commission_lot_and_lagged_capacity():
    assert position_size(D("1.001"), 20_000) == 9_900
    assert position_size(D("1.001"), 751) == 700
    assert position_size(D("1.001"), 99) == 0


def test_slippage_can_block_apparent_discount():
    event = Event(
        "501203", "基金", date(2022, 3, 25), date(2022, 3, 29), "", "", True,
    )
    sessions = [date(2022, 3, day) for day in (25, 28, 29)]
    market = {
        sessions[0]: MarketBar(D("1.000"), D("1.000"), D("1.020"), D("0.960"), D("100000")),
        sessions[1]: MarketBar(D("0.975"), D("1.000"), D("1.020"), D("0.960"), D("100000")),
    }
    navs = [
        NetAssetValue(sessions[0], D("1.00"), D("1.00")),
        NetAssetValue(sessions[1], D("0.98"), D("0.98")),
        NetAssetValue(sessions[2], D("0.99"), D("0.99")),
    ]
    result = assess(event, sessions, market, navs)
    assert result["status"] == "price_above_threshold"
    assert result["filled_shares"] == 0
    assert result["price_to_redemption_nav_gross_return"] > 0
    assert result["net_pnl_cny"] == 0


def test_thin_session_keeps_submitted_order_and_marks_pnl_unresolved():
    notice, entry, redemption = [date(2022, 3, day) for day in (25, 28, 29)]
    event = Event(
        "501203", "基金", notice, redemption, "", "", True,
        fee_tiers=parse_fee_tiers("7:0.02;*:0"),
    )
    market = {
        notice: MarketBar(D("1.000"), D("1.000"), D("1.020"), D("0.960"), D("20000")),
        entry: MarketBar(D("0.965"), D("0.965"), D("0.968"), D("0.960"), D("50")),
    }
    navs = [NetAssetValue(day, D("1.00"), D("1.00")) for day in (notice, entry, redemption)]
    result = assess(event, [notice, entry, redemption], market, navs)
    assert result["status"] == "insufficient_entry_day_volume"
    assert result["order_triggered"]
    assert result["modeled_quantity_if_allowed"] == 10_200
    assert result["filled_shares"] == 0 and result["net_pnl_cny"] is None
    assert result["invested_cny"] is None
    assert result["fee_rate"] == D("0.02")


def test_cash_entitlement_requires_same_day_redemption_terms():
    entry, redemption = [date(2022, 3, day) for day in (28, 29)]
    verified = Distribution(entry, D("0.02"), None, "https://example.org")
    unknown = Distribution(redemption, D("0.05"), None, "https://example.org")
    excluded = Distribution(redemption, D("0.05"), False, "https://example.org")
    assert cash_entitlement([verified], entry, redemption, 100, True) == D("2")
    assert cash_entitlement([verified, unknown], entry, redemption, 100, True) is None
    assert cash_entitlement([verified, excluded], entry, redemption, 100, True) == D("2")
