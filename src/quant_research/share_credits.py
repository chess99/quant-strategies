"""第三方存量股份补偿的窄契约，独立规范化与数量函数。

登记日只保存资格；主模型到账才认资产，不提前增加NAV应收或可用现金。
floor/ceil与0/20%市值预留是独立会计假设，不代表实际派股或法定税率。
既有市场价格、成交量与股份单位均不因这类存量转移而人工缩放。
"""

from decimal import Decimal, InvalidOperation, localcontext
from datetime import date, datetime
import re

import numpy as np
import pandas as pd


ELIGIBILITY_ROLE = "ordinary-market-holder-not-excluded-compensation-obligor"
RECOGNITION_POLICY = "credit-date-only-no-prior-nav-receivable"
SETTLEMENT_BASIS = "announced-schedule-not-proven-individual-settlement"
TAX_BASIS = "credited-shares-times-credit-date-predecision-market-mark"


def _integer(value, *, positive=False):
    if isinstance(value, str) and re.fullmatch(r"\d+", value):
        value = int(value)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < (1 if positive else 0):
        raise ValueError("share quantities and rational components require explicit integers")
    return int(value)


def _decimal(value):
    try:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError
        result = Decimal(str(value))
        if not result.is_finite():
            raise ValueError
        return result
    except (ValueError, TypeError, InvalidOperation):
        raise ValueError("explicit finite decimal required") from None


def _date(value):
    if (not isinstance(value, (str, pd.Timestamp, np.datetime64, date, datetime))
            or isinstance(value, str) and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)):
        raise ValueError("documented date must be an ISO calendar day")
    result = pd.Timestamp(value)
    if pd.isna(result) or result.tzinfo is not None or result != result.normalize():
        raise ValueError("unknown share-credit date")
    return result


def normalize_events(events, calendar):
    if events is None:
        return []
    rows = events.to_dict("records") if isinstance(events, pd.DataFrame) else list(events)
    sessions = set(pd.DatetimeIndex(calendar).normalize())
    output, seen = [], set()
    for source in rows:
        row = dict(source)
        required = {"event_id", "kind", "symbol", "record_date", "definitive_terms_publication_date", "credit_date",
            "share_available_date", "quantity_numerator", "quantity_denominator", "eligibility_role",
            "recognition_policy", "settlement_basis", "quantity_rounding",
            "income_tax_reserve_basis", "market_price_scale", "share_unit_scale", "recipient_transfer_fee_cny", "source_ref"}
        if (required.difference(row) or {"ex_date", "share_multiplier", "cash_per_share", "stock_bonus_rate"}.intersection(row)
                or row["kind"] != "non-dilutive-compensation-transfer"
                or not isinstance(row["event_id"], str) or not row["event_id"] or row["event_id"] in seen
                or not re.fullmatch(r"(?:SH|SZ)\d{6}", str(row["symbol"]))
                or row["eligibility_role"] != ELIGIBILITY_ROLE or row["recognition_policy"] != RECOGNITION_POLICY
                or row["settlement_basis"] != SETTLEMENT_BASIS or row["income_tax_reserve_basis"] != TAX_BASIS
                or row["quantity_rounding"] not in ("floor", "ceil")
                or not isinstance(row["source_ref"], str) or not row["source_ref"].startswith("https://")):
            raise ValueError("unsupported or incomplete non-dilutive share-credit contract")
        dates = {key: _date(row[key]) for key in ("record_date", "definitive_terms_publication_date", "credit_date", "share_available_date")}
        no_prior = row.get("nav_receivable_before_credit", False)
        if ("nav_recognition_date" in row and _date(row["nav_recognition_date"]) != dates["credit_date"]
                or not isinstance(no_prior, (bool, np.bool_)) or bool(no_prior)):
            raise ValueError("contradictory recognition aliases")
        if (dates["record_date"] >= dates["credit_date"]
                or dates["definitive_terms_publication_date"] >= dates["credit_date"]
                or dates["share_available_date"] <= dates["credit_date"]
                or any(dates[key] not in sessions for key in ("record_date", "credit_date", "share_available_date"))
                or _decimal(row["market_price_scale"]) != 1 or _decimal(row["share_unit_scale"]) != 1
                or _decimal(row["recipient_transfer_fee_cny"]) != 0):
            raise ValueError("invalid timing or artificial price/unit/cost transformation")
        numerator = _integer(row["quantity_numerator"], positive=True)
        denominator = _integer(row["quantity_denominator"], positive=True)
        values = [_decimal(row[key]) for key in ("income_tax_reserve_rate", "income_tax_reserve_rate_decimal") if key in row]
        if not values or any(value != values[0] for value in values):
            raise ValueError("missing or contradictory market-value reserve rate")
        reserve = values[0]
        if reserve not in (Decimal(0), Decimal("0.20")):
            raise ValueError("only the registered zero/twenty-percent market-value reserve scenarios are accepted")
        seen.add(row["event_id"])
        row.pop("income_tax_reserve_rate", None)
        output.append(dict(row, **dates, quantity_numerator=numerator, quantity_denominator=denominator,
            nav_recognition_date=dates["credit_date"], nav_receivable_before_credit=False,
            income_tax_reserve_rate_decimal=format(reserve, "f")))
    return sorted(output, key=lambda row: (row["credit_date"], row["event_id"]))


def calculate_credit(eligible_shares, numerator, denominator, *, rounding, mark_price, tax_reserve_rate):
    shares, numerator, denominator = (_integer(eligible_shares), _integer(numerator, positive=True),
                                      _integer(denominator, positive=True))
    rate = _decimal(tax_reserve_rate)
    if rounding not in ("floor", "ceil") or rate not in (Decimal(0), Decimal("0.20")):
        raise ValueError("unregistered accounting sensitivity")
    whole, remainder = divmod(shares * numerator, denominator)
    credited = whole + (1 if rounding == "ceil" and remainder else 0)
    price = None if shares == 0 else _decimal(mark_price)
    if price is not None and price <= 0:
        raise ValueError("positive entitlement needs an available positive valuation mark")
    with localcontext() as context:
        context.prec = 50
        exact = Decimal(shares * numerator) / Decimal(denominator)
        difference = Decimal(credited) - exact
        reserve = Decimal(0) if price is None else Decimal(credited) * price * rate
    return dict(eligible_shares=shares, proportional_whole_shares=whole,
        proportional_remainder_numerator=remainder, proportional_remainder_denominator=denominator,
        proportional_shares_decimal=format(exact, "f"), credited_shares=credited,
        rounding_difference_shares_decimal=format(difference, "f"),
        valuation_price=None if price is None else float(price), tax_reserve_rate_decimal=format(rate, "f"),
        tax_base_cny=0. if price is None else float(Decimal(credited) * price),
        tax_reserve_cny=float(reserve), tax_reserve_cny_decimal=format(reserve, "f"),
        one_share_value_boundary_cny=float(price) if remainder and price is not None else 0.,
        rounding_and_tax_are_model_assumptions=True)
