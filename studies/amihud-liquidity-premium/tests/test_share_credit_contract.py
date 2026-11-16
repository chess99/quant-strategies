"""独立非稀释股份补偿契约：精确数量与源事实/模型假设分离。"""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest


spec = importlib.util.spec_from_file_location("amihud_share_credit_contract_tests", Path(__file__).resolve().parents[1] / "share_credit_contract.py")
CONTRACT = importlib.util.module_from_spec(spec); spec.loader.exec_module(CONTRACT)


def event():
    return dict(event_id="600785-2017-compensation", kind="non-dilutive-compensation-transfer", symbol="SH600785", record_date="2017-02-23",
        definitive_terms_publication_date="2017-10-31", credit_date="2017-11-08", share_available_date="2017-11-09",
        quantity_numerator=285613, quantity_denominator=207431280,
        eligibility_role=CONTRACT.ELIGIBILITY_ROLE, recognition_policy=CONTRACT.RECOGNITION_POLICY,
        settlement_basis=CONTRACT.SETTLEMENT_BASIS, quantity_rounding="floor", income_tax_reserve_rate="0.20",
        income_tax_reserve_basis=CONTRACT.TAX_BASIS, market_price_scale=1, share_unit_scale=1,
        recipient_transfer_fee_cny=0, source_ref="https://static.cninfo.com.cn/finalpage/2017-10-31/1204098635.PDF")


def test_default_none_does_not_create_any_event_or_account_mutation():
    assert CONTRACT.normalize_events(None, pd.bdate_range("2017-01-01", "2017-12-31")) == []


def test_late_final_terms_never_create_february_nav_receivable_or_price_adjustment():
    source = event(); copy = dict(source)
    result = CONTRACT.normalize_events([source], pd.bdate_range("2017-01-01", "2017-12-31"))[0]
    assert result["record_date"] == pd.Timestamp("2017-02-23")
    assert result["nav_recognition_date"] == pd.Timestamp("2017-11-08")
    assert result["nav_receivable_before_credit"] is False
    assert result["market_price_scale"] == result["share_unit_scale"] == 1
    assert source == copy


def test_canonical_datetime_and_decimal_rate_input_is_replayable_without_conflicting_aliases():
    calendar=pd.bdate_range("2017-01-01","2017-12-31")
    normalized=CONTRACT.normalize_events([event()],calendar)
    assert "income_tax_reserve_rate" not in normalized[0]
    replay=CONTRACT.normalize_events(pd.DataFrame(normalized),calendar)
    assert replay==normalized
    bad=dict(normalized[0],income_tax_reserve_rate="0")
    with pytest.raises(ValueError):CONTRACT.normalize_events([bad],calendar)
    bad=dict(normalized[0],nav_recognition_date=pd.Timestamp("2017-02-23"))
    with pytest.raises(ValueError):CONTRACT.normalize_events([bad],calendar)


def test_exact_integer_ratio_floor_and_ceil_and_explicit_market_value_reserve():
    floor = CONTRACT.calculate_credit(6400, 285613, 207431280, rounding="floor", mark_price="20", tax_reserve_rate="0.20")
    ceil = CONTRACT.calculate_credit(6400, 285613, 207431280, rounding="ceil", mark_price="20", tax_reserve_rate="0")
    assert floor["credited_shares"] == 8 and ceil["credited_shares"] == 9
    assert floor["proportional_whole_shares"] == 8
    assert floor["proportional_remainder_numerator"] == 168472960
    assert floor["tax_reserve_cny"] == 32.
    assert ceil["tax_reserve_cny"] == 0.
    assert floor["one_share_value_boundary_cny"] == 20.
    assert floor["rounding_and_tax_are_model_assumptions"] is True


def test_exact_proportion_without_fraction_has_no_rounding_sensitivity():
    a = CONTRACT.calculate_credit(207431280, 285613, 207431280, rounding="floor", mark_price=10, tax_reserve_rate=0)
    b = CONTRACT.calculate_credit(207431280, 285613, 207431280, rounding="ceil", mark_price=10, tax_reserve_rate=0)
    assert a["credited_shares"] == b["credited_shares"] == 285613
    assert a["one_share_value_boundary_cny"] == 0.


def test_zero_registration_is_no_entitlement_without_filling_unknown_price():
    result = CONTRACT.calculate_credit(0, 285613, 207431280, rounding="floor", mark_price=None, tax_reserve_rate="0.20")
    assert result["credited_shares"] == 0 and result["tax_reserve_cny"] == 0.
    assert result["valuation_price"] is None


@pytest.mark.parametrize("change", [dict(credit_date="2017-10-30"), dict(share_available_date="2017-11-07"),
    dict(definitive_terms_publication_date="2017-11-08"), dict(share_available_date="2017-11-08"),
    dict(quantity_rounding="round"), dict(income_tax_reserve_rate="0.10"), dict(market_price_scale=1.001),
    dict(share_unit_scale=1.001), dict(ex_date="2017-11-08"), dict(recipient_transfer_fee_cny=5)])
def test_contract_refuses_early_recognition_ordinary_split_and_unregistered_assumptions(change):
    source = event(); source.update(change)
    with pytest.raises(ValueError): CONTRACT.normalize_events([source], pd.bdate_range("2017-01-01", "2017-12-31"))


@pytest.mark.parametrize("shares,price", [(True, 20), (-1, 20), (6400, None), (6400, 0)])
def test_positive_entitlement_cannot_use_unknown_market_mark_or_invalid_shares(shares, price):
    with pytest.raises(ValueError): CONTRACT.calculate_credit(shares, 285613, 207431280, rounding="floor", mark_price=price, tax_reserve_rate=0)
