"""基准只采集输入：原价、份额单位及真实拆分日期边界。"""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest


PATH = Path(__file__).resolve().parents[1] / "studies/factor-research/build_benchmark_inputs.py"


def module():
    spec = importlib.util.spec_from_file_location("benchmark_input_test", PATH)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def prices():
    dates = pd.bdate_range("2022-08-24", periods=5)
    raw = pd.DataFrame(dict(symbol="SH510500", trade_date=dates, open=7., high=7.1,
        low=6.9, close=7., volume=1000., amount=7000., price_kind="raw-executable", volume_unit="fund-shares"))
    return raw, raw.copy(), dates


def test_full_calendar_keeps_missing_price_without_zero_fill():
    raw, second, dates = prices()
    frame, audit = module().accept_prices(raw.drop(index=1), second, dates, "SH510500")
    assert len(frame) == 5 and pd.isna(frame.open.iloc[1])
    assert audit["missing_sessions"] == 1 and audit["crosschecked_sessions"] == 4


@pytest.mark.parametrize("damage", ["adjusted", "volume_unit", "secondary_price", "volume_scale", "vwap"])
def test_rejects_wrong_price_or_volume_units(damage):
    raw, second, dates = prices()
    if damage == "adjusted": raw["price_kind"] = "qfq"
    elif damage == "volume_unit": raw["volume_unit"] = "lots"
    elif damage == "secondary_price": second.loc[0, "close"] = 8.
    elif damage == "volume_scale": second["volume"] *= 100.
    else: raw["amount"] *= 1000.
    with pytest.raises(ValueError): module().accept_prices(raw, second, dates, "SH510500")


def test_split_mapping_keeps_day_end_registration_and_next_quote_units():
    rows = module().split_reviews()
    assert rows[1]["record_date"] == "2022-08-26"
    assert rows[1]["ex_date"] == "2022-08-29"
    assert rows[1]["share_multiplier"] == 1.14539
    assert rows[1]["share_rounding_policy"] == "ceil"
    assert rows[0]["official_conversion_date"] == "2015-04-14"
    assert rows[0]["ex_date"] == "2015-04-15"
    assert rows[0]["share_rounding_policy"] == "floor"


def test_unknown_or_wrong_split_not_silently_accepted():
    m = module()
    candidates = [{"first_adjusted_trade_date": "2015-04-15", "share_multiplier": .28032483},
                  {"first_adjusted_trade_date": "2022-08-26", "share_multiplier": 1.14539}]
    m.check_split_candidates(candidates)
    candidates[1]["share_multiplier"] = 1.1454
    with pytest.raises(ValueError): m.check_split_candidates(candidates)
    candidates[1] = {"first_adjusted_trade_date": "2020-01-01", "share_multiplier": 2.}
    with pytest.raises(ValueError): m.check_split_candidates(candidates)


def test_third_source_resolves_one_field_and_unresolved_field_stays_unknown():
    raw, second, dates = prices()
    second.loc[0, "close"] = 7.05
    third = second.copy()
    frame, audit = module().accept_prices(raw, second, dates, "SH510500", third=third)
    assert frame.close.iloc[0] == 7.05 and len(audit["resolved_conflicts"]) == 1
    second.loc[1, "volume"] = 2000.
    frame, audit = module().accept_prices(raw, second, dates, "SH510500", third=third.iloc[:1], allow_unresolved=True)
    assert pd.isna(frame.volume.iloc[1]) and len(audit["unresolved_conflicts"]) == 1
