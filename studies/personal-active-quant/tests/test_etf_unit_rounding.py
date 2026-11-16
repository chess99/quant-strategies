"""仅显式ETF政策可按来源舍入；独立账本核对不信申报credit。"""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


HERE = Path(__file__).resolve().parents[1]
SYMBOL = "SH510500"


def load(name):
    spec = importlib.util.spec_from_file_location("etf_rounding_" + name, HERE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(policy="floor", ratio=1.14539, missing_open=False):
    dates = pd.bdate_range("2020-01-02", periods=26)
    bars = pd.DataFrame(dict(symbol=SYMBOL, trade_date=dates, open=10., close=10., volume=1_000_000.,
                             buy_blocked=False, sell_blocked=False))
    bars.loc[bars.trade_date.ge(dates[22]), ["open", "close"]] = 10. / ratio
    if missing_open:
        bars = bars[bars.trade_date.ne(dates[22])]
    action = dict(symbol=SYMBOL, ex_date=dates[22], record_date=dates[21], pay_date=pd.NaT,
        share_multiplier=ratio, cash_per_share=0., source_ref="official/synthetic-split")
    if policy is not None:
        action.update(unit_rounding_policy=policy, unit_rounding_source_ref=action["source_ref"])
    actions = pd.DataFrame([action])
    plan = [dict(execution_date=dates[20], observation_date=dates[19], weights={SYMBOL: .9})]
    return dates, bars, actions, plan


def execute(policy="floor", ratio=1.14539, missing_open=False, account=None):
    dates, bars, actions, plan = fixture(policy, ratio, missing_open)
    result = (account or load("account")).run_account(bars, dates, plan, actions,
        initial_cash=10000., commission=0., min_commission=0., slippage=0., max_adv=1.)
    return result, dates, bars, actions


def write(result, folder):
    folder.mkdir()
    for name, frame in result.items():
        if isinstance(frame, pd.DataFrame): frame.to_csv(folder / (name + ".csv"), index=False)


PARAMS = dict(initial_cash=10000., commission=0., min_commission=0., slippage=0.,
              asset_type="etf", cash_dividend_tax=0., stock_bonus_tax=0.)


def test_old_strict_default_still_rejects_fraction_and_accepts_integer():
    with pytest.raises(ValueError, match="fractional"):
        execute(None)
    result, _, _, _ = execute(None, 2.)
    assert result["actions"].shares_after.tolist() == [1800]
    assert "unit_rounding_policy" not in result["actions"]


@pytest.mark.parametrize("policy,ratio,expected", [("floor", .28032483, 252), ("ceil", 1.14539, 1031),
    ("floor", 2., 1800), ("ceil", 2., 1800)])
def test_exact_credit_available_cost_and_valuation_pressure(policy, ratio, expected, tmp_path):
    result, dates, bars, source = execute(policy, ratio)
    event = result["actions"].iloc[0]
    holding = result["holdings"].query("trade_date == @dates[22]").iloc[0]
    assert event.shares_before == 900 and event.shares_after == expected
    assert holding.available_shares == expected
    assert holding.average_cost * expected == pytest.approx(9000.)
    assert abs(float(event.unit_rounding_delta_decimal)) < 1
    assert event.unit_rounding_value_boundary_cny == (0. if ratio == 2. else pytest.approx(10. / ratio))
    folder = tmp_path / "ledger"
    write(result, folder)
    audit = load("h1_validate").validate_account(folder, parameters=PARAMS, raw_bars=bars,
                                                 source_actions=source, require_full=True)
    assert audit["all_passed"], audit["issues"]
    assert audit["etf_unit_rounding_events_checked"] == 1


@pytest.mark.parametrize("damage", ["policy", "missing_source", "unbound_source"])
def test_bad_policy_or_missing_bound_source_rejected(damage):
    dates, bars, actions, plan = fixture()
    if damage == "policy": actions["unit_rounding_policy"] = "nearest"
    elif damage == "missing_source": actions = actions.drop(columns="unit_rounding_source_ref")
    else: actions["unit_rounding_source_ref"] = "unrelated-document"
    with pytest.raises(ValueError):
        load("account").run_account(bars, dates, plan, actions, initial_cash=10000., max_adv=1.)


def test_no_ex_quote_uses_known_unit_reference_not_future_quote(tmp_path):
    result, dates, bars, source = execute("ceil", 1.14539, True)
    changed = bars.copy()
    changed.loc[changed.trade_date.gt(dates[22]), ["open", "close"]] = 999.
    _, _, actions, plan = fixture("ceil", 1.14539, True)
    other = load("account").run_account(changed, dates, plan, actions, initial_cash=10000.,
        commission=0., min_commission=0., slippage=0., max_adv=1.)
    first, second = result["actions"].iloc[0], other["actions"].iloc[0]
    assert first.unit_rounding_valuation_price_source == "known-ex-reference"
    assert first.unit_rounding_valuation_price == second.unit_rounding_valuation_price == pytest.approx(10. / 1.14539)
    folder = tmp_path / "ledger"
    write(result, folder)
    audit = load("h1_validate").validate_account(folder, parameters=PARAMS, raw_bars=bars,
                                                 source_actions=source, require_full=True)
    assert audit["all_passed"], audit["issues"]


def test_individual_rounding_never_changes_market_volume_multiplier():
    dates, bars, source, plan = fixture("ceil")
    plan.append(dict(execution_date=dates[22], observation_date=dates[21], weights={}))
    result = load("account").run_account(bars, dates, plan, source, initial_cash=10000.,
        commission=0., min_commission=0., slippage=0., max_adv=1.)
    sale = result["trades"].query("side == 'sell'").iloc[0]
    assert sale.filled_shares == 1031
    assert sale.lag_median_volume == pytest.approx(1_000_000 * 1.14539)
    assert sale.lag_median_volume != pytest.approx(1_000_000 * 1031 / 900)


@pytest.mark.parametrize("damage", ["credit", "policy", "source", "exact", "difference", "boundary", "available", "average_cost", "no_source_input", "valuation"])
def test_independent_validator_rejects_tamper(damage, tmp_path):
    result, dates, bars, source = execute("ceil")
    result = copy.deepcopy(result)
    if damage == "credit": result["actions"].loc[0, "shares_after"] += 1
    elif damage == "policy": result["actions"]["unit_rounding_policy"] = "floor"
    elif damage == "source": result["actions"]["unit_rounding_source_ref"] = "different"
    elif damage == "exact": result["actions"]["unit_shares_exact_decimal"] = "1031"
    elif damage == "difference": result["actions"]["unit_rounding_delta_decimal"] = "0"
    elif damage == "boundary": result["actions"]["unit_rounding_value_boundary_cny"] = 0.
    elif damage == "available": result["holdings"].loc[result["holdings"].trade_date.eq(dates[22]), "available_shares"] += 1
    elif damage == "average_cost": result["holdings"].loc[result["holdings"].trade_date.eq(dates[22]), "average_cost"] += 1
    elif damage == "valuation":
        result["actions"]["unit_rounding_valuation_price"] = 100.
        result["actions"]["unit_rounding_value_boundary_cny"] = 100.
        result["actions"]["unit_rounding_value_cny"] = result["actions"].unit_rounding_delta_decimal.map(float) * 100.
    folder = tmp_path / "ledger"
    write(result, folder)
    audit = load("h1_validate").validate_account(folder, parameters=PARAMS, raw_bars=bars,
        source_actions=None if damage == "no_source_input" else source, require_full=True)
    assert not audit["all_passed"]


def stock_case(account, extra=False):
    dates, bars, actions, plan = fixture(None)
    actions = actions.assign(stock_bonus_rate=0., capital_conversion_rate=.14539, share_available_date=dates[22])
    if extra:
        actions = actions.assign(unit_rounding_policy="not-a-stock-rule", unit_rounding_source_ref="ignored")
    return account.run_account(bars, dates, plan, actions, initial_cash=10000., commission=0.,
        min_commission=0., slippage=0., max_adv=1., asset_type="stock")


def test_etf_metadata_never_changes_stock_tables():
    account = load("account")
    before, after = stock_case(account), stock_case(account, True)
    for name in before:
        if isinstance(before[name], pd.DataFrame): pd.testing.assert_frame_equal(before[name], after[name], check_exact=True)
        else: assert before[name] == after[name]
