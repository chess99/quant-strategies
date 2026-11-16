"""核心反证使用手工混合账；另核合成执行导出的真实CSV往返。"""

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


HERE = Path(__file__).resolve().parents[1]
STOCK, ETF = "SH600000", "SH510300"
DAYS = pd.to_datetime(["2024-01-08", "2024-01-09", "2024-01-10"])
PARAMETERS = dict(initial_cash=5000., commission=.0003, min_commission=5., slippage=0.,
    max_adv=.01, asset_type="stock", cash_dividend_tax=.2, stock_bonus_tax=.2)
OVERRIDES = {ETF: dict(asset_type="etf", slippage=.001)}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


@pytest.fixture
def validator():
    return load("independent_mixed_validation", HERE / "h1_validate.py")


def write(folder, frames):
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(folder / (name + ".csv"), index=False)


def rules(symbols, overrides):
    rows = []
    for symbol in sorted(symbols):
        row = dict(symbol=symbol, **{k: PARAMETERS[k] for k in ("asset_type", "commission", "min_commission",
            "slippage", "max_adv", "cash_dividend_tax", "stock_bonus_tax")})
        changed = overrides.get(symbol, {})
        row.update(changed)
        if changed.get("asset_type") == "etf":
            row["cash_dividend_tax"] = changed.get("cash_dividend_tax", 0.)
            row["stock_bonus_tax"] = changed.get("stock_bonus_tax", 0.)
        rows.append(row)
    return pd.DataFrame(rows)


def rebuild(frames, initial):
    """仅按已列手工现金、持股和应收重加财富，供一致篡改反证。"""
    cash = frames["cash"]
    cash["cash_after"] = cash.amount.cumsum()
    dates = pd.DatetimeIndex(frames["equity"].trade_date)
    amounts = cash[cash.trade_date.notna()].groupby("trade_date").amount.sum().reindex(dates, fill_value=0.)
    balance = initial + amounts.cumsum().to_numpy()
    held = frames["holdings"].copy()
    held["market_value"] = held.shares * held.close
    frames["holdings"] = held
    marked = held.groupby("trade_date").market_value.sum().reindex(dates, fill_value=0.).to_numpy()
    claims = frames["receivables"]
    outstanding = np.array([claims.loc[claims.ex_date.le(day) & (claims.paid_date.isna() | claims.paid_date.gt(day)), "amount"].sum()
                            for day in dates])
    nav = balance + marked + outstanding
    frames["equity"] = pd.DataFrame(dict(trade_date=dates, cash=balance, positions_value=marked,
        receivables=outstanding, total_value=nav, daily_return=nav/np.r_[initial, nav[:-1]]-1,
        cash_ratio=balance/nav))


def mixed_ledger(folder, *, fold=False):
    etf_slip = 0. if fold else .001
    overrides = {ETF: dict(asset_type="etf", slippage=etf_slip)}
    etf_buy = 20. * (1 + etf_slip)
    etf_quantity = 33 if fold else 100
    etf_close = 60. if fold else 19.
    etf_sale = etf_close * (1 - etf_slip)
    tx = [dict(trade_date=DAYS[0], symbol=STOCK, side="buy", filled_shares=100, price=10.,
        gross_value=1000., commission=5., stamp_tax=0., transfer_fee=.01, total_fee=5.01),
        dict(trade_date=DAYS[0], symbol=ETF, side="buy", filled_shares=100, price=etf_buy,
        gross_value=100*etf_buy, commission=5., stamp_tax=0., transfer_fee=0., total_fee=5.),
        dict(trade_date=DAYS[2], symbol=STOCK, side="sell", filled_shares=120, price=7.5,
        gross_value=900., commission=5., stamp_tax=.45, transfer_fee=.009, total_fee=5.459),
        dict(trade_date=DAYS[2], symbol=ETF, side="sell", filled_shares=etf_quantity, price=etf_sale,
        gross_value=etf_quantity*etf_sale, commission=5., stamp_tax=0., transfer_fee=0., total_fee=5.)]
    cash_rows = [dict(trade_date=pd.NaT, event="initial_cash", symbol=None, amount=5000.),
        dict(trade_date=DAYS[0], event="buy", symbol=STOCK, amount=-1005.01),
        dict(trade_date=DAYS[0], event="buy", symbol=ETF, amount=-100*etf_buy-5),
        dict(trade_date=DAYS[2], event="dividend_payment", symbol=STOCK, amount=100.),
        dict(trade_date=DAYS[2], event="dividend_tax", symbol=STOCK, amount=-20.),
        dict(trade_date=DAYS[2], event="stock_bonus_tax", symbol=STOCK, amount=-4.)]
    if not fold:
        cash_rows.append(dict(trade_date=DAYS[2], event="dividend_payment", symbol=ETF, amount=100.))
    cash_rows.extend([dict(trade_date=DAYS[2], event="sell", symbol=STOCK, amount=894.541),
        dict(trade_date=DAYS[2], event="sell", symbol=ETF, amount=etf_quantity*etf_sale-5)])
    stock_action = dict(symbol=STOCK, trade_date=DAYS[1], ex_date=DAYS[1], record_date=DAYS[0], pay_date=DAYS[2],
        cash_per_share=1., share_multiplier=1.2, shares_before=100, shares_after=120, entitled_shares=100,
        stock_bonus_rate=.2, capital_conversion_rate=0., bonus_shares=20., bonus_taxable_amount=20.,
        bonus_tax_amount=4., bonus_tax_pay_date=DAYS[2], share_available_date=DAYS[1],
        receivable_created=76., source_ref="official/manual-stock")
    etf_action = dict(symbol=ETF, trade_date=DAYS[1], ex_date=DAYS[1], record_date=pd.NaT,
        pay_date=pd.NaT if fold else DAYS[2], cash_per_share=0. if fold else 1., share_multiplier=.333 if fold else 1.,
        shares_before=100, shares_after=etf_quantity, entitled_shares=100, source_ref="official/manual-etf",
        receivable_created=0. if fold else 100.)
    if fold:
        etf_action.update(unit_rounding_policy="floor", unit_rounding_source_ref="official/manual-etf",
            unit_multiplier_decimal="0.333", unit_shares_exact_decimal="33.300", unit_shares_credited=33,
            unit_rounding_delta_decimal="-0.300", unit_available_before=100, unit_available_exact_decimal="33.300",
            unit_available_credited=33, unit_available_rounding_delta_decimal="-0.300",
            unit_rounding_valuation_price=60., unit_rounding_valuation_price_source="raw-open",
            unit_rounding_value_cny=-18., unit_rounding_value_boundary_cny=60.)
    claims = [dict(symbol=STOCK, ex_date=DAYS[1], record_date=DAYS[0], pay_date=DAYS[2], paid_date=DAYS[2],
        entitled_shares=100, gross_amount=100., tax_amount=20., amount=80., claim_kind="cash_dividend", source_ref="official/manual-stock"),
        dict(symbol=STOCK, ex_date=DAYS[1], record_date=DAYS[0], pay_date=DAYS[2], paid_date=DAYS[2],
        entitled_shares=100, gross_amount=0., tax_amount=4., amount=-4., claim_kind="stock_bonus_tax",
        bonus_shares=20., taxable_amount=20., bonus_tax_par_value_per_share=1.,
        bonus_tax_basis_source_ref="official/par-value", source_ref="official/manual-stock")]
    if not fold:
        claims.append(dict(symbol=ETF, ex_date=DAYS[1], record_date=pd.NaT, pay_date=DAYS[2], paid_date=DAYS[2],
            entitled_shares=100, gross_amount=100., tax_amount=0., amount=100., claim_kind="cash_dividend", source_ref="official/manual-etf"))
    held = [dict(symbol=STOCK, trade_date=DAYS[0], shares=100, available_shares=0, average_cost=10.0501, close=10., stale_quote=False),
        dict(symbol=STOCK, trade_date=DAYS[1], shares=120, available_shares=120, average_cost=1005.01/120, close=7.5, stale_quote=False),
        dict(symbol=ETF, trade_date=DAYS[0], shares=100, available_shares=0, average_cost=etf_buy+.05, close=20., stale_quote=False),
        dict(symbol=ETF, trade_date=DAYS[1], shares=etf_quantity, available_shares=etf_quantity,
            average_cost=(100*etf_buy+5)/etf_quantity, close=etf_close, stale_quote=False)]
    frames = dict(equity=pd.DataFrame(dict(trade_date=DAYS)), cash=pd.DataFrame(cash_rows), holdings=pd.DataFrame(held),
        actions=pd.DataFrame([stock_action, etf_action]), receivables=pd.DataFrame(claims), trades=pd.DataFrame(tx),
        instrument_rules=rules([STOCK, ETF], overrides))
    rebuild(frames, 5000.)
    source = pd.DataFrame([stock_action, etf_action])
    raw = pd.concat([pd.DataFrame(dict(symbol=STOCK, trade_date=DAYS, open=[10., 7.5, 7.5], close=[10., 7.5, 7.5])),
        pd.DataFrame(dict(symbol=ETF, trade_date=DAYS, open=[20., etf_close, etf_close], close=[20., etf_close, etf_close]))], ignore_index=True)
    warm = pd.bdate_range(end=DAYS[0] - pd.offsets.BDay(), periods=21)
    raw = pd.concat([pd.DataFrame(dict(symbol=symbol, trade_date=warm, open=price, close=price))
        for symbol, price in ((STOCK, 10.), (ETF, 20.))] + [raw], ignore_index=True)
    raw["volume"] = 10000.
    write(folder, frames)
    return frames, raw, source, overrides


def audit(validator, folder, raw, source, overrides):
    return validator.validate_account(folder, parameters=PARAMETERS, instrument_overrides=overrides,
        raw_bars=raw, source_actions=source, require_full=True)


def test_handwritten_mixed_cash_stock_bonus_etf_dividend_and_per_symbol_slip(validator, tmp_path):
    folder = tmp_path / "mixed"
    _, raw, source, overrides = mixed_ledger(folder)
    result = audit(validator, folder, raw, source, overrides)
    assert result["all_passed"], result["issues"]
    assert result["checks"]["instrument-rule-binding"]
    assert result["fee_totals"]["stamp_tax"] == pytest.approx(.45)
    assert result["max_account_identity_error_cny"] < 1e-9


def test_etf_record_date_is_not_stock_registration_and_stock_stays_record_dated(validator, tmp_path):
    folder = tmp_path / "mixed"
    frames, raw, source, overrides = mixed_ledger(folder)
    frames["actions"].loc[frames["actions"].symbol.eq(ETF), "record_date"] = DAYS[1]
    write(folder, frames)
    assert audit(validator, folder, raw, source, overrides)["all_passed"]
    frames["actions"].loc[frames["actions"].symbol.eq(STOCK), "record_date"] = DAYS[1]
    write(folder, frames)
    assert not audit(validator, folder, raw, source, overrides)["all_passed"]


@pytest.mark.parametrize("field,value", [("asset_type", "stock"), ("slippage", 0.), ("cash_dividend_tax", .2),
    ("stock_bonus_tax", .2), ("min_commission", 0.)])
def test_rule_log_cannot_override_the_independent_declared_profile(validator, tmp_path, field, value):
    folder = tmp_path / "mixed"
    frames, raw, source, overrides = mixed_ledger(folder)
    frames["instrument_rules"].loc[frames["instrument_rules"].symbol.eq(ETF), field] = value
    write(folder, frames)
    result = audit(validator, folder, raw, source, overrides)
    assert not result["all_passed"]
    assert "instrument-rule-binding" in {issue["code"] for issue in result["issues"]}


def test_consistent_but_wrong_etf_stock_fees_are_rejected(validator, tmp_path):
    folder = tmp_path / "mixed"
    frames, raw, source, overrides = mixed_ledger(folder)
    sale = frames["trades"].symbol.eq(ETF) & frames["trades"].side.eq("sell")
    amount = float(frames["trades"].loc[sale, "gross_value"].iloc[0])
    extra = amount * (.0005 + .00001)
    frames["trades"].loc[sale, "stamp_tax"] = amount*.0005
    frames["trades"].loc[sale, "transfer_fee"] = amount*.00001
    frames["trades"].loc[sale, "total_fee"] += extra
    frames["cash"].loc[frames["cash"].symbol.eq(ETF) & frames["cash"].event.eq("sell"), "amount"] -= extra
    rebuild(frames, 5000.); write(folder, frames)
    result = audit(validator, folder, raw, source, overrides)
    assert "transaction-fees" in {issue["code"] for issue in result["issues"]}


def test_consistent_but_wrong_etf_dividend_tax_is_rejected(validator, tmp_path):
    folder = tmp_path / "mixed"
    frames, raw, source, overrides = mixed_ledger(folder)
    frames["receivables"].loc[frames["receivables"].symbol.eq(ETF), ["tax_amount", "amount"]] = [20., 80.]
    frames["cash"] = pd.concat([frames["cash"], pd.DataFrame([dict(trade_date=DAYS[2], event="dividend_tax",
        symbol=ETF, amount=-20.)])], ignore_index=True)
    rebuild(frames, 5000.); write(folder, frames)
    result = audit(validator, folder, raw, source, overrides)
    assert "claim-tax" in {issue["code"] for issue in result["issues"]}


def test_stock_components_and_etf_rounding_coexist_and_need_source(validator, tmp_path):
    folder = tmp_path / "mixed"
    frames, raw, source, overrides = mixed_ledger(folder, fold=True)
    result = audit(validator, folder, raw, source, overrides)
    assert result["all_passed"], result["issues"]
    assert result["etf_unit_rounding_events_checked"] == 1
    assert not audit(validator, folder, raw, None, overrides)["all_passed"]
    frames["actions"].loc[frames["actions"].symbol.eq(ETF), "unit_shares_credited"] = 34
    write(folder, frames)
    assert not audit(validator, folder, raw, source, overrides)["all_passed"]


def test_same_security_opposite_orders_share_one_daily_participation_limit(validator, tmp_path):
    folder = tmp_path / "mixed"
    frames, raw, source, overrides = mixed_ledger(folder)
    buy = dict(trade_date=DAYS[2], symbol=ETF, side="buy", filled_shares=100, price=19.019,
        gross_value=1901.9, commission=5., stamp_tax=0., transfer_fee=0., total_fee=5.)
    frames["trades"] = pd.concat([frames["trades"], pd.DataFrame([buy])], ignore_index=True)
    frames["cash"] = pd.concat([frames["cash"], pd.DataFrame([dict(trade_date=DAYS[2], event="buy",
        symbol=ETF, amount=-1906.9)])], ignore_index=True)
    frames["holdings"] = pd.concat([frames["holdings"], pd.DataFrame([dict(trade_date=DAYS[2], symbol=ETF,
        shares=100, available_shares=0, average_cost=19.069, close=19., stale_quote=False)])], ignore_index=True)
    rebuild(frames, 5000.); write(folder, frames)
    result = audit(validator, folder, raw, source, overrides)
    assert not result["all_passed"]
    assert "instrument-participation" in {issue["code"] for issue in result["issues"]}


def test_declared_participation_and_missing_scope_row_are_independently_checked(validator, tmp_path):
    folder = tmp_path / "mixed"
    frames, raw, source, overrides = mixed_ledger(folder)
    overrides[ETF]["max_adv"] = .005
    frames["instrument_rules"] = rules([STOCK, ETF], overrides)
    write(folder, frames)
    result = audit(validator, folder, raw, source, overrides)
    assert "instrument-participation" in {issue["code"] for issue in result["issues"]}
    frames["instrument_rules"] = frames["instrument_rules"][frames["instrument_rules"].symbol.eq(ETF)]
    write(folder, frames)
    result = audit(validator, folder, raw, source, overrides)
    assert "instrument-rule-coverage" in {issue["code"] for issue in result["issues"]}


def test_commission_override_does_not_inherit_global_rate(validator):
    trades = pd.DataFrame([dict(trade_date=DAYS[0], symbol=symbol, side="buy", filled_shares=10000,
        price=10., gross_value=100000., commission=30. if symbol == STOCK else 100., stamp_tax=0.,
        transfer_fee=1. if symbol == STOCK else 0., total_fee=31. if symbol == STOCK else 100.) for symbol in (STOCK, ETF)])
    p = dict(PARAMETERS, _instrument_rules={STOCK: dict(PARAMETERS), ETF: dict(PARAMETERS, asset_type="etf", commission=.001)})
    checks = {}
    validator._fees(trades, p, lambda code, passed, **_: checks.update({code: bool(passed)}), 1e-6)
    assert checks["transaction-fees"]
    trades.loc[trades.symbol.eq(ETF), ["commission", "total_fee"]] = 30.
    validator._fees(trades, p, lambda code, passed, **_: checks.update({code: bool(passed)}), 1e-6)
    assert not checks["transaction-fees"]


def test_stock_exchange_cost_and_lock_coexist_with_etf_unit_rounding(validator, tmp_path):
    old = load("legacy_mixed_lifecycle_helpers", HERE / "tests/test_h1_validate.py")
    folder = tmp_path / "mixed-life"
    frames = old.exchange_ledger(folder)
    frames["cash"].loc[frames["cash"].event.eq("initial_cash"), "amount"] = 6000.
    frames["cash"] = pd.concat([frames["cash"].iloc[:2], pd.DataFrame([dict(trade_date=DAYS[0], event="buy",
        symbol=ETF, amount=-2005.)]), frames["cash"].iloc[2:]], ignore_index=True)
    trade = dict(trade_date=DAYS[0], symbol=ETF, side="buy", filled_shares=100, price=20., gross_value=2000.,
        commission=5., stamp_tax=0., transfer_fee=0., total_fee=5.)
    frames["trades"] = pd.concat([frames["trades"], pd.DataFrame([trade])], ignore_index=True)
    _, _, unit_source, _ = mixed_ledger(tmp_path / "unit-template", fold=True)
    unit = unit_source[unit_source.symbol.eq(ETF)].copy()
    frames["actions"] = pd.concat([frames["actions"], unit], ignore_index=True)
    frames["holdings"]["average_cost"] = [1005.01/(100 if day == DAYS[0] else 120 if day == DAYS[1] else 150)
        for day in frames["holdings"].trade_date]
    held = pd.DataFrame([dict(trade_date=day, symbol=ETF, shares=100 if i == 0 else 33,
        available_shares=0 if i == 0 else 33, average_cost=20.05 if i == 0 else 2005./33,
        close=20. if i == 0 else 60., stale_quote=False) for i, day in enumerate(DAYS)])
    frames["holdings"] = pd.concat([frames["holdings"], held], ignore_index=True)
    overrides = {ETF: dict(asset_type="etf", slippage=0.)}
    frames["instrument_rules"] = rules([STOCK, ETF, "SZ000001"], overrides)
    rebuild(frames, 6000.); write(folder, frames)
    result = validator.validate_account(folder, parameters=dict(PARAMETERS, initial_cash=6000.),
        instrument_overrides=overrides, source_actions=unit_source, require_full=True)
    assert result["all_passed"], result["issues"]
    assert result["checks"]["instrument-lifecycle-stock-only"]
    overrides["SZ000001"] = dict(asset_type="etf")
    frames["instrument_rules"] = rules([STOCK, ETF, "SZ000001"], overrides)
    write(folder, frames)
    result = validator.validate_account(folder, parameters=dict(PARAMETERS, initial_cash=6000.),
        instrument_overrides=overrides, source_actions=unit_source, require_full=True)
    assert "instrument-lifecycle-stock-only" in {issue["code"] for issue in result["issues"]}


def test_profile_input_conflict_unknown_fields_and_missing_rule_table_are_rejected(validator, tmp_path):
    folder = tmp_path / "mixed"
    _, raw, source, overrides = mixed_ledger(folder)
    result = validator.validate_account(folder, parameters=dict(PARAMETERS, instrument_overrides={}),
        instrument_overrides=overrides)
    assert not result["all_passed"]
    assert not audit(validator, folder, raw, source, {ETF: dict(asset_type="etf", typo=0)})["all_passed"]
    (folder / "instrument_rules.csv").unlink()
    assert not audit(validator, folder, raw, source, overrides)["all_passed"]


def test_share_credit_cannot_be_laundered_as_an_etf_in_a_mixed_profile(validator, tmp_path):
    old = load("legacy_mixed_credit_helpers", HERE / "tests/test_h1_validate.py")
    folder = tmp_path / "credit"
    frames, raw = old.share_credit_ledger(folder)
    overrides = {STOCK: dict(asset_type="etf", slippage=0.)}
    frames["instrument_rules"] = rules([STOCK], overrides)
    write(folder, frames)
    result = validator.validate_account(folder, parameters=old.PARAMS, instrument_overrides=overrides,
        raw_bars=raw, require_full=True)
    assert "share-credit-asset-type" in {issue["code"] for issue in result["issues"]}


def test_synthetic_mixed_execution_exports_roundtrip_full_independent_audit(validator, tmp_path):
    account = load("synthetic_mixed_actor_for_csv_roundtrip", HERE / "account.py")
    dates = pd.bdate_range("2024-01-02", periods=26)
    panels = []
    for symbol, price in ((STOCK, 10.), (ETF, 20.)):
        part = pd.DataFrame(dict(symbol=symbol, trade_date=dates, open=price, close=price, volume=1_000_000.,
            buy_blocked=False, sell_blocked=False))
        after = part.trade_date.ge(dates[22])
        part.loc[after, ["open", "close"]] = (10.-.1)/1.2 if symbol == STOCK else 20./.333
        panels.append(part)
    bars = pd.concat(panels, ignore_index=True)
    actions = pd.DataFrame([dict(symbol=STOCK, ex_date=dates[22], record_date=dates[21], pay_date=dates[23],
        share_available_date=dates[24], cash_per_share=.1, share_multiplier=1.2, stock_bonus_rate=.2,
        capital_conversion_rate=0., bonus_tax_par_value_per_share=1., bonus_tax_basis_source_ref="official/par",
        source_ref="official/manual-stock"),
        dict(symbol=ETF, ex_date=dates[22], pay_date=pd.NaT, cash_per_share=0., share_multiplier=.333,
        unit_rounding_policy="floor", unit_rounding_source_ref="official/manual-etf", source_ref="official/manual-etf")])
    schedule = [dict(execution_date=dates[20], observation_date=dates[19], weights={STOCK: .25, ETF: .5}),
        dict(execution_date=dates[23], observation_date=dates[22], weights={})]
    parameters = dict(PARAMETERS, initial_cash=10000.)
    result = account.run_account(bars, dates, schedule, actions, instrument_overrides=OVERRIDES, **parameters)
    folder = tmp_path / "actor-export"
    write(folder, {name: frame for name, frame in result.items() if isinstance(frame, pd.DataFrame)})
    checked = validator.validate_account(folder, parameters=parameters, instrument_overrides=OVERRIDES,
        expected_metrics=result["metrics"], raw_bars=bars, source_actions=actions, require_full=True)
    assert checked["all_passed"], checked["issues"]
    assert checked["independent_price_check"]["participation_check"]["status"] == "verified"
    assert checked["etf_unit_rounding_events_checked"] == 1


def test_default_none_keeps_old_audit_dict_and_does_not_require_rules(validator, tmp_path):
    old = load("old_validation_test_helpers", HERE / "tests/test_h1_validate.py")
    folder = tmp_path / "old"
    _, metrics = old.ledger(folder)
    ordinary = validator.validate_account(folder, parameters=old.PARAMS, expected_metrics=metrics, require_full=True)
    explicit = validator.validate_account(folder, parameters=old.PARAMS, expected_metrics=metrics,
        require_full=True, instrument_overrides=None)
    assert ordinary == explicit and ordinary["all_passed"]
    assert not any(key.startswith("instrument") for key in ordinary["checks"])


def test_enabled_empty_override_can_validate_an_all_cash_empty_event_account(validator, tmp_path):
    folder = tmp_path / "cash-only"
    frames, raw, source, _ = mixed_ledger(folder)
    for table in ("trades", "holdings", "actions", "receivables"):
        frames[table] = frames[table].iloc[:0].copy()
    frames["cash"] = frames["cash"].iloc[:1].copy()
    frames["instrument_rules"] = rules([STOCK, ETF], {})
    rebuild(frames, 5000.); write(folder, frames)
    result = audit(validator, folder, raw, source.iloc[:0], {})
    assert result["all_passed"], result["issues"]
    assert result["independent_price_check"]["participation_check"]["checked_trade_rows"] == 0


def staged_physical_case(folder):
    study = HERE.parent / "amihud-liquidity-premium"
    controller = load("staged_physical_synthetic_actor", study / "satellite_controller.py")
    examples = load("staged_physical_synthetic_fixture", study / "tests/test_satellite_controller.py")
    full, bars = examples.sample(43)
    bars.loc[bars.symbol.eq(ETF) & bars.trade_date.ge(full[22]), ["open", "close"]] = 20.
    result = controller.run_joint_account(bars, full[20:], full_calendar=full, mode="market", initial_cash=100000.)
    write(folder, {name: result[name] for name in ("equity", "cash", "trades", "orders", "holdings", "actions", "receivables", "lifecycle", "instrument_rules")})
    parameters = dict(PARAMETERS, initial_cash=100000., slippage=.003)
    overrides = {symbol: dict(asset_type="etf", slippage=.001, max_adv=.01, cash_dividend_tax=0., stock_bonus_tax=0.)
        for symbol in set(controller.CORE_WEIGHTS) | set(controller.MARKET_WEIGHTS)}
    context = dict(contract="amihud-low-touch-satellite-capital", mode="market", native_events=result["native_events"],
        **{name: result[name].copy(deep=True) for name in ("target_intents", "funding_plans", "stock_signal_targets", "capital_plans")})
    return result, parameters, overrides, context, bars


def test_staged_sell_exception_requires_exact_native_order_and_source_binding(validator, tmp_path):
    folder = tmp_path / "staged"
    result, parameters, overrides, context, bars = staged_physical_case(folder)
    assert result["trades"].duplicated(["trade_date", "symbol", "side"]).any()
    ordinary = validator.validate_account(folder, parameters=parameters, instrument_overrides=overrides,
        raw_bars=bars, source_actions=pd.DataFrame(), require_full=True)
    assert "duplicate-trade" in {row["code"] for row in ordinary["issues"]}
    staged = validator.validate_account(folder, parameters=parameters, instrument_overrides=overrides,
        execution_context=context, raw_bars=bars, source_actions=pd.DataFrame(), require_full=True)
    assert staged["all_passed"], staged["issues"]
    assert staged["checks"]["staged-native-order-binding"]
    assert staged["checks"]["staged-filled-order-binding"]
    assert staged["checks"]["staged-duplicate-sells"]
    assert staged["checks"]["order-position-context"]


@pytest.mark.parametrize("damage", ["missing-order", "copied-trade", "normal-as-funding", "core-mode", "wrong-fee", "wrong-before"])
def test_mixed_staged_declaration_cannot_hide_invalid_physical_ledger(validator, tmp_path, damage):
    folder = tmp_path / "staged"
    result, parameters, overrides, context, bars = staged_physical_case(folder)
    if damage == "missing-order":
        result["orders"].iloc[1:].to_csv(folder / "orders.csv", index=False)
    elif damage == "copied-trade":
        pd.concat([result["trades"], result["trades"].iloc[[0]]], ignore_index=True).to_csv(folder / "trades.csv", index=False)
    elif damage == "normal-as-funding":
        rows = context["target_intents"].stage.eq("etf-reductions")
        context["target_intents"].loc[rows, "stage"] = "funding"
        context["target_intents"].loc[rows, "source_kind"] = "capital-funding"
    elif damage == "core-mode":
        context["mode"] = "core"
    elif damage == "wrong-fee":
        result["trades"].loc[0, ["commission", "total_fee"]] += 1.
        result["trades"].to_csv(folder / "trades.csv", index=False)
    else:
        result["orders"].loc[0, "position_shares_before"] += 1
        result["orders"].to_csv(folder / "orders.csv", index=False)
    checked = validator.validate_account(folder, parameters=parameters, instrument_overrides=overrides,
        execution_context=context, raw_bars=bars, source_actions=pd.DataFrame(), require_full=True)
    assert not checked["all_passed"]


def test_staged_context_never_waives_repeated_buys_or_none_asset_path(validator, tmp_path):
    folder = tmp_path / "staged"
    result, parameters, overrides, context, bars = staged_physical_case(folder)
    no_mixed = validator.validate_account(folder, parameters=parameters, execution_context=context,
        raw_bars=bars, source_actions=pd.DataFrame(), require_full=True)
    assert not no_mixed["all_passed"]
    for table in ("orders", "trades"):
        repeated = result[table].duplicated(["trade_date", "symbol", "side"], keep=False)
        result[table].loc[repeated, "side"] = "buy"
        result[table].to_csv(folder / (table+".csv"), index=False)
    for event in context["native_events"]:
        if event["kind"] == "order" and event["record"]["side"] == "sell" and event["record"]["symbol"] == ETF:
            event["record"]["side"] = "buy"
    checked = validator.validate_account(folder, parameters=parameters, instrument_overrides=overrides,
        execution_context=context, raw_bars=bars, source_actions=pd.DataFrame(), require_full=True)
    assert "duplicate-trade" in {row["code"] for row in checked["issues"]}
    assert not checked["checks"]["staged-duplicate-sells"]
