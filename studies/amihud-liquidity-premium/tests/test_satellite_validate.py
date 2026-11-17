"""主账固定时，袖套对冲篡改仍须被独立归属重放识别。"""

import copy
from datetime import date
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


HERE = Path(__file__).resolve().parents[1]
ETF = "SH510300"


@pytest.fixture
def validator():
    spec = importlib.util.spec_from_file_location("independent_satellite_validation", HERE / "satellite_validate.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def shared_fill_fixture(transfer=False):
    dates = pd.to_datetime(["2024-01-02", "2024-02-01"] if transfer else ["2024-01-02"])
    initial = dict(trade_date=pd.NaT, event="initial_cash", symbol=None, amount=10000., cash_after=10000.)
    cashflow = dict(trade_date=dates[0], event="buy", symbol=ETF, amount=-3005., cash_after=6995.)
    order = dict(trade_date=dates[0], observation_date=pd.Timestamp("2023-12-29"), symbol=ETF, side="buy",
        requested_shares=400, filled_shares=300, unfilled_shares=100, price=10., commission=5., stamp_tax=0.,
        transfer_fee=0., total_fee=5., gross_value=3000., lag_median_volume=30000., reason="partial")
    eq = [dict(trade_date=dates[0], cash=6995., positions_value=3000., receivables=0., total_value=9995.,
        cash_ratio=6995./9995., daily_return=-.0005)]
    native = [dict(sequence=1, kind="initial", trade_date=pd.NaT, record=initial),
        dict(sequence=2, kind="session_start", trade_date=dates[0]),
        dict(sequence=3, kind="before_policy", trade_date=dates[0]),
        dict(sequence=4, kind="order", trade_date=dates[0], record=order, cash_flows=[cashflow]),
        dict(sequence=5, kind="session_close", trade_date=dates[0], record=eq[0])]
    owned_cash = [dict(sequence=1, native_sequence=1, trade_date=pd.NaT, sleeve="core", event="initial-cash", symbol=None, amount=8000., cash_after=8000.),
        dict(sequence=2, native_sequence=1, trade_date=pd.NaT, sleeve="satellite", event="initial-cash", symbol=None, amount=2000., cash_after=2000.),
        dict(sequence=3, native_sequence=4, trade_date=dates[0], sleeve="core", event="buy", symbol=ETF, amount=-2253.75, cash_after=5746.25),
        dict(sequence=4, native_sequence=4, trade_date=dates[0], sleeve="satellite", event="buy", symbol=ETF, amount=-751.25, cash_after=1248.75)]
    allocations = [dict(native_sequence=4, trade_date=dates[0], symbol=ETF, sleeve=owner, side="buy", requested_shares=requested,
        filled_shares=quantity, price=10., fee_cny=fee, gross_value=quantity*10., internal_cross_id=None)
        for owner, requested, quantity, fee in (("core", 300, 225, 3.75), ("satellite", 100, 75, 1.25))]
    held = [dict(trade_date=dates[0], symbol=ETF, shares=300, close=10., market_value=3000.)]
    sleeve_held = [dict(trade_date=dates[0], sleeve=owner, symbol=ETF, shares=quantity, close=10., market_value=quantity*10.)
        for owner, quantity in (("core", 225), ("satellite", 75))]
    sleeve_eq = [dict(trade_date=dates[0], sleeve=owner, cash=cash, positions_value=quantity*10., receivables=0.,
        total_value=cash+quantity*10., joint_value=9995., actual_nav_weight=(cash+quantity*10.)/9995., target_nav=target)
        for owner, cash, quantity, target in (("core", 5746.25, 225, 8000.), ("satellite", 1248.75, 75, 2000.))]
    transfers = []
    if transfer:
        eq.append(dict(trade_date=dates[1], cash=6995., positions_value=6000., receivables=0., total_value=12995.,
            cash_ratio=6995./12995., daily_return=12995./9995.-1))
        native += [dict(sequence=6, kind="session_start", trade_date=dates[1]), dict(sequence=7, kind="before_policy", trade_date=dates[1]),
            dict(sequence=8, kind="session_close", trade_date=dates[1], record=eq[1])]
        transfers.append(dict(transfer_id=0, trade_date=dates[1], donor="satellite", receiver="core", amount=749.75,
            requested_amount=749.75, unfunded_gap=0., target_satellite_nav=1999., native_sequence=7))
        owned_cash += [dict(sequence=5, native_sequence=7, trade_date=dates[1], sleeve="satellite", event="capital-transfer-out",
            symbol=None, amount=-749.75, cash_after=499., transfer_id=0),
            dict(sequence=6, native_sequence=7, trade_date=dates[1], sleeve="core", event="capital-transfer-in",
            symbol=None, amount=749.75, cash_after=6496., transfer_id=0)]
        held.append(dict(trade_date=dates[1], symbol=ETF, shares=300, close=20., market_value=6000.))
        for owner, cash, quantity, target in (("core", 6496., 225, 7996.), ("satellite", 499., 75, 1999.)):
            sleeve_held.append(dict(trade_date=dates[1], sleeve=owner, symbol=ETF, shares=quantity, close=20., market_value=quantity*20.))
            sleeve_eq.append(dict(trade_date=dates[1], sleeve=owner, cash=cash, positions_value=quantity*20., receivables=0.,
                total_value=cash+quantity*20., joint_value=12995., actual_nav_weight=(cash+quantity*20.)/12995., target_nav=target))
    master = dict(cash=pd.DataFrame([initial, cashflow]), orders=pd.DataFrame([order]), trades=pd.DataFrame([order]),
        equity=pd.DataFrame(eq), holdings=pd.DataFrame(held), actions=pd.DataFrame(), receivables=pd.DataFrame())
    sleeves = dict(sleeve_cash=pd.DataFrame(owned_cash), sleeve_orders=pd.DataFrame(allocations), sleeve_equity=pd.DataFrame(sleeve_eq),
        sleeve_holdings=pd.DataFrame(sleeve_held), sleeve_claims=pd.DataFrame(), capital_transfers=pd.DataFrame(transfers))
    raw = pd.DataFrame(dict(trade_date=dates, symbol=ETF, open=[10., 20.] if transfer else [10.], close=[10., 20.] if transfer else [10.]))
    return master, sleeves, native, raw


def paid_after_exit_fixture():
    master, sleeves, native, _ = shared_fill_fixture()
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05"])
    claim = dict(symbol=ETF, ex_date=dates[1], pay_date=dates[2], record_date=pd.NaT, source_ref="official/manual-dividend",
        claim_kind="cash_dividend", entitled_shares=300, gross_amount=300., tax_amount=0., amount=300., paid_date=dates[2])
    action = dict(trade_date=dates[1], symbol=ETF, ex_date=dates[1], record_date=pd.NaT, pay_date=dates[2],
        cash_per_share=1., share_multiplier=1., shares_before=300, shares_after=300, entitled_shares=300,
        receivable_created=300., source_ref=claim["source_ref"])
    sale = dict(master["orders"].iloc[0], trade_date=dates[1], observation_date=dates[0], side="sell", requested_shares=300,
        filled_shares=300, unfilled_shares=0, price=9., gross_value=2700., reason="filled")
    sell_cash = dict(trade_date=dates[1], event="sell", symbol=ETF, amount=2695., cash_after=9690.)
    paid_cash = dict(trade_date=dates[2], event="dividend_payment", symbol=ETF, amount=300., cash_after=9990.)
    extra_equity = [dict(trade_date=dates[1], cash=9690., positions_value=0., receivables=300., total_value=9990.,
        cash_ratio=9690./9990., daily_return=9990./9995.-1),
        dict(trade_date=dates[2], cash=9990., positions_value=0., receivables=0., total_value=9990., cash_ratio=1., daily_return=0.)]
    master["cash"] = pd.concat([master["cash"], pd.DataFrame([sell_cash, paid_cash])], ignore_index=True)
    for table in ("orders", "trades"):
        master[table] = pd.concat([master[table], pd.DataFrame([sale])], ignore_index=True)
    master["actions"], master["receivables"] = pd.DataFrame([action]), pd.DataFrame([claim])
    master["equity"] = pd.concat([master["equity"], pd.DataFrame(extra_equity)], ignore_index=True)
    native += [dict(sequence=6, kind="session_start", trade_date=dates[1]),
        dict(sequence=7, kind="corporate_action", trade_date=dates[1], record=action),
        dict(sequence=8, kind="before_policy", trade_date=dates[1]),
        dict(sequence=9, kind="order", trade_date=dates[1], record=sale, cash_flows=[sell_cash]),
        dict(sequence=10, kind="session_close", trade_date=dates[1], record=extra_equity[0]),
        dict(sequence=11, kind="session_start", trade_date=dates[2]),
        dict(sequence=12, kind="payment", trade_date=dates[2], record=claim, cash_flows=[paid_cash]),
        dict(sequence=13, kind="before_policy", trade_date=dates[2]),
        dict(sequence=14, kind="session_close", trade_date=dates[2], record=extra_equity[1])]
    cash_rows, order_rows, claim_rows, eq_rows = [], [], [], []
    for owner, shares, prior_cash, sale_amount, final_cash, weight in (("core", 225, 5746.25, 2021.25, 7992.5, 8000.),
            ("satellite", 75, 1248.75, 673.75, 1997.5, 2000.)):
        cash_rows.append(dict(sequence=5 if owner == "core" else 6, native_sequence=9, trade_date=dates[1],
            sleeve=owner, event="sell", symbol=ETF, amount=sale_amount, cash_after=prior_cash+sale_amount))
        cash_rows.append(dict(sequence=7 if owner == "core" else 8, native_sequence=12, trade_date=dates[2],
            sleeve=owner, event="dividend_payment", symbol=ETF, amount=float(shares), cash_after=final_cash))
        order_rows.append(dict(native_sequence=9, trade_date=dates[1], symbol=ETF, sleeve=owner, side="sell", requested_shares=shares,
            filled_shares=shares, price=9., fee_cny=5.*shares/300., gross_value=9.*shares, internal_cross_id=None))
        claim_rows.append(dict(claim, sleeve=owner, recorded_on=dates[1], qualification_weight=shares,
            gross_amount=float(shares), amount=float(shares)))
        for day, cash, unpaid in ((dates[1], prior_cash+sale_amount, float(shares)), (dates[2], final_cash, 0.)):
            eq_rows.append(dict(trade_date=day, sleeve=owner, cash=cash, positions_value=0., receivables=unpaid,
                total_value=final_cash, joint_value=9990., actual_nav_weight=final_cash/9990., target_nav=weight))
    sleeves["sleeve_cash"] = pd.concat([sleeves["sleeve_cash"], pd.DataFrame(cash_rows).sort_values("sequence")], ignore_index=True)
    sleeves["sleeve_orders"] = pd.concat([sleeves["sleeve_orders"], pd.DataFrame(order_rows)], ignore_index=True)
    sleeves["sleeve_claims"] = pd.DataFrame(claim_rows)
    sleeves["sleeve_equity"] = pd.concat([sleeves["sleeve_equity"], pd.DataFrame(eq_rows)], ignore_index=True)
    raw = pd.DataFrame(dict(trade_date=dates, symbol=ETF, open=[10., 9., 9.], close=[10., 9., 9.]))
    return master, sleeves, native, raw


def check(validator, values, **kwargs):
    master, sleeves, native, raw = values
    return validator.validate_satellite(master, sleeves, native, raw_bars=raw, require_intents=False, **kwargs)


def test_manual_shared_order_replays_one_fee_and_cash_fraction(validator):
    result = check(validator, shared_fill_fixture())
    assert result["all_passed"], result["issues"]
    assert result["scope"] == "ownership-ledger-without-plans"
    assert "target-intents" in result["not_checked"]


def test_compensating_sleeve_cash_and_nav_tamper_fails_with_unchanged_master(validator):
    master, sleeves, native, raw = shared_fill_fixture()
    cash = sleeves["sleeve_cash"]
    cash.loc[cash.sleeve.eq("satellite") & cash.event.eq("buy"), ["amount", "cash_after"]] += 100.
    cash.loc[cash.sleeve.eq("core") & cash.event.eq("buy"), ["amount", "cash_after"]] -= 100.
    eq = sleeves["sleeve_equity"]
    for owner, change in (("satellite", 100.), ("core", -100.)):
        eq.loc[eq.sleeve.eq(owner), ["cash", "total_value"]] += change
        eq.loc[eq.sleeve.eq(owner), "actual_nav_weight"] = eq.loc[eq.sleeve.eq(owner), "total_value"]/9995.
    assert sleeves["sleeve_equity"].total_value.sum() == master["equity"].total_value.iloc[0]
    result = validator.validate_satellite(master, sleeves, native, raw_bars=raw, require_intents=False)
    assert not result["all_passed"]
    assert "cash-attribution" in {issue["code"] for issue in result["issues"]}


def test_month_first_transfer_is_computed_from_prior_joint_nav_and_current_known_mark(validator):
    result = check(validator, shared_fill_fixture(transfer=True))
    assert result["all_passed"], result["issues"]
    assert result["checks"]["capital-transfer-rule"]


def test_non_month_first_transfer_cannot_hide_behind_conserved_master_cash(validator):
    master, sleeves, native, raw = shared_fill_fixture(transfer=True)
    old, new = pd.Timestamp("2024-02-01"), pd.Timestamp("2024-01-03")
    for frame in list(master.values())+list(sleeves.values())+[raw]:
        if "trade_date" in frame:
            frame.loc[frame.trade_date.eq(old), "trade_date"] = new
    for event in native:
        if event["trade_date"] == old:
            event["trade_date"] = new
        if event.get("record", {}).get("trade_date") == old:
            event["record"]["trade_date"] = new
    result = validator.validate_satellite(master, sleeves, native, raw_bars=raw, require_intents=False)
    assert "capital-month-start" in {issue["code"] for issue in result["issues"]}


def test_native_event_cannot_omit_physical_cash_or_order_record(validator):
    master, sleeves, native, raw = shared_fill_fixture()
    native[3]["cash_flows"] = []
    result = validator.validate_satellite(master, sleeves, native, raw_bars=raw, require_intents=False)
    assert "native-cash-coverage" in {issue["code"] for issue in result["issues"]}
    assert not result["all_passed"]


def test_production_mode_refuses_missing_upstream_target_evidence(validator):
    master, sleeves, native, raw = shared_fill_fixture()
    result = validator.validate_satellite(master, sleeves, native, raw_bars=raw)
    assert not result["all_passed"]
    assert "upstream-intent-coverage" in {issue["code"] for issue in result["issues"]}


def test_shared_dividend_stays_with_pre_ex_owner_after_complete_sale(validator):
    result = check(validator, paid_after_exit_fixture())
    assert result["all_passed"], result["issues"]


def test_two_sleeve_claim_and_cash_swap_cannot_change_original_qualification(validator):
    master, sleeves, native, raw = paid_after_exit_fixture()
    claims = sleeves["sleeve_claims"]
    claims[["qualification_weight", "gross_amount", "amount"]] = 150.
    cash = sleeves["sleeve_cash"]
    cash.loc[cash.native_sequence.eq(12) & cash.sleeve.eq("core"), ["amount", "cash_after"]] -= 75.
    cash.loc[cash.native_sequence.eq(12) & cash.sleeve.eq("satellite"), ["amount", "cash_after"]] += 75.
    eq = sleeves["sleeve_equity"]
    for owner, delta in (("core", -75.), ("satellite", 75.)):
        before = eq.sleeve.eq(owner) & eq.trade_date.eq(pd.Timestamp("2024-01-03"))
        eq.loc[before, "receivables"] += delta
        after = eq.sleeve.eq(owner) & eq.trade_date.eq(pd.Timestamp("2024-01-05"))
        eq.loc[after, "cash"] += delta
        eq.loc[before|after, "total_value"] += delta
        eq.loc[before|after, "actual_nav_weight"] = eq.loc[before|after, "total_value"]/9990.
    result = validator.validate_satellite(master, sleeves, native, raw_bars=raw, require_intents=False)
    assert "claim-attribution" in {issue["code"] for issue in result["issues"]}
    assert not result["all_passed"]


def test_internal_shared_ownership_cross_has_no_physical_order_and_uses_known_open(validator):
    master, sleeves, native, raw = shared_fill_fixture()
    day = pd.Timestamp("2024-01-02")
    sleeves["sleeve_cash"] = pd.concat([sleeves["sleeve_cash"], pd.DataFrame([
        dict(sequence=5, native_sequence=4, trade_date=day, sleeve="satellite", event="internal-cross-buy", symbol=ETF,
            amount=-250., cash_after=998.75, cross_id="cross-2"),
        dict(sequence=6, native_sequence=4, trade_date=day, sleeve="core", event="internal-cross-sell", symbol=ETF,
            amount=250., cash_after=5996.25, cross_id="cross-2")])], ignore_index=True)
    sleeves["sleeve_orders"] = pd.concat([sleeves["sleeve_orders"], pd.DataFrame([
        dict(native_sequence=4, trade_date=day, symbol=ETF, sleeve=owner, side=side, requested_shares=25,
            filled_shares=25, price=10., fee_cny=0., gross_value=250., internal_cross_id="cross-2")
        for owner, side in (("core", "sell"), ("satellite", "buy"))])], ignore_index=True)
    for owner, cash, quantity in (("core", 5996.25, 200), ("satellite", 998.75, 100)):
        eq = sleeves["sleeve_equity"].sleeve.eq(owner)
        sleeves["sleeve_equity"].loc[eq, ["cash", "positions_value"]] = [cash, quantity*10.]
        held = sleeves["sleeve_holdings"].sleeve.eq(owner)
        sleeves["sleeve_holdings"].loc[held, ["shares", "market_value"]] = [quantity, quantity*10.]
    result = validator.validate_satellite(master, sleeves, native, raw_bars=raw, require_intents=False)
    assert result["all_passed"], result["issues"]
    cross = sleeves["sleeve_orders"].internal_cross_id.eq("cross-2")
    sleeves["sleeve_orders"].loc[cross, "price"] = 20.
    result = validator.validate_satellite(master, sleeves, native, raw_bars=raw, require_intents=False)
    assert "internal-cross-attribution" in {issue["code"] for issue in result["issues"]}


def production_fixture(tmp_path, mode="market", *, real_stock=False, rising=None, phase=0, slippage_bps=30, combined_events=False,
                       blocked_exit=False, unpriced_exit=False, hard_funding=False, market_weights=None,
                       signal_origin_index=None, smallcap_event=False, unpriced_retained=False, unpriced_initial=False,
                       unsafe_incomplete_gate=False,synthetic_price_changes=None,
                       unsafe_funding_rebuy=False,unsafe_reductions=False):
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        return module
    c = load("full_plan_synthetic_actor", HERE / "satellite_controller.py")
    if unsafe_funding_rebuy:
        execute=c.JointController._execute_targets
        def bypass_native_rebuy_gate(self,*args,**kwargs):
            saved=self.funding_sold
            if kwargs.get("side")=="buy":self.funding_sold=set()
            try:return execute(self,*args,**kwargs)
            finally:self.funding_sold=saved
        c.JointController._execute_targets=bypass_native_rebuy_gate
    if unsafe_reductions:
        c.JointController._remaining_reductions=lambda self,targets,strict=False:[]
    if unsafe_incomplete_gate:
        # 复现旧producer放行的反例；独立审不能只依赖producer报告的gate。
        c.JointController._unresolved_stock_plan=lambda self,native,planning_nav:[]
    example = load("full_plan_synthetic_inputs", HERE / "tests/test_satellite_controller.py")
    if real_stock:
        source = load("full_plan_original_stock_inputs", HERE / "tests/test_strict_replay.py")
        market = source.SyntheticMarket(sessions=100 if signal_origin_index is not None else 45 if combined_events else 64)
        full = market.calendar
        if combined_events or blocked_exit or unpriced_exit or unpriced_retained or unpriced_initial:
            model = market.policies.load_models()["low_touch"]
            old_code = model.build_plan(market.base, 20000.)["names"][0]
            old = "SH"+old_code[:6] if old_code.endswith(".XSHG") else "SZ"+old_code[:6]
            j = market.symbol_index[old]
            if combined_events:
                market.arrays["open"][24:, j] = (10.-.1)/1.044
                market.arrays["close"][24:, j] = (10.-.1)/1.044
                market.removed_code, market.removed_from = old_code, full[27]
            elif blocked_exit or unpriced_exit:
                market.removed_code, market.removed_from = old_code, full[23]
                if blocked_exit:
                    market.arrays["paused"][24, j] = True
                if unpriced_exit:
                    initial = model.build_plan(market.base, 20000.)["names"]
                    ranking = model.rank_amihud(market.base)[0]
                    replacement = next(code for code in ranking if code not in initial)
                    new_symbol = "SH"+replacement[:6] if replacement.endswith(".XSHG") else "SZ"+replacement[:6]
                    market.arrays["open"][24, market.symbol_index[new_symbol]] = np.nan
            else:
                initial=model.build_plan(market.base,20000.)["names"]
                missing=initial[1] if unpriced_retained else initial[0]
                missing_symbol="SH"+missing[:6] if missing.endswith(".XSHG") else "SZ"+missing[:6]
                market.arrays["open"][22 if unpriced_retained else 21,market.symbol_index[missing_symbol]]=np.nan
        bars = market.bars()
        etfs = pd.DataFrame([dict(symbol=symbol, trade_date=day, open=10., close=10., volume=1_000_000.,
            paused=False, buy_blocked=False, sell_blocked=False, is_st=False, state_known=True, high_limit=100., low_limit=1.)
            for symbol in set(c.CORE_WEIGHTS)|set(c.MARKET_WEIGHTS) for day in full])
        bars = pd.concat([bars, etfs], ignore_index=True)
        if unpriced_retained:
            bars.loc[bars.symbol.isin(c.CORE_WEIGHTS)&bars.trade_date.ge(full[22]),["open","close"]]=5.
        kwargs = dict(market=market)
    else:
        full, bars = example.sample(43)
        kwargs = {}
    if market_weights == {"SH512100": .99}:
        if smallcap_event:
            changed_dates = pd.bdate_range("2022-08-01", periods=len(full))
            mapping = dict(zip(full, changed_dates))
            bars["trade_date"] = bars.trade_date.map(mapping)
            full = changed_dates
        extra = pd.DataFrame(dict(symbol="SH512100", trade_date=full, open=10., close=10., volume=10000.,
            paused=False, buy_blocked=False, sell_blocked=False, is_st=False, state_known=True, high_limit=100., low_limit=1.))
        bars = pd.concat([bars, extra], ignore_index=True)
        kwargs["market_weights"] = market_weights
    if rising is not None:
        bars.loc[bars.symbol.eq(rising) & bars.trade_date.ge(full[22]), ["open", "close"]] = 20.
    for symbol,multiplier in (synthetic_price_changes or {}).items():
        bars.loc[bars.symbol.eq(symbol)&bars.trade_date.ge(full[22]),["open","close"]]=10.*multiplier
    if hard_funding:
        bars.loc[bars.symbol.eq("SH510500") & bars.trade_date.eq(full[22]), ["paused", "sell_blocked"]] = True
    actions = pd.DataFrame()
    if smallcap_event:
        ex = pd.Timestamp("2022-09-02")
        bars.loc[bars.symbol.eq("SH512100") & bars.trade_date.ge(ex), ["open", "close"]] = 10./.36555
        halt = bars.symbol.eq("SH512100") & bars.trade_date.eq(ex)
        bars.loc[halt, ["open", "close"]] = np.nan
        bars.loc[halt, "volume"] = 0.
        bars.loc[halt, ["paused", "buy_blocked", "sell_blocked"]] = True
        actions = pd.DataFrame([dict(symbol="SH512100", ex_date=ex, pay_date=pd.NaT, cash_per_share=0.,
            share_multiplier=.36555, unit_rounding_policy="ceil", unit_rounding_source_ref="official/manual-smallcap-unit",
            source_ref="official/manual-smallcap-unit")])
        kwargs["actions"] = actions
    if combined_events:
        new = "SZ003999"
        bars = bars[~(bars.symbol.eq(old) & bars.trade_date.ge(full[27]))].copy()
        bars.loc[bars.symbol.eq("SH511010") & bars.trade_date.ge(full[25]), ["open", "close"]] = 10./.333
        heir = pd.DataFrame(dict(symbol=new, trade_date=full, open=8., close=8., volume=1_000_000.,
            paused=False, buy_blocked=False, sell_blocked=False, is_st=False, state_known=True, high_limit=100., low_limit=1.))
        bars = pd.concat([bars, heir], ignore_index=True)
        actions = pd.DataFrame([dict(symbol=old, ex_date=full[24], record_date=full[23], pay_date=full[32],
            cash_per_share=.1, share_multiplier=1.044, stock_bonus_rate=.017, capital_conversion_rate=.027,
            bonus_tax_par_value_per_share=1., bonus_tax_basis_source_ref="official/manual-par",
            share_available_date=full[26], source_ref="official/manual-stock-action"),
            dict(symbol="SH511010", ex_date=full[25], pay_date=pd.NaT, cash_per_share=0., share_multiplier=.333,
            unit_rounding_policy="floor", unit_rounding_source_ref="official/manual-unit", source_ref="official/manual-unit")])
        lifecycle = pd.DataFrame([dict(symbol=old, new_symbol=new, kind="share-exchange", resolution_status="documented-share-exchange",
            exchange_date=full[27], record_date=full[26], share_available_date=full[30], source_publication_date=full[22],
            ratio="1.2345", source_ref="official/manual-exchange")])
        credits = pd.DataFrame([dict(event_id="manual-credit", kind="non-dilutive-compensation-transfer", symbol=new,
            record_date=full[28], definitive_terms_publication_date=full[29], credit_date=full[31], share_available_date=full[32],
            quantity_numerator=1, quantity_denominator=100, eligibility_role="ordinary-market-holder-not-excluded-compensation-obligor",
            recognition_policy="credit-date-only-no-prior-nav-receivable", settlement_basis="announced-schedule-not-proven-individual-settlement",
            quantity_rounding="floor", income_tax_reserve_rate=".20", income_tax_reserve_basis="credited-shares-times-credit-date-predecision-market-mark",
            market_price_scale=1, share_unit_scale=1, recipient_transfer_fee_cny=0, source_ref="https://example.org/manual-credit")])
        kwargs.update(actions=actions, lifecycle_events=lifecycle, share_credit_events=credits)
    entry_index = 70 if signal_origin_index is not None else 21
    initial_cash = 1000000. if signal_origin_index is not None else 100000.
    if signal_origin_index is not None:
        kwargs["signal_origin"] = full[signal_origin_index]
    result = c.run_joint_account(bars, full[entry_index:], full_calendar=full, mode=mode, initial_cash=initial_cash,
        phase=phase, stock_slippage_bps=slippage_bps, **kwargs)
    h1 = load("full_plan_physical_independent", HERE.parent / "personal-active-quant/h1_validate.py")
    folder = tmp_path / (mode+"-physical")
    folder.mkdir()
    for name in ("equity", "cash", "orders", "trades", "holdings", "actions", "receivables", "lifecycle", "instrument_rules",
                 "share_credit_inputs", "share_credits"):
        if name in result:
            result[name].to_csv(folder / (name+".csv"), index=False)
    params = dict(initial_cash=initial_cash, asset_type="etf" if mode == "core" else "stock", commission=.0003,
        min_commission=5., slippage=.001 if mode == "core" else slippage_bps/10000., max_adv=.01,
        cash_dividend_tax=0. if mode == "core" else .2, stock_bonus_tax=0. if mode == "core" else .2)
    overrides = None if mode == "core" else {symbol: dict(asset_type="etf", slippage=.001,
        max_adv=.01, cash_dividend_tax=0., stock_bonus_tax=0.) for symbol in set(c.KNOWN_ETFS)&set(result["instrument_rules"].symbol)}
    context = None if mode == "core" else dict(contract="amihud-low-touch-satellite-capital", mode=mode,
        native_events=result["native_events"], **{name: result[name] for name in ("target_intents", "funding_plans", "stock_signal_targets", "capital_plans")})
    physical = h1.validate_account(folder, parameters=params, instrument_overrides=overrides, execution_context=context,
        raw_bars=bars, source_actions=actions, expected_metrics=result["metrics"], require_full=True)
    if unsafe_funding_rebuy:
        assert not physical["all_passed"] and "staged-no-reversal" in {r["code"] for r in physical["issues"]}
    else:assert physical["all_passed"], physical["issues"]
    options = dict(initial_weights={"satellite":0.,"core":1.} if mode == "core" else {"satellite":.2,"core":.8},
        stock_symbols=set(market.symbols) if real_stock else set(), mode=mode, parameters=params,
        instrument_overrides=overrides, raw_bars=bars, source_actions=actions, physical_audit=physical, full_calendar=full,
        phase=phase if real_stock else None, market_weights=market_weights,
        signal_origin=full[signal_origin_index] if signal_origin_index is not None else None)
    return result, options


def test_funding_sale_allows_cash_conserving_internal_ownership_cross(validator,tmp_path):
    result,options=production_fixture(tmp_path,synthetic_price_changes={"SH510500":2.,"SH511010":.5})
    crossing=result["sleeve_orders"][result["sleeve_orders"].internal_cross_id.notna()]
    funding=result["funding_plans"].query("target_sell_shares > 0")[["trade_date","symbol"]]
    overlap=crossing.merge(funding,on=["trade_date","symbol"])
    assert not overlap.empty
    assert result["trades"].query("side == 'buy'").merge(funding,on=["trade_date","symbol"]).empty
    checked=validator.validate_satellite(result,result,result["native_events"],**options)
    assert checked["all_passed"],checked["issues"]
    assert checked["checks"]["funding-no-same-day-reversal"]


def test_funding_sale_still_rejects_same_ticker_external_rebuy(validator,tmp_path):
    result,options=production_fixture(tmp_path,synthetic_price_changes={"SH510500":2.},unsafe_funding_rebuy=True)
    checked=validator.validate_satellite(result,result,result["native_events"],**options)
    assert not checked["all_passed"]
    assert "funding-no-same-day-reversal" in {r["code"] for r in checked["issues"]}


def test_unfinished_funding_reduction_still_blocks_internal_cross(validator,tmp_path):
    result,options=production_fixture(tmp_path,synthetic_price_changes={"SH510500":2.,"SH511010":.5},
        hard_funding=True,unsafe_reductions=True)
    assert result["sleeve_orders"].internal_cross_id.notna().any()
    checked=validator.validate_satellite(result,result,result["native_events"],**options)
    assert not checked["all_passed"]
    assert "global-failed-sell-no-buys" in {r["code"] for r in checked["issues"]}


@pytest.mark.parametrize("mode,real_stock", [("core", False), ("market", False), ("low_touch", True)])
def test_full_production_gate_accepts_only_complete_independent_positive_fixture(validator, tmp_path, mode, real_stock):
    result, options = production_fixture(tmp_path, mode, real_stock=real_stock)
    checked = validator.validate_satellite(result, result, result["native_events"], **options)
    assert checked["all_passed"], checked["issues"][:15]
    assert checked["checks"]["upstream-intent-validation"]
    assert checked["physical_participation"]["status"] == "verified"


def test_upstream_etf_budget_target_joint_tamper_is_rejected(validator, tmp_path):
    result, options = production_fixture(tmp_path)
    damaged = copy.deepcopy(result)
    plans = damaged["capital_plans"]
    row = plans.index[plans.status.eq("frozen") & plans.sleeve.eq("core")][0]
    plans.at[row, "planning_nav"] += 1000.
    targets = dict(plans.at[row, "target_shares"])
    targets[ETF] += 100
    plans.at[row, "target_shares"] = targets
    intents = damaged["target_intents"]
    selected = intents.plan_id.eq(plans.at[row, "plan_id"]) & intents.symbol.eq(ETF)
    intents.loc[selected, "target_shares"] += 100
    intents.loc[selected, "signed_request"] += 100
    checked = validator.validate_satellite(damaged, damaged, damaged["native_events"], **options)
    assert not checked["all_passed"]
    assert "etf-funded-open-nav" in {issue["code"] for issue in checked["issues"]}


@pytest.mark.parametrize("phase,slippage", [(5, 15), (25, 50)])
def test_stock_phase_and_cost_sources_are_preserved_without_phase_selection(validator, tmp_path, phase, slippage):
    result, options = production_fixture(tmp_path, "low_touch", real_stock=True, phase=phase, slippage_bps=slippage)
    checked = validator.validate_satellite(result, result, result["native_events"], **options)
    assert checked["all_passed"], checked["issues"][:15]
    bad = dict(options, phase=0)
    rejected = validator.validate_satellite(result, result, result["native_events"], **bad)
    assert "stock-activation-phase" in {issue["code"] for issue in rejected["issues"]}


def test_full_funding_roundtrip_and_joint_funding_formula_tamper(validator, tmp_path):
    result, options = production_fixture(tmp_path, rising=ETF)
    checked = validator.validate_satellite(result, result, result["native_events"], **options)
    assert checked["all_passed"], checked["issues"][:15]
    assert result["funding_plans"].H.gt(0).any()
    changed = copy.deepcopy(result)
    rows = changed["funding_plans"].H.gt(0)
    changed["funding_plans"].loc[rows, ["G", "D", "denominator_total"]] *= 1.1
    changed["funding_plans"].loc[rows, "r"] /= 1.1
    rejected = validator.validate_satellite(changed, changed, changed["native_events"], **options)
    assert "funding-formula" in {issue["code"] for issue in rejected["issues"]}
    assert not rejected["all_passed"]


def test_stock_bonus_etf_fold_exchange_and_late_credit_share_one_real_account(validator, tmp_path):
    result, options = production_fixture(tmp_path, "low_touch", real_stock=True, combined_events=True)
    checked = validator.validate_satellite(result, result, result["native_events"], **options)
    assert checked["all_passed"], checked["issues"][:20]
    assert len(result["lifecycle"]) == 1
    assert result["share_credits"].credited_shares.gt(0).all()
    assert "stock_bonus_tax" in set(result["cash"].event)
    assert result["actions"].unit_rounding_policy.notna().any()
    assert result["execution_gates"].buys_blocked.any()


def write_audit_bundle(result, folder):
    spec = importlib.util.spec_from_file_location("satellite_csv_audit_producer", HERE / "satellite_controller.py")
    c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
    folder.mkdir()
    frames = c.serializable_audit_frames({name: frame for name, frame in result.items() if isinstance(frame, pd.DataFrame)})
    for name, frame in frames.items():
        frame.to_csv(folder/(name+".csv"), index=False)
    def portable(value):
        if isinstance(value, dict):
            return {key: portable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [portable(item) for item in value]
        if value is None or pd.isna(value):
            return None
        if isinstance(value, (pd.Timestamp, date)):
            return value.isoformat()
        return value.item() if isinstance(value, np.generic) else value
    path = folder/"native-events.json"
    path.write_text(json.dumps(portable(result["native_events"]), ensure_ascii=False, allow_nan=False))
    return path


def test_full_csv_json_roundtrip_preserves_container_null_and_credit_decimals(validator, tmp_path):
    result, options = production_fixture(tmp_path, "low_touch", real_stock=True, combined_events=True)
    path = write_audit_bundle(result, tmp_path/"portable")
    checked = validator.validate_satellite(path.parent, path.parent, path, **options)
    assert checked["all_passed"], checked["issues"][:20]


@pytest.mark.parametrize("field",["stock_bonus_rate_decimal","capital_conversion_rate_decimal"])
def test_only_optional_source_rate_legacy_nan_is_missing_not_zero(validator,field):
    assert validator._equal(pd.NA,"nan",field,1e-6)
    assert validator._equal("nan",None,field,1e-6)
    assert not validator._equal("nan","0",field,1e-6)
    assert not validator._equal("NaN",None,field,1e-6)
    assert not validator._equal("Infinity",None,field,1e-6)
    assert validator._equal(".125","0.1250",field,1e-6)
    assert not validator._equal(".125",".125000000000001",field,1e-6)
    assert not validator._equal(None,"nan","tax_reserve_cny_decimal",1e-6)
    assert not validator._equal(None,"nan","credited_shares",1e-6)


def test_mixed_nullable_rate_publish_roundtrip_keeps_strict_action_facts(validator,tmp_path):
    result,options=production_fixture(tmp_path,"low_touch",real_stock=True,combined_events=True)
    # 模拟合法宽表中的缺失源率：原生JSON保留旧str(nan)，CSV默认NA读回为缺失。
    field="stock_bonus_rate_decimal"
    selected=result["actions"].symbol.eq("SH511010")
    assert selected.any()
    result["actions"].loc[selected,field]="nan"
    for event in result["native_events"]:
        if event["kind"]=="corporate_action" and event.get("record") is not None and event["record"]["symbol"]=="SH511010":
            event["record"][field]="nan"
    path=write_audit_bundle(result,tmp_path/"optional-rate")
    checked=validator.validate_satellite(path.parent,path.parent,path,**options)
    assert checked["all_passed"],checked["issues"][:10]
    for changed,value in ((field,".25"),("shares_after",999999),("cash_per_share",999.),("entitled_shares",999999)):
        frame=pd.read_csv(path.parent/"actions.csv",dtype={field:"string"})
        original=frame.copy(deep=True);frame.loc[frame.symbol.eq("SH511010"),changed]=value
        frame.to_csv(path.parent/"actions.csv",index=False)
        rejected=validator.validate_satellite(path.parent,path.parent,path,**options)
        assert not rejected["all_passed"]
        differences=[r for r in rejected["issues"] if r["code"]=="native-actions-coverage" and r.get("field")==changed]
        assert differences and differences[0].get("symbol")=="SH511010"
        assert "left" in differences[0] and "right" in differences[0] and "trade_date" in differences[0]
        original.to_csv(path.parent/"actions.csv",index=False)


def test_many_bad_native_actions_keep_total_count_but_only_five_field_examples(validator,tmp_path):
    result,options=production_fixture(tmp_path,"low_touch",real_stock=True,combined_events=True)
    action=result["actions"].iloc[0].to_dict()
    originals=[e for e in result["native_events"] if e["kind"]=="corporate_action" and e.get("record") is not None]
    event=next(e for e in originals if e["record"]["symbol"]==action["symbol"])
    result["actions"]=pd.DataFrame([dict(action,stock_bonus_rate_decimal=".999") for _ in range(30)])
    events=[copy.deepcopy(e) for e in result["native_events"] if e["kind"]!="corporate_action"]
    events.extend(copy.deepcopy(event) for _ in range(30))
    for n,e in enumerate(events,1):e["sequence"]=n
    checked=validator.validate_satellite(result,result,events,**options)
    assert not checked["all_passed"]
    assert checked["issue_counts"]["native-actions-coverage"]==30
    examples=[r for r in checked["issues"] if r["code"]=="native-actions-coverage"]
    assert len(examples)==5 and all(r.get("field")=="stock_bonus_rate_decimal" for r in examples)


@pytest.mark.parametrize("damage", ["no-audit", "old-audit", "missing-volume", "missing-actions", "unverified-h1-volume"])
def test_production_requires_independent_physical_source_evidence(validator, tmp_path, damage):
    result, options = production_fixture(tmp_path)
    options = copy.deepcopy(options)
    if damage == "no-audit":
        options["physical_audit"] = None
    elif damage == "old-audit":
        options["physical_audit"]["equity_sessions"] += 1
    elif damage == "missing-volume":
        options["raw_bars"] = options["raw_bars"].drop(columns="volume")
    elif damage == "missing-actions":
        options["source_actions"] = None
    else:
        options["physical_audit"]["independent_price_check"]["participation_check"]["status"] = "unavailable"
    checked = validator.validate_satellite(result, result, result["native_events"], **options)
    assert not checked["all_passed"]


@pytest.mark.parametrize("unpriced", [False, True])
def test_unsubmitted_stock_reduction_is_required_even_without_physical_sell(validator, tmp_path, unpriced):
    result, options = production_fixture(tmp_path, "low_touch", real_stock=True,
        blocked_exit=not unpriced, unpriced_exit=unpriced)
    checked = validator.validate_satellite(result, result, result["native_events"], **options)
    assert checked["all_passed"], checked["issues"][:15]
    reason = "stock-plan-price-unresolved" if unpriced else "original-stock-gate"
    selected = result["target_intents"].skip_reason.eq(reason)
    assert selected.any()
    damaged = copy.deepcopy(result)
    day = damaged["target_intents"].loc[selected, "trade_date"].iloc[0]
    damaged["target_intents"] = damaged["target_intents"][~selected].copy()
    gate = damaged["execution_gates"].trade_date.eq(day)
    damaged["execution_gates"].loc[gate, "buys_blocked"] = False
    for index in damaged["execution_gates"].index[gate]:
        damaged["execution_gates"].at[index, "unfinished_reductions"] = []
    rejected = validator.validate_satellite(damaged, damaged, damaged["native_events"], **options)
    assert not rejected["all_passed"]
    assert "execution-gate-derived" in {issue["code"] for issue in rejected["issues"]}


def test_retained_old_stock_with_incomplete_plan_blocks_executable_core_buy_and_independent_tamper(validator,tmp_path):
    result,options=production_fixture(tmp_path,"low_touch",real_stock=True,unpriced_retained=True)
    checked=validator.validate_satellite(result,result,result["native_events"],**options)
    assert checked["all_passed"],checked["issues"][:20]
    incomplete=result["stock_signal_targets"].query("pending and data_ok and not has_current_targets")
    assert not incomplete.empty
    day=incomplete.trade_date.iloc[0]
    names={code[:6] for code in incomplete.iloc[0].names}
    old=result["sleeve_holdings"].query("trade_date == @day and sleeve == 'satellite'")
    assert not old.empty and all(symbol[2:] in names for symbol in old.symbol)
    assert result["execution_gates"].set_index("trade_date").loc[day].buys_blocked
    assert result["trades"].query("trade_date == @day and side == 'buy'").empty
    # 原2日重试仍在；次日股票目标可定后，真实核心补仓得以执行。
    next_day=options["full_calendar"][options["full_calendar"].get_loc(day)+1]
    core_codes=["SH510300","SH511010","SH518880"]
    assert not result["trades"].query("trade_date == @next_day and side == 'buy' and symbol in @core_codes").empty
    damaged=copy.deepcopy(result)
    targeted=damaged["target_intents"].trade_date.eq(day)&damaged["target_intents"].skip_reason.eq("stock-plan-incomplete")
    assert targeted.any()
    damaged["target_intents"]=damaged["target_intents"][~targeted].copy()
    for index in damaged["execution_gates"].index[damaged["execution_gates"].trade_date.eq(day)]:
        damaged["execution_gates"].at[index,"buys_blocked"]=False
        damaged["execution_gates"].at[index,"unfinished_reductions"]=[]
    rejected=validator.validate_satellite(damaged,damaged,damaged["native_events"],**options)
    assert not rejected["all_passed"]
    assert "execution-gate-derived" in {issue["code"] for issue in rejected["issues"]}
    path=write_audit_bundle(result,tmp_path/"retained-portable")
    portable=validator.validate_satellite(path.parent,path.parent,path,**options)
    assert portable["all_passed"],portable["issues"][:20]


def test_independent_gate_rejects_legacy_core_buy_while_stock_plan_is_incomplete(validator,tmp_path):
    result,options=production_fixture(tmp_path,"low_touch",real_stock=True,unpriced_retained=True,unsafe_incomplete_gate=True)
    incomplete=result["stock_signal_targets"].query("pending and data_ok and not has_current_targets")
    day=incomplete.trade_date.iloc[0]
    assert not result["trades"].query("trade_date == @day and side == 'buy'").empty
    rejected=validator.validate_satellite(result,result,result["native_events"],**options)
    assert not rejected["all_passed"]
    assert "global-failed-sell-no-buys" in {issue["code"] for issue in rejected["issues"]}


def test_incomplete_stock_plan_without_stock_holdings_does_not_block_h1(validator,tmp_path):
    result,options=production_fixture(tmp_path,"low_touch",real_stock=True,unpriced_initial=True)
    checked=validator.validate_satellite(result,result,result["native_events"],**options)
    assert checked["all_passed"],checked["issues"][:20]
    day=result["equity"].trade_date.iloc[0]
    snapshot=result["stock_signal_targets"].iloc[0]
    assert snapshot.pending and snapshot.target_shares is None
    assert result["sleeve_holdings"].query("trade_date == @day and sleeve == 'satellite'").empty
    assert not result["execution_gates"].set_index("trade_date").loc[day].buys_blocked
    buys=result["trades"].query("trade_date == @day and side == 'buy'")
    assert not buys.empty and buys.symbol.isin(["SH510300","SH511010","SH518880"]).all()


def test_funding_cannot_omit_blocked_donor_or_change_fixed_symbol_order(validator, tmp_path):
    result, options = production_fixture(tmp_path, rising=ETF, hard_funding=True)
    checked = validator.validate_satellite(result, result, result["native_events"], **options)
    assert checked["all_passed"], checked["issues"][:15]
    rows = result["funding_plans"].H.gt(0)
    assert "SH510500" in set(result["funding_plans"].loc[rows, "symbol"])
    omitted = copy.deepcopy(result)
    omitted["funding_plans"] = omitted["funding_plans"][~(rows & omitted["funding_plans"].symbol.eq("SH510500"))].copy()
    failed = validator.validate_satellite(omitted, omitted, omitted["native_events"], **options)
    assert "funding-all-donors" in {issue["code"] for issue in failed["issues"]}
    reversed_plan = copy.deepcopy(result)
    reversed_plan["funding_plans"] = pd.concat([reversed_plan["funding_plans"][~rows], reversed_plan["funding_plans"][rows].iloc[::-1]], ignore_index=True)
    failed = validator.validate_satellite(reversed_plan, reversed_plan, reversed_plan["native_events"], **options)
    assert "funding-all-donors" in {issue["code"] for issue in failed["issues"]}


def test_future_raw_prices_cannot_change_a_complete_earlier_audit_prefix(validator, tmp_path):
    result, options = production_fixture(tmp_path, "low_touch", real_stock=True, combined_events=True)
    cutoff = options["full_calendar"][34]
    prefix = {}
    for name, value in result.items():
        if isinstance(value, pd.DataFrame):
            frame = value.copy(deep=True)
            if "trade_date" in frame:
                frame = frame[frame.trade_date.isna() | frame.trade_date.lt(cutoff)].copy()
            if name in {"share_credit_inputs", "share_credits"}:
                frame = frame[frame.credit_date.lt(cutoff)].copy()
            prefix[name] = frame
    prefix["native_events"] = [copy.deepcopy(event) for event in result["native_events"]
        if pd.isna(event["trade_date"]) or event["trade_date"] < cutoff]
    h1_path = HERE.parent/"personal-active-quant/h1_validate.py"
    spec = importlib.util.spec_from_file_location("prefix_physical_independent", h1_path)
    h1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(h1)
    folder = tmp_path/"prefix-physical"
    folder.mkdir()
    for name in ("equity", "cash", "orders", "trades", "holdings", "actions", "receivables", "lifecycle", "instrument_rules", "share_credit_inputs", "share_credits"):
        if name in prefix:
            prefix[name].to_csv(folder/(name+".csv"), index=False)
    context = dict(contract="amihud-low-touch-satellite-capital", mode="low_touch", native_events=prefix["native_events"],
        **{name: prefix[name] for name in ("target_intents", "funding_plans", "stock_signal_targets", "capital_plans")})
    physical = h1.validate_account(folder, parameters=options["parameters"], instrument_overrides=options["instrument_overrides"],
        execution_context=context, raw_bars=options["raw_bars"], source_actions=options["source_actions"], require_full=True)
    assert physical["all_passed"], physical["issues"]
    earlier = dict(options, physical_audit=physical)
    first = validator.validate_satellite(prefix, prefix, prefix["native_events"], **earlier)
    changed = options["raw_bars"].copy()
    changed.loc[changed.trade_date.ge(cutoff), ["open", "close"]] = 999.
    second = validator.validate_satellite(prefix, prefix, prefix["native_events"], **dict(earlier, raw_bars=changed))
    assert first["all_passed"], first["issues"][:15]
    assert first == second


def test_registered_smallcap_daily_retry_fold_and_completion_are_independently_validated(validator, tmp_path):
    result, options = production_fixture(tmp_path, market_weights={"SH512100": .99}, smallcap_event=True)
    checked = validator.validate_satellite(result, result, result["native_events"], **options)
    assert checked["all_passed"], checked["issues"][:20]
    plans = result["capital_plans"].query("sleeve == 'satellite'")
    assert plans.status.eq("unit-adjustment").any()
    assert plans.status.eq("completed").any()
    assert result["orders"].query("symbol == 'SH512100'").trade_date.nunique() > 3
    halt = result["trades"].trade_date.eq(pd.Timestamp("2022-09-02")) & result["trades"].symbol.eq("SH512100")
    assert not halt.any()
    path = write_audit_bundle(result, tmp_path/"smallcap-portable")
    portable = validator.validate_satellite(path.parent, path.parent, path, **options)
    assert portable["all_passed"], portable["issues"][:20]
    damaged = copy.deepcopy(result)
    unit = damaged["capital_plans"].status.eq("unit-adjustment")
    for index in damaged["capital_plans"].index[unit]:
        targets = dict(damaged["capital_plans"].at[index, "target_shares"])
        targets["SH512100"] += 1
        damaged["capital_plans"].at[index, "target_shares"] = targets
    rejected = validator.validate_satellite(damaged, damaged, damaged["native_events"], **options)
    assert "persistent-unit-economic-target" in {issue["code"] for issue in rejected["issues"]}
    wrong_declaration = dict(options, market_weights={"SH510300": .693, "SH510500": .297})
    rejected = validator.validate_satellite(result, result, result["native_events"], **wrong_declaration)
    assert not rejected["all_passed"]


def test_nominal_prepare_priming_retains_declared_anchor_without_cash_or_profit_history(validator, tmp_path):
    result, options = production_fixture(tmp_path, "low_touch", real_stock=True, signal_origin_index=21)
    checked = validator.validate_satellite(result, result, result["native_events"], **options)
    assert checked["all_passed"], checked["issues"][:20]
    assert 0 < len(result["signal_priming"]) <= 30
    assert result["signal_priming"].nominal_cash.eq(200000.).all()
    path = write_audit_bundle(result, tmp_path/"priming-portable")
    portable = validator.validate_satellite(path.parent, path.parent, path, **options)
    assert portable["all_passed"], portable["issues"][:20]
    wrong = dict(options, signal_origin=options["full_calendar"][70])
    rejected = validator.validate_satellite(result, result, result["native_events"], **wrong)
    assert "priming-calendar-coverage" in {issue["code"] for issue in rejected["issues"]}
    damaged = copy.deepcopy(result)
    damaged["signal_priming"].loc[damaged["signal_priming"].index[0], "portfolio_pnl_reads"] = 1
    rejected = validator.validate_satellite(damaged, damaged, damaged["native_events"], **options)
    assert "priming-nominal-source" in {issue["code"] for issue in rejected["issues"]}
