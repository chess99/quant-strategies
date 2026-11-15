"""毛预测标签的时间、权益与覆盖合同；不运行策略账户。"""

import numpy as np
import pandas as pd
import pytest

from quant_research.factors.labels import build_forward_labels


CALENDAR = pd.bdate_range("2024-01-01", "2024-04-30")


def bars(symbols=("SH600000",), *, price=10.0):
    return pd.DataFrame([
        dict(symbol=symbol, trade_date=date, open=price, close=price, volume=0.0)
        for symbol in symbols for date in CALENDAR
    ])


def action(ex_date="2024-01-03", record_date="2024-01-02", **changes):
    result = dict(symbol="SH600000", ex_date=ex_date, record_date=record_date,
                  cash_per_share=0.0, share_multiplier=1.0,
                  source_ref="https://example.org/audited-distribution")
    result.update(changes)
    return result


def labels(*, prices=None, actions=None, lifecycle_events=None,
           observations=("2024-01-01",), symbols=("SH600000",),
           horizons=(3,), as_of="2024-04-30", calendar=CALENDAR, investor_scope=None):
    optional = {} if investor_scope is None else {"investor_scope": investor_scope}
    return build_forward_labels(
        bars() if prices is None else prices, calendar, observations, symbols,
        horizons=horizons, actions=actions, lifecycle_events=lifecycle_events,
        as_of=as_of, **optional,
    )


def test_open_to_open_horizon_and_shanghai_decision_cutoff():
    prices = bars()
    prices.loc[prices.trade_date.eq("2024-01-05"), "open"] = 100.0
    prices.loc[prices.trade_date.eq("2024-01-08"), "open"] = 130.0
    row = labels(prices=prices, observations=("2024-01-04",), horizons=(1,)).iloc[0]
    assert row.forecast_date == pd.Timestamp("2024-01-04")
    assert row.decision_at == pd.Timestamp("2024-01-05", tz="Asia/Shanghai")
    assert row.label_start == pd.Timestamp("2024-01-05 09:30", tz="Asia/Shanghai")
    assert row.label_end == pd.Timestamp("2024-01-08 09:30", tz="Asia/Shanghai")
    assert row.label_start > row.decision_at
    assert row.status == "ok" and row.matured
    assert row.gross_return == pytest.approx(0.3)
    assert row.exit_tradability == "price_only"


def test_cash_is_not_reinvested_and_shares_follow_documented_distributions():
    prices = bars()
    prices.loc[prices.trade_date.eq("2024-01-05"), "open"] = 6.0
    events = [
        action(cash_per_share=0.5, pay_date="2024-01-10"),
        action("2024-01-04", "2024-01-03", share_multiplier=2.0,
               share_available_date="2024-01-04"),
        action("2024-01-05", "2024-01-04", cash_per_share=0.2),
    ]
    row = labels(prices=prices, actions=events).iloc[0]
    assert row.status == "ok"
    assert row.ending_shares == pytest.approx(2.0)
    assert row.gross_cash_entitlement == pytest.approx(0.9)
    assert row.gross_return == pytest.approx((2 * 6 + 0.9) / 10 - 1)


def test_entry_day_ex_rights_belong_to_prior_holder_and_exit_day_rights_are_included():
    prices = bars()
    prices.loc[prices.trade_date.eq("2024-01-05"), "open"] = 4.0
    events = [
        action("2024-01-02", "2024-01-01", cash_per_share=100.0,
               share_multiplier=3.0, share_available_date="2024-01-02"),
        action("2024-01-05", "2024-01-04", cash_per_share=1.0,
               share_multiplier=2.0, share_available_date="2024-01-05"),
    ]
    row = labels(prices=prices, actions=events).iloc[0]
    assert row.status == "ok"
    assert row.ending_shares == 2.0
    assert row.gross_cash_entitlement == 1.0
    assert row.gross_return == pytest.approx(-0.1)


def test_record_date_qualifies_actual_unit_holdings_not_ex_date_holdings():
    events = [
        action("2024-01-03", "2024-01-02", share_multiplier=2.0,
               share_available_date="2024-01-03"),
        action("2024-01-04", "2024-01-02", cash_per_share=1.0),
    ]
    row = labels(actions=events).iloc[0]
    assert row.status == "ok"
    assert row.ending_shares == 2.0
    assert row.gross_cash_entitlement == 1.0
    assert row.gross_return == pytest.approx(1.1)


def test_record_before_entry_has_no_entitlement_even_when_ex_date_is_inside_window():
    row = labels(actions=[action(record_date="2024-01-01", cash_per_share=2.0)]).iloc[0]
    assert row.status == "ok"
    assert row.gross_cash_entitlement == 0.0
    assert row.gross_return == 0.0


def test_unpaid_cash_is_an_economic_entitlement_not_available_trading_cash():
    row = labels(actions=[action(cash_per_share=1.0)]).iloc[0]
    assert row.status == "ok"
    assert row.gross_return == pytest.approx(0.1)
    assert row.gross_cash_entitlement == 1.0


def test_locked_bonus_units_are_marked_but_never_called_executable_exit():
    row = labels(actions=[action(share_multiplier=1.25,
        share_available_date="2024-01-09")]).iloc[0]
    assert row.status == "ok"
    assert row.ending_shares == pytest.approx(1.25)
    assert row.locked_shares_at_exit == pytest.approx(0.25)
    assert row.exit_tradability == "locked_units"
    assert row.gross_return == pytest.approx(0.25)


@pytest.mark.parametrize("field,value,reason", [
    ("record_date", None, "missing_record_date"),
    ("cash_per_share", None, "invalid_cash_term"),
    ("share_multiplier", None, "invalid_share_term"),
    ("source_ref", None, "missing_action_source"),
    ("ex_date", None, "unknown_action_date"),
])
def test_unresolved_action_terms_are_retained_as_blocked(field, value, reason):
    row = labels(actions=[action(cash_per_share=0.1, **{field: value})]
                 if field != "cash_per_share" else [action(cash_per_share=value)]).iloc[0]
    assert row.status == "blocked" and row.matured
    assert reason in row.reason_codes
    assert np.isnan(row.gross_return)


def test_missing_new_share_availability_preserves_economic_mark_without_assumed_unlock():
    row = labels(actions=[action(share_multiplier=1.2)]).iloc[0]
    assert row.status == "ok"
    assert row.exit_tradability == "availability_unknown"
    assert row.unknown_availability_shares == pytest.approx(0.2)
    assert row.locked_shares_at_exit == 0.0
    assert row.ending_shares == pytest.approx(1.2)
    assert row.gross_return == pytest.approx(0.2)


@pytest.mark.parametrize("available", [None, pd.NaT, np.nan, "", 0, 0.0])
def test_unknown_availability_placeholders_do_not_turn_into_ex_date_or_epoch(available):
    row = labels(actions=[action(share_multiplier=1.2,
                                 share_available_date=available)]).iloc[0]
    assert row.status == "ok" and row.exit_tradability == "availability_unknown"
    assert row.unknown_availability_shares == pytest.approx(0.2)
    assert row.locked_shares_at_exit == 0.0


def test_known_locked_and_unknown_availability_units_are_reported_separately():
    events = [action(share_multiplier=1.2, share_available_date="2024-01-09"),
              action("2024-01-04", "2024-01-03", share_multiplier=1.5)]
    row = labels(actions=events).iloc[0]
    assert row.status == "ok" and row.exit_tradability == "availability_unknown"
    assert row.ending_shares == pytest.approx(1.8)
    assert row.locked_shares_at_exit == pytest.approx(0.2)
    assert row.unknown_availability_shares == pytest.approx(0.6)
    assert row.gross_return == pytest.approx(0.8)


def test_known_lower_lock_survives_consolidation_with_unknown_new_availability():
    events = [action(share_multiplier=1.2, share_available_date="2024-01-09"),
              action("2024-01-04", "2024-01-03", share_multiplier=0.5)]
    row = labels(actions=events).iloc[0]
    assert row.status == "ok" and row.exit_tradability == "availability_unknown"
    assert row.ending_shares == pytest.approx(0.6)
    assert row.locked_shares_at_exit == pytest.approx(0.1)
    assert row.unknown_availability_shares == pytest.approx(0.6)


def test_missing_exit_price_still_blocks_when_only_unlock_is_unknown():
    prices = bars()
    prices = prices[~prices.trade_date.eq("2024-01-05")]
    row = labels(prices=prices, actions=[action(share_multiplier=1.2)]).iloc[0]
    assert row.status == "blocked" and "missing_exit_price" in row.reason_codes
    assert np.isnan(row.gross_return)


@pytest.mark.parametrize("field,reason", [("record_date", "missing_record_date"),
                                         ("ex_date", "unknown_action_date")])
def test_zero_effective_or_record_date_is_not_accepted_as_a_real_1970_date(field, reason):
    row = labels(actions=[action(share_multiplier=1.2, **{field: 0})]).iloc[0]
    assert row.status == "blocked" and reason in row.reason_codes


@pytest.mark.parametrize("field,value,reason", [
    ("record_date", "2024-01-03", "invalid_record_date"),
    ("share_available_date", "2024-01-02", "invalid_share_available_date"),
])
def test_contradictory_event_dates_block(field, value, reason):
    changes = {field: value, "share_multiplier": 1.2}
    if field != "share_available_date":
        changes["share_available_date"] = "2024-01-03"
    row = labels(actions=[action(**changes)]).iloc[0]
    assert row.status == "blocked" and reason in row.reason_codes


def test_actions_after_exit_do_not_change_earlier_label():
    row = labels(actions=[action("2024-01-08", "2024-01-05",
                                cash_per_share=None)]).iloc[0]
    assert row.status == "ok" and row.gross_return == 0.0


def test_duplicate_action_not_silently_added_or_deduplicated():
    row = labels(actions=[action(cash_per_share=0.2), action(cash_per_share=0.2)]).iloc[0]
    assert row.status == "blocked"
    assert "duplicate_action_date" in row.reason_codes


def test_missing_optional_action_kind_in_a_dataframe_is_not_an_unknown_term():
    events = pd.DataFrame([action(cash_per_share=1.0),
        action("2024-01-04", "2024-01-03", cash_per_share=0.1, kind="cash_dividend")])
    row = labels(actions=events).iloc[0]
    assert row.status == "ok"
    assert row.gross_cash_entitlement == pytest.approx(1.1)


def test_all_requests_survive_missing_quotes_and_future_horizons():
    prices = bars(("SH600000",))
    result = labels(prices=prices, observations=("2024-01-01", "2024-04-29"),
                    symbols=("SH600000", "SZ000001"), horizons=(3, 60))
    assert len(result) == 8
    assert set(result.status) == {"ok", "blocked", "not_matured"}
    missing = result[result.symbol.eq("SZ000001") & result.forecast_date.eq("2024-01-01")
                     & result.horizon.eq(3)].iloc[0]
    assert "missing_entry_price" in missing.reason_codes
    assert "missing_exit_price" in missing.reason_codes
    assert missing.matured and np.isnan(missing.gross_return)


def test_missing_exit_is_neither_forward_filled_nor_moved_to_next_quote():
    prices = bars()
    prices = prices[~prices.trade_date.eq("2024-01-05")]
    row = labels(prices=prices).iloc[0]
    assert row.label_end == pd.Timestamp("2024-01-05 09:30", tz="Asia/Shanghai")
    assert row.status == "blocked" and "missing_exit_price" in row.reason_codes
    assert np.isnan(row.gross_return)


@pytest.mark.parametrize("price", [0.0, -1.0, np.nan, np.inf])
def test_nonpositive_or_nonfinite_price_does_not_become_zero_return(price):
    prices = bars()
    prices.loc[prices.trade_date.eq("2024-01-05"), "open"] = price
    row = labels(prices=prices).iloc[0]
    assert row.status == "blocked" and "invalid_exit_price" in row.reason_codes
    assert np.isnan(row.gross_return)


def test_numerically_overflowing_return_is_blocked():
    prices = bars()
    prices.loc[prices.trade_date.eq("2024-01-02"), "open"] = np.nextafter(0.0, 1.0)
    row = labels(prices=prices).iloc[0]
    assert row.status == "blocked"
    assert "nonfinite_label_value" in row.reason_codes
    assert np.isnan(row.gross_return)


def test_duplicate_quote_blocks_only_affected_request():
    prices = bars(("SH600000", "SZ000001"))
    duplicate = prices[prices.symbol.eq("SH600000") & prices.trade_date.eq("2024-01-05")]
    result = labels(prices=pd.concat([prices, duplicate]), symbols=("SH600000", "SZ000001"))
    by_symbol = result.set_index("symbol")
    assert by_symbol.loc["SH600000", "status"] == "blocked"
    assert "duplicate_exit_quote" in by_symbol.loc["SH600000", "reason_codes"]
    assert by_symbol.loc["SZ000001", "status"] == "ok"


def test_asof_maturity_does_not_leak_loaded_future_prices():
    prices = bars()
    prices.loc[prices.trade_date.eq("2024-01-05"), "open"] = 1000.0
    row = labels(prices=prices, as_of="2024-01-04").iloc[0]
    assert row.status == "not_matured" and not row.matured
    assert row.as_of == pd.Timestamp("2024-01-04 23:59:59.999999999", tz="Asia/Shanghai")
    assert row.label_end == pd.Timestamp("2024-01-05 09:30", tz="Asia/Shanghai")
    assert np.isnan(row.exit_price) and np.isnan(row.gross_return)


@pytest.mark.parametrize("cutoff,matured", [
    ("2024-01-05 09:29:59", False),
    ("2024-01-05 09:30:00", False),
    ("2024-01-05 09:30:00.000000001", True),
    ("2024-01-05 09:31:00", True),
    (pd.Timestamp("2024-01-05 01:29:59", tz="UTC"), False),
    (pd.Timestamp("2024-01-05 01:31:00", tz="UTC"), True),
])
def test_exit_open_is_not_mature_before_its_actual_timestamp(cutoff, matured):
    row = labels(as_of=cutoff).iloc[0]
    assert row.matured == matured
    assert row.status == ("ok" if matured else "not_matured")
    assert row.as_of == (pd.Timestamp(cutoff).tz_localize("Asia/Shanghai")
                         if pd.Timestamp(cutoff).tzinfo is None
                         else pd.Timestamp(cutoff).tz_convert("Asia/Shanghai"))


def test_date_only_cutoff_means_end_of_day_but_midnight_timestamp_remains_midnight():
    date_only = labels(as_of="2024-01-05").iloc[0]
    midnight = labels(as_of=pd.Timestamp("2024-01-05")).iloc[0]
    assert date_only.status == "ok"
    assert date_only.as_of == pd.Timestamp("2024-01-05 23:59:59.999999999", tz="Asia/Shanghai")
    assert midnight.status == "not_matured"
    assert midnight.as_of == pd.Timestamp("2024-01-05 00:00", tz="Asia/Shanghai")


@pytest.mark.parametrize("kind", ["share-exchange", "delisting", "unknown-exit"])
def test_lifecycle_paths_block_instead_of_zero_recovery(kind):
    row = labels(lifecycle_events=[dict(symbol="SH600000", event_date="2024-01-04",
                                       kind=kind)]).iloc[0]
    assert row.status == "blocked" and "unresolved_lifecycle" in row.reason_codes
    assert np.isnan(row.gross_return)


def test_lifecycle_without_known_event_date_is_not_silently_ignored():
    row = labels(lifecycle_events=[dict(symbol="SH600000", kind="unknown-exit")]).iloc[0]
    assert row.status == "blocked" and "unknown_lifecycle_date" in row.reason_codes


def test_natural_next_day_decision_handles_weekends_without_moving_entry():
    row = labels(observations=("2024-01-05",), horizons=(1,)).iloc[0]
    assert row.decision_at == pd.Timestamp("2024-01-06", tz="Asia/Shanghai")
    assert row.label_start == pd.Timestamp("2024-01-08 09:30", tz="Asia/Shanghai")
    assert row.label_end == pd.Timestamp("2024-01-09 09:30", tz="Asia/Shanghai")


def test_invalid_observation_is_a_retained_blocked_row():
    row = labels(observations=("2024-01-06",)).iloc[0]
    assert row.status == "blocked" and "observation_not_in_calendar" in row.reason_codes
    assert pd.isna(row.label_start) and pd.isna(row.label_end)


@pytest.mark.parametrize("changes", [
    dict(horizons=(0,)), dict(horizons=(1.5,)), dict(horizons=(True,)),
    dict(observations=("2024-01-01", "2024-01-01")),
    dict(symbols=("SH600000", "SH600000")),
    dict(calendar=CALENDAR[::-1]),
])
def test_ambiguous_requests_or_calendar_are_rejected(changes):
    with pytest.raises(ValueError):
        labels(**changes)


def test_empty_request_preserves_output_schema():
    result = labels(symbols=())
    assert result.empty
    assert {"forecast_date", "decision_at", "label_start", "label_end", "as_of",
            "status", "matured", "reason_codes", "gross_return"}.issubset(result.columns)


INVESTOR_SCOPE = "ordinary-unaffiliated-secondary-market-no-external-transfers"


def conditional_action(**changes):
    event = action("2024-01-05", "2024-01-04", share_multiplier=2.0,
        share_available_date="2024-01-05",
        eligibility_no_acquisition_window={"start": "2024-01-03", "end": "2024-01-04"})
    event.update(changes)
    return event


def test_conditional_action_requires_investor_scope_even_when_unit_entry_precedes_window():
    event = conditional_action(frozen_schedule_scope_proof={
        "possible_window_buys": 0, "covered_case_labels": 168})
    row = labels(actions=[event]).iloc[0]
    assert row.status == "blocked"
    assert row.conditional_check == "blocked"
    assert "conditional_investor_scope_unproven" in row.reason_codes
    assert np.isnan(row.gross_return)


def test_conditional_unit_proof_is_recomputed_without_inheriting_old_account_proof():
    row = labels(actions=[conditional_action()], investor_scope=INVESTOR_SCOPE).iloc[0]
    assert row.status == "ok"
    assert row.conditional_check == "proven_unit_entry_before_window"
    assert row.ending_shares == 2.0


def test_proven_conditional_ownership_and_unknown_unlock_are_separate_questions():
    event = conditional_action(share_available_date=None)
    proven = labels(actions=[event], investor_scope=INVESTOR_SCOPE).iloc[0]
    assert proven.status == "ok"
    assert proven.conditional_check == "proven_unit_entry_before_window"
    assert proven.exit_tradability == "availability_unknown"
    assert proven.unknown_availability_shares == 1.0
    unproven = labels(actions=[event]).iloc[0]
    assert unproven.status == "blocked"
    assert "conditional_investor_scope_unproven" in unproven.reason_codes


def test_unknown_no_ex_rights_economic_date_does_not_use_vendor_placeholder_date():
    event = action(ex_date=None, record_date="2024-01-02", share_multiplier=1.05,
                   no_ex_rights=True, vendor_event_date="2024-01-03",
                   economic_effective_date=None, share_available_date=None)
    row = labels(actions=[event]).iloc[0]
    assert row.status == "blocked" and "unknown_action_date" in row.reason_codes
    assert np.isnan(row.gross_return)


@pytest.mark.parametrize("observation", ["2024-01-02", "2024-01-03"])
def test_entry_on_or_inside_excluded_window_is_unproven_not_assumed_ineligible(observation):
    event = conditional_action(frozen_schedule_scope_proof={"possible_window_buys": 0})
    row = labels(observations=(observation,), actions=[event], investor_scope=INVESTOR_SCOPE).iloc[0]
    assert row.status == "blocked" and row.conditional_check == "blocked"
    assert "conditional_entry_not_before_window" in row.reason_codes
    assert np.isnan(row.gross_return)


@pytest.mark.parametrize("window", [
    {}, {"start": "2024-01-03"}, {"start": None, "end": "2024-01-04"},
    {"start": "2024-01-04", "end": "2024-01-03"},
    {"start": "2024-01-03", "end": "2024-01-05"},
])
def test_unknown_or_contradictory_conditional_window_stays_blocked(window):
    row = labels(actions=[conditional_action(eligibility_no_acquisition_window=window)],
                 investor_scope=INVESTOR_SCOPE).iloc[0]
    assert row.status == "blocked" and row.conditional_check == "blocked"
    assert "conditional_window_invalid" in row.reason_codes


def test_extra_unresolved_eligibility_conditions_are_not_ignored():
    row = labels(actions=[conditional_action(eligibility_additional_conditions={
        "investor_class": "unresolved"})], investor_scope=INVESTOR_SCOPE).iloc[0]
    assert row.status == "blocked" and "conditional_terms_unresolved" in row.reason_codes


@pytest.mark.parametrize("value", [None, np.nan])
def test_explicit_unknown_conditional_window_in_record_is_not_an_ordinary_action(value):
    row = labels(actions=[conditional_action(eligibility_no_acquisition_window=value)],
                 investor_scope=INVESTOR_SCOPE).iloc[0]
    assert row.status == "blocked" and row.conditional_check == "blocked"
    assert "conditional_window_invalid" in row.reason_codes


def test_old_frozen_proof_without_source_condition_is_not_treated_as_ordinary_action():
    event = conditional_action(frozen_schedule_scope_proof={"possible_window_buys": 0})
    event.pop("eligibility_no_acquisition_window")
    row = labels(actions=[event], investor_scope=INVESTOR_SCOPE).iloc[0]
    assert row.status == "blocked" and "conditional_window_invalid" in row.reason_codes


def test_explicit_conditional_marker_requires_supported_source_conditions():
    row = labels(actions=[action(conditional_entitlement=True)],
                 investor_scope=INVESTOR_SCOPE).iloc[0]
    assert row.status == "blocked" and "conditional_window_invalid" in row.reason_codes


def test_unknown_investor_scope_cannot_claim_ordinary_holder_entitlement():
    row = labels(actions=[conditional_action()], investor_scope="unknown-holder").iloc[0]
    assert row.status == "blocked" and "conditional_investor_scope_unproven" in row.reason_codes


def test_conditional_proof_does_not_override_unresolved_lifecycle():
    row = labels(actions=[conditional_action()], investor_scope=INVESTOR_SCOPE,
        lifecycle_events=[dict(symbol="SH600000", event_date="2024-01-04", kind="external-transfer")]).iloc[0]
    assert row.status == "blocked" and row.conditional_check == "blocked"
    assert "unresolved_lifecycle" in row.reason_codes


def test_conditional_proof_does_not_override_external_share_inflow_action():
    row = labels(actions=[action(kind="external-transfer"), conditional_action()],
                 investor_scope=INVESTOR_SCOPE).iloc[0]
    assert row.status == "blocked" and "unsupported_action_kind" in row.reason_codes


def test_ordinary_actions_do_not_become_conditional_from_missing_dataframe_metadata():
    events = pd.DataFrame([action(cash_per_share=0.2),
                          conditional_action(symbol="SZ000001")])
    out = labels(prices=bars(("SH600000", "SZ000001")), symbols=("SH600000", "SZ000001"),
                 actions=events).set_index("symbol")
    assert out.loc["SH600000", "status"] == "ok"
    assert out.loc["SH600000", "conditional_check"] == "not_applicable"
    assert out.loc["SH600000", "gross_return"] == pytest.approx(0.02)
    assert out.loc["SZ000001", "status"] == "blocked"
