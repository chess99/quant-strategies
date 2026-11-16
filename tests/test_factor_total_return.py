"""毛收盘总收益指数的经济权益、因果时点与断点，不验证账户成交。"""

import numpy as np
import pandas as pd
import pytest

from quant_research.factors.total_return import build_total_return


SYMBOL = "SH600000"
TZ = "Asia/Shanghai"
DATES = pd.bdate_range("2024-01-04", periods=7)


def bars(prices=(10., 11., 12., 13., 14., 15., 16.)):
    return pd.DataFrame(dict(symbol=SYMBOL, trade_date=DATES, raw_close=prices,
        available_at=DATES.tz_localize(TZ) + pd.Timedelta(hours=16),
        adjusted_close_proxy=np.arange(7) + 9000., factor=123.))


def action(**changes):
    row = dict(symbol=SYMBOL, ex_date=DATES[2], record_date=DATES[1],
        cash_per_share=1., share_multiplier=1., source_ref="synthetic-audited-action")
    row.update(changes)
    return row


def build(*, prices=None, actions=(), unresolved=(), lifecycle=(), quotes=None):
    return build_total_return(bars() if quotes is None and prices is None else
        bars(prices) if quotes is None else quotes, DATES,
        actions=actions, unresolved=unresolved, lifecycle=lifecycle)


def test_raw_close_only_and_complete_calendar_with_explicit_gross_reinvestment_convention():
    result = build()
    assert result.frame.trade_date.tolist() == list(DATES)
    assert result.frame.total_return_close.tolist() == [100., 110., 120., 130., 140., 150., 160.]
    assert result.frame.status.eq("ok").all()
    assert result.frame.segment_id.tolist() == [1]*7
    assert result.source_audit["convention"] == "gross-close-to-close-dividend-reinvestment"
    assert not result.source_audit["vendor_adjustment_factor_used"]
    assert result.source_audit["actions_declared_complete_by_caller"]


def test_cash_and_stock_distributions_remove_mechanical_price_drops():
    result = build(prices=(10., 10., 9., 9.9, 4.95, 5.445, 5.445), actions=[
        action(), action(ex_date=DATES[4], record_date=DATES[3],
                         cash_per_share=0., share_multiplier=2.)])
    np.testing.assert_allclose(result.frame.total_return_close,
        [100., 100., 100., 110., 110., 121., 121.])


def test_cash_reinvestment_is_not_the_unreinvested_label_wealth():
    result = build(prices=(10., 10., 9., 9.9, 8.9, 8.9, 8.9), actions=[action(),
        action(ex_date=DATES[4], record_date=DATES[3])])
    assert result.frame.total_return_close.iloc[-1] == pytest.approx(110.)
    # 未再投资账户仍有原来一股及现金2元，财富为初始的109%。
    assert (8.9 + 2.) / 10. * 100. == pytest.approx(109.)
    assert result.source_audit["account_return"] is False


def test_unknown_or_locked_share_availability_and_pay_dates_do_not_gate_economic_index():
    rows = [action(cash_per_share=0., share_multiplier=2.,
                   share_available_date=None, pay_date=None)]
    result = build(prices=(10., 10., 5., 5., 5., 5., 5.), actions=rows)
    assert result.frame.total_return_close.eq(100.).all()
    assert result.source_audit["action_audit"][0]["share_availability"] == "unknown"
    rows[0]["share_available_date"] = DATES[-1]
    assert build(prices=(10., 10., 5., 5., 5., 5., 5.), actions=rows).frame.status.eq("ok").all()


@pytest.mark.parametrize("field,value", [
    ("eligibility_no_acquisition_window", {"start": "2023-01-01", "end": "2023-02-01"}),
    ("eligibility_model_scope", "ordinary-account"),
    ("eligibility_additional_conditions", []),
    ("eligibility_conditions", "not-affiliated"),
    ("frozen_schedule_scope_proof", {"approved": True}),
    ("frozen_scope_proof", {"approved": True}),
    ("conditional_entitlement", True),
])
def test_personal_eligibility_proofs_never_authorize_market_wide_multipliers(field, value):
    frame = build(actions=[action(**{field: value})]).frame
    assert pd.isna(frame.total_return_close.iloc[2])
    assert "conditional_entitlement_not_market_wide" in frame.reason_codes.iloc[2]
    assert frame.total_return_close.iloc[3] == 100.
    assert frame.segment_id.iloc[3] == 2


def test_sparse_null_condition_fields_do_not_recreate_the_ordinary_action_bug():
    row = action(eligibility_no_acquisition_window=None, eligibility_conditions=np.nan,
                 conditional_entitlement=False)
    assert build(actions=[row]).frame.status.eq("ok").all()
    assert build(actions=pd.DataFrame([row])).frame.status.eq("ok").all()
    row["conditional_entitlement"] = True
    assert build(actions=[row]).frame.status.iloc[2] == "blocked"


@pytest.mark.parametrize("changes,reason", [
    ({"cash_per_share": None}, "unknown_or_invalid_cash"),
    ({"cash_per_share": -1.}, "unknown_or_invalid_cash"),
    ({"cash_per_share": True}, "unknown_or_invalid_cash"),
    ({"share_multiplier": None}, "unknown_or_invalid_multiplier"),
    ({"share_multiplier": 0.}, "unknown_or_invalid_multiplier"),
    ({"action_type": "rights_issue"}, "unsupported_action_type"),
    ({"source_ref": None}, "missing_action_source"),
    ({"record_date": None}, "unknown_record_date"),
])
def test_unknown_economic_terms_leave_a_nan_break_without_zero_or_one_defaults(changes, reason):
    frame = build(actions=[action(**changes)]).frame
    assert frame.status.iloc[2] == "blocked"
    assert reason in frame.reason_codes.iloc[2]
    assert pd.isna(frame.total_return_close.iloc[2])
    assert frame.total_return_close.iloc[3] == 100.
    assert frame.segment_id.iloc[1] != frame.segment_id.iloc[3]


def test_null_kind_is_ordinary_and_record_date_is_previous_trading_session_not_calendar_day():
    # 周一除息的登记日是上周五。
    assert DATES[2].dayofweek == 0
    assert build(actions=[action(action_type=None)]).frame.status.eq("ok").all()
    frame = build(actions=[action(ex_date=DATES[3], record_date=DATES[0])]).frame
    assert frame.status.iloc[1:4].eq("blocked").all()
    assert "record_not_previous_session" in frame.reason_codes.iloc[1]
    assert frame.total_return_close.iloc[4] == 100.


def test_missing_or_invalid_raw_close_keeps_grid_and_restarts_without_spanning_gap():
    quotes = bars().drop(index=2)
    quotes.loc[quotes.trade_date.eq(DATES[4]), "raw_close"] = 0.
    frame = build(quotes=quotes).frame
    assert len(frame) == 7
    assert frame.status.iloc[[2, 4]].eq("blocked").all()
    assert frame.total_return_close.iloc[[2, 4]].isna().all()
    assert frame.total_return_close.iloc[[3, 5]].eq(100.).all()
    assert frame.segment_id.iloc[[0, 3, 5]].tolist() == [1, 2, 3]
    assert frame.total_return_close.pct_change(fill_method=None).iloc[[2, 3, 4, 5]].isna().all()


def test_broken_price_availability_is_not_silently_replaced_by_an_assumption():
    quotes = bars()
    quotes.loc[2, "available_at"] = pd.NaT
    frame = build(quotes=quotes).frame
    assert frame.status.iloc[2] == "blocked"
    assert "missing_price_available_at" in frame.reason_codes.iloc[2]
    quotes.loc[2, "available_at"] = DATES[2].tz_localize(TZ) + pd.Timedelta(hours=14)
    with pytest.raises(ValueError, match="before.*close"):
        build(quotes=quotes)


def test_missing_publication_uses_ex_day_16h_b_assumption_and_audits_it():
    result = build(actions=[action(source_publication_date=None)])
    audit = result.source_audit["action_audit"][0]
    assert audit["publication_timing"] == "ex-day-16h-implemented-batch-assumption"
    assert audit["timing_quality"] == "B"
    assert result.frame.available_at.iloc[2] == DATES[2].tz_localize(TZ) + pd.Timedelta(hours=16)


def test_actual_publication_time_is_respected_and_date_only_is_end_of_day():
    result = build(actions=[action(source_publication_at="2024-01-08T20:00:00+08:00")])
    assert result.frame.available_at.iloc[2] == pd.Timestamp("2024-01-08T20:00:00+08:00")
    assert result.frame.available_at.iloc[3] >= result.frame.available_at.iloc[2]
    result = build(actions=[action(source_publication_date="2024-01-08")])
    assert result.frame.available_at.iloc[2] == (
        DATES[2].tz_localize(TZ) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1))


def test_future_publication_does_not_retroactively_fill_ex_day_or_use_late_cash():
    rows = [action(source_publication_date="2024-01-10")]
    one = build(actions=rows).frame
    rows[0]["cash_per_share"] = 999999.
    two = build(actions=rows).frame
    pd.testing.assert_frame_equal(one, two)
    assert one.status.iloc[2] == "blocked"
    assert "action_source_not_known_on_ex_date" in one.reason_codes.iloc[2]
    assert one.total_return_close.iloc[3] == 100.


def test_multiple_actions_on_same_date_are_ambiguous_not_sequentially_compounded():
    frame = build(actions=[action(), action(cash_per_share=2.)]).frame
    assert "duplicate_action_date" in frame.reason_codes.iloc[2]
    assert pd.isna(frame.total_return_close.iloc[2])


def test_unresolved_known_ex_breaks_one_point_and_execution_only_reasons_do_not_gate():
    unresolved = [dict(symbol=SYMBOL, ex_date=DATES[2], reasons=["unknown-gross-cash"])]
    frame = build(unresolved=unresolved).frame
    assert frame.status.iloc[2] == "blocked"
    assert "unresolved_action_terms" in frame.reason_codes.iloc[2]
    assert frame.total_return_close.iloc[3] == 100.
    unresolved[0]["reasons"] = ["missing-pay-date", "missing-share-available-date"]
    assert build(unresolved=unresolved).frame.status.eq("ok").all()


def test_no_official_ex_uses_record_qualification_break_and_never_vendor_effective_date():
    result = build(unresolved=[dict(symbol=SYMBOL, ex_date=DATES[5], record_date=DATES[1],
        reasons=["unknown-terms"], known_source_evidence={"no_ex_rights": True,
            "dates": {"official_ex_date": None}})])
    frame = result.frame
    assert frame.status.iloc[2] == "blocked"
    assert "unknown_action_effective_date" in frame.reason_codes.iloc[2]
    assert frame.total_return_close.iloc[3] == 100.
    assert frame.status.iloc[5] == "ok"
    assert result.source_audit["record_break_convention"] == "fresh-post-record-unit-new-segment"


def test_unlocated_economic_uncertainty_blocks_all_and_explicit_scope_blocks_its_interval():
    frame = build(unresolved=[dict(symbol=SYMBOL, reasons=["unknown-terms"])]).frame
    assert frame.status.eq("blocked").all()
    assert frame.total_return_close.isna().all()
    frame = build(unresolved=[dict(symbol=SYMBOL, reasons=["unknown-terms"],
        scope_start=DATES[2], scope_end=DATES[4])]).frame
    assert frame.status.iloc[2:5].eq("blocked").all()
    assert frame.status.iloc[[0, 1, 5, 6]].eq("ok").all()
    assert frame.total_return_close.iloc[5] == 100.


def test_lifecycle_never_invents_recovery_or_code_continuity():
    result = build(lifecycle=[dict(symbol=SYMBOL, event_date=DATES[3],
        last_quote_date=DATES[1], resolution_status="unresolved", canonical_symbol="SH999999")])
    assert result.frame.status.iloc[:2].eq("ok").all()
    assert result.frame.status.iloc[2:].eq("blocked").all()
    assert "unresolved_lifecycle" in result.frame.reason_codes.iloc[2]
    assert result.frame.total_return_close.iloc[2:].isna().all()
    assert build(lifecycle=[dict(symbol=SYMBOL)]).frame.status.eq("blocked").all()


def test_future_events_and_other_symbols_do_not_change_earlier_values():
    before = build().frame.iloc[:3]
    after = build(actions=[action(ex_date=DATES[5], record_date=DATES[4]),
        action(symbol="SZ000001", ex_date=DATES[1], record_date=DATES[0])]).frame.iloc[:3]
    pd.testing.assert_frame_equal(before, after)


@pytest.mark.parametrize("damage", ["duplicate", "outside", "multi-symbol", "calendar"])
def test_invalid_grid_is_rejected_instead_of_hidden_row_selection(damage):
    quotes = bars()
    dates = DATES
    if damage == "duplicate":
        quotes = pd.concat([quotes, quotes.iloc[[0]]], ignore_index=True)
    elif damage == "outside":
        quotes.loc[0, "trade_date"] = DATES[0] - pd.Timedelta(days=1)
    elif damage == "multi-symbol":
        quotes.loc[0, "symbol"] = "SZ000001"
    else:
        dates = DATES.append(DATES[:1])
    with pytest.raises(ValueError):
        build_total_return(quotes, dates)
