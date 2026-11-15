"""未解权益只阻断受影响标签，且不能被已有有限收益掩盖。"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


PATH = Path(__file__).resolve().parents[1] / "studies/factor-research/build_gross_inputs.py"


def module():
    spec = importlib.util.spec_from_file_location("factor_gross_inputs_test", PATH)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def labels():
    return pd.DataFrame(dict(symbol=["SH600000"] * 3 + ["SZ000001"],
        label_start=pd.to_datetime(["2020-01-02", "2020-02-03", "2020-03-02", "2020-01-02"])
            .tz_localize("Asia/Shanghai"),
        label_end=pd.to_datetime(["2020-01-31", "2020-02-28", "2020-03-31", "2020-01-31"])
            .tz_localize("Asia/Shanghai"),
        status=["ok"] * 4, reason_codes=[()] * 4, gross_return=[.1] * 4))


def test_dated_economic_conflict_blocks_only_crossing_interval_and_symbol():
    original = labels()
    result = module().gate_unresolved_labels(original, [dict(symbol="SH600000", ex_date="2020-02-10",
        record_date="2020-02-07", reasons=["unknown-amount"])])
    assert result.status.tolist() == ["ok", "blocked", "ok", "ok"]
    assert np.isnan(result.loc[1, "gross_return"])
    assert "unresolved_action_terms" in result.loc[1, "reason_codes"]
    assert original.status.eq("ok").all()


def test_undated_event_uses_known_registration_to_bound_possible_entitlement():
    result = module().gate_unresolved_labels(labels(), [dict(symbol="SH600000", ex_date=None,
        record_date="2020-02-07", reasons=["missing-ex-date"])])
    assert result.status.tolist() == ["ok", "blocked", "ok", "ok"]
    assert "unknown_action_effective_date" in result.loc[1, "reason_codes"]


def test_undated_unbounded_event_is_retained_as_symbol_wide_uncertainty():
    result = module().gate_unresolved_labels(labels(), [dict(symbol="SH600000", ex_date=None,
        record_date=None, reasons=["unknown"])])
    assert result.status.tolist() == ["blocked", "blocked", "blocked", "ok"]


def test_not_matured_and_original_block_reason_are_preserved():
    frame = labels()
    frame.loc[1, "status"] = "not_matured"
    frame.at[1, "reason_codes"] = ("label_not_matured",)
    frame.loc[1, "gross_return"] = np.nan
    result = module().gate_unresolved_labels(frame, [dict(symbol="SH600000", ex_date=None,
        record_date=None, reasons=["unknown"])])
    assert result.loc[1, "status"] == "not_matured"
    assert result.loc[1, "reason_codes"] == ("label_not_matured",)


def test_blocked_label_clears_economic_outputs_not_only_return():
    frame = labels()
    frame["ending_shares"], frame["gross_cash_entitlement"] = 2., 3.
    result = module().gate_unresolved_labels(frame, [dict(symbol="SH600000", ex_date="2020-01-20")])
    assert result.loc[0, ["gross_return", "ending_shares", "gross_cash_entitlement"]].isna().all()


def test_entry_on_ex_date_has_no_preentry_action_and_is_not_blocked():
    result = module().gate_unresolved_labels(labels(), [dict(symbol="SH600000", ex_date="2020-02-03")])
    assert result.status.eq("ok").all()


def test_stable_selection_requires_review_digests_and_exact_base_rows():
    source = dict(original=dict(events=[]), cash=dict(entries=[dict(id="cash")]),
        reorganization=dict(events=[dict(symbol="SH600000", vendor_event_date="2020-01-04",
                                          classification="third-party-capitalization")]))
    actions = [dict(symbol="SH600000", ex_date="2020-01-04", cash_per_share=0., share_multiplier=1.5)]
    result = module().make_selection(source, actions, base_revision_keys=[("SH600000", "2020-01-04")])
    assert result["reviews"]["cash"]["allowed_entry_ids"] == ["cash"]
    assert len(result["reviews"]["cash"]["sha256"]) == 64
    assert result["base_revisions"][0]["operation"] == "remove-exact-base-action"
    assert len(result["base_revisions"][0]["base_action_sha256"]) == 64


def test_numeric_unknown_dates_never_become_1970_or_escape_uncertainty():
    result = module().gate_unresolved_labels(labels(), [dict(symbol="SH600000", ex_date=0,
        record_date=0, reasons=["unknown"])])
    assert result.status.tolist() == ["blocked", "blocked", "blocked", "ok"]


def test_payment_and_unknown_unlock_descriptors_do_not_reject_economic_labels():
    result = module().gate_unresolved_labels(labels(), [dict(symbol="SH600000", ex_date="2020-01-20",
        record_date="2020-01-17", reasons=["missing-pay-date", "missing-share-available-date"])])
    assert result.status.eq("ok").all()


def test_record_close_after_exit_open_does_not_grant_entitlement():
    result = module().gate_unresolved_labels(labels(), [dict(symbol="SH600000", ex_date=None,
        record_date="2020-01-31", reasons=["missing-ex-date"])])
    assert result.status.eq("ok").all()


def test_known_no_ex_rights_vendor_key_is_not_promoted_to_economic_date():
    result = module().gate_unresolved_labels(labels(), [dict(symbol="SH600000", ex_date="2020-03-10",
        record_date="2020-02-07", reasons=["unknown"],
        known_source_evidence=dict(no_ex_rights=True, dates=dict(official_ex_date=None)))])
    assert result.status.tolist() == ["ok", "blocked", "ok", "ok"]
    assert "unknown_action_effective_date" in result.loc[1, "reason_codes"]


def test_sparse_dataframe_condition_columns_do_not_turn_ordinary_rows_conditional():
    ordinary = dict(symbol="A", eligibility_no_acquisition_window=None,
                    eligibility_model_scope=None, conditional_entitlement=None)
    explicit = dict(ordinary, symbol="B", conditional_entitlement=True)
    result = module().action_records(pd.DataFrame([ordinary, explicit]))
    assert "eligibility_no_acquisition_window" not in result[0]
    assert result[1]["conditional_entitlement"] is True
    assert "eligibility_no_acquisition_window" in result[1]
