"""使用合成财务及市值记录测试可得日、版本和TTM，不读取真实收益。"""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from quant_research.factors.financial import FINANCIAL_FIELDS, build_financial_snapshots


SYMBOL = "SH600519"
TZ = "Asia/Shanghai"


def income(period="20191231", ann="20200320", **overrides):
    record = {
        "ts_code": "600519.SH", "ann_date": ann, "f_ann_date": ann,
        "end_date": period, "report_type": "1", "comp_type": "1",
        "n_income_attr_p": 100, "n_income": 120, "revenue": 1000,
        "total_revenue": 1100, "operate_profit": 80, "oper_cost": 700,
        "source_ref": "https://example.org/report/" + period,
    }
    record.update(overrides)
    return record


def cap(day="2020-04-30", value=2000, available_at=None, **overrides):
    row = {"symbol": SYMBOL, "observation_date": day, "total_market_cap": value,
           "available_at": available_at or day + " 15:00:00+08:00",
           "source_ref": "https://example.org/capitalization/" + day}
    row.update(overrides)
    return row


def interim_records():
    return [
        income(),
        income("20190331", "20190425", n_income_attr_p=20, n_income=25,
               revenue=300, operate_profit=25, oper_cost=200),
        income("20200331", "20200425", n_income_attr_p=30, n_income=36,
               revenue=400, operate_profit=34, oper_cost=260),
    ]


def cell(table, field, day="2020-04-30", symbol=SYMBOL):
    return table.loc[(symbol, pd.Timestamp(day)), field]


def test_annual_report_is_itself_ttm_and_parent_net_income_are_distinct():
    result = build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL], [cap()])
    expected = dict(parent_profit_ttm=100, net_income_ttm=120, revenue_ttm=1000,
                    operating_profit_ttm=80, cogs_ttm=700, gross_profit_ttm=300,
                    total_market_cap=2000)
    assert set(result.values.columns) == set(FINANCIAL_FIELDS) == set(expected)
    for field, value in expected.items():
        assert cell(result.values, field) == value
        assert cell(result.status, field) == "ok"
    assert result.decision_at.iloc[0] == pd.Timestamp("2020-05-01", tz=TZ)
    assert cell(result.available_at, "parent_profit_ttm") == pd.Timestamp(
        "2020-03-20 23:59:59.999999999", tz=TZ)


def test_type5_restores_original_amount_only_after_its_own_public_day():
    prior = [income("20171231", "20180420", n_income_attr_p=100),
             income("20170630", "20170824", n_income_attr_p=40)]
    latest = income("20180630", "20180824", f_ann_date="20181213", n_income_attr_p=60)
    original = income("20180630", "20180824", report_type="5", n_income_attr_p=50)
    days = ["2018-08-23", "2018-08-25", "2018-12-14"]
    out = build_financial_snapshots(prior + [latest, original], days, [SYMBOL], [])
    assert cell(out.values, "parent_profit_ttm", days[0]) == 100
    assert cell(out.values, "parent_profit_ttm", days[1]) == 110
    assert cell(out.values, "parent_profit_ttm", days[2]) == 120
    assert out.lineage.query("component == 'current'").selected_report_type.tolist() == ["1", "5", "1"]


def test_type5_does_not_outrank_same_day_explicit_adjusted_statement():
    rows = [income(report_type="5", n_income_attr_p=90), income(report_type="4", n_income_attr_p=105)]
    result = build_financial_snapshots(rows, ["2020-04-30"], [SYMBOL], [])
    assert cell(result.values, "parent_profit_ttm") == 105
    assert result.lineage.query("component == 'current'").selected_report_type.iloc[0] == "4"


def test_same_day_type1_and_type5_disagreement_stays_fieldwise_conflict():
    result = build_financial_snapshots([income(), income(report_type="5", n_income_attr_p=90)],
                                       ["2020-04-30"], [SYMBOL], [])
    assert cell(result.status, "parent_profit_ttm") == "conflicting_versions"
    assert cell(result.status, "revenue_ttm") == "ok"


def test_interim_ttm_uses_three_already_public_cumulative_components():
    result = build_financial_snapshots(interim_records(), ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.values, "parent_profit_ttm") == 110
    assert cell(result.values, "net_income_ttm") == 131
    assert cell(result.values, "revenue_ttm") == 1100
    assert cell(result.values, "operating_profit_ttm") == 89
    assert cell(result.values, "cogs_ttm") == 760
    assert cell(result.values, "gross_profit_ttm") == 340
    trace = result.lineage.query("component != 'market_cap'")
    assert set(trace.report_period) == {"2019-03-31", "2019-12-31", "2020-03-31"}
    assert set(trace.selected_report_type) == {"1"}


def test_missing_income_preserves_the_complete_requested_grid():
    result = build_financial_snapshots([], ["2020-04-29", "2020-04-30"],
                                       [SYMBOL, "SZ000001"], [cap()])
    assert len(result.values) == 4
    assert result.values.index.names == ["symbol", "observation_date"]
    assert cell(result.status, "parent_profit_ttm") == "missing_income_history"
    assert cell(result.values, "total_market_cap") == 2000
    assert np.isnan(cell(result.values, "total_market_cap", "2020-04-29"))


def test_effective_publication_is_later_of_ann_and_f_ann_and_date_only_is_end_of_day():
    record = income(ann="20200320", f_ann_date="20200502")
    result = build_financial_snapshots([record], ["2020-04-30", "2020-05-02"], [SYMBOL], [])
    assert cell(result.status, "parent_profit_ttm") == "unrecoverable_disclosed_period"
    assert cell(result.values, "parent_profit_ttm", "2020-05-02") == 100
    assert cell(result.available_at, "parent_profit_ttm", "2020-05-02") == pd.Timestamp(
        "2020-05-02 23:59:59.999999999", tz=TZ)


def test_missing_f_ann_uses_declared_ann_without_fabricated_earlier_visibility():
    result = build_financial_snapshots([income(f_ann_date=None)], ["2020-03-20"], [SYMBOL], [])
    assert cell(result.values, "parent_profit_ttm", "2020-03-20") == 100
    assert cell(result.available_at, "parent_profit_ttm", "2020-03-20") == pd.Timestamp(
        "2020-03-20 23:59:59.999999999", tz=TZ)


def test_appending_future_financial_versions_cannot_change_earlier_snapshots():
    original = interim_records()
    future = income("20200630", "20200820", n_income_attr_p=999999999)
    before = build_financial_snapshots(original, ["2020-04-30"], [SYMBOL], [cap()])
    after = build_financial_snapshots(original + [future], ["2020-04-30"], [SYMBOL], [cap()])
    for name in ["values", "status", "available_at", "decision_at"]:
        check = pd.testing.assert_series_equal if name == "decision_at" else pd.testing.assert_frame_equal
        check(getattr(before, name), getattr(after, name))


def test_latest_period_is_not_skipped_to_rescue_an_older_annual_report():
    records = [income(), income("20200331", "20200425")]
    result = build_financial_snapshots(records, ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.status, "parent_profit_ttm") == "missing_component"
    assert np.isnan(cell(result.values, "parent_profit_ttm"))
    trace = result.lineage.query("component == 'current'").iloc[0]
    assert trace.report_period == "2020-03-31"


def test_latest_period_missing_one_field_does_not_block_other_fields_or_fall_back():
    records = interim_records()
    records[-1]["n_income_attr_p"] = None
    result = build_financial_snapshots(records, ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.status, "parent_profit_ttm") == "missing_field"
    assert cell(result.status, "net_income_ttm") == "ok"
    assert cell(result.values, "net_income_ttm") == 131


def test_old_period_correction_uses_its_later_publication_in_ttm_availability():
    records = interim_records() + [income(ann="20200429", report_type="4", n_income_attr_p=105)]
    result = build_financial_snapshots(records, ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.values, "parent_profit_ttm") == 115
    assert cell(result.available_at, "parent_profit_ttm") == pd.Timestamp(
        "2020-04-29 23:59:59.999999999", tz=TZ)
    # The most recently published row is an old annual report, not the latest fiscal period.
    assert result.lineage.query("component == 'current'").iloc[0].report_period == "2020-03-31"


def test_same_publication_type4_has_priority_but_missing_values_do_not_fall_back():
    records = [income(), income(report_type="4", n_income_attr_p=None, revenue=1200)]
    result = build_financial_snapshots(records, ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.status, "parent_profit_ttm") == "missing_field"
    assert cell(result.values, "revenue_ttm") == 1200
    assert set(result.lineage.query("component == 'current'").selected_report_type) == {"4"}


def test_latest_publication_wins_before_type_priority():
    records = [income(report_type="4", n_income_attr_p=90),
               income(ann="20200428", report_type="1", n_income_attr_p=130)]
    result = build_financial_snapshots(records, ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.values, "parent_profit_ttm") == 130


def test_conflicting_selected_versions_are_blocked_per_field_not_whole_row():
    records = [income(n_income_attr_p=100), income(n_income_attr_p=101)]
    result = build_financial_snapshots(records, ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.status, "parent_profit_ttm") == "conflicting_versions"
    assert cell(result.status, "net_income_ttm") == "ok"
    assert cell(result.values, "revenue_ttm") == 1000
    assert len(result.lineage.query("component == 'current'").iloc[0].source_row_ids) == 2


def test_unrequested_rd_conflicts_do_not_block_parent_profit_or_ep_inputs():
    result = build_financial_snapshots([income(rd_exp=1), income(rd_exp=2)],
                                       ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.status, "parent_profit_ttm") == "ok"
    assert cell(result.status, "total_market_cap") == "ok"


def test_numeric_semantics_deduplicate_numbers_but_missing_and_present_conflict():
    good = build_financial_snapshots([income(n_income_attr_p="100.00"), income(n_income_attr_p=100)],
                                     ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(good.status, "parent_profit_ttm") == "ok"
    bad = build_financial_snapshots([income(n_income_attr_p=None), income(n_income_attr_p=100)],
                                    ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(bad.status, "parent_profit_ttm") == "conflicting_versions"


def test_old_conflict_is_not_used_after_a_later_unambiguous_publication():
    records = [income(n_income_attr_p=100), income(n_income_attr_p=101),
               income(ann="20200429", n_income_attr_p=110)]
    result = build_financial_snapshots(records, ["2020-03-25", "2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.status, "parent_profit_ttm", "2020-03-25") == "conflicting_versions"
    assert cell(result.status, "parent_profit_ttm") == "ok"
    assert cell(result.values, "parent_profit_ttm") == 110


@pytest.mark.parametrize("bad", [True, "not-a-number", float("inf")])
def test_bad_numeric_fields_are_retained_with_field_status(bad):
    result = build_financial_snapshots([income(n_income_attr_p=bad)], ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.status, "parent_profit_ttm") == "invalid_field"
    assert cell(result.status, "revenue_ttm") == "ok"


def test_gross_profit_depends_only_on_revenue_and_cogs_and_net_income_is_not_parent():
    result = build_financial_snapshots([income(oper_cost=None, n_income=None)],
                                       ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.status, "gross_profit_ttm") == "missing_field"
    assert cell(result.status, "net_income_ttm") == "missing_field"
    assert cell(result.values, "parent_profit_ttm") == 100
    assert cell(result.values, "operating_profit_ttm") == 80


def test_revenue_never_silently_falls_back_to_total_revenue():
    record = income(revenue=None, total_revenue=1200)
    result = build_financial_snapshots([record], ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.status, "revenue_ttm") == "missing_field"
    alternate = build_financial_snapshots([record], ["2020-04-30"], [SYMBOL], [cap()],
                                          revenue_field="total_revenue")
    assert cell(alternate.values, "revenue_ttm") == 1200
    assert alternate.audit["revenue_field"] == "total_revenue"
    assert alternate.lineage.query("component == 'current'").iloc[0].revenue_input_field == "total_revenue"


def test_unsupported_company_types_are_not_treated_as_general_industry():
    result = build_financial_snapshots([income(comp_type="2")], ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.status, "parent_profit_ttm") == "unsupported_company_type"
    assert cell(result.status, "total_market_cap") == "ok"


def test_market_cap_is_exact_date_and_not_float_cap_or_an_earlier_observation():
    result = build_financial_snapshots([income()], ["2020-04-29", "2020-04-30"], [SYMBOL],
                                       [cap("2020-04-29", 3000, circulating_market_cap=100)])
    assert cell(result.values, "total_market_cap", "2020-04-29") == 3000
    assert cell(result.status, "total_market_cap") == "missing_market_cap"


@pytest.mark.parametrize("bad", [0, -1, None, True, "oops", float("inf")])
def test_invalid_market_cap_does_not_poison_financial_margins(bad):
    result = build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL], [cap(value=bad)])
    assert cell(result.status, "total_market_cap") == "invalid_market_cap"
    assert cell(result.status, "revenue_ttm") == "ok"


def test_market_cap_future_or_unknown_availability_cannot_be_used():
    for stamp in ["2020-05-02 15:00:00+08:00", None, 20200430]:
        c = cap()
        c["available_at"] = stamp
        result = build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL], [c])
        assert cell(result.status, "total_market_cap") == "not_available"
        assert np.isnan(cell(result.values, "total_market_cap"))
        assert cell(result.status, "revenue_ttm") == "ok"


def test_conflicting_cap_sources_block_only_the_capitalization_field():
    result = build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL],
                                       [cap(value=2000), cap(value=2001)])
    assert cell(result.status, "total_market_cap") == "conflicting_market_caps"
    assert cell(result.values, "parent_profit_ttm") == 100


def test_equal_cap_sources_take_max_availability_but_future_correction_is_not_used():
    records = [cap(value=2000), cap(value="2000.00", available_at="2020-04-30 18:00:00+08:00"),
               cap(value=9999, available_at="2020-05-01 15:00:00+08:00")]
    result = build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL], records)
    assert cell(result.values, "total_market_cap") == 2000
    assert cell(result.available_at, "total_market_cap") == pd.Timestamp("2020-04-30 18:00:00", tz=TZ)


def test_for_symbol_retains_field_metadata_and_only_uses_ok_fields_for_common_time():
    result = build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL],
                                       [cap(available_at="2020-05-02 15:00:00+08:00")])
    frame = result.for_symbol(SYMBOL)
    assert frame.symbol.tolist() == [SYMBOL]
    assert frame.parent_profit_ttm__status.tolist() == ["ok"]
    assert frame.total_market_cap__status.tolist() == ["not_available"]
    assert frame.available_at.iloc[0] < frame.decision_at.iloc[0]
    assert frame.total_market_cap__available_at.iloc[0] > frame.decision_at.iloc[0]
    assert "parent_profit_ttm__available_at" in frame


def test_timestamp_market_cap_before_its_closing_observation_is_rejected_as_unavailable():
    result = build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL],
                                       [cap(available_at="2020-04-29 15:00:00+08:00")])
    assert cell(result.status, "total_market_cap") == "not_available"


@pytest.mark.parametrize("changes", [
    {"ann_date": "not-a-date"}, {"end_date": "20190230"},
    {"ann_date": None}, {"end_date": "20211231", "ann_date": "20200101", "f_ann_date": "20200101"},
])
def test_undefined_record_identity_or_dates_fail_input_contract(changes):
    record = income(**changes)
    with pytest.raises(ValueError):
        build_financial_snapshots([record], ["2020-04-30"], [SYMBOL], [cap()])


def test_numeric_calendar_guesses_duplicate_observations_and_symbol_aliases_are_rejected():
    with pytest.raises(ValueError):
        build_financial_snapshots([income()], [20200430], [SYMBOL], [cap()])
    with pytest.raises(ValueError):
        build_financial_snapshots([income()], ["2020-04-30", "2020-04-30"], [SYMBOL], [cap()])
    with pytest.raises(ValueError):
        build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL, "600519.SH"], [cap()])


def test_record_order_and_input_mutation_cannot_change_numeric_snapshots():
    records = interim_records()
    original = deepcopy(records)
    left = build_financial_snapshots(records, ["2020-04-30"], [SYMBOL], [cap()])
    right = build_financial_snapshots(list(reversed(records)), ["2020-04-30"], [SYMBOL], [cap()])
    pd.testing.assert_frame_equal(left.values, right.values)
    pd.testing.assert_frame_equal(left.status, right.status)
    assert records == original


def test_empty_requested_observations_still_have_explicit_frame_schemas():
    result = build_financial_snapshots([], [], [SYMBOL], [])
    assert result.values.empty
    assert tuple(result.values.columns) == tuple(FINANCIAL_FIELDS)
    assert {"symbol", "observation_date", "component", "report_period"}.issubset(result.lineage)


def test_integral_api_type_codes_from_dataframe_are_not_silently_excluded():
    records = pd.DataFrame([income(report_type=1.0, comp_type=1.0)])
    result = build_financial_snapshots(records, ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.status, "parent_profit_ttm") == "ok"


def test_negative_profit_and_negative_margin_are_not_deleted_from_input_universe():
    result = build_financial_snapshots([income(n_income_attr_p=-100, n_income=-120, oper_cost=1100)],
                                       ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.values, "parent_profit_ttm") == -100
    assert cell(result.values, "gross_profit_ttm") == -100
    assert cell(result.status, "net_income_ttm") == "ok"


def test_cap_availability_preserves_the_exact_decision_nanosecond_boundary():
    for stamp, status in [("2020-05-01 00:00:00+08:00", "ok"),
                           ("2020-05-01 00:00:00.000000001+08:00", "not_available")]:
        result = build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL],
                                           [cap(available_at=stamp)])
        assert cell(result.status, "total_market_cap") == status


def test_cap_trade_date_alias_is_explicit_and_conflicting_date_columns_are_rejected():
    row = cap()
    row["trade_date"] = row.pop("observation_date")
    result = build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL], [row])
    assert cell(result.values, "total_market_cap") == 2000
    row["observation_date"] = "2020-04-29"
    with pytest.raises(ValueError, match="disagree"):
        build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL], [row])


def test_known_new_period_with_later_recovered_value_blocks_stale_annual_fallback():
    records = interim_records()
    records[-1]["f_ann_date"] = "20200630"
    result = build_financial_snapshots(records, ["2020-04-24", "2020-04-30", "2020-06-30"],
                                       [SYMBOL], [cap()])
    assert cell(result.values, "parent_profit_ttm", "2020-04-24") == 100
    for field in FINANCIAL_FIELDS[:-1]:
        assert cell(result.status, field) == "unrecoverable_disclosed_period"
        assert np.isnan(cell(result.values, field))
    assert cell(result.values, "total_market_cap") == 2000
    assert cell(result.values, "parent_profit_ttm", "2020-06-30") == 110
    key = (SYMBOL, pd.Timestamp("2020-04-30"))
    assert result.periods.loc[key, "known_disclosed_period"] == pd.Timestamp("2020-03-31")
    assert result.periods.loc[key, "latest_recovered_period"] == pd.Timestamp("2019-12-31")
    trace = result.lineage.loc[result.lineage.component.eq("current")
                               & result.lineage.observation_date.eq(pd.Timestamp("2020-04-30"))].iloc[0]
    assert trace.evidence_kind == "timing-only-disclosure"
    assert trace.field_values == {}


def test_source_asof_timing_only_barrier_matches_delayed_raw_record_without_future_amounts():
    records = interim_records()
    delayed = records.pop()
    delayed.update(f_ann_date="20200630", n_income_attr_p=999999999)
    barrier = {key: delayed[key] for key in ["ts_code", "end_date", "ann_date", "report_type", "comp_type"]}
    from_raw = build_financial_snapshots(records + [delayed], ["2020-04-30"], [SYMBOL], [cap()])
    from_asof = build_financial_snapshots(records, ["2020-04-30"], [SYMBOL], [cap()],
                                          disclosure_barriers=[barrier])
    for name in ["values", "status", "available_at", "periods"]:
        pd.testing.assert_frame_equal(getattr(from_raw, name), getattr(from_asof, name))
    assert all(999999999 not in values.values() for values in from_raw.lineage.field_values)


def test_a_delayed_other_version_cannot_block_an_already_recovered_same_period():
    records = interim_records()
    records[-1].update(ann_date="20200420", f_ann_date="20200420")
    delayed = income("20200331", "20200425", f_ann_date="20200630", n_income_attr_p=999999999)
    result = build_financial_snapshots(records + [delayed], ["2020-04-30"], [SYMBOL], [cap()])
    assert cell(result.status, "parent_profit_ttm") == "ok"
    assert cell(result.values, "parent_profit_ttm") == 110


def test_a_later_complete_period_does_not_remain_permanently_blocked_by_an_older_gap():
    records = interim_records()
    records[-1]["f_ann_date"] = "20201231"
    records.extend([
        income("20190630", "20190820", n_income_attr_p=35),
        income("20200630", "20200820", n_income_attr_p=50),
    ])
    result = build_financial_snapshots(records, ["2020-04-30", "2020-08-31"], [SYMBOL], [])
    assert cell(result.status, "parent_profit_ttm") == "unrecoverable_disclosed_period"
    assert cell(result.status, "parent_profit_ttm", "2020-08-31") == "ok"
    assert cell(result.values, "parent_profit_ttm", "2020-08-31") == 115


def test_an_older_known_gap_blocks_only_when_it_is_a_required_ttm_component():
    records = [
        income("20200331", "20200425", f_ann_date="20210530", n_income_attr_p=30),
        income("20201231", "20210320", n_income_attr_p=140),
        income("20210331", "20210425", n_income_attr_p=50),
    ]
    result = build_financial_snapshots(records, ["2021-03-31", "2021-04-30", "2021-06-01"], [SYMBOL], [])
    assert cell(result.values, "parent_profit_ttm", "2021-03-31") == 140
    assert cell(result.status, "parent_profit_ttm", "2021-04-30") == "unrecoverable_disclosed_period"
    assert cell(result.values, "parent_profit_ttm", "2021-06-01") == 160


@pytest.mark.parametrize("extra", [{"f_ann_date": "20200630"}, {"n_income_attr_p": 9999}])
def test_explicit_disclosure_barrier_rejects_future_timing_or_amount_payloads(extra):
    barrier = dict(ts_code="600519.SH", end_date="20200331", ann_date="20200425")
    barrier.update(extra)
    with pytest.raises(ValueError, match="barrier"):
        build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL], [],
                                   disclosure_barriers=[barrier])


def test_future_disclosure_barriers_do_not_change_earlier_snapshots():
    base = build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL], [cap()])
    barrier = dict(symbol=SYMBOL, end_date="20200630", ann_date="20200820")
    with_future = build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL], [cap()],
                                           disclosure_barriers=[barrier])
    pd.testing.assert_frame_equal(base.values, with_future.values)
    pd.testing.assert_frame_equal(base.periods, with_future.periods)


def test_explicit_barrier_keeps_the_callers_timing_only_source_identity():
    barrier = dict(symbol=SYMBOL, end_date="20200331", ann_date="20200425",
                   source_row_id="timing-metadata-digest", source_ref="https://example.org/initial-report")
    result = build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL], [],
                                       disclosure_barriers=[barrier])
    trace = result.lineage.query("component == 'current'").iloc[0]
    assert "timing-metadata-digest" in trace.source_row_ids
    assert trace.source_f_ann_dates == ()


def test_impossible_initial_date_is_audited_without_inventing_a_disclosure_date():
    records = interim_records()
    records[-1].update(ann_date="20200130", f_ann_date="20200630")
    result = build_financial_snapshots(records, ["2020-04-30", "2020-06-30"], [SYMBOL], [])
    # The impossible original date proves neither actual early disclosure nor an incorrect amount.
    assert cell(result.values, "parent_profit_ttm") == 100
    assert cell(result.values, "parent_profit_ttm", "2020-06-30") == 110
    assert len(result.audit["invalid_original_disclosure_timing"]) == 1
    assert result.audit["invalid_original_disclosure_timing"][0]["ann_date"] == "2020-01-30"


def test_impossible_external_barrier_is_rejected_instead_of_retimed():
    barrier = dict(symbol=SYMBOL, end_date="20200331", ann_date="20200130")
    with pytest.raises(ValueError, match="barrier"):
        build_financial_snapshots([income()], ["2020-04-30"], [SYMBOL], [],
                                   disclosure_barriers=[barrier])


@pytest.mark.parametrize("period,ann", [
    ("20200430", "20200525"), ("20200229", "20200425"), ("20191031", "20200325"),
])
def test_legitimate_nonstandard_reports_are_audited_and_do_not_block_standard_ttm(period, ann):
    special = income(period, ann, n_income_attr_p=9999, source_record_id="ipo-report-identity")
    result = build_financial_snapshots(interim_records() + [special], ["2020-05-31"], [SYMBOL], [])
    assert cell(result.values, "parent_profit_ttm", "2020-05-31") == 110
    key = (SYMBOL, pd.Timestamp("2020-05-31"))
    assert result.periods.loc[key, "known_disclosed_period"] == pd.Timestamp("2020-03-31")
    assert result.periods.loc[key, "latest_recovered_period"] == pd.Timestamp("2020-03-31")
    assert result.audit["ignored_income_rows"]["non_calendar_quarter_report_period"] == 1
    excluded = result.audit["out_of_scope_income_records"]
    assert len(excluded) == 1
    assert excluded[0]["source_row_id"] == "ipo-report-identity"
    assert excluded[0]["end_date"] == pd.Timestamp(period).strftime("%Y-%m-%d")
    assert excluded[0]["reason"] == "non-calendar-quarter-period"


def test_nonstandard_only_history_preserves_requested_grid_without_fabricated_quarters():
    special = income("20190831", "20200103")
    result = build_financial_snapshots([special], ["2020-04-29", "2020-04-30"], [SYMBOL], [cap()])
    assert len(result.values) == 2
    assert result.status.parent_profit_ttm.eq("missing_income_history").all()
    assert result.periods.isna().all().all()
    assert cell(result.status, "total_market_cap") == "ok"
    assert len(result.audit["out_of_scope_income_records"]) == 1


def test_nonstandard_timing_barrier_is_outside_standard_model_and_audited_separately():
    barrier = dict(symbol=SYMBOL, end_date="20200430", ann_date="20200525",
                   source_row_id="nonstandard-timing-identity")
    result = build_financial_snapshots(interim_records(), ["2020-05-31"], [SYMBOL], [],
                                       disclosure_barriers=[barrier])
    assert cell(result.values, "parent_profit_ttm", "2020-05-31") == 110
    excluded = result.audit["out_of_scope_disclosure_barriers"]
    assert len(excluded) == 1
    assert excluded[0]["source_row_id"] == "nonstandard-timing-identity"
    assert result.audit["known_original_disclosure_notices"] == 3


def test_nonstandard_report_after_its_actual_publication_is_still_structurally_invalid():
    invalid = income("20200531", "20200520")
    with pytest.raises(ValueError):
        build_financial_snapshots(interim_records() + [invalid], ["2020-06-30"], [SYMBOL], [])


def test_out_of_scope_audit_does_not_turn_missing_f_ann_into_a_source_fact():
    special = income("20190831", "20200103", f_ann_date=None)
    result = build_financial_snapshots([special], ["2020-04-30"], [SYMBOL], [])
    excluded = result.audit["out_of_scope_income_records"][0]
    assert excluded["f_ann_date"] is None
    assert excluded["effective_public_date"] == "2020-01-03"
