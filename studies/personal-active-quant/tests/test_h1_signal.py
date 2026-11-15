"""H1 财务事件纯函数；合成历史验证时序，不计算投资收益。"""

import copy
import importlib.util
from datetime import date, timedelta
from pathlib import Path
import statistics

import pytest


PATH = Path(__file__).resolve().parents[1] / "h1_signal.py"
SYMBOL = "600519.SH"


@pytest.fixture
def module():
    spec = importlib.util.spec_from_file_location("personal_h1_signal", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def period(index):
    year, q = divmod(index, 4)
    return f"{year:04d}" + ["0331", "0630", "0930", "1231"][q]


def income(end, value, ann, kind="1", **extra):
    return dict(ts_code=SYMBOL, end_date=end, ann_date=ann, f_ann_date=ann,
                report_type=kind, n_income_attr_p=value, **extra)


def forecast(end="20241231", ann="20250103", lower=1, upper=2, **extra):
    return dict(ts_code=SYMBOL, end_date=end, ann_date=ann,
                net_profit_min=lower, net_profit_max=upper, **extra)


def history():
    # 2020Q1 至 2023Q4：季度利润以非线性趋势增长，保证样本标准差非零。
    rows, quarterly = [], {}
    for year in range(2020, 2024):
        cumulative = 0
        for q in range(4):
            index = year * 4 + q
            value = (index - 2020 * 4 + 1) ** 2 - 100
            quarterly[index] = value
            cumulative += value
            end = period(index)
            published = (date.fromisoformat(f"{end[:4]}-{end[4:6]}-{end[6:]}")
                         + timedelta(days=20)).strftime("%Y%m%d")
            rows.append(income(end, cumulative, published))
    return rows, quarterly


def target(module, rows=None, **kwargs):
    rows = history()[0] if rows is None else rows
    events = module.build_events(income=rows,
        forecast=[forecast("20240331", "20240415", 1, 1)], **kwargs)
    return next(e for e in events if e["report_period"] == "2024-03-31")


def test_score_exact_eight_quarters_and_negative_profit_base(module):
    event = target(module)
    quarterly = history()[1]
    changes = [quarterly[i] - quarterly[i - 4]
               for i in range(2024 * 4 - 8, 2024 * 4)]
    expected_scale = statistics.stdev(changes)
    assert event["eligible"] and not event["reasons"]
    assert event["quarter_profit"] == 10000
    assert event["seasonal_baseline"] == quarterly[2023 * 4]
    assert event["scale"] == pytest.approx(expected_scale)
    assert event["sue"] == pytest.approx((10000 - quarterly[2023 * 4]) / expected_scale)
    assert len(event["scale_changes"]) == 8
    assert event["publication_date"] == "2024-04-15"


def test_forecast_before_report_end_and_units_range_retained(module):
    events = module.build_events(forecast=[forecast(ann="20241215", lower=-2, upper=4)])
    event = events[0]
    assert event["publication_date"] == "2024-12-15"
    assert (event["value_lower"], event["value_upper"], event["value_midpoint"]) == (-20000, 40000, 10000)
    assert event["versions"][0]["raw_unit"] == "10k-CNY"
    assert event["versions"][0]["raw"]["net_profit_min"] == -2
    assert "future-report-period" not in event["reasons"]


def test_forecast_first_ann_is_never_used_to_backdate_current_value(module):
    event = module.build_events(forecast=[forecast(ann="20250113", first_ann_date="20250103")])[0]
    assert event["publication_date"] == "2025-01-13"
    assert "first-version-gap" in event["reasons"]
    assert not event["eligible"]


def test_maotai_same_value_repeat_is_one_event_with_full_chain(module):
    rows = [forecast(ann=d, lower=8570000, upper=8570000, first_ann_date="20250103")
            for d in ["20250103", "20250113"]]
    events = module.build_events(forecast=rows)
    assert len(events) == 1
    assert events[0]["publication_date"] == "2025-01-03"
    assert events[0]["value_midpoint"] == 85700000000
    assert len(events[0]["versions"]) == 2
    assert events[0]["versions"][1]["status"] == "repeated-information"
    assert "first-version-gap" not in events[0]["reasons"]


def test_income_publication_is_max_ann_and_f_ann(module):
    rows = [income("20240331", 10, "20240425")]
    rows[0]["f_ann_date"] = "20240420"
    event = module.build_events(income=rows)[0]
    assert event["publication_date"] == "2024-04-25"


def test_unverified_earliest_express_cannot_be_skipped_for_later_statement(module):
    express = [dict(ts_code=SYMBOL, end_date="20241231", ann_date="20250222",
                    n_income=11958811147.26)]
    rows = [income("20241231", 11977327023.54, "20250419")]
    event = module.build_events(income=rows, express=express)[0]
    assert event["publication_date"] == "2025-02-22"
    assert event["source"] == "express" and not event["eligible"]
    assert "express-parent-mapping-unverified" in event["reasons"]
    verified = module.build_events(income=rows, express=express,
                                    allow_express_parent_mapping=True)[0]
    assert verified["value_midpoint"] == 11958811147.26
    assert "express-parent-mapping-unverified" not in verified["reasons"]


def test_same_day_authority_is_income_then_express_then_forecast(module):
    rows = [income("20241231", 300, "20250113")]
    event = module.build_events(income=rows, forecast=[forecast(ann="20250113")],
        express=[dict(ts_code=SYMBOL, end_date="20241231", ann_date="20250113", n_income=200)])[0]
    assert event["source"] == "income" and event["value_midpoint"] == 300
    assert len(event["first_batch"]) == 3
    assert "same-day-source-difference" in event["audit_flags"]
    assert "express-parent-mapping-unverified" not in event["reasons"]


def test_conflicting_same_source_same_day_is_blocked(module):
    event = module.build_events(forecast=[forecast(lower=1), forecast(lower=2)])[0]
    assert "version-value-conflict" in event["reasons"]
    assert all("version-value-conflict" in row["reasons"] for row in event["versions"])
    assert event["value_midpoint"] is None and not event["eligible"]


def test_duplicate_same_source_same_day_same_value_is_not_conflict(module):
    row = forecast()
    event = module.build_events(forecast=[row, copy.deepcopy(row)])[0]
    assert "version-value-conflict" not in event["reasons"]
    assert len(event["versions"]) == 2


def test_adjusted_income_only_is_not_a_new_first_event(module):
    event = module.build_events(income=[income("20240331", 20, "20250420", "4")])[0]
    assert "missing-initial-disclosure" in event["reasons"]
    assert event["publication_date"] is None and len(event["versions"]) == 1


def test_post_publication_revision_does_not_rewrite_old_sue(module):
    rows = history()[0]
    before = target(module, rows)
    later = income("20230331", 999999, "20240520", "4")
    after = target(module, rows + [later])
    assert before["sue"] == after["sue"]
    assert before["scale_changes"] == after["scale_changes"]


def test_same_day_old_quarter_restatement_is_not_visible_to_signal(module):
    rows = history()[0]
    baseline = target(module, rows)
    rows += [income("20230331", 999999, "20240415", "4")]
    event = target(module, rows)
    assert event["sue"] == baseline["sue"]
    rows[-1]["ann_date"] = rows[-1]["f_ann_date"] = "20240414"
    revised = target(module, rows)
    assert revised["sue"] != baseline["sue"]


def test_original_and_adjusted_history_versions_both_remain(module):
    rows = history()[0]
    rows += [income("20230331", 500, "20240414", "4")]
    old = next(e for e in module.build_events(income=rows) if e["report_period"] == "2023-03-31")
    assert len(old["versions"]) == 2
    assert old["value_midpoint"] != 500
    assert target(module, rows)["seasonal_baseline"] == 500


def test_missing_one_of_latest_eight_changes_does_not_use_older_quarter(module):
    rows = [r for r in history()[0] if r["end_date"] != "20220630"]
    event = target(module, rows)
    assert not event["eligible"]
    assert any(r.startswith("missing-income:") for r in event["reasons"])
    assert event["sue"] is None


def test_historical_conflict_blocks_affected_snapshot(module):
    rows = history()[0]
    conflicting = copy.deepcopy(next(r for r in rows if r["end_date"] == "20230331"))
    conflicting["n_income_attr_p"] += 10
    event = target(module, rows + [conflicting])
    assert any(r.startswith("conflicting-income:") for r in event["reasons"])
    assert event["sue"] is None


def test_zero_scale_does_not_get_fake_denominator(module):
    rows, cumulative = [], 0
    for i in range(2020 * 4, 2024 * 4):
        cumulative = (cumulative if i % 4 else 0) + (i % 4 + 10)
        end = period(i)
        ann = (date.fromisoformat(f"{end[:4]}-{end[4:6]}-{end[6:]}") + timedelta(days=20)).strftime("%Y%m%d")
        rows.append(income(end, cumulative, ann))
    event = target(module, rows)
    assert "zero-scale" in event["reasons"]
    assert event["scale"] == 0 and event["sue"] is None


def test_q2_uses_strictly_prior_same_year_cumulative(module):
    rows = history()[0] + [income("20240331", 100, "20240420")]
    events = module.build_events(income=rows, forecast=[forecast("20240630", "20240701", 1, 1)])
    event = next(e for e in events if e["report_period"] == "2024-06-30")
    assert event["quarter_profit"] == 9900
    rows[-1]["ann_date"] = rows[-1]["f_ann_date"] = "20240701"
    events = module.build_events(income=rows, forecast=[forecast("20240630", "20240701", 1, 1)])
    event = next(e for e in events if e["report_period"] == "2024-06-30")
    assert "missing-income:2024-03-31" in event["reasons"]


def test_external_known_gap_or_backfill_block_remains_explicit(module):
    event = target(module, period_exclusions={(SYMBOL, "20240331"): ["known-earlier-operating-update"]})
    assert "known-earlier-operating-update" in event["reasons"] and not event["eligible"]


def test_invalid_dates_values_and_input_mutation(module):
    rows = [forecast(ann="bad", lower=float("nan"))]
    before = copy.deepcopy(rows)
    event = module.build_events(forecast=rows)[0]
    assert not event["eligible"]
    assert "invalid-publication-date" in event["reasons"]
    assert "invalid-value-range" in event["versions"][0]["reasons"]
    assert rows[0]["ann_date"] == before[0]["ann_date"]


def test_next_session_only_and_sixty_trading_session_lifetime(module):
    calendar = [date(2025, 1, 3) + timedelta(days=i) for i in range(100)]
    event = {"symbol": SYMBOL, "report_period": "2024-12-31", "publication_date": "2025-01-03",
             "eligible": True, "sue": 1.0}
    assert not module.active_signals([event], calendar, "2025-01-03")
    first = module.active_signals([event], calendar, "2025-01-04")[0]
    assert first["age_sessions"] == 1 and first["first_tradable_date"] == "2025-01-04"
    assert module.active_signals([event], calendar, calendar[60])[0]["age_sessions"] == 60
    assert not module.active_signals([event], calendar, calendar[61])


def test_active_signals_holiday_weekend_future_exclusion_and_deterministic_order(module):
    calendar = ["2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08"]
    a = {"symbol": "600519.SH", "publication_date": "2025-01-04", "eligible": True, "sue": 2}
    b = {**a, "symbol": "002415.SZ"}
    future = {**a, "publication_date": "2025-01-08", "sue": 20}
    blocked = {**a, "eligible": False, "sue": 30}
    active = module.active_signals([a, future, blocked, b], calendar, "2025-01-07")
    assert [e["symbol"] for e in active] == ["002415.SZ", "600519.SH"]
    assert all(e["age_sessions"] == 2 for e in active)
    with pytest.raises(ValueError, match="calendar"):
        module.active_signals([a], calendar[::-1], "2025-01-07")


def test_scale_ends_at_latest_known_yoy_quarter_when_previous_year_report_is_late(module):
    rows, quarterly = history()
    rows = [r for r in rows if r["end_date"] != "20231231"]
    event = target(module, rows)
    changes = [quarterly[i] - quarterly[i - 4]
               for i in range(2023 * 4 + 2 - 7, 2023 * 4 + 3)]
    assert event["eligible"]
    assert event["scale_end_period"] == "2023-09-30"
    assert event["scale"] == pytest.approx(statistics.stdev(changes))


def test_negative_seasonal_profit_is_valid_without_percentage_division(module):
    rows = history()[0]
    for row in rows:
        row["n_income_attr_p"] -= 200 * (_quarter_number(row["end_date"]))
    event = target(module, rows)
    assert event["seasonal_baseline"] < 0
    assert event["eligible"] and event["sue"] > 0


def _quarter_number(end):
    return {"0331": 1, "0630": 2, "0930": 3, "1231": 4}[end[4:]]


def test_earlier_adjusted_statement_prevents_later_original_looking_like_first(module):
    rows = [income("20240331", 10, "20240420", "4"),
            income("20240331", 12, "20240421", "1")]
    event = module.build_events(income=rows)[0]
    assert not event["eligible"]
    assert "earlier-adjusted-income-without-initial" in event["reasons"]


def test_external_period_exclusion_also_blocks_affected_historical_income(module):
    event = target(module, period_exclusions={(SYMBOL, "20230331"): ["known-backfill"]})
    assert not event["eligible"]
    assert "excluded-income:2023-03-31:known-backfill" in event["reasons"]


def test_later_conflicting_versions_do_not_block_first_original_sue(module):
    rows = history()[0]
    event = target(module, rows)
    additions = [income("20240331", value, "20240520", "4") for value in [100, 200]]
    updated = target(module, rows + additions)
    assert updated["sue"] == event["sue"] and updated["eligible"]


def test_nonpositive_score_is_computed_but_ineligible(module):
    event = next(e for e in module.build_events(income=history()[0],
        forecast=[forecast("20240331", "20240415", -1, -1)])
        if e["report_period"] == "2024-03-31")
    assert event["sue"] < 0
    assert event["reasons"] == ["nonpositive-sue"] and not event["eligible"]


def test_overflowing_finite_inputs_are_rejected_without_nonfinite_output(module):
    import json
    rows = history()[0]
    for row in rows:
        row["n_income_attr_p"] = 1e308 if _quarter_number(row["end_date"]) % 2 else -1e308
    event = target(module, rows)
    assert not event["eligible"] and event["sue"] is None
    json.dumps({k: event[k] for k in ["quarter_profit", "seasonal_baseline", "scale", "sue", "scale_changes"]}, allow_nan=False)


def test_recovered_qualitative_first_forecast_is_not_a_missing_version(module):
    earlier = forecast("20240331", "20240201", None, None, first_ann_date="20240201")
    quantitative = forecast("20240331", "20240305", 1, 1, first_ann_date="20240201")
    event = next(e for e in module.build_events(income=history()[0], forecast=[earlier, quantitative])
                 if e["report_period"] == "2024-03-31")
    assert event["publication_date"] == "2024-03-05" and event["value_midpoint"] == 10000
    assert event["eligible"] and "first-version-gap" not in event["reasons"]
    assert "earlier-nonquantitative-forecast" in event["audit_flags"]
    assert len(event["versions"]) == 2 and not event["versions"][0]["quantitative"]
    assert event["versions"][0]["value_midpoint"] is None


def test_missing_version_before_recovered_qualitative_start_still_blocks(module):
    earlier = forecast("20240331", "20240210", None, None, first_ann_date="20240201")
    quantitative = forecast("20240331", "20240305", 1, 1, first_ann_date="20240201")
    event = next(e for e in module.build_events(income=history()[0], forecast=[earlier, quantitative])
                 if e["report_period"] == "2024-03-31")
    assert "first-version-gap" in event["reasons"] and not event["eligible"]


def test_same_day_adjusted_history_precedes_original_and_keeps_both(module):
    rows = history()[0]
    original = next(r for r in rows if r["end_date"] == "20230331")
    rows += [income("20230331", 500, original["ann_date"], "4")]
    event = target(module, rows)
    assert event["eligible"] and event["seasonal_baseline"] == 500
    old = next(e for e in module.build_events(income=rows) if e["report_period"] == "2023-03-31")
    assert old["value_midpoint"] == original["n_income_attr_p"]
    assert len(old["versions"]) == 2
    assert all("version-value-conflict" not in r["reasons"] for r in old["versions"])


def test_same_day_adjustment_does_not_replace_current_type1_first_candidate(module):
    rows = history()[0] + [income("20240331", 10000, "20240415", "1"),
                           income("20240331", 9000, "20240415", "4")]
    event = next(e for e in module.build_events(income=rows) if e["report_period"] == "2024-03-31")
    assert event["eligible"] and event["value_midpoint"] == 10000
    assert len(event["versions"]) == 2
    assert event["first_batch"][0]["report_type"] == "1"
    assert len(event["first_batch"]) == 1


def test_conflict_in_nonselected_original_type_does_not_pollute_adjusted_history(module):
    rows = history()[0]
    original = next(r for r in rows if r["end_date"] == "20230331")
    rows += [income("20230331", 700, original["ann_date"], "1"),
             income("20230331", 500, original["ann_date"], "4")]
    event = target(module, rows)
    assert event["eligible"] and event["seasonal_baseline"] == 500
    old = next(e for e in module.build_events(income=rows) if e["report_period"] == "2023-03-31")
    assert all("version-value-conflict" in r["reasons"] for r in old["versions"] if r["report_type"] == "1")
    assert all("version-value-conflict" not in r["reasons"] for r in old["versions"] if r["report_type"] == "4")


def test_selected_adjusted_conflict_never_falls_back_to_original_or_older_date(module):
    rows = history()[0] + [income("20230331", 300, "20240413", "4"),
                           income("20230331", 500, "20240414", "4"),
                           income("20230331", 600, "20240414", "4"),
                           income("20230331", 700, "20240414", "1")]
    event = target(module, rows)
    assert not event["eligible"] and event["seasonal_baseline"] is None
    assert "conflicting-income:2023-03-31" in event["reasons"]
    assert event["sue"] is None


def test_snapshot_latest_publication_precedes_same_day_type_authority(module):
    rows = history()[0] + [income("20230331", 500, "20240413", "4"),
                           income("20230331", 600, "20240414", "1")]
    event = target(module, rows)
    assert event["eligible"] and event["seasonal_baseline"] == 600


def test_latest_disclosed_conflicting_quarter_cannot_retreat_to_older_complete_block(module):
    rows = history()[0]
    original = next(r for r in rows if r["end_date"] == "20231231")
    rows += [income("20231231", original["n_income_attr_p"] + 1, original["ann_date"])]
    event = target(module, rows)
    assert not event["eligible"] and event["sue"] is None
    assert event["scale_end_period"] == "2023-12-31"
    assert "conflicting-income:2023-12-31" in event["reasons"]


def test_latest_disclosed_quarter_missing_yoy_base_remains_scale_endpoint(module):
    rows = [r for r in history()[0] if r["end_date"] != "20221231"]
    event = target(module, rows)
    assert event["scale_end_period"] == "2023-12-31"
    assert not event["eligible"] and "missing-income:2022-12-31" in event["reasons"]


def test_control_financial_history_requires_no_positive_sue_or_active_event(module):
    status = module.FinancialHistoryIndex(history()[0]).status(SYMBOL, "20240415")
    assert status["eligible"] and not status["errors"]
    assert status["scale_end"] == "2023-12-31" and len(status["changes"]) == 8
    event = target(module)
    assert status["scale"] == event["scale"] and status["changes"] == event["scale_changes"]
    assert not {"sue", "quarter_profit", "seasonal_baseline"} & status.keys()


def test_control_history_publication_cutoff_is_strict_and_natural_absence_can_lag(module):
    index = module.FinancialHistoryIndex(history()[0])
    before = index.status(SYMBOL, "20240120")
    after = index.status(SYMBOL, "20240121")
    assert before["eligible"] and before["scale_end"] == "2023-09-30"
    assert after["eligible"] and after["scale_end"] == "2023-12-31"


def test_control_history_bad_latest_quarter_blocks_without_old_block_rescue(module):
    rows = history()[0]
    last = next(r for r in rows if r["end_date"] == "20231231")
    rows += [income("20231231", 111, last["ann_date"])]
    status = module.FinancialHistoryIndex(rows).status(SYMBOL, "20240415")
    assert not status["eligible"] and status["scale_end"] == "2023-12-31"
    assert "conflicting-income:2023-12-31" in status["errors"]


def test_control_history_missing_internal_quarter_zero_scale_and_external_exclusion(module):
    rows = history()[0]
    incomplete = module.FinancialHistoryIndex([r for r in rows if r["end_date"] != "20220630"])
    assert not incomplete.status(SYMBOL, "20240415")["eligible"]
    zero = copy.deepcopy(rows)
    for row in zero:
        row["n_income_attr_p"] = _quarter_number(row["end_date"]) * 10
    assert "zero-scale" in module.FinancialHistoryIndex(zero).status(SYMBOL, "20240415")["errors"]
    excluded = module.FinancialHistoryIndex(rows,
        period_exclusions={(SYMBOL, "20230331"): ["known-backfill"]})
    assert "excluded-income:2023-03-31:known-backfill" in excluded.status(SYMBOL, "20240415")["errors"]
    assert not module.FinancialHistoryIndex([]).status(SYMBOL, "20240415")["eligible"]


def test_control_history_cache_reuses_visible_versions_and_returns_independent_copies(module, monkeypatch):
    calls, original = [], module._snapshot

    def counted(*args, **kwargs):
        calls.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "_snapshot", counted)
    index = module.FinancialHistoryIndex(history()[0])
    first = index.status(SYMBOL, "20240201")
    first["changes"][0]["change"] = -999
    later = index.status(SYMBOL, "20240301")
    assert later["changes"][0]["change"] != -999 and calls == [SYMBOL]
    index.status("002415.SZ", "20240301")
    assert calls == [SYMBOL, "002415.SZ"]


@pytest.mark.parametrize("end,ann", [("20230331", "bad"), ("not-a-period", "bad"), ("20230102", "bad")])
def test_control_history_unknown_publication_and_invalid_period_remain_blocking(module, end, ann):
    rows = history()[0] + [income(end, 123, ann)]
    index = module.FinancialHistoryIndex(rows)
    first, cached = index.status(SYMBOL, "20240201"), index.status(SYMBOL, "20240301")
    assert not first["eligible"] and cached == first
    assert any(error.startswith("unresolved-income-date:") for error in first["errors"])


def test_invalid_report_period_with_known_date_enters_cache_only_when_public(module):
    rows = history()[0] + [income("20230102", 123, "20240301")]
    index = module.FinancialHistoryIndex(rows)
    assert index.status(SYMBOL, "20240301")["eligible"]
    after = index.status(SYMBOL, "20240302")
    assert not after["eligible"] and "invalid-income:None" in after["errors"]


def test_future_income_revision_does_not_rewrite_cached_or_uncached_control_history(module):
    rows = history()[0]
    reference = module.FinancialHistoryIndex(rows).status(SYMBOL, "20240415")
    later = income("20230331", 999999, "20240416", "4")
    index = module.FinancialHistoryIndex(rows + [later])
    assert index.status(SYMBOL, "20240415") == reference
    assert index.status(SYMBOL, "20240416") == reference
    assert index.status(SYMBOL, "20240417")["scale"] != reference["scale"]
