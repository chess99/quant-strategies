"""H1 纯目标调度：合成输入检验时序和控制匹配，不计算投资收益。"""

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


SOURCE = Path(__file__).resolve().parents[1] / "h1_portfolio.py"
CALENDAR = pd.bdate_range("2013-01-01", "2024-03-29")
DATES = CALENDAR[(CALENDAR >= "2024-01-08") & (CALENDAR <= "2024-01-26")]


@pytest.fixture
def module():
    spec = importlib.util.spec_from_file_location("personal_h1_portfolio", SOURCE)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def event(number, score, published="2024-01-05", period="2023-12-31", **extra):
    return dict(symbol=f"{600000 + number}.SH", sue=score, eligible=score > 0,
                publication_date=published, report_period=period, reasons=[], **extra)


def market(count=12, industries=None):
    rows = []
    for day in DATES:
        previous = CALENDAR[CALENDAR.get_loc(day) - 1]
        for number in range(count):
            rows.append(dict(symbol=f"SH{600000 + number}", trade_date=day,
                observation_date=previous, industry=(industries or {}).get(number, "110000"),
                screen_eligible=True, in_historical_universe=True,
                circulating_market_cap_lag=100. + number, amount_med20_lag=30_000_000. + number,
                open=10000. - number, close=number + 1., market_cap=10000. - number))
    return SimpleNamespace(bars=pd.DataFrame(rows), calendar=DATES)


def build(module, inputs=None, events=None, **kwargs):
    return module.build_schedules(inputs or market(), events or [event(0, 5)], CALENDAR,
                                 kwargs.pop("history_checker", lambda symbol, cutoff_date: True),
                                 **kwargs)


def primary_candidates(result, day="2024-01-08"):
    frame = result.selections
    return frame[frame.role.eq("primary_candidate") & frame.scheduled_date.eq(pd.Timestamp(day))]


def test_publication_cutoff_age_highest_event_and_fixed_cash_slot(module):
    events = [event(0, 3), event(0, 5, period="2023-09-30"),
              event(1, 100, published="2024-01-08"), event(2, 10, published="2014-01-02"),
              event(3, -2)]
    result = build(module, events=events)
    first = result.primary.iloc[0]
    assert first.scheduled_date == first.execution_date == pd.Timestamp("2024-01-08")
    assert first.observation_date == pd.Timestamp("2024-01-07")
    assert first.feature_observation_date == pd.Timestamp("2024-01-05")
    assert first.weights == {"SH600000": pytest.approx(.95 / 30)}
    candidates = primary_candidates(result)
    assert len(candidates) == 2
    assert len(result.event_catalog) == len(events)
    by_score = candidates.set_index("sue")
    assert by_score.loc[3, "reason"] == "duplicate-symbol"
    assert by_score.loc[5, "age_sessions"] == 1
    assert result.audit["periods"][0]["signal_reason_counts"] == {
        "ineligible-signal": 1, "not-yet-public": 1, "signal-expired": 1, "active": 2}
    catalog = result.event_catalog.set_index("sue")
    assert catalog.loc[5, "first_tradable_date"] == pd.Timestamp("2024-01-08")
    assert catalog.loc[5, "last_active_date"] == pd.Timestamp("2024-03-29")


def test_industry_limit_and_symbol_ties_and_maximum_thirty(module):
    industries = {number: f"{110000 + (number // 5) * 10000}" for number in range(90)}
    inputs = market(90, industries)
    result = build(module, inputs, [event(i, 10) for i in reversed(range(90))])
    weights = result.primary.iloc[0].weights
    assert len(weights) == 30 and sum(weights.values()) == pytest.approx(.95)
    assert list(weights)[:4] == [f"SH{600000 + i}" for i in range(4)]
    assert "SH600004" not in weights
    chosen = primary_candidates(result).query("selected")
    assert chosen.groupby("industry").size().max() <= 4
    assert "industry-cap" in set(primary_candidates(result).reason)
    assert "portfolio-full" in set(primary_candidates(result).reason)


def test_no_current_or_future_price_fields_affect_selection(module):
    inputs = market()
    events = [event(0, 5), event(1, 4)]
    first = build(module, inputs, events)
    changed = copy.deepcopy(inputs)
    for name in ("open", "close", "market_cap"):
        changed.bars[name] = np.nan
    changed.bars.loc[changed.bars.trade_date.gt(DATES[0]), "circulating_market_cap_lag"] *= 1e6
    second = build(module, changed, events)
    assert first.primary.iloc[0].weights == second.primary.iloc[0].weights
    for seed in first.controls:
        assert first.controls[seed].iloc[0].weights == second.controls[seed].iloc[0].weights


def test_same_eligibility_history_financials_and_historical_universe(module):
    inputs = market()
    inputs.bars.loc[inputs.bars.symbol.eq("SH600001"), "industry"] = "480000"
    inputs.bars.loc[inputs.bars.symbol.eq("SH600002"), "screen_eligible"] = False
    inputs.bars.loc[inputs.bars.symbol.eq("SH600003"), "in_historical_universe"] = False
    calls = []

    def checker(symbol, cutoff_date):
        calls.append((symbol, cutoff_date))
        return symbol != "SH600004"

    result = build(module, inputs, [event(i, 20 - i) for i in range(5)], history_checker=checker)
    assert list(result.primary.iloc[0].weights) == ["SH600000"]
    reasons = set(primary_candidates(result).reason)
    assert {"excluded-industry", "market-ineligible", "not-historical-universe", "financial-history"} <= reasons
    assert all(symbol.startswith("SH") and date in DATES for symbol, date in calls)
    for schedule in result.controls.values():
        assert set(schedule.iloc[0].weights).isdisjoint({f"SH60000{i}" for i in range(5)})


def test_control_slots_industries_rank_distance_and_full_seed_distribution(module):
    industries = {i: "110000" if i < 6 else "220000" for i in range(12)}
    result = build(module, market(industries=industries), [event(2, 8), event(7, 7)])
    assert list(result.controls) == list(range(20261114, 20261134))
    selected = set(result.primary.iloc[0].weights)
    expected_industries = {industries[int(s[2:]) - 600000] for s in selected}
    for schedule in result.controls.values():
        weights = schedule.iloc[0].weights
        assert len(weights) == 2 and set(weights).isdisjoint(selected)
        assert all(w == pytest.approx(.95 / 30) for w in weights.values())
        assert {industries[int(s[2:]) - 600000] for s in weights} == expected_industries
    assert result.audit["confirmation_ready"]
    assert 1 <= result.audit["effective_distinct_controls"] <= 20
    matches = result.selections.query("role == 'control_match'")
    assert matches.status.eq("matched").all() and matches.distance.notna().all()


def test_no_ties_means_one_effective_control_and_no_forced_randomization(module):
    inputs = market(4)
    result = build(module, inputs)
    assert result.audit["effective_distinct_controls"] == 1
    assert all(list(frame.iloc[0].weights) == ["SH600001"] for frame in result.controls.values())


def test_exact_rank_ties_are_seeded_reproducible_and_row_order_independent(module):
    inputs = market(12)
    first = build(module, inputs, [event(3, 5)])
    inputs.bars = inputs.bars.sample(frac=1, random_state=42)
    repeated = build(module, inputs, [event(3, 5)])
    alternatives = set()
    for seed in first.controls:
        one, two = first.controls[seed].iloc[0], repeated.controls[seed].iloc[0]
        assert one.weights == two.weights
        assert set(one.weights) <= {"SH600002", "SH600004"}
        alternatives.update(one.weights)
    assert alternatives == {"SH600002", "SH600004"}


def test_outside_market_event_is_rejected_without_blocking_common_pool(module):
    result = build(module, events=[event(0, 5), event(99, 100)])
    assert list(result.primary.iloc[0].weights) == ["SH600000"]
    assert result.audit["confirmation_ready"]
    assert primary_candidates(result).query("symbol == 'SH600099'").iloc[0].reason == "missing-market-bar"


@pytest.mark.parametrize("column", ["circulating_market_cap_lag", "amount_med20_lag"])
def test_missing_matching_features_exclude_common_pool_without_future_repair(module, column):
    inputs = market()
    inputs.bars.loc[inputs.bars.symbol.eq("SH600005") & inputs.bars.trade_date.eq(DATES[0]), column] = np.nan
    result = build(module, inputs)
    assert result.primary.iloc[0].weights
    assert result.audit["confirmation_ready"]
    assert result.audit["periods"][0]["missing_matching_symbols"] == ["SH600005"]
    coverage = result.audit["missing_matching_by_year_industry"]
    assert coverage == [{"year": 2024, "industry": "110000", "observations": 1,
                         "symbols": 1}]
    for schedule in result.controls.values():
        assert "SH600005" not in schedule.iloc[0].weights


def test_missing_primary_matching_input_excludes_both_sides(module):
    inputs = market()
    inputs.bars.loc[inputs.bars.symbol.eq("SH600000"), "circulating_market_cap_lag"] = np.nan
    result = build(module, inputs, [event(0, 100), event(1, 5)])
    assert list(result.primary.iloc[0].weights) == ["SH600001"]
    rejected = primary_candidates(result).query("symbol == 'SH600000'").iloc[0]
    assert rejected.reason == "missing-matching-input"
    assert result.audit["confirmation_ready"]


def test_small_industry_fallback_preserves_primary_exposure_and_records_overlap(module):
    result = build(module, market(1))
    assert result.primary.iloc[0].weights
    assert result.audit["confirmation_ready"]
    assert all(frame.iloc[0].weights == result.primary.iloc[0].weights
               for frame in result.controls.values())
    matches = result.selections.query("role == 'control_match'")
    assert matches.status.eq("overlap").all()
    assert matches.reason.eq("no-independent-selection-identification").all()
    assert result.audit["periods"][0]["overlap_industries"] == ["110000"]


def test_small_industry_reuses_entire_basket_not_only_unfillable_slot(module):
    inputs = market(5, {0: "110000", 1: "110000", 2: "110000", 3: "220000", 4: "220000"})
    result = build(module, inputs, [event(0, 5), event(1, 4), event(3, 3)])
    for schedule in result.controls.values():
        assert set(schedule.iloc[0].weights) == {"SH600000", "SH600001", "SH600004"}
        assert sum(schedule.iloc[0].weights.values()) == pytest.approx(.95 * 3 / 30)
    assert result.audit["periods"][0]["overlap_industries"] == ["110000"]


@pytest.mark.parametrize("delay", [2, 5])
def test_delay_changes_only_execution_date_not_information_or_selection(module, delay):
    events = [event(0, 5), event(1, 100, published="2024-01-08")]
    immediate = build(module, events=events)
    delayed = build(module, events=events, delay_sessions=delay)
    before, after = immediate.primary.iloc[0], delayed.primary.iloc[0]
    assert after.execution_date == CALENDAR[CALENDAR.get_loc(before.execution_date) + delay]
    for name in ("scheduled_date", "observation_date", "feature_observation_date", "weights"):
        assert before[name] == after[name]
    assert after.weights == {"SH600000": pytest.approx(.95 / 30)}


def test_calendar_must_cover_financial_warmup_earliest_event_and_evaluation_end(module):
    with pytest.raises(ValueError, match="calendar.*cover"):
        module.build_schedules(market(), [event(0, 5, published="2014-01-02")], DATES,
                               lambda symbol, cutoff_date: True)
    with pytest.raises(ValueError, match="calendar.*cover"):
        module.build_schedules(market(), [event(0, 5)], CALENDAR[CALENDAR <= DATES[-2]],
                               lambda symbol, cutoff_date: True)
    with pytest.raises(ValueError, match="calendar.*cover"):
        module.build_schedules(market(), [event(0, 5, published="2012-12-30")], CALENDAR,
                               lambda symbol, cutoff_date: True)


def test_stale_or_future_observation_rejects_candidate_and_blocks_date(module):
    inputs = market()
    mask = inputs.bars.symbol.eq("SH600000") & inputs.bars.trade_date.eq(DATES[0])
    inputs.bars.loc[mask, "observation_date"] = DATES[0]
    result = build(module, inputs)
    assert result.primary.iloc[0].weights == {}
    assert primary_candidates(result).iloc[0].reason == "noncausal-market-observation"
    assert not result.audit["periods"][0]["confirmation_ready"]


def test_duplicate_bar_or_duplicate_first_event_fails_closed(module):
    inputs = market()
    inputs.bars = pd.concat([inputs.bars, inputs.bars.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate.*bar"):
        build(module, inputs)
    with pytest.raises(ValueError, match="duplicate.*event"):
        build(module, events=[event(0, 5), event(0, 6)])


def test_midweek_requested_start_does_not_create_extra_rebalance(module):
    result = build(module, start="2024-01-10", end="2024-01-23")
    assert list(result.primary.scheduled_date) == [pd.Timestamp("2024-01-15"), pd.Timestamp("2024-01-22")]


def test_signal_age_sixty_included_sixty_one_excluded(module):
    start = CALENDAR.get_loc(DATES[0])
    live = CALENDAR[start - 60].strftime("%Y-%m-%d")
    expired = CALENDAR[start - 61].strftime("%Y-%m-%d")
    result = build(module, events=[event(0, 5, live), event(1, 100, expired)])
    assert list(result.primary.iloc[0].weights) == ["SH600000"]
    assert primary_candidates(result).iloc[0].age_sessions == 60
    assert result.audit["periods"][0]["signal_reason_counts"]["signal-expired"] == 1


def test_no_signal_means_cash_in_all_accounts_with_an_empty_catalog(module):
    result = module.build_schedules(market(), [], CALENDAR, lambda symbol, cutoff_date: True)
    assert result.event_catalog.empty
    assert all(weights == {} for weights in result.primary.weights)
    assert all(weights == {} for frame in result.controls.values() for weights in frame.weights)
