"""单一512100源范围固定；不计算投资收益、不以缺失冒充无分红。"""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def source():
    path = Path(__file__).resolve().parents[1] / "collect_smallcap_etf_inputs.py"
    spec = importlib.util.spec_from_file_location("smallcap_etf_source_tests", path)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_request_scope_is_exactly_the_approved_fourteen_public_queries(source):
    rows = source.request_plan()
    assert len(rows) == 14 and len({row["url"] for row in rows}) == 14
    assert sum(row["kind"] == "tencent-raw" for row in rows) == 11
    assert "2016-11-04,2016-12-31" in next(row["url"] for row in rows if row["id"] == "tencent-2016")
    assert "2026-01-01,2026-10-23" in next(row["url"] for row in rows if row["id"] == "tencent-2026")
    assert not any("tushare" in row["url"] or "token=" in row["url"] for row in rows)


def test_only_whitelisted_requests_can_be_fetched_and_no_execution_means_cache_only(source, tmp_path):
    calls = []
    def transport(url):
        calls.append(url); return b"public-source-only"
    request = source.request_plan()[0]
    with pytest.raises(ValueError, match="explicit --execute"):
        source.fetch_one(tmp_path, request, execute=False, transport=transport)
    body = source.fetch_one(tmp_path, request, execute=True, transport=transport)
    assert body == b"public-source-only" and calls == [request["url"]]
    assert source.fetch_one(tmp_path, request, execute=False, transport=transport) == body
    with pytest.raises(ValueError, match="fixed request scope"):
        source.fetch_one(tmp_path, dict(request, url="https://example.com/new-query"), execute=True, transport=transport)
    assert len(calls) == 1


def test_action_page_failures_and_census_conflicts_never_become_zero_actions(source):
    with pytest.raises(ValueError):
        source.SOURCE.parse_action_candidates("<html>blocked</html>", source.SYMBOL)
    first = dict(candidate_events=[dict(action_type="cash_dividend", action_date="2020-01-02", cash_per_share=.1)])
    second = dict(cash_events=[], share_change_candidates=[])
    with pytest.raises(ValueError, match="cash action census conflict"):
        source.check_actions(first, second)


def test_secondary_share_candidates_are_not_silently_dropped(source):
    candidate = dict(action_type="share-change-candidate", provider_row={"拆分折算日":"2022-09-02","拆分折算比例":"1:0.3656"})
    result = source.check_actions(dict(candidate_events=[candidate]),
        dict(cash_events=[],share_change_candidates=[dict(first_adjusted_trade_date="2022-09-05",share_multiplier=.36555)]))
    assert result["secondary_share_change_candidates"] == [candidate]


def test_official_full_session_halt_sets_only_known_zero_turnover_and_keeps_no_price(source):
    days = pd.to_datetime(["2022-09-01", "2022-09-02", "2022-09-05"])
    bars = pd.DataFrame(dict(symbol=[source.SYMBOL]*3, trade_date=days, open=[.99,np.nan,2.71],
        high=[1.,np.nan,2.72], low=[.98,np.nan,2.70], close=[.99,np.nan,2.71],
        volume=[100000.,np.nan,50000.], amount=[99000.,np.nan,135500.]))
    review = dict(official_suspensions=[dict(date="2022-09-02", full_session=True,
        source_document_id="merge-plan")])
    result = source.apply_known_suspensions(bars, review)
    halt = result.iloc[1]
    assert halt.volume == halt.amount == 0.
    assert halt[["open","high","low","close"]].isna().all()
    bars.loc[1,"open"] = .991
    with pytest.raises(ValueError, match="halt conflicts with an actual quote"):
        source.apply_known_suspensions(bars, review)


def test_legal_merge_updates_pending_units_and_lag_volume_without_trading_the_halt(source,tmp_path):
    account=source.load("smallcap_native_unit_test",source.ROOT/"studies/personal-active-quant/account.py")
    validator=source.load("smallcap_independent_unit_test",source.ROOT/"studies/personal-active-quant/h1_validate.py")
    days=pd.bdate_range("2022-08-01","2022-09-07")
    merged=days>=pd.Timestamp("2022-09-02")
    bars=pd.DataFrame(dict(symbol=[source.SYMBOL]*len(days),trade_date=days,
        open=np.where(merged,2.711,.991),close=np.where(merged,2.711,.991),
        volume=np.where(merged,36555.,100000.),buy_blocked=False,sell_blocked=False,paused=False))
    halt=bars.trade_date.eq("2022-09-02")
    bars.loc[halt,["open","close"]]=np.nan
    bars.loc[halt,"volume"]=0.;bars.loc[halt,["buy_blocked","sell_blocked","paused"]]=True
    actions=pd.DataFrame([dict(symbol=source.SYMBOL,ex_date=pd.Timestamp("2022-09-02"),
        record_date=pd.Timestamp("2022-09-01"),pay_date=pd.NaT,cash_per_share=0.,share_multiplier=.36555,
        share_available_date=pd.Timestamp("2022-09-05"),unit_rounding_policy="ceil",
        unit_rounding_source_ref="official-preknown-merge",source_ref="official-preknown-merge")])
    plans=[dict(execution_date=pd.Timestamp(day),observation_date=pd.Timestamp(day)-pd.offsets.BDay(),
                weights={source.SYMBOL:.8}) for day in ["2022-08-31","2022-09-01"]]
    parameters=dict(initial_cash=100000.,asset_type="stock",commission=0.,min_commission=0.,
        slippage=0.,max_adv=.01,retry_days=8,cash_dividend_tax=.2,stock_bonus_tax=.2)
    overrides={source.SYMBOL:dict(asset_type="etf",cash_dividend_tax=0.,stock_bonus_tax=0.)}
    result=account.run_account(bars,days[days>="2022-08-31"],plans,actions=actions,
        instrument_overrides=overrides,**parameters)
    action=result["actions"].iloc[0]
    assert action.shares_before==2000 and action.shares_after==732
    assert action.unit_available_before==2000 and action.unit_available_credited==732
    assert action.unit_rounding_valuation_price_source=="known-ex-reference"
    assert not result["trades"].trade_date.eq("2022-09-02").any()
    restored=result["trades"].loc[result["trades"].trade_date.eq(pd.Timestamp("2022-09-05"))].iloc[0]
    assert restored.lag_median_volume==pytest.approx(36555.) and restored.filled_shares==300
    request=result["orders"].loc[result["orders"].trade_date.eq(pd.Timestamp("2022-09-05"))].iloc[0]
    assert request.requested_shares < 30000  # cached target has changed from old to new units.
    for name,frame in result.items():
        if isinstance(frame,pd.DataFrame):frame.to_csv(tmp_path/(name+".csv"),index=False)
    checked=validator.validate_account(tmp_path,parameters=parameters,instrument_overrides=overrides,
        raw_bars=bars,source_actions=actions,expected_metrics=result["metrics"],require_full=True)
    assert checked["all_passed"],checked["issues"]
    assert checked["independent_price_check"]["participation_check"]["status"]=="verified"
