import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

STUDY = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("jlaw_ai_review", STUDY / "run_review.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def prices():
    dates = pd.bdate_range("2018-01-01", periods=400)
    close = np.linspace(10, 20, len(dates))
    p = pd.DataFrame({"symbol": "SH600001", "trade_date": dates, "open": close,
        "high": close * 1.005, "low": close * .995, "close": close,
        "adj_open": close, "adj_close": close, "volume": 4e6, "money": 8e7,
        "paused": False, "is_st": False, "state_known": True})
    return p


def pullback_prices():
    p = prices()
    # Breakout at 395; first return to its fixed pivot at 399.
    pivot = float(p.high.iloc[375:395].max())
    p.loc[395, ["open", "close", "adj_open", "adj_close", "high", "low", "volume"]] = [pivot*1.01, pivot*1.025, pivot*1.01, pivot*1.025, pivot*1.03, pivot*1.005, 8e6]
    for i in [396,397,398]:
        p.loc[i, ["open", "close", "adj_open", "adj_close", "high", "low", "volume"]] = [pivot*1.04,pivot*1.04,pivot*1.04,pivot*1.04,pivot*1.05,pivot*1.025,4e6]
    p.loc[399, ["open", "close", "adj_open", "adj_close", "high", "low", "volume"]] = [pivot*1.01,pivot*1.005,pivot*1.01,pivot*1.005,pivot*1.015,pivot*.985,2e6]
    return p


def test_first_pullback_is_causal_and_prior_touch_disqualifies():
    p=pullback_prices()
    f=module.candidate_features(p)
    assert bool(f.iloc[-1].candidate)
    assert f.iloc[-1].breakout_index == 395
    p.loc[397,"low"] = f.iloc[-1].pivot
    assert not bool(module.candidate_features(p).iloc[-1].candidate)


def test_future_rows_cannot_change_features_or_visible_packet():
    p=pullback_prices()
    before=module.candidate_features(p.iloc[:390])
    changed=p.copy()
    changed.loc[390:, ["open","high","low","close","adj_open","adj_close","volume","money"]] *= 99
    after=module.candidate_features(changed).iloc[:390]
    pd.testing.assert_frame_equal(before,after)
    assert module.visible_packet("C01",p,389,{}) == module.visible_packet("C01",changed,389,{})


def test_normalized_packet_has_no_identity_or_absolute_time():
    packet=module.visible_packet("C01",pullback_prices(),399,{})
    text=json.dumps(packet)
    assert "SH600001" not in text and "2019-" not in text
    assert packet["bars"][-1]["close"] == 100
    assert packet["bars"][-1]["day"] == 0
    assert len(packet["bars"]) == 252
    p=pullback_prices();p[["adj_open","adj_close"]] *= 13
    scaled=module.visible_packet("C01",p,399,{})
    assert np.allclose([b["close"] for b in scaled["bars"]], [b["close"] for b in packet["bars"]])
    assert scaled["bars"]==packet["bars"] and scaled["features"]==packet["features"]


def test_primary_packet_does_not_supply_unverified_financial_performance():
    packet=module.visible_packet("C01",pullback_prices(),399,{"visible_reports":12,
        "notice_age_days":32,"latest_revenue_growth_yoy":3.0,"growth_acceleration":2.0,
        "symbol":"SH600001","notice_date":"2019-08-01","revenue":999999})
    context=packet["financial_context"]
    assert context["visible_reports"]==12 and context["notice_age_days"]==32
    assert context["latest_revenue_growth_yoy"] is None and context["growth_acceleration"] is None
    assert context["status"]=="not_supplied_unverified_original_disclosure"
    assert "SH600001" not in json.dumps(packet) and "2019-08-01" not in json.dumps(packet)


def test_financial_visibility_requires_announcement_and_update_before_observation():
    frame=pd.DataFrame({"symbol":["SH600001"]*3,
        "report_date":pd.to_datetime(["2018-03-31","2019-03-31","2019-06-30"]),
        "notice_date":pd.to_datetime(["2018-04-20","2019-04-20","2019-08-20"]),
        "update_date":pd.to_datetime(["2018-04-20","2020-01-01","2019-08-20"]),
        "quarter_revenue":[100,150,160]})
    first=module.financial_packet(frame,"SH600001",pd.Timestamp("2019-08-20"))
    assert first["visible_reports"] == 1
    assert first["latest_revenue_growth_yoy"] is None
    changed=pd.concat([frame,pd.DataFrame({"symbol":["SH600001"],"report_date":[pd.Timestamp("2021-03-31")],"notice_date":[pd.Timestamp("2021-04-20")],"update_date":[pd.Timestamp("2021-04-20")],"quarter_revenue":[99999]})],ignore_index=True)
    assert module.financial_packet(changed,"SH600001",pd.Timestamp("2019-08-20")) == first


def test_stable_year_quota_sampling_is_independent_of_input_order_and_unique_symbol():
    candidates=[]
    for year in range(2016,2027):
        for j in range(8):
            candidates.append({"symbol":f"SH{year}{j:02d}","signal_date":pd.Timestamp(f"{year}-03-01"),"row_index":300})
    a=module.sample_candidates(candidates)
    b=module.sample_candidates(list(reversed(candidates)))
    assert a == b and len(a)==32 and len({x["symbol"] for x in a})==32
    assert {x["case_id"] for x in a} == {f"C{i:02d}" for i in range(1,33)}
    assert module.case_fingerprint(a)==module.case_fingerprint(b)


def test_decisions_are_exhaustive_and_watch_is_not_buy():
    packets=[{"case_id":"C01"},{"case_id":"C02"}]
    valid={"decisions":[{"case_id":"C01","decision":"watch"},{"case_id":"C02","decision":"accept"}]}
    result=module.validate_decisions(valid,packets)
    assert not module.should_trade(result["C01"],"ai")
    assert module.should_trade(result["C01"],"mechanical")
    assert module.should_trade(result["C02"],"ai")
    with pytest.raises(ValueError):module.validate_decisions({"decisions":valid["decisions"][:1]},packets)
    with pytest.raises(ValueError):module.validate_decisions({"decisions":[{"case_id":"C01","decision":"buy"},{"case_id":"C02","decision":"accept"}]},packets)


def test_cost_inclusive_win_rate_uses_only_closed_filled_trades():
    cases=[{"status":"closed","filled":True,"net_pnl":1,"net_return":.1},
           {"status":"closed","filled":True,"net_pnl":-1,"net_return":-.1},
           {"status":"not_filled","filled":False,"net_pnl":0,"net_return":0},
           {"status":"open","filled":True,"net_pnl":2,"net_return":.2}]
    summary=module.case_summary(cases)
    assert summary["closed_trades"]==2 and summary["win_rate"]==.5
    assert summary["filled_trades"]==3 and summary["case_count"]==4


def test_prepare_does_not_call_future_evaluation(tmp_path,monkeypatch):
    monkeypatch.setattr(module,"load_prepare_data",lambda *args: (_ for _ in ()).throw(RuntimeError("prepare loader reached")))
    monkeypatch.setattr(module,"evaluate_case",lambda *args:pytest.fail("future evaluation during prepare"))
    with pytest.raises(RuntimeError,match="prepare loader reached"):
        module.prepare(tmp_path)


def test_entry_rule_uses_next_open_chase_and_risk_bounds():
    assert module.planned_shares(1e6,100,95,99) > 0
    assert module.planned_shares(1e6,103,95,99)==0
    assert module.planned_shares(1e6,100,90,99)==0
    assert module.planned_shares(1e6,100,99.5,99)==0
    assert module.planned_shares(1e6,96,94,100)==0
    shares=module.planned_shares(1e6,100,95,99)
    assert shares%100==0 and shares*100<=100000


def tiny_market():
    dates=pd.bdate_range("2020-01-01",periods=111)
    fields={k:np.full((111,1),v,dtype=float) for k,v in
            {"open":100,"close":100,"adj_open":100,"adj_close":100,"volume":1e6,"high_limit":110,"low_limit":90}.items()}
    fields.update({"paused":np.zeros((111,1),bool),"is_st":np.zeros((111,1),bool),"state_known":np.ones((111,1),bool)})
    p=pd.DataFrame({"symbol":"SH600001","trade_date":dates,"open":100.,"high":101.,"low":99.,"close":100.,"adj_open":100.,"adj_close":100.,"volume":1e6})
    market=SimpleNamespace(calendar=dates,day_index={d:i for i,d in enumerate(dates)},symbol_index={"SH600001":0},
                           arrays=fields,actions=pd.DataFrame(),review_frames={"SH600001":p})
    market.point=lambda day,symbol:(market.day_index[pd.Timestamp(day)],0)
    case={"case_id":"C01","symbol":"SH600001","signal_date":str(dates[40].date())}
    packet={"features":{"pivot":100.,"planned_stop":95.}}
    return market,case,packet


def test_actual_trade_costs_and_previous_close_exit_are_causal():
    market,case,packet=tiny_market()
    market.arrays["close"][45,0]=market.arrays["adj_close"][45,0]=94
    market.arrays["open"][46,0]=market.arrays["adj_open"][46,0]=94
    market.review_frames["SH600001"].loc[45,["close","adj_close"]]=94
    market.review_frames["SH600001"].loc[46,["open","adj_open"]]=94
    result,book=module.evaluate_case(market,case,packet)
    assert result["status"]=="closed" and result["exit_date"]==str(market.calendar[46].date())
    assert result["exit_reason"]=="previous_close_stop"
    assert result["net_return"]<-.06 and result["fees"]>0
    assert result["net_pnl"]==pytest.approx(book.cash-1e6)
    assert result["account_return"]==pytest.approx(result["net_pnl"]/1e6)


def test_watch_creates_no_book_or_order_and_counts_zero_in_original_case_mean():
    market,case,packet=tiny_market()
    result,book=module.evaluate_case(market,case,packet,enabled=False)
    assert book is None and result["status"]=="filtered_out" and result["account_return"]==0
    summary=module.case_summary([result,{"filled":True,"status":"closed","net_pnl":1000,"net_return":.02,"account_return":.001}])
    assert summary["mean_account_return_all_original_cases"]==.0005
    assert summary["win_rate"]==1


def test_60th_day_close_execution_uses_close_not_open_price_limit_state():
    market,case,packet=tiny_market()
    market.arrays["open"][100,0]=market.arrays["adj_open"][100,0]=90
    market.review_frames["SH600001"].loc[100,["open","adj_open"]]=90
    result,book=module.evaluate_case(market,case,packet)
    assert result["status"]=="closed" and result["exit_execution"]=="close"
    assert result["exit_date"]==str(market.calendar[100].date())
    assert result["holding_sessions"]==60


def test_unmodeled_delisting_invalidates_case_without_artificial_zero_sale():
    market,case,packet=tiny_market()
    market.actions=pd.DataFrame({"action_date":[market.calendar[50]],"symbol":["SH600001"],"action_type":["delisting"],"cash_per_share":[0.]})
    result,book=module.evaluate_case(market,case,packet)
    assert result["status"]=="input_invalid" and result["account_return"] is None
    assert "SH600001" in book.positions and book.positions["SH600001"].shares>0
    assert module.case_summary([result])["mean_account_return_all_original_cases"] is None


def test_complete_evidence_is_locked_before_future_loader(tmp_path,monkeypatch):
    prepared=tmp_path/"prepared";prepared.mkdir()
    packets=[{"case_id":"C01"}]
    module.write_json(prepared/"blind_cases.json",packets)
    fingerprint=module.case_fingerprint([])
    module.write_json(prepared/"manifest.json",{"visible_pack_sha256":module.digest(packets),"case_fingerprint":fingerprint})
    private=tmp_path/"private";private.mkdir()
    module.write_json(private/"private_mapping.json",{"fingerprint":fingerprint,"cases":[]})
    monkeypatch.setattr(module,"prepare_result_directory",lambda *args,**kwargs:private)
    decision_file=tmp_path/"decisions.json"
    module.write_json(decision_file,{"decisions":[{"case_id":"C01","decision":"accept","reason":"clear contraction","evidence_bars":[[-20,0]]}]})
    def loader(mapping):
        assert (private/"decisions.lock.json").exists()
        raise RuntimeError("future loader only after lock")
    monkeypatch.setattr(module,"load_evaluation_market",loader)
    with pytest.raises(RuntimeError,match="only after lock"):
        module.evaluate(prepared,decision_file)
    changed={"decisions":[{"case_id":"C01","decision":"reject","reason":"changed","evidence_bars":[[-20,0]]}]}
    module.write_json(decision_file,changed)
    with pytest.raises(ValueError,match="already locked"):
        module.evaluate(prepared,decision_file)


def test_mapping_fingerprint_is_recomputed_not_trusted_as_a_label(tmp_path,monkeypatch):
    prepared=tmp_path/"prepared";prepared.mkdir()
    packets=[{"case_id":"C01"}]
    original=[{"case_id":"C01","symbol":"SH600001","signal_date":"2020-01-02"}]
    fingerprint=module.case_fingerprint(original)
    module.write_json(prepared/"blind_cases.json",packets)
    module.write_json(prepared/"manifest.json",{"visible_pack_sha256":module.digest(packets),"case_fingerprint":fingerprint})
    private=tmp_path/"private";private.mkdir()
    changed=[dict(original[0],symbol="SH600002")]
    module.write_json(private/"private_mapping.json",{"fingerprint":fingerprint,"cases":changed})
    monkeypatch.setattr(module,"prepare_result_directory",lambda *args,**kwargs:private)
    monkeypatch.setattr(module,"load_evaluation_market",lambda *args:pytest.fail("tampered mapping reached future loader"))
    decision_file=tmp_path/"decisions.json"
    module.write_json(decision_file,{"decisions":[{"case_id":"C01","decision":"accept","reason":"frozen","evidence_bars":[[-20,0]]}]})
    with pytest.raises(ValueError,match="private mapping changed"):
        module.evaluate(prepared,decision_file)
