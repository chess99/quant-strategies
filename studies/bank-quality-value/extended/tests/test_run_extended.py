import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def module():
    path=Path(__file__).parents[1]
    sys.path.insert(0,str(path))
    spec=importlib.util.spec_from_file_location("bank_extended",path/"run_extended.py")
    result=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=result
    spec.loader.exec_module(result)
    return result


def test_timing_band_holds_state_and_never_reads_future():
    m=module()
    dates=pd.bdate_range("2020-01-01",periods=7)
    frame=pd.DataFrame({"trade_date":dates,"total_return_close":[100,103,101,97,99,103,98],
                        "sma200":100.,"sma120":100.})
    got=m.timing_path(frame,"daily_sma200_band")
    assert got.tolist()==[0.,1.,1.,0.,0.,1.,0.]
    frame.loc[6,"total_return_close"]=1000
    assert m.timing_path(frame,"daily_sma200_band").iloc[:6].equals(got.iloc[:6])


def test_credit_floor_excludes_missing_and_bad_credit():
    m=module()
    frame=pd.DataFrame({"symbol":["a","b","c"],"annual_roe":[10.,10.,10.],
        "npl_ratio":[1.,4.,1.],"provision_coverage":[200.,200.,200.],
        "cet1_ratio":[9.,9.,np.nan],"latest_profit_growth":[0.,0.,0.],
        "pb":[.5,.2,.1],"dividend_yield":[.05,.08,.1]})
    assert m.score_selector(frame,"roe_value").symbol.tolist()==["a"]


def test_same_selector_momentum_requires_price_history():
    m=module()
    frame=pd.DataFrame({"symbol":["a","b"],"annual_roe":[10.,10.],
        "npl_ratio":[1.,1.],"provision_coverage":[200.,200.],"cet1_ratio":[9.,9.],
        "latest_profit_growth":[0.,0.],"pb":[.5,.5],"dividend_yield":[.05,.05],
        "mom252_21":[.1,np.nan]})
    assert m.score_selector(frame,"value_momentum").symbol.tolist()==["a"]


def test_filtered_stock_slots_are_left_as_cash():
    m=module()
    targets=m.target_weights(["a","b","c","d","e","f","g","h"],.98,
                              allowed={"a","b"})
    assert sum(targets.values())==.245
    assert m.target_weights(["a"],.98)=={"a":.2}


def test_development_choice_ignores_later_performance():
    m=module()
    results={"a":{"development":{"sharpe":.5,"average_exposure":.5,"turnover":2.},
                   "later":{"sharpe":5}},
             "b":{"development":{"sharpe":.8,"average_exposure":.5,"turnover":1.},
                   "later":{"sharpe":-5}}}
    assert m.choose_development_winner(results)=="b"


def test_relative_max_holding_exit_cannot_immediately_reenter():
    m=module()
    blocked=set()
    assert m.reversion_selection({"a"},{"a"},{"a":-2.},{"a":0},63,blocked)==[]
    assert blocked=={"a"}
    assert m.reversion_selection(set(),{"a"},{"a":-2.},{},64,blocked)==[]
    assert m.reversion_selection(set(),{"a"},{"a":-1.4},{},65,blocked)==[]
    assert not blocked
    assert m.reversion_selection(set(),{"a"},{"a":-2.},{},66,blocked)==["a"]


def test_credit_buffer_never_subtracts_npl_from_different_report_period():
    m=module()
    frame=pd.DataFrame({"symbol":["a"],"annual_roe":[10.],"npl_ratio":[1.],
        "provision_coverage":[300.],"cet1_ratio":[9.],"latest_profit_growth":[0.],
        "pb":[.5],"dividend_yield":[.05],"loan_provision_ratio":[3.5],
        "npl_ratio_report_date":pd.to_datetime(["2021-09-30"]),
        "provision_coverage_report_date":pd.to_datetime(["2021-09-30"]),
        "loan_provision_ratio_report_date":pd.to_datetime(["2021-06-30"])})
    got=m.score_selector(frame,"credit_dividend")
    assert abs(got.iloc[0].score-.1)<1e-12


def test_rule_schedule_changes_only_current_year_and_keeps_account_settings():
    m=module()
    scenario={"selector":"credit_dividend","timing":"none","initial_cash":1e7,
              "rule_schedule":{"2023":{"selector":"dividend","timing":"contrarian120"}}}
    assert m.scenario_at(scenario,pd.Timestamp("2022-12-30"))["selector"]=="credit_dividend"
    active=m.scenario_at(scenario,pd.Timestamp("2023-01-03"))
    assert active["selector"]=="dividend"
    assert active["initial_cash"]==1e7
    assert scenario["selector"]=="credit_dividend"


def test_initial_capital_is_consistent_in_account_cash_and_config():
    from types import SimpleNamespace
    from quant_research.backtest import BacktestConfig
    m=module()
    market=SimpleNamespace(template=SimpleNamespace(config=BacktestConfig()),etf_templates={})
    book=m.new_account(market,{"initial_cash":1e7})
    assert book.cash==book.config.initial_cash==book.cash_records[0]["cash_after"]==1e7
