import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def module():
    path=Path(__file__).parents[1]/"credit_diagnostics.py"
    spec=importlib.util.spec_from_file_location("credit_diagnostics",path)
    result=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=result
    spec.loader.exec_module(result)
    return result


def test_attribution_reconciles_cash_market_value_and_latent_tax():
    m=module()
    cash=pd.DataFrame([
        dict(trade_date=pd.NaT,event="initial_cash",symbol=None,amount=1000.),
        dict(trade_date="2020-01-02",event="buy",symbol="a",amount=-1000.),
        dict(trade_date="2020-01-10",event="dividend_payment",symbol="a",amount=50.)])
    trades=pd.DataFrame([dict(trade_date="2020-01-02",symbol="a",side="buy",filled_shares=100)])
    holdings=pd.DataFrame([dict(trade_date="2020-01-20",symbol="a",shares=100,market_value=1200.)])
    corp=pd.DataFrame([dict(trade_date="2020-01-10",symbol="a",action_type="cash_dividend",
        shares_before=100,shares_after=100,receivable=50.,payment_date="2020-01-10")])
    equity=pd.DataFrame([dict(trade_date="2020-01-20",total_value=1240.,dividend_tax_liability=10.)])
    frame,summary=m.bank_attribution(cash,trades,holdings,corp,equity,pd.DataFrame())
    assert frame.iloc[0].profit==pytest.approx(240.)
    assert frame.iloc[0].terminal_tax==pytest.approx(10.)
    assert summary["reconciliation_residual"]==pytest.approx(0.)


def test_pending_dividend_survives_sale_and_bonus_preserves_tax_basis():
    m=module()
    trades=pd.DataFrame([
        dict(trade_date="2020-01-02",symbol="a",side="buy",filled_shares=100),
        dict(trade_date="2020-01-13",symbol="a",side="sell",filled_shares=100)])
    corp=pd.DataFrame([
        dict(trade_date="2020-01-10",symbol="a",action_type="cash_dividend",shares_before=100,
             shares_after=100,receivable=100.,payment_date="2020-01-25"),
        dict(trade_date="2020-01-10",symbol="a",action_type="bonus",shares_before=100,
             shares_after=200,receivable=np.nan,payment_date=pd.NaT)])
    tax=m.terminal_taxes(trades,corp,pd.Timestamp("2020-01-20"),pd.DataFrame())
    assert tax["a"]==pytest.approx(10.)
    receivables=m.unpaid_dividends(corp,pd.Timestamp("2020-01-20"))
    assert receivables["a"]==100.


def test_top_banks_are_frozen_from_development_weights():
    m=module()
    holdings=pd.DataFrame([
        dict(trade_date="2021-12-30",symbol="a",market_value=800.),
        dict(trade_date="2021-12-30",symbol="b",market_value=200.),
        dict(trade_date="2024-01-02",symbol="b",market_value=1000000.)])
    equity=pd.DataFrame([dict(trade_date="2021-12-30",total_value=1000.),
                         dict(trade_date="2024-01-02",total_value=1000000.)])
    top=m.development_top_banks(holdings,equity,count=1)
    assert top.symbol.tolist()==["a"]


def test_rolling_choice_cannot_use_next_year_returns():
    m=module()
    dates=pd.bdate_range("2019-02-22","2026-10-23")
    rng=np.random.default_rng(10)
    noise=rng.normal(0,.01,len(dates))
    curves={"a":pd.DataFrame({"trade_date":dates,"daily_return":noise+.001}),
            "b":pd.DataFrame({"trade_date":dates,"daily_return":noise+.0002})}
    plan=m.rolling_plan(curves,start_year=2022,end_year=2023)
    assert plan["2022"]["rule"]=="a"
    curves["b"].loc[curves["b"].trade_date.ge("2022-01-01"),"daily_return"]=.1
    changed=m.rolling_plan(curves,start_year=2022,end_year=2023)
    assert changed["2022"]["rule"]=="a"
    assert changed["2023"]["rule"]=="b"
    assert changed["2023"]["training_end"]=="2022-12-30"


def test_year_concentration_is_log_growth_not_sum_of_percent_returns():
    m=module()
    dates=pd.to_datetime(["2020-12-31","2021-12-31","2022-12-31"])
    equity=pd.DataFrame({"trade_date":dates,"daily_return":[.1,.2,-.1]})
    result=m.year_concentration(equity)
    assert result["total_log_growth"]==pytest.approx(np.log(1.1*1.2*.9))
    assert result["largest_positive_year"]=="2021"
