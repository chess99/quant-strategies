"""薄共同controller只使用合成行情；未运行任何新增投资规格。"""

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


HERE = Path(__file__).resolve().parents[1]


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


@pytest.fixture
def controller():
    return load("satellite_controller_tests",HERE/"satellite_controller.py")


def sample(periods=31,volume=1000000.):
    full=pd.bdate_range("2024-01-02",periods=periods)
    symbols=["SZ000001","SH510300","SH510500","SH511010","SH518880"]
    bars=pd.DataFrame([dict(trade_date=day,symbol=symbol,open=10.,close=10.,volume=volume,
        paused=False,buy_blocked=False,sell_blocked=False,is_st=False,state_known=True,
        high_limit=100.,low_limit=1.) for day in full for symbol in symbols])
    return full,bars


class FixedSignal:
    """测试资金执行的假信号，不提供真实收益证据。"""
    def __init__(self,force_exit=None,fixed_quantity=None):
        self.snapshots=[];self.plan_id=None;self.targets=None;self.force_exit=force_exit
        self.fixed_quantity=fixed_quantity

    def prepare(self,date,view,monthly_budget=None):
        if self.targets is None or monthly_budget is not None:
            nav=view.previous_close_nav
            quantity=int(nav*.98/view.quote("SZ000001")["open"]/100)*100
            self.targets={"SZ000001":quantity if self.fixed_quantity is None else self.fixed_quantity}
        if self.force_exit is not None and date>=self.force_exit:
            self.targets={"SZ000001":0}
        self.plan_id="fake-stock-"+str(date.date())
        self.snapshots.append(dict(trade_date=date,original_plan_nav=view.previous_close_nav,
            plan_id=self.plan_id,target_shares=dict(self.targets),names=["SZ000001"],weights={"SZ000001":1.},
            completed=[],pending=True,data_ok=True))
        return dict(self.targets)

    def settle(self,view):
        pass


def test_pure_core_preserves_all_native_tables_and_metrics(controller):
    full,bars=sample(45)
    dates=full[20:]
    core=bars[bars.symbol.isin(controller.CORE_WEIGHTS)]
    expected=controller.STRICT.ACCOUNT.run_account(core,dates,
        controller.monthly_schedule(dates,full,controller.CORE_WEIGHTS),initial_cash=100000.,
        asset_type="etf",commission=.0003,min_commission=5.,slippage=.001,max_adv=.01,
        cash_rate=0.,cash_dividend_tax=0.,stock_bonus_tax=0.,retry_days=2)
    actual=controller.run_joint_account(bars,dates,full_calendar=full,mode="core",initial_cash=100000.)
    for name,frame in expected.items():
        if isinstance(frame,pd.DataFrame):pd.testing.assert_frame_equal(frame,actual[name],check_exact=True)
        else:assert frame==actual[name]
    assert actual["sleeve_equity"].query("sleeve == 'satellite'").total_value.eq(0).all()
    assert actual["capital_plans"].planning_nav.gt(0).all()


def test_shared_etf_has_one_physical_fee_and_full_day_shared_volume(controller):
    full,bars=sample(volume=100000.)
    result=controller.run_joint_account(bars,full[20:],full_calendar=full,mode="market",initial_cash=100000.)
    fills=result["trades"].query("symbol == 'SH510300' and trade_date == @full[20]")
    assert len(fills)==1 and fills.filled_shares.iloc[0]==1000
    owned=result["sleeve_orders"].query("symbol == 'SH510300' and trade_date == @full[20] and side == 'buy'")
    assert owned.filled_shares.sum()==1000
    assert owned.fee_cny.sum()==pytest.approx(fills.total_fee.iloc[0])
    assert set(owned.sleeve)=={"satellite","core"}
    daily=result["sleeve_cash"].groupby("sleeve").cash_after.min()
    assert daily.ge(-1e-7).all()


def test_monthly_transfer_is_real_cash_and_no_other_day_borrows(controller):
    full,bars=sample(43)
    changed=bars.symbol.eq("SZ000001")&bars.trade_date.ge(full[22])
    bars.loc[changed,["open","close"]]=20.
    result=controller.run_joint_account(bars,full[20:],full_calendar=full,mode="low_touch",
        stock_signal=FixedSignal(),initial_cash=100000.)
    transfers=result["capital_transfers"]
    firsts=set(pd.Series(full[20:],index=full[20:]).groupby(full[20:].to_period("M")).first())
    assert set(transfers.trade_date).issubset(firsts)
    assert transfers.trade_date.value_counts().max()==1
    moved=result["sleeve_cash"].query("event.str.startswith('capital-transfer')",engine="python")
    assert np.allclose(moved.groupby("trade_date").amount.sum(),0.)
    assert result["sleeve_cash"].cash_after.ge(-1e-7).all()
    funding=result["funding_plans"].query("q > 0")
    assert not funding.empty and funding.H.gt(0).all()
    assert funding.target_sell_shares.gt(0).all()


def test_failed_stock_reduction_blocks_both_sleeves_buys(controller):
    full,bars=sample()
    day=full[22]
    bad=bars.symbol.eq("SZ000001")&bars.trade_date.eq(day)
    bars.loc[bad,["paused","sell_blocked"]]=True
    result=controller.run_joint_account(bars,full[20:],full_calendar=full,mode="low_touch",
        stock_signal=FixedSignal(force_exit=day),initial_cash=100000.)
    fills=result["trades"][result["trades"].trade_date.eq(day)]
    assert not fills.side.eq("buy").any()
    gate=result["execution_gates"].set_index("trade_date").loc[day]
    assert gate.buys_blocked and gate.unfinished_reductions


def test_funding_does_not_reverse_into_same_day_buyback(controller):
    full,bars=sample()
    bars.loc[bars.symbol.eq("SZ000001")&bars.trade_date.ge(full[22]),["open","close"]]=20.
    result=controller.run_joint_account(bars,full[20:],full_calendar=full,mode="low_touch",
        stock_signal=FixedSignal(fixed_quantity=1900),initial_cash=100000.)
    first=full[22]
    trade=result["trades"].query("symbol == 'SZ000001' and trade_date == @first")
    assert trade.side.tolist()==["sell"]
    intents=result["target_intents"]
    assert intents.get("skip_reason",pd.Series(dtype=str)).eq("funding-reversal-deferred").any()


def test_future_prices_do_not_change_earlier_joint_decisions(controller):
    full,bars=sample(43)
    first=controller.run_joint_account(bars,full[20:],full_calendar=full,mode="market",initial_cash=100000.)
    edited=bars.copy();cut=full[28]
    edited.loc[edited.trade_date.ge(cut),["open","close"]]=23.
    second=controller.run_joint_account(edited,full[20:],full_calendar=full,mode="market",initial_cash=100000.)
    for name in ("equity","trades","cash","holdings","sleeve_cash","capital_transfers"):
        a,b=first[name],second[name]
        pd.testing.assert_frame_equal(a[a.trade_date.lt(cut)].reset_index(drop=True),
            b[b.trade_date.lt(cut)].reset_index(drop=True),check_exact=True)


@pytest.mark.parametrize("fold",[False,True])
def test_pure_core_missing_quote_and_pending_unit_fold_preserve_native_tables(controller,fold):
    full,bars=sample(31,volume=50000.)
    actions=None
    if fold:
        changed=bars.symbol.eq("SH510300")&bars.trade_date.ge(full[21])
        bars.loc[changed,["open","close"]]=30.
        actions=pd.DataFrame([dict(symbol="SH510300",ex_date=full[21],pay_date=pd.NaT,
            cash_per_share=0.,share_multiplier=.333,source_ref="synthetic/etf-fold",
            unit_rounding_policy="floor",unit_rounding_source_ref="synthetic/etf-fold")])
    else:
        bars.loc[bars.symbol.eq("SH511010")&bars.trade_date.eq(full[20]),"open"]=np.nan
    dates=full[20:];core=bars[bars.symbol.isin(controller.CORE_WEIGHTS)]
    expected=controller.STRICT.ACCOUNT.run_account(core,dates,
        controller.monthly_schedule(dates,full,controller.CORE_WEIGHTS),actions=actions,initial_cash=100000.,
        asset_type="etf",commission=.0003,min_commission=5.,slippage=.001,max_adv=.01,
        cash_rate=0.,cash_dividend_tax=0.,stock_bonus_tax=0.,retry_days=2)
    actual=controller.run_joint_account(bars,dates,full_calendar=full,mode="core",initial_cash=100000.,actions=actions)
    for name,frame in expected.items():
        if isinstance(frame,pd.DataFrame):pd.testing.assert_frame_equal(frame,actual[name],check_exact=True)
        else:assert frame==actual[name]


def test_fundraising_keeps_hard_to_sell_positions_in_fixed_plan(controller):
    full,bars=sample()
    second=bars[bars.symbol.eq("SZ000001")].copy();second["symbol"]="SH600000"
    bars=pd.concat([bars,second],ignore_index=True)
    bars.loc[bars.symbol.isin(["SZ000001","SH600000"])&bars.trade_date.ge(full[22]),["open","close"]]=20.
    bars.loc[bars.symbol.eq("SH600000")&bars.trade_date.eq(full[22]),["paused","sell_blocked"]]=True
    class TwoSignal(FixedSignal):
        def prepare(self,date,view,monthly_budget=None):
            self.targets={"SZ000001":900,"SH600000":900};self.plan_id="two-"+str(date.date())
            self.snapshots.append(dict(trade_date=date,original_plan_nav=view.previous_close_nav,
                plan_id=self.plan_id,target_shares=dict(self.targets),names=list(self.targets),
                weights={symbol:.5 for symbol in self.targets},completed=[],pending=True,data_ok=True))
            return dict(self.targets)
    result=controller.run_joint_account(bars,full[20:],full_calendar=full,mode="low_touch",
        stock_signal=TwoSignal(),initial_cash=100000.)
    funding=result["funding_plans"].query("trade_date == @full[22] and q > 0")
    assert funding.symbol.tolist()==["SH600000","SZ000001"]
    assert funding.r.nunique()==1 and funding.target_sell_shares.gt(0).all()
    fills=result["trades"].query("trade_date == @full[22]")
    assert not fills.side.eq("buy").any()
    assert not fills.symbol.eq("SH600000").any()
    transfer=result["capital_transfers"].query("trade_date == @full[22]").iloc[0]
    assert transfer.unfunded_gap>0 and transfer.amount<transfer.requested_amount


def test_unpriced_new_stock_plan_does_not_hide_known_old_exit_gate(controller):
    full,bars=sample()
    class UnpricedSignal(FixedSignal):
        def prepare(self,date,view,monthly_budget=None):
            if date>=full[22]:
                self.plan_id="unpriced-"+str(date.date())
                self.snapshots.append(dict(trade_date=date,original_plan_nav=view.previous_close_nav,
                    plan_id=self.plan_id,target_shares=None,names=["SH600000"],weights={"SH600000":1.},
                    completed=[],pending=True,data_ok=True))
                return None
            return super().prepare(date,view,monthly_budget)
    result=controller.run_joint_account(bars,full[20:],full_calendar=full,mode="low_touch",
        stock_signal=UnpricedSignal(),initial_cash=100000.)
    day=full[22]
    assert not result["trades"].query("trade_date == @day").side.eq("buy").any()
    gate=result["execution_gates"].set_index("trade_date").loc[day]
    assert gate.buys_blocked
    assert any(row[1]=="stock-target-unresolved-old-exit" for row in gate.unfinished_reductions)
    assert result["target_intents"].skip_reason.eq("stock-plan-price-unresolved").any()


@pytest.mark.parametrize("held",[True,False])
@pytest.mark.parametrize("data_ok",[True,False])
def test_incomplete_pending_stock_plan_blocks_core_only_when_stock_inventory_remains(controller,held,data_ok):
    full,bars=sample()
    day=full[22]
    missing=bars[bars.symbol.eq("SZ000001")].copy();missing["symbol"]="SH600000"
    missing.loc[missing.trade_date.eq(day),"open"]=np.nan
    bars=pd.concat([bars,missing],ignore_index=True)
    # 核心价格回落，月首存在真实可执行的补仓，而不是只检查一个空买单集。
    bars.loc[bars.symbol.isin(controller.CORE_WEIGHTS)&bars.trade_date.ge(day),["open","close"]]=5.
    class RetainedUnpriced(FixedSignal):
        def prepare(self,date,view,monthly_budget=None):
            if date>=day or not held:
                self.plan_id="retained-unpriced-"+str(date.date())
                self.snapshots.append(dict(trade_date=date,original_plan_nav=view.previous_close_nav,
                    plan_id=self.plan_id,target_shares=None,names=["SZ000001","SH600000"],
                    weights={"SZ000001":.5,"SH600000":.5},completed=[],pending=True,data_ok=data_ok))
                return None
            return super().prepare(date,view,monthly_budget)
    result=controller.run_joint_account(bars,full[20:],full_calendar=full,mode="low_touch",
        stock_signal=RetainedUnpriced(),initial_cash=100000.)
    buys=result["trades"].query("trade_date == @day and side == 'buy'")
    gate=result["execution_gates"].set_index("trade_date").loc[day]
    if held:
        assert buys.empty
        assert gate.buys_blocked
        assert any(row[1]=="stock-target-unresolved-old-position" for row in gate.unfinished_reductions)
        assert not result["sleeve_orders"].query("trade_date == @day").internal_cross_id.notna().any()
        intents=result["target_intents"].query("trade_date == @day and skip_reason == 'stock-plan-incomplete'")
        assert intents.symbol.tolist()==["SZ000001"]
        assert intents.target_shares.isna().all()  # 保留名录不等于已知应清零。
    else:
        assert not gate.buys_blocked
        assert not buys.empty and buys.symbol.isin(controller.CORE_WEIGHTS).all()


@pytest.mark.parametrize("buyer_cash,expected_cross",[(4000.,50),(200.,20)])
def test_opposite_shared_targets_cross_only_actual_cash_without_physical_trade(controller,buyer_cash,expected_cross):
    full,_=sample()
    book=controller.BOOK.CapitalBook({"satellite":.2,"core":.8})
    book.cash={"satellite":1000.,"core":buyer_cash}
    book.holdings={"SH510300":{"satellite":100,"core":300}}
    class Native:
        def positions(self):return {"SH510300":{"shares":400,"available":400,"last_price":10.}}
        def quote(self,symbol):return {"open":10.}
        def state(self):return dict(cash=1000.+buyer_cash,positions=self.positions(),receivables=[])
        def order_target(self,*args,**kwargs):raise AssertionError("net-zero target must not create an external trade")
    native=Native()
    policy=controller.JointController(full[20:],full_calendar=full,book=book,mode="market")
    policy.date,policy.observation=full[20],full[19]
    policy.etf_plans={owner:dict(plan_id=owner+"-synthetic",planning_nav=1000.) for owner in book.cash}
    targets={"SH510300":{"satellite":50,"core":350}}
    policy._execute_targets(native,targets,side="sell",stage="sells",planning_nav=None,source_kind="monthly-etf")
    assert book.owned("core","SH510300")==300
    assert not policy._remaining_reductions(targets)
    policy._execute_targets(native,targets,side="buy",stage="buys",planning_nav=None,source_kind="monthly-etf")
    assert book.owned("core","SH510300")==300+expected_cross
    assert book.cash["core"]==buyer_cash-expected_cross*10.
    assert sum(row["fee_cny"] for row in book.order_rows)==0.
    assert len(policy.target_intents)==2
    assert all(row["dispatch_status"]=="internal-cross-submitted" for row in policy.target_intents)
    book.assert_state(native.state())


def test_etf_retry_window_expires_without_spending_later_month_cash(controller):
    full,bars=sample(45,volume=10000.)
    dates=full[20:]
    result=controller.run_joint_account(bars,dates,full_calendar=full,mode="market",initial_cash=100000.)
    allowed=set()
    for first in dates[~dates.to_period("M").duplicated()]:
        index=dates.get_loc(first);allowed.update(dates[index:index+3])
    assert set(result["trades"].trade_date).issubset(allowed)


def test_positive_funding_gap_with_no_donor_positions_preserves_unfunded_cash(controller):
    full,_=sample()
    book=controller.BOOK.CapitalBook({"satellite":.2,"core":.8})
    book.cash={"satellite":200.,"core":0.}
    class Native:
        def positions(self):return {}
        def quote(self,symbol):return {}
    policy=controller.JointController(full[20:],full_calendar=full,book=book,mode="market")
    policy.date,policy.observation=full[20],full[19]
    funding=policy._fund(Native(),600.)
    assert funding=={}
    assert policy.funding_plans[-1]["reason"]=="no-positive-donor-holdings"
    assert policy.funding_plans[-1]["H"]==400.
    book.rebalance(full[20],600.,Native(),month_start=True,frozen_gap=400.,planning_satellite_nav=200.,planning_sequence=0)
    assert book.cash=={"satellite":200.,"core":0.}
    assert book.transfer_rows[-1]["unfunded_gap"]==400.


def test_new_audit_container_columns_roundtrip_as_standard_json(controller,tmp_path):
    full,bars=sample()
    bars.loc[bars.symbol.eq("SH511010")&bars.trade_date.eq(full[20]),"open"]=np.nan
    result=controller.run_joint_account(bars,full[20:],full_calendar=full,mode="market",initial_cash=100000.)
    serialized=controller.serializable_audit_frames(result)
    for name in controller.AUDIT_COLUMNS:
        path=tmp_path/(name+".csv");serialized[name].to_csv(path,index=False)
        restored=pd.read_csv(path,keep_default_na=False)
        assert len(restored)==len(result[name])
        for column in controller.AUDIT_JSON_COLUMNS.intersection(restored.columns):
            if name=="target_intents" and column=="target_shares":continue
            for value in restored[column]:json.loads(value)
    pd.testing.assert_frame_equal(serialized["equity"],result["equity"],check_exact=True)


@pytest.mark.parametrize("delegated",[False,True])
def test_funding_stock_respects_original_slipped_sell_limit_gate(controller,delegated):
    full,bars=sample()
    day=full[22]
    bars.loc[bars.symbol.eq("SZ000001")&bars.trade_date.ge(day),["open","close"]]=20.
    bars.loc[bars.symbol.eq("SZ000001")&bars.trade_date.eq(day),"low_limit"]=19.95
    class GatedSignal(FixedSignal):
        def prepare(self,date,view,monthly_budget=None):
            self.view=view
            return super().prepare(date,view,monthly_budget)
        def allows(self,symbol,side):
            quote=self.view.quote(symbol)
            if side=="sell":return quote["open"]*(1-.003)>quote["low_limit"]
            return True
    result=controller.run_joint_account(bars,full[20:],full_calendar=full,mode="low_touch",
        stock_signal=GatedSignal() if delegated else FixedSignal(),initial_cash=100000.)
    # raw20>19.95，但滑点后19.94<19.95；不能让筹资绕过原价格门。
    fills=result["trades"].query("trade_date == @day")
    assert not fills.symbol.eq("SZ000001").any()
    assert not fills.side.eq("buy").any()
    funding=result["funding_plans"].query("trade_date == @day and q > 0")
    assert funding.target_sell_shares.gt(0).all()
    intents=result["target_intents"].query("trade_date == @day and source_kind == 'capital-funding'")
    assert intents.skip_reason.eq("original-stock-gate").all()
    assert intents.dispatch_status.eq("not-submitted").all()


def test_smallcap_market_mapping_is_explicit_etf_and_retries_after_core_window(controller):
    full,bars=sample(43,volume=10000.)
    small=bars[bars.symbol.eq("SH510500")].copy();small["symbol"]="SH512100"
    bars=pd.concat([bars,small],ignore_index=True)
    result=controller.run_joint_account(bars,full[20:],full_calendar=full,mode="market",initial_cash=100000.,
        market_weights={"SH512100":.99})
    small_fills=result["trades"].query("symbol == 'SH512100'")
    assert set(result["instrument_rules"].query("symbol == 'SH512100'").asset_type)=={"etf"}
    assert not small_fills.empty
    assert small_fills.trade_date.gt(full[24]).any()  # Feb monthly H1 retry ends at full[24].
    core=result["trades"].query("symbol in ['SH510300','SH511010','SH518880']")
    allowed=set()
    dates=full[20:]
    for day in dates[~dates.to_period('M').duplicated()]:
        i=dates.get_loc(day);allowed.update(dates[i:i+3])
    assert set(core.trade_date).issubset(allowed)
    assert result["capital_plans"].query("sleeve == 'satellite'").retry_policy.eq("until-complete-or-next-month").all()


@pytest.mark.parametrize("weights",[{"SH512100":.98},{"SH512100":.99,"SH510500":.01},
    {"SH510300":.7,"SH510500":.29},{"SH518880":.99}])
def test_unregistered_market_mapping_is_rejected(controller,weights):
    full,bars=sample()
    with pytest.raises(ValueError,match="market mapping"):
        controller.run_joint_account(bars,full[20:],full_calendar=full,mode="market",market_weights=weights)


@pytest.mark.parametrize("offset",[61,90,97])
def test_last_cycle_nominal_priming_matches_origin_pure_prepare(controller,offset):
    source=load("satellite_priming_synthetic_market",HERE/"tests/test_strict_replay.py")
    market=source.SyntheticMarket(sessions=150)
    origin,entry=market.calendar[21],market.calendar[21+offset]
    fast=controller.LowTouchIntents(market)
    summary=fast.prime_before(entry,origin,nominal_cash=200000.)
    slow=controller.LowTouchIntents(market)
    f=slow.frozen;nominal=controller.NominalView(200000.)
    f.context.portfolio=nominal
    for day in market.calendar[(market.calendar>=origin)&(market.calendar<entry)]:
        i=market.calendar.get_loc(day);f.context.previous_date=market.calendar[i-1].date()
        f.context.current_dt=day+pd.Timedelta(hours=8,minutes=50)
        f.model.prepare(f.context)
    a,b=fast.frozen.model.g,slow.frozen.model.g
    for field in ("names","ranking","target_weights","last_rebalance","last_observation"):
        assert getattr(a,field)==getattr(b,field)
    assert summary["prepared_sessions"]<=30
    assert summary["executed_orders"]==0 and summary["portfolio_pnl_reads"]==0
    assert fast.frozen.sessions==offset
    assert all(row["allowed_interface_reads"]==["total_value"] for row in fast.priming_rows)
    if offset%30==0:
        assert summary["priming_start"]==market.calendar[21+offset-30]


def test_nominal_priming_forbids_portfolio_and_execution_reads(controller):
    nominal=controller.NominalView(200000.)
    assert nominal.total_value==200000.
    for name in ("positions","available_cash","cash","returns","pnl","total_returns"):
        with pytest.raises(controller.PrimingAccessError):getattr(nominal,name)
    source=load("satellite_priming_tripwire_market",HERE/"tests/test_strict_replay.py")
    market=source.SyntheticMarket(sessions=100)
    signal=controller.LowTouchIntents(market)
    def invalid(context):
        return context.portfolio.positions
    signal.frozen.model.prepare=invalid
    with pytest.raises(controller.PrimingAccessError):
        signal.prime_before(market.calendar[70],market.calendar[21])


@pytest.mark.parametrize("name",["execute","get_current_data","get_trades"])
def test_nominal_priming_module_tripwires_do_not_read_execution(controller,name):
    source=load("satellite_priming_module_market",HERE/"tests/test_strict_replay.py")
    market=source.SyntheticMarket(sessions=100)
    signal=controller.LowTouchIntents(market)
    signal.frozen.model.prepare=lambda context:getattr(signal.frozen.model,name)(context)
    with pytest.raises(controller.PrimingAccessError):
        signal.prime_before(market.calendar[70],market.calendar[21])


def test_smallcap_completed_plan_does_not_rebalance_again_on_price_drift(controller):
    full,bars=sample(31,volume=1000000.)
    small=bars[bars.symbol.eq("SH510500")].copy();small["symbol"]="SH512100"
    small.loc[small.trade_date.ge(full[21]),["open","close"]]=20.
    bars=pd.concat([bars,small],ignore_index=True)
    result=controller.run_joint_account(bars,full[20:],full_calendar=full,mode="market",initial_cash=100000.,
        market_weights=controller.SMALLCAP_MARKET_WEIGHTS)
    fills=result["trades"].query("symbol == 'SH512100' and trade_date == @full[21]")
    assert fills.empty
    completion=result["capital_plans"].query("sleeve == 'satellite' and status == 'completed'")
    assert completion.trade_date.eq(full[20]).any()
    first=completion[completion.trade_date.eq(full[20])].iloc[0]
    assert abs(first.target_shares["SH512100"]-first.owned_at_completion["SH512100"])<100


def test_smallcap_pending_plan_crosses_announced_merge_halt_and_resumption(controller):
    full=pd.bdate_range("2022-08-01",periods=42)
    entry=pd.Timestamp("2022-09-01");halt=pd.Timestamp("2022-09-02");resume=pd.Timestamp("2022-09-05")
    ratio=.36555
    bars=pd.DataFrame([dict(trade_date=day,symbol=symbol,open=1. if symbol=="SH512100" else 10.,
        close=1. if symbol=="SH512100" else 10.,volume=100000. if symbol=="SH512100" else 1000000.,
        paused=False,buy_blocked=False,sell_blocked=False,is_st=False,state_known=True,high_limit=100.,low_limit=.1)
        for day in full for symbol in [*controller.CORE_WEIGHTS,"SH512100"]])
    post=bars.symbol.eq("SH512100")&bars.trade_date.ge(halt)
    bars.loc[post,["open","close"]]=1./ratio
    bars.loc[post,"volume"]=100000.*ratio
    # 复牌价故意不同于当时已知除权参考，停牌日不得拿未来复牌价估值。
    bars.loc[bars.symbol.eq("SH512100")&bars.trade_date.ge(resume),["open","close"]]=2./ratio
    paused=bars.symbol.eq("SH512100")&bars.trade_date.eq(halt)
    bars.loc[paused,["open","close"]]=np.nan
    bars.loc[paused,"volume"]=0.
    bars.loc[paused,["paused","buy_blocked","sell_blocked"]]=True
    action=pd.DataFrame([dict(symbol="SH512100",record_date=entry,ex_date=halt,pay_date=pd.NaT,
        cash_per_share=0.,share_multiplier=ratio,share_available_date=resume,
        unit_rounding_policy="ceil",unit_rounding_source_ref="synthetic/known-20220824-merge",
        source_ref="synthetic/known-20220824-merge")])
    result=controller.run_joint_account(bars,full[full>=entry],full_calendar=full,mode="market",initial_cash=100000.,
        market_weights=controller.SMALLCAP_MARKET_WEIGHTS,actions=action)
    freeze=result["capital_plans"].query("sleeve == 'satellite' and status == 'frozen'").iloc[0]
    adjustment=result["capital_plans"].query("sleeve == 'satellite' and status == 'unit-adjustment'").iloc[0]
    assert adjustment.target_shares["SH512100"]==int(np.floor(freeze.target_shares["SH512100"]*ratio+1e-9))
    assert adjustment.trade_date==halt and adjustment.unit_target_policy=="floor-economic-target"
    missing_intents=result["target_intents"].query("trade_date == @halt and source_kind == 'monthly-etf' and skip_reason == 'missing-open'")
    assert not missing_intents.empty and missing_intents.planning_nav.notna().all()
    assert missing_intents.planning_nav.eq(freeze.planning_nav).all()
    action_row=result["actions"].query("symbol == 'SH512100'").iloc[0]
    assert action_row.unit_shares_credited==int(np.ceil(action_row.shares_before*ratio))
    held_halt=result["holdings"].query("symbol == 'SH512100' and trade_date == @halt").iloc[0]
    assert held_halt.shares==held_halt.available_shares==action_row.unit_shares_credited
    assert held_halt.stale_quote
    assert held_halt.close==pytest.approx(1./ratio)
    assert action_row.unit_rounding_valuation_price==pytest.approx(1./ratio)
    assert not result["trades"].query("symbol == 'SH512100'").trade_date.eq(halt).any()
    resumed=result["trades"].query("symbol == 'SH512100' and trade_date == @resume").iloc[0]
    assert resumed.lag_median_volume==pytest.approx(100000.*ratio)
    assert resumed.filled_shares<=int(100000.*ratio*.01)
    held_resume=result["holdings"].query("symbol == 'SH512100' and trade_date == @resume").iloc[0]
    assert held_resume.available_shares==held_halt.shares


def test_primed_real_intent_entry_resizes_without_reanchoring_signal_clock(controller):
    source=load("satellite_primed_entry_synthetic_market",HERE/"tests/test_strict_replay.py")
    market=source.SyntheticMarket(sessions=150)
    origin,entry=market.calendar[21],market.calendar[118]
    bars=market.bars()
    etf_bars=pd.DataFrame([dict(trade_date=day,symbol=symbol,open=10.,close=10.,volume=10000000.,
        paused=False,buy_blocked=False,sell_blocked=False,is_st=False,state_known=True,high_limit=100.,low_limit=1.)
        for day in market.calendar for symbol in controller.CORE_WEIGHTS])
    result=controller.run_joint_account(pd.concat([bars,etf_bars],ignore_index=True),market.calendar[118:],
        full_calendar=market.calendar,market=market,mode="low_touch",signal_origin=origin)
    warm=result["signal_priming"]
    assert not warm.empty and warm.nominal_cash.eq(200000.).all()
    assert warm.trade_date.lt(entry).all() and warm.executed_orders.eq(0).all()
    first=result["stock_signal_targets"].iloc[0]
    assert first.monthly_resize and first.original_plan_nav==200000.
    assert pd.Timestamp(first.last_rebalance)==market.calendar[110]  # origin+90 execution grid observes preceding session.
    refreshed=result["stock_signal_targets"][result["stock_signal_targets"].trade_date.eq(market.calendar[141])].iloc[0]
    assert pd.Timestamp(refreshed.last_rebalance)==market.calendar[140]


@pytest.mark.parametrize("partial",[False,True])
def test_original_stock_intent_bridge_preserves_economic_path_without_capital_resize(controller,partial):
    source=load("satellite_original_synthetic_market",HERE/"tests/test_strict_replay.py")
    market=source.SyntheticMarket(sessions=64,volume=100000. if partial else 10000000.)
    if partial:
        market.arrays["open"][22:,:]=12.;market.arrays["close"][22:,:]=12.
    dates=market.calendar[21:];bars=market.bars()
    parameters=dict(initial_cash=1000000.,asset_type="stock",commission=.0003,min_commission=5.,
        slippage=.0015,max_adv=.01,cash_rate=0.,cash_dividend_tax=.2,stock_bonus_tax=.2)
    original=controller.STRICT.FrozenAmihudPolicy(market,variant="low_touch",phase=0,
        initial_cash=1000000.,slippage_bps=15)
    expected=controller.STRICT.ACCOUNT.run_account(bars,dates,[],policy_step=original,
        policy_symbols=market.symbols,**parameters)
    book=controller.BOOK.CapitalBook({"satellite":1.,"core":0.},stock_symbols=market.symbols)
    signal=controller.LowTouchIntents(market,initial_cash=1000000.,phase=0,slippage_bps=15)
    broker=controller.JointController(dates,full_calendar=market.calendar,book=book,stock_signal=signal)
    def bridge(day,native):
        broker.date=day;broker.observation=market.calendar[market.calendar.get_loc(day)-1]
        view=controller.SleeveView(native,book)
        targets=signal.prepare(day,view)
        if targets is not None:
            wanted={symbol:{"satellite":quantity} for symbol,quantity in targets.items()}
            nav=signal.snapshots[-1]["original_plan_nav"]
            broker._execute_targets(native,wanted,side="sell",stage="test-sells",planning_nav=nav,source_kind="stock-g")
            if not broker._remaining_reductions(wanted):
                broker._execute_targets(native,wanted,side="buy",stage="test-buys",planning_nav=nav,source_kind="stock-g")
            signal.settle(view)
    actual=controller.STRICT.ACCOUNT.run_account(bars,dates,[],policy_step=bridge,policy_symbols=market.symbols,
        event_observer=broker.observe,**parameters)
    columns=["trade_date","symbol","side","filled_shares","price","gross_value","total_fee"]
    pd.testing.assert_frame_equal(expected["trades"][columns],actual["trades"][columns],check_exact=True)
    for name in ("equity","holdings","cash"):
        pd.testing.assert_frame_equal(expected[name],actual[name],check_exact=True)
    assert original.signals==signal.signals
