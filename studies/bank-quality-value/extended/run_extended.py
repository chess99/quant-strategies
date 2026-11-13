"""银行选股与进出场机制的固定矩阵、时间切分和公开结果导出。"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parents[1]
for path in [ROOT/"src",BASE,HERE]:
    sys.path.insert(0,str(path))

from quant_research.backtest import BacktestConfig,CostModel  # noqa: E402
from quant_research.result_export import (input_summary,local_code_source,  # noqa: E402
    prepare_result_directory,write_result_manifest)
from account import BankAccount  # noqa: E402
from data_inputs import BankInputs  # noqa: E402
from features import (bank_metric_changes,normalize_bank_extra_rows,price_features,  # noqa: E402
                      roe_pb_residual,total_return_panel,valuation_features)
from macro import load_macro_data,macro_snapshot  # noqa: E402
import run_study as base  # noqa: E402


SELECTORS=["equal","dividend","low_pb","high_roe","roe_value","roe_residual",
           "credit_dividend","improvement","value_momentum","reversal_improvement",
           "pb_history","growth_value","macro_switch","strict_quality"]
TIMINGS=["none","monthly_sma10","daily_sma200_band","contrarian120","stock_sma120_band"]
PERIODS={"development":("2019-02-22","2021-12-31"),
         "validation":("2022-01-01","2023-12-31"),
         "later":("2024-01-01","2026-10-23"),
         "covid":("2020-01-01","2020-06-30")}


def score_selector(frame,name,macro=None):
    frame=frame.copy()
    if name!="equal":
        floor=(frame.annual_roe.gt(0)&frame.npl_ratio.le(3)&frame.provision_coverage.ge(120)
               &frame.cet1_ratio.ge(8)&frame.latest_profit_growth.ge(-.3))
        frame=frame[floor].copy()
    if frame.empty:
        return frame.assign(score=pd.Series(dtype=float))
    roe_value=frame.annual_roe/frame.pb.where(frame.pb.gt(0))
    def rank(x):
        return x.rank(pct=True)
    if name=="equal":
        score=pd.Series(1.,index=frame.index)
    elif name=="dividend":
        score=frame.dividend_yield
    elif name=="low_pb":
        score=-frame.pb
    elif name=="high_roe":
        score=frame.annual_roe
    elif name=="roe_value":
        score=roe_value
    elif name=="roe_residual":
        score=-roe_pb_residual(frame,"annual_roe")
    elif name in {"credit_dividend","macro_switch"}:
        loan=frame.loan_provision_ratio.copy()
        derived=frame.npl_ratio*frame.provision_coverage/100
        if "loan_provision_ratio_report_date" in frame:
            same_loan=frame.loan_provision_ratio_report_date.eq(frame.npl_ratio_report_date)
            same_coverage=frame.provision_coverage_report_date.eq(frame.npl_ratio_report_date)
            loan=loan.where(same_loan)
            derived=derived.where(same_coverage)
        reserve=loan.fillna(derived)
        score=(reserve-frame.npl_ratio).clip(lower=0)*frame.dividend_yield
        if name=="macro_switch":
            if macro is None or not np.isfinite(macro.get("pmi_percentile_36m",np.nan)):
                score=score*np.nan
            elif macro["pmi_percentile_36m"]>=.5:
                score=roe_value
    elif name=="improvement":
        score=(rank(frame.latest_profit_growth)+rank(frame.equity_to_assets_delta_yoy)
               +rank(-frame.npl_ratio_delta_yoy))/3
    elif name=="value_momentum":
        score=.5*rank(roe_value)+.5*rank(frame.mom252_21)
    elif name=="reversal_improvement":
        frame=frame[frame.latest_profit_growth.ge(0)&frame.npl_ratio_delta_yoy.le(0)].copy()
        score=.5*rank(frame.latest_profit_growth)+.5*rank(-frame.mom21)
    elif name=="pb_history":
        score=-frame.pb_percentile_3y
    elif name=="growth_value":
        frame=frame[frame.latest_profit_growth.gt(0)].copy()
        score=(frame.annual_roe/frame.pb)*frame.latest_profit_growth.clip(upper=.5)
    elif name in {"reported_credit_proxy","complete_credit_half","complete_credit",
                  "complete_credit_positive","complete_credit_buffer"}:
        weight=0. if name=="reported_credit_proxy" else .5 if name=="complete_credit_half" else 1.
        strength=frame.credit_buffer-weight*frame.credit_attention_ratio
        valid=frame.credit_attention_ratio.notna()&frame.credit_buffer.notna()
        if name=="complete_credit_positive":
            valid&=strength.gt(0)
        frame=frame[valid].copy()
        score=strength.loc[frame.index]
        if name!="complete_credit_buffer":
            score=score*frame.dividend_yield
    elif name in {"attention_change","credit_buffer_change","credit_delta_matched"}:
        frame=frame[frame.credit_attention_delta_yoy.notna()].copy()
        if name=="attention_change":
            strength=-frame.credit_attention_delta_yoy
        elif name=="credit_buffer_change":
            strength=frame.credit_buffer_delta_yoy
        else:
            strength=frame.credit_buffer-frame.credit_attention_ratio
        score=strength*frame.dividend_yield
    elif name=="strict_quality":
        frame=frame[frame.bank_quality].copy()
        score=.5*rank(frame.dividend_yield)+.5*rank(frame.roe_mean_3y/frame.pb)
    else:
        raise ValueError(name)
    frame["score"]=score
    return frame[np.isfinite(frame.score)].sort_values(["score","symbol"],ascending=[False,True])


def timing_path(frame,mode,window=None):
    frame=frame.sort_values("trade_date").copy()
    dates=pd.DatetimeIndex(frame.trade_date)
    price=frame.total_return_close
    if mode=="none":
        return pd.Series(1.,index=dates)
    if mode=="monthly_sma10":
        monthly=frame.groupby(dates.to_period("M")).tail(1).set_index("trade_date").total_return_close
        average=monthly.rolling(window or 10,min_periods=window or 10).mean()
        signal=(monthly>average).where(average.notna(),False).astype(float)
        return signal.reindex(dates,method="ffill").fillna(0.)
    days=window or (120 if mode in {"contrarian120","stock_sma120_band"} else 200)
    average=frame.get("sma"+str(days),price.rolling(days,min_periods=days).mean())
    on=.5 if mode=="contrarian120" else 0.
    states=[]
    for close,ma in zip(price,average):
        if not np.isfinite(ma) or ma<=0:
            states.append(0.)
            continue
        if mode=="contrarian120":
            score=4.68+50*(close/ma-1)
            if score<=3:
                on=1.
            elif score>=7:
                on=.5
        else:
            if close>=1.02*ma:
                on=1.
            elif close<=.98*ma:
                on=0.
        states.append(on)
    return pd.Series(states,index=dates,dtype=float)


def target_weights(selected,exposure,allowed=None,cap=.2):
    if not selected:
        return {}
    weight=min(exposure/len(selected),cap)
    return {symbol:weight for symbol in selected if allowed is None or symbol in allowed}


def choose_development_winner(results):
    qualified=[]
    for name,result in results.items():
        dev=result["development"]
        if dev.get("average_exposure",0)>=.25 and np.isfinite(dev.get("sharpe",np.nan)):
            qualified.append((-dev["sharpe"],dev.get("turnover",0),name))
    return sorted(qualified)[0][2] if qualified else None


def reversion_selection(held,eligible,zvalues,holding_start,index,blocked):
    for symbol in list(blocked):
        if np.isfinite(zvalues.get(symbol,np.nan)) and zvalues[symbol]>=-1.5:
            blocked.discard(symbol)
    keep=[]
    exited=set()
    for symbol in held:
        z=zvalues.get(symbol,np.nan)
        age=index-holding_start.get(symbol,index)
        if symbol in eligible and np.isfinite(z) and z<0 and age<63:
            keep.append(symbol)
        else:
            exited.add(symbol)
            if age>=63:
                blocked.add(symbol)
    for z,symbol in sorted((zvalues.get(s,np.inf),s) for s in eligible
                           if np.isfinite(zvalues.get(s,np.nan))):
        if z< -1.5 and symbol not in keep and symbol not in exited and symbol not in blocked and len(keep)<8:
            keep.append(symbol)
    return keep


def guarded_financials(frame,policy="deadline"):
    frame=frame.copy()
    frame["original_notice_date"]=pd.to_datetime(frame.notice_date)
    deadline=[]
    for date in pd.to_datetime(frame.report_date):
        if date.month==12:
            deadline.append(pd.Timestamp(date.year+1,4,30))
        else:
            deadline.append(pd.Timestamp(date.year,{3:4,6:8,9:10}[date.month],
                                         {3:30,6:31,9:31}[date.month]))
    frame["notice_date"]=pd.concat([frame.original_notice_date,
        pd.Series(deadline,index=frame.index)],axis=1).max(axis=1)
    if policy=="revision":
        frame["notice_date"]=pd.concat([frame.notice_date,pd.to_datetime(frame.update_date)],axis=1).max(axis=1)
    return frame


class ResearchMarket:
    def __init__(self,policy="deadline",cache=None):
        from pit_valuation import normalize_bps_rows,pit_valuation_panel
        source=BASE/"results/2026-11-12__frozen-v2__local-cn-v7/inputs"
        inputs=BankInputs(**{name:pd.read_parquet(source/(name+".parquet")) for name in
            ["industry","master","financials","valuation","corporate_actions","bank_special"]},audit={})
        raw_root=ROOT/"data/quant-research/experiments/bank-quality-value/bank-special-2026-11-12"
        extras,bps=[],[]
        for symbol in inputs.master.symbol:
            rows=json.loads((raw_root/(symbol+".json")).read_text())["rows"]
            extras.append(normalize_bank_extra_rows(symbol,rows))
            bps.append(normalize_bps_rows(symbol,rows))
        self.extra=guarded_financials(pd.concat(extras,ignore_index=True),policy)
        self.bps=pd.concat(bps,ignore_index=True)
        self.rights=json.loads((ROOT/"data/bank-quality-value/rights/sina-all-bank-rights.json").read_text())
        inputs.financials=guarded_financials(inputs.financials,policy)
        inputs.bank_special=guarded_financials(inputs.bank_special,policy)
        # 证券市值只作审计，不把供应商PB作为点时估值。
        bars=pd.read_parquet(source/"bars.parquet")
        valuation=pit_valuation_panel(self.bps,bars,inputs.corporate_actions,self.rights,
                                      availability_policy=policy,cash_policy="none")
        self.pit_valuation=valuation
        inputs.valuation=inputs.valuation.drop(columns=["pb"]).merge(
            valuation[["symbol","trade_date","pb"]],on=["symbol","trade_date"],how="left")
        self.base=base.Market(inputs,"2018-01-02","2026-10-23",source)
        self.calendar=self.base.calendar
        self.inputs=inputs
        self.price=price_features(total_return_panel(self.base.bars,inputs.corporate_actions))
        self.price_lookup={(r.trade_date,r.symbol):r for r in self.price.itertuples(index=False)}
        self.price_groups={s:g for s,g in self.price.groupby("symbol")}
        self.etfs={}
        for symbol in ["SH512800","SH512890"]:
            bars=pd.read_parquet(source/("etf_"+symbol+"_bars.parquet"))
            actions=pd.read_parquet(source/("etf_"+symbol+"_actions.parquet"))
            self.etfs[symbol]={"bars":bars,"actions":actions,
                "price":price_features(total_return_panel(bars,actions))}
        # 上市前使用已存在的官方全收益指数暖身，避免ETF历史短造成整年被动空仓。
        low=self.etfs["SH512890"]["price"]
        first=low.trade_date.min()
        index_path=(ROOT/"studies/dividend-low-vol-score-timing/results/"
                    "2026-10-24__frozen-v1__run-02-official/inputs/index-total-return.csv")
        official=pd.read_csv(index_path,parse_dates=["date"]).set_index("date").close
        level=official/official.loc[first]
        warm=pd.DataFrame({"trade_date":level.index,"symbol":"SH512890",
                           "total_return_close":level.to_numpy(),
                           "daily_total_return":level.pct_change().to_numpy()})
        self.etfs["SH512890"]["price"]=price_features(pd.concat([
            warm[warm.trade_date<first],low],ignore_index=True))
        self.macro=load_macro_data()
        self.snapshots={}
        self._paths={}
        self.template=BankAccount(self.base.bars,self.base.state,calendar=self.calendar,
            corporate_actions=inputs.corporate_actions,
            config=BacktestConfig(initial_cash=1e6,maximum_volume_ratio=.01,slippage_rate=.0005,
                                 minimum_state_quality="B"))
        self.etf_templates={}
        for symbol,item in self.etfs.items():
            bars=item["bars"].copy()
            bars["volume"]=bars.adv20
            state=bars[["symbol","trade_date"]].assign(
                paused=bars.adv20.isna()|bars.adv20.le(0)|item["bars"].volume.le(0),
                is_st=False,buy_blocked=False,sell_blocked=False,
                status_quality="B",st_quality="B",limit_quality="B")
            self.etf_templates[symbol]=BankAccount(bars,state,calendar=self.calendar,
                corporate_actions=item["actions"],asset_types={symbol:"etf"},tax_mode="none",
                config=BacktestConfig(initial_cash=1e6,maximum_volume_ratio=.01,
                                     slippage_rate=.0005,minimum_state_quality="B"))
        self._relative_features()

    def _relative_features(self):
        # 描述性等权行业指数只用于相对价格信号，账户仍按真实成交计算。
        panel=self.price.copy()
        master=self.inputs.master.set_index("symbol")
        age=panel.trade_date-pd.to_datetime(panel.symbol.map(master.listing_date))
        visible=panel[age.ge(pd.Timedelta(days=365))]
        sector=(1+visible.groupby("trade_date").daily_total_return.mean().fillna(0)).cumprod()
        self.relative={}
        for symbol,group in panel.groupby("symbol"):
            ratio=group.set_index("trade_date").total_return_close/sector
            z=(ratio-ratio.rolling(126,min_periods=126).mean())/ratio.rolling(126,min_periods=126).std()
            for date,value in z.items():
                self.relative[(date,symbol)]=value

    def path(self,mode,symbol="SH512800",window=None):
        key=(mode,symbol,window)
        if key not in self._paths:
            frame=self.etfs[symbol]["price"] if symbol in self.etfs else self.price_groups[symbol]
            self._paths[key]=timing_path(frame,mode,window).to_dict()
        return self._paths[key]

    def candidates(self,obs):
        if obs in self.snapshots:
            return self.snapshots[obs].copy()
        frame=self.base.candidates(obs)
        extra=bank_metric_changes(self.extra,obs)
        frame=frame.drop(columns=[c for c in extra if c in frame and c!="symbol"])
        frame=frame.merge(extra,on="symbol",how="left")
        own=valuation_features(self.pit_valuation,obs)
        frame=frame.merge(own[["symbol","pb_percentile_3y","pb_history_count"]],on="symbol",how="left")
        features=self.price[self.price.trade_date.eq(obs)]
        frame=frame.merge(features[["symbol","mom252_21","mom21","vol60"]],on="symbol",how="left")
        frame["relative_z"]=[self.relative.get((obs,s),np.nan) for s in frame.symbol]
        for name in frame:
            if name.endswith("notice_date") and frame[name].gt(obs).any():
                raise ValueError("future notice in "+name)
        self.snapshots[obs]=frame.copy()
        return frame


def new_account(market,scenario):
    template=market.etf_templates[scenario["etf"]] if scenario.get("etf") else market.template
    book=copy.copy(template)
    for name in ["order_records","trade_records","equity_records","position_records",
                 "fee_records","corporate_action_records","receivables"]:
        setattr(book,name,[])
    book.positions={}
    book.lots={}
    capital=float(scenario.get("initial_cash",1e6))
    if not np.isfinite(capital) or capital<=0:
        raise ValueError("initial capital must be finite and positive")
    book.cash=capital
    book.cash_records=[dict(trade_date=pd.NaT,event="initial_cash",symbol=None,amount=capital,cash_after=capital)]
    book._current_session=None
    book._session_volume_used={}
    book._applied_action_rows=set()
    book._next_order_id=1
    book.dividend_tax_paid=0.
    book.gross_dividends=0.
    book.tax_mode="none" if scenario.get("etf") else scenario.get("tax_mode","fifo")
    book.payment_lag=scenario.get("payment_lag",10)
    multiplier=scenario.get("cost_multiplier",1.)
    book.costs=CostModel(buy_commission=.0003*multiplier,sell_commission=.0003*multiplier,
                         minimum_commission=5*multiplier)
    book.config=replace(template.config,initial_cash=capital,slippage_rate=.0005*multiplier)
    return book


def scenario_at(scenario,day):
    result=dict(scenario)
    override=scenario.get("rule_schedule",{}).get(str(pd.Timestamp(day).year),{})
    unsupported=set(override)-{"selector","timing","count","window","fixed_exposure"}
    if unsupported:
        raise ValueError("unsupported scheduled fields: "+",".join(sorted(unsupported)))
    result.update(override)
    return result


def summarize(book):
    result=base.metrics(book.equity,book.trades)
    result["average_exposure"]=float((book.equity.positions_value/book.equity.total_value).mean())
    for label,(start,end) in PERIODS.items():
        equity=book.equity[book.equity.trade_date.between(start,end)]
        if len(equity)<2:
            continue
        trades=book.trades
        if len(trades):
            trades=trades[trades.trade_date.between(start,end)]
        part=base.metrics(equity,trades)
        part["average_exposure"]=float((equity.positions_value/equity.total_value).mean())
        result[label]=part
    result["minimum_cash"]=float(book.equity.cash.min())
    result["dividend_tax_paid"]=book.dividend_tax_paid
    return result


def simulate(market,scenario,output):
    book=new_account(market,scenario)
    active=market.calendar[market.calendar>=pd.Timestamp(scenario.get("start","2019-02-22"))]
    months=pd.Series(active,index=active.to_period("M")).groupby(level=0).first()
    schedule=set(months)
    selected=[]
    targets={}
    previous_targets=None
    attempts=0
    decisions=[]
    signals=[]
    holding_start={}
    relative_eligible=set()
    reversion_blocked=set()
    for day in active:
        effective=scenario_at(scenario,day)
        index=market.calendar.get_loc(day)
        oi=index-1-scenario.get("delay",0)
        if oi<0:
            continue
        obs=market.calendar[oi]
        book._start_session(day)
        if scenario.get("cash_rate",0) and book.equity_records:
            days=(day-book.equity_records[-1]["trade_date"]).days
            book._record_cash(day,"cash_interest",None,book.cash*((1+scenario["cash_rate"])**(days/365.25)-1))
        etf=effective.get("etf")
        if etf:
            selected=[etf]
        elif day in schedule:
            frame=market.candidates(obs)
            scored=score_selector(frame,effective["selector"],macro_snapshot(market.macro,obs))
            scored=scored[~scored.symbol.isin(effective.get("exclude_symbols",[]))]
            relative_eligible=set(scored.head(16).symbol)
            if effective["selector"]=="equal":
                selected=sorted(scored.symbol.tolist())
            else:
                selected=base.buffered_selection(scored,set(book.positions),effective.get("count",8))
            for row in scored.to_dict("records"):
                signals.append(dict(row,observation_date=obs,execution_date=day,
                                    active_selector=effective["selector"],
                                    selected=row["symbol"] in selected))
        timing=effective["timing"]
        exposure=.98*effective.get("fixed_exposure",1.)
        if timing=="stock_sma120_band":
            allowed={s for s in selected if market.path(timing,s).get(obs,0)>0}
        else:
            allowed=None
            if timing!="none":
                exposure*=market.path(timing,etf or "SH512800",effective.get("window")).get(obs,0.)
        if scenario.get("relative_reversion"):
            eligible=relative_eligible
            zvalues={s:market.relative.get((obs,s),np.nan) for s in eligible|set(book.positions)|reversion_blocked}
            selected=reversion_selection(set(book.positions),eligible,zvalues,holding_start,index,reversion_blocked)
            # 每个槽位固定12.25%，空余槽位不集中补仓。
            targets={s:.98/8 for s in selected}
        else:
            targets=target_weights(selected,exposure,allowed,cap=1. if etf else .2)
        should_rebalance=(day in schedule or previous_targets!=targets)
        if etf and timing=="none" and not scenario.get("fixed_exposure"):
            should_rebalance=previous_targets is None
        if should_rebalance:
            attempts=5 if not etf else 30
            previous_targets=targets.copy()
            decisions.append(dict(trade_date=day,observation_date=obs,
                                  active_selector=effective.get("selector",etf),active_timing=timing,
                                  target_exposure=sum(targets.values()),names=len(targets)))
        if attempts>0:
            old=set(book.positions)
            before=len(book.order_records)
            book.rebalance_to_weights(day,targets)
            attempts-=1
            for symbol in set(book.positions)-old:
                holding_start[symbol]=index
            for symbol in old-set(book.positions):
                holding_start.pop(symbol,None)
            if not any(row["unfilled_shares"]>0 for row in book.order_records[before:]):
                attempts=0
        record=book.mark_close(day)
        if abs(record["cash"]+record["positions_value"]+record["dividend_receivable"]
               -record["dividend_tax_liability"]-record["total_value"])>1e-6:
            raise ValueError("accounting mismatch")
        if record["cash"] < -1e-6:
            raise ValueError("negative cash")
    output.mkdir(parents=True,exist_ok=True)
    for name,frame in {"equity":book.equity,"trades":book.trades,"holdings":book.holdings,
        "cash":book.cash_ledger,"orders":book.orders,"decisions":pd.DataFrame(decisions),
        "signals":pd.DataFrame(signals),"corporate_actions":book.corporate_actions}.items():
        frame.to_parquet(output/(name+".parquet"),index=False)
    result=summarize(book)
    result["scenario"]=scenario
    base.write_json(output/"metrics.json",result)
    return result


def matrix():
    rows=[dict(id=s+"__"+t,selector=s,timing=t) for s in SELECTORS for t in TIMINGS]
    rows += [dict(id=s+"__"+t,etf=s,timing=t) for s in ["SH512800","SH512890"] for t in TIMINGS]
    rows += [dict(id=s+"__relative_reversion",selector=s,timing="none",relative_reversion=True)
             for s in ["roe_value","dividend"]]
    rows += [dict(id=s+f"__fixed{int(e*100)}",selector=s,timing="none",fixed_exposure=e)
        for s in ["equal","roe_value"] for e in [.5,.75]]
    rows += [dict(id=s+f"__fixed{int(e*100)}",etf=s,timing="none",fixed_exposure=e)
        for s in ["SH512800","SH512890"] for e in [.5,.75]]
    return rows


def public_manifest(output,results,protocol):
    summaries=[input_summary("bank-market",dict(provider="公开Qlib/东方财富/申万历史行业",
        version="2026-10-23",date_range={"start":"2018-01-02","end":"2026-10-23"},
        symbol_count=42,quality_grade="B/C",source_url="https://datacenter.eastmoney.com")),
        input_summary("bank-bps",dict(provider="东方财富报告期BPS与保守可得日",
        version="2026-11-12",symbol_count=42,quality_grade="B",
        source_url="https://datacenter.eastmoney.com/securities/api/data/get")),
        input_summary("macro",dict(provider="东方财富制造业PMI/中国国债收益率",
        date_range={"start":"2008-01-01","end":"2026-10-23"},quality_grade="B"))]
    source=[HERE/"run_extended.py",HERE/"features.py",HERE/"pit_valuation.py",HERE/"macro.py",HERE/"inference.py",
            BASE/"account.py",BASE/"run_study.py",BASE/"data_inputs.py",ROOT/"src/quant_research/backtest.py"]
    metadata=dict(schema_version=1,study_id="bank-quality-value",experiment="bank-selection-and-timing",
        platform="local-cn",period={"start":protocol["start"],"end":protocol["end"]},
        source=local_code_source(source,repo_root=ROOT),inputs=summaries,protocol=protocol,
        benchmark=["SH512800","SH512890"],scenario_count=len(results),metrics=results)
    write_result_manifest(output,base.clean(metadata),repo_root=ROOT)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    parser.add_argument("--only")
    parser.add_argument("--availability",choices=["deadline","revision"],default="deadline")
    args=parser.parse_args()
    output=prepare_result_directory(args.output,experiment="bank-selection-and-timing",repo_root=ROOT)
    protocol=json.loads((HERE/"protocol.json").read_text())
    market=ResearchMarket(args.availability)
    results=json.loads((output/"metrics.json").read_text()) if args.only and (output/"metrics.json").exists() else {}
    for scenario in matrix():
        if args.only and scenario["id"] not in args.only.split(","):
            continue
        print("running",scenario["id"],flush=True)
        results[scenario["id"]]=simulate(market,scenario,output/scenario["id"])
        d=results[scenario["id"]]
        print(f"{scenario['id']}: CAGR {d['annualized_return']:.2%}, DD {d['maximum_drawdown']:.2%}",flush=True)
    base.write_json(output/"metrics.json",results)
    base.write_json(output/"protocol.json",protocol)
    if {s["id"] for s in matrix()}.issubset(results):
        banks={name:d for name,d in results.items() if not d["scenario"].get("etf")
               and name in {s["id"] for s in matrix()}
               and not d["scenario"].get("fixed_exposure") and d["scenario"]["selector"]!="equal"}
        winner=choose_development_winner(banks)
        base.write_json(output/"development-selection.json",dict(winner=winner,criterion="development Sharpe",
                                                                  inspected_period=PERIODS["development"]))
    public_manifest(output,results,protocol)
    print(output,flush=True)


if __name__=="__main__":
    main()
