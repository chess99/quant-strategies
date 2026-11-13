"""信用红利的银行贡献、开发期剔除、逐年滚动和容量诊断。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parents[1]
for entry in [ROOT/"src",BASE,HERE]:
    sys.path.insert(0,str(entry))

from account import dividend_tax_rate  # noqa: E402
from quant_research.result_export import (input_summary,local_code_source,  # noqa: E402
    prepare_result_directory,write_result_manifest)
from run_extended import ResearchMarket,base,simulate  # noqa: E402


RULES=("credit_dividend__none","credit_dividend__contrarian120","dividend__none",
       "roe_value__none","value_momentum__none")
DEVELOPMENT=("2019-02-22","2021-12-31")


def terminal_taxes(trades,corporate_actions,end,source_actions):
    """独立重放FIFO数量与股息税基，按实际成交而非信号分配期末清算税。"""
    end=pd.Timestamp(end).normalize()
    stock_basis={}
    if len(source_actions) and "taxable_stock_dividend_per_old_share" in source_actions:
        source=source_actions[source_actions.action_type.eq("cash_dividend")]
        stock_basis={(pd.Timestamp(row.action_date),row.symbol):
            0. if pd.isna(row.taxable_stock_dividend_per_old_share) else float(row.taxable_stock_dividend_per_old_share)
            for row in source.itertuples(index=False)}
    trades=trades.copy()
    actions=corporate_actions.copy()
    for frame in [trades,actions]:
        if len(frame):
            frame["trade_date"]=pd.to_datetime(frame.trade_date).dt.normalize()
    td={date:frame for date,frame in trades.groupby("trade_date")} if len(trades) else {}
    ad={date:frame for date,frame in actions.groupby("trade_date")} if len(actions) else {}
    lots={}
    for date in sorted(set(td)|set(ad)):
        if date>end:
            continue
        group=ad.get(date,pd.DataFrame())
        if len(group):
            group=group.assign(priority=group.action_type.map({"cash_dividend":0,"bonus":1,"split":1,
                                                              "consolidation":1}).fillna(2))
            for row in group.sort_values("priority",kind="stable").to_dict("records"):
                symbol=row["symbol"]
                existing=lots.get(symbol,[])
                if not existing:
                    continue
                before=sum(lot["shares"] for lot in existing)
                if int(row["shares_before"])!=before:
                    raise ValueError("corporate-action FIFO quantity mismatch: "+symbol)
                kind=row["action_type"]
                if kind=="cash_dividend":
                    dps=float(row["receivable"])/before+stock_basis.get((date,symbol),0.)
                    for lot in existing:
                        lot["basis"]+=dps
                elif kind in {"bonus","split","consolidation"}:
                    after=int(row["shares_after"])
                    multiplier=after/before
                    assigned=0
                    for i,lot in enumerate(existing):
                        old=lot["shares"]
                        new=after-assigned if i==len(existing)-1 else int(old*multiplier)
                        if new<=0:
                            raise ValueError("unsupported fractional lot termination")
                        lot["basis"]*=old/new
                        lot["shares"]=new
                        assigned+=new
                else:
                    raise ValueError("unsupported held corporate event: "+kind)
        for row in td.get(date,pd.DataFrame()).to_dict("records"):
            symbol=row["symbol"]
            if row["side"]=="buy":
                lots.setdefault(symbol,[]).append(dict(date=date,shares=int(row["filled_shares"]),basis=0.))
            else:
                left=int(row["filled_shares"])
                while left:
                    if not lots.get(symbol):
                        raise ValueError("sell exceeds FIFO quantity: "+symbol)
                    lot=lots[symbol][0]
                    used=min(left,lot["shares"])
                    lot["shares"]-=used
                    left-=used
                    if lot["shares"]==0:
                        lots[symbol].pop(0)
    return {symbol:sum(lot["shares"]*lot["basis"]*dividend_tax_rate(lot["date"],end)
                       for lot in owned) for symbol,owned in lots.items()}


def unpaid_dividends(corporate_actions,end):
    if corporate_actions.empty:
        return {}
    frame=corporate_actions.copy()
    frame["trade_date"]=pd.to_datetime(frame.trade_date)
    frame["payment_date"]=pd.to_datetime(frame.payment_date)
    pending=frame[frame.action_type.eq("cash_dividend")&frame.trade_date.le(end)
                  &frame.payment_date.gt(end)]
    return pending.groupby("symbol").receivable.sum().to_dict()


def bank_attribution(cash,trades,holdings,corporate_actions,equity,source_actions):
    """已付税费在现金流内，期末按证券分摊估税，不留无法解释的组合利润。"""
    cash=cash.copy()
    equity=equity.copy()
    equity["trade_date"]=pd.to_datetime(equity.trade_date)
    end=equity.trade_date.max()
    initial=float(cash.loc[cash.event.eq("initial_cash"),"amount"].sum())
    flows=cash[cash.symbol.notna()].groupby("symbol").amount.sum().to_dict()
    owned=holdings.copy()
    owned["trade_date"]=pd.to_datetime(owned.trade_date)
    market=owned[owned.trade_date.eq(end)].groupby("symbol").market_value.sum().to_dict()
    taxes=terminal_taxes(trades,corporate_actions,end,source_actions)
    pending=unpaid_dividends(corporate_actions,end)
    rows=[]
    for symbol in sorted(set(flows)|set(market)|set(pending)|set(taxes)):
        values=dict(symbol=symbol,cash_net_flow=float(flows.get(symbol,0.)),
            terminal_market_value=float(market.get(symbol,0.)),terminal_receivable=float(pending.get(symbol,0.)),
            terminal_tax=float(taxes.get(symbol,0.)))
        values["profit"]=(values["cash_net_flow"]+values["terminal_market_value"]
                          +values["terminal_receivable"]-values["terminal_tax"])
        rows.append(values)
    frame=pd.DataFrame(rows).sort_values(["profit","symbol"],ascending=[False,True]).reset_index(drop=True)
    account_profit=float(equity.iloc[-1].total_value-initial)
    other_cash=float(cash.loc[cash.symbol.isna()&~cash.event.eq("initial_cash"),"amount"].sum())
    residual=account_profit-float(frame.profit.sum())-other_cash
    if abs(residual)>1e-5:
        raise ValueError("unreconciled bank P&L attribution")
    if abs(sum(taxes.values())-float(equity.iloc[-1].dividend_tax_liability))>1e-5:
        raise ValueError("terminal tax allocation does not reconcile")
    frame["contribution_to_initial_capital"]=frame.profit/initial
    frame["share_of_total_profit"]=frame.profit/account_profit if account_profit else np.nan
    summary=dict(initial_cash=initial,terminal_value=float(equity.iloc[-1].total_value),
        account_profit=account_profit,bank_profit=float(frame.profit.sum()),other_cash_profit=other_cash,
        terminal_tax=sum(taxes.values()),reconciliation_residual=residual,
        top1_share_of_profit=float(frame.head(1).profit.sum()/account_profit) if account_profit>0 else None,
        top3_share_of_profit=float(frame.head(3).profit.sum()/account_profit) if account_profit>0 else None,
        positive_banks=int(frame.profit.gt(0).sum()),negative_banks=int(frame.profit.lt(0).sum()))
    return frame,summary


def development_top_banks(holdings,equity,count=5):
    holdings=holdings.copy()
    equity=equity.copy()
    for frame in [holdings,equity]:
        frame["trade_date"]=pd.to_datetime(frame.trade_date)
    nav=equity[equity.trade_date.between(*DEVELOPMENT)]
    held=holdings[holdings.trade_date.between(*DEVELOPMENT)].merge(
        nav[["trade_date","total_value"]],on="trade_date",how="inner")
    held["weight"]=held.market_value/held.total_value
    result=(held.groupby("symbol").weight.sum()/len(nav)).rename("development_average_weight").reset_index()
    return result.sort_values(["development_average_weight","symbol"],ascending=[False,True]).head(count).reset_index(drop=True)


def year_concentration(equity):
    frame=equity.copy()
    frame["trade_date"]=pd.to_datetime(frame.trade_date)
    frame["log_return"]=np.log1p(frame.daily_return)
    logs=frame.groupby(frame.trade_date.dt.year).log_return.sum()
    total=float(logs.sum())
    yearly={str(year):dict(total_return=float(np.expm1(value)),log_growth=float(value),
            share_of_log_growth=float(value/total) if total>0 else None) for year,value in logs.items()}
    ordered=logs.sort_values(ascending=False)
    return dict(years=yearly,total_log_growth=total,largest_positive_year=str(ordered.index[0]),
        largest_year_share=float(ordered.iloc[0]/total) if total>0 else None,
        top3_year_share=float(ordered.head(3).sum()/total) if total>0 else None,
        interpretation="对数累计收益归因，非把年度百分比相加；存在负年份时正年份份额可以超过100%")


def rolling_plan(curves,start_year=2022,end_year=2026,window_years=3,min_months=24):
    plan={}
    for year in range(start_year,end_year+1):
        cutoff=pd.Timestamp(year-1,12,31)
        beginning=cutoff-pd.DateOffset(years=window_years)+pd.Timedelta(days=1)
        candidates=[]
        for name,curve in curves.items():
            dates=pd.to_datetime(curve.trade_date)
            part=curve[dates.between(beginning,cutoff)].copy()
            if len(part)<2 or pd.to_datetime(part.trade_date).dt.to_period("M").nunique()<min_months:
                continue
            returns=part.daily_return.astype(float)
            exposure=float((part.positions_value/part.total_value).mean()) if "positions_value" in part else 1.
            vol=float(returns.std(ddof=1))
            sharpe=float(returns.mean()/vol*np.sqrt(252)) if vol>0 else np.nan
            if np.isfinite(sharpe) and exposure>=.25:
                candidates.append((-sharpe,name,part))
        if not candidates:
            raise ValueError("insufficient past history for rolling year "+str(year))
        score,name,part=sorted(candidates,key=lambda row:(row[0],row[1]))[0]
        plan[str(year)]=dict(rule=name,training_start=str(pd.to_datetime(part.trade_date).min().date()),
            training_end=str(pd.to_datetime(part.trade_date).max().date()),training_sharpe=-score,
            history_months=int(pd.to_datetime(part.trade_date).dt.to_period("M").nunique()))
    return plan


def run(output,experiments=True,only=None):
    output=prepare_result_directory(output,experiment="bank-credit-diagnostics",repo_root=ROOT)
    source=ROOT/"data/quant-research/experiments/bank-selection-and-timing"
    master=pd.read_parquet(BASE/"results/2026-11-12__frozen-v2__local-cn-v7/inputs/master.parquet").set_index("symbol")
    actions=pd.read_parquet(BASE/"results/2026-11-12__frozen-v2__local-cn-v7/inputs/corporate_actions.parquet")
    summaries={}
    for name in RULES[:2]:
        case=source/name
        frames={kind:pd.read_parquet(case/(kind+".parquet")) for kind in
                ["cash","trades","holdings","corporate_actions","equity"]}
        table,summary=bank_attribution(**frames,source_actions=actions)
        table["bank"]=table.symbol.map(master.display_name)
        table.to_csv(output/(name+"__bank-contribution.csv"),index=False)
        summary["years"]=year_concentration(frames["equity"])
        summaries[name]=summary
    case=source/"credit_dividend__none"
    top=development_top_banks(pd.read_parquet(case/"holdings.parquet"),pd.read_parquet(case/"equity.parquet"))
    top["bank"]=top.symbol.map(master.display_name)
    top.to_csv(output/"development-top-banks.csv",index=False)
    curves={name:pd.read_parquet(source/name/"equity.parquet") for name in RULES}
    plan=rolling_plan(curves)
    base.write_json(output/"rolling-plan.json",plan)
    base.write_json(output/"attribution.json",summaries)
    results=json.loads((output/"metrics.json").read_text()) if (output/"metrics.json").exists() else {}
    if experiments:
        market=ResearchMarket()
        scenarios=[dict(id="control_2022",selector="credit_dividend",timing="none",start="2022-01-04")]
        scenarios += [dict(id="without_"+symbol,selector="credit_dividend",timing="none",
            start="2022-01-04",exclude_symbols=[symbol],diagnostic=True) for symbol in top.symbol]
        schedule={year:dict(selector=value["rule"].split("__")[0],timing=value["rule"].split("__")[1])
                  for year,value in plan.items()}
        scenarios.append(dict(id="annual_walkforward",selector="credit_dividend",timing="none",
            start="2022-01-04",rule_schedule=schedule,diagnostic=True))
        scenarios += [dict(id=symbol+"__2022_"+timing,etf=symbol,timing=timing,start="2022-01-04",diagnostic=True)
            for symbol,timing in [("SH512800","none"),("SH512890","none"),("SH512890","contrarian120")]]
        scenarios += [dict(id="capacity_"+str(int(cash)),selector="credit_dividend",timing="none",
            initial_cash=cash,diagnostic=True) for cash in [1e6,1e7,1e8]]
        for scenario in scenarios:
            if only and scenario["id"] not in only:
                continue
            print("running",scenario["id"],flush=True)
            results[scenario["id"]]=simulate(market,scenario,output/scenario["id"])
            print(scenario["id"],results[scenario["id"]]["annualized_return"],flush=True)
        base.write_json(output/"metrics.json",results)
    protocol=dict(attribution="FIFO期末股息估税逐银行分摊；现金净流+末值+应收-估税，核对组合净收益",
        exclusions="按2019—2021开发期平均持仓权重固定前5，逐一剔除，2022年同日重新建仓对照",
        rolling="固定五候选，逐年使用此前36个月且至少24个月历史Sharpe选一条；交易账户接续，不重置现金和持仓",
        capacities=[1000000,10000000,100000000],costs="沿用原账户费用、税、1%滞后ADV约束",
        limitation="回溯诊断，历史已见；容量情景不验证真实盘口冲击，不能作为实盘容量承诺")
    base.write_json(output/"protocol.json",protocol)
    write_result_manifest(output,base.clean(dict(schema_version=1,study_id="bank-quality-value",
        experiment="bank-credit-diagnostics",platform="local-cn",period={"start":"2019-02-22","end":"2026-10-23"},
        source=local_code_source([HERE/"credit_diagnostics.py",HERE/"run_extended.py",BASE/"account.py"],repo_root=ROOT),
        inputs=[input_summary("bank-candidate-account-ledgers",dict(provider="银行选股与择时既有公开数据回放",
            version="same-period-credit-buffer",date_range={"start":"2019-02-22","end":"2026-10-23"},
            symbol_count=42,quality_grade="B/C"))],protocol=protocol,attribution=summaries,metrics=results)),repo_root=ROOT)
    return summaries,results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"data/quant-research/experiments/bank-credit-completion/diagnostics")
    parser.add_argument("--attribution-only",action="store_true")
    parser.add_argument("--only")
    args=parser.parse_args()
    run(args.output,not args.attribution_only,args.only.split(",") if args.only else None)


if __name__=="__main__":
    main()
