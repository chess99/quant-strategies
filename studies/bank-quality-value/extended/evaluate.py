"""锁定候选后的敏感性和统一统计，不按后段历史重新选择策略。"""

import argparse
import copy
import json
from pathlib import Path

import pandas as pd

from inference import analyze_results
from run_extended import ROOT,ResearchMarket,base,matrix,public_manifest,simulate


def run(output,robustness=False):
    output=Path(output)
    results=json.loads((output/"metrics.json").read_text())
    lock=json.loads((output/"development-selection.json").read_text())["winner"]
    if robustness:
        original=results[lock]["scenario"]
        families=[original]
        if original["id"]!="credit_dividend__none":
            families.append(results["credit_dividend__none"]["scenario"])
        market=ResearchMarket()
        scenarios=[]
        for original in families:
            options=[("count6",{"count":6}),("count10",{"count":10}),
                ("delay1",{"delay":1}),("cost2",{"cost_multiplier":2}),
                ("tax20",{"tax_mode":"flat20"}),("cash2",{"cash_rate":.02})]
            if original["timing"]=="contrarian120":
                options += [("window100",{"window":100}),("window140",{"window":140})]
            for suffix,kwargs in options:
                scenario=copy.deepcopy(original)
                scenario.update(kwargs,id=original["id"]+"__"+suffix,robustness=True)
                scenarios.append(scenario)
        for exposure in [.5,.75]:
            scenarios.append(dict(id=f"credit_dividend__fixed{int(exposure*100)}",
                selector="credit_dividend",timing="none",fixed_exposure=exposure,diagnostic=True))
        scenarios.append(dict(id="SH512890__contrarian120__cash2",etf="SH512890",
                              timing="contrarian120",cash_rate=.02,robustness=True))
        for scenario in scenarios:
            print("robustness",scenario["id"],flush=True)
            results[scenario["id"]]=simulate(market,scenario,output/scenario["id"])
        revised=ResearchMarket("revision")
        for original in families+[results["roe_value__none"]["scenario"],
                                  results["value_momentum__none"]["scenario"]]:
            scenario=copy.deepcopy(original)
            scenario.update(id=original["id"]+"__revision",robustness=True,availability="revision")
            print("robustness",scenario["id"],flush=True)
            results[scenario["id"]]=simulate(revised,scenario,output/scenario["id"])
        base.write_json(output/"metrics.json",results)
    curves={name:pd.read_parquet(output/name/"equity.parquet") for name in results}
    inference=analyze_results(results,curves)
    assert inference["selection"]["winner"]==lock,"development choice drift"
    base.write_json(output/"inference.json",inference)
    rows=[]
    for name,result in results.items():
        row={"scenario":name,"selector":result["scenario"].get("selector"),
             "timing":result["scenario"]["timing"],"role":"primary" if name in {s["id"] for s in matrix()} else "diagnostic"}
        for key in ["annualized_return","maximum_drawdown","sharpe","average_exposure",
                    "annualized_two_sided_turnover","longest_underwater_trading_days","worst_3y_total_return"]:
            row[key]=result.get(key)
        for period in ["development","validation","later"]:
            for key in ["annualized_return","maximum_drawdown","sharpe"]:
                row[period+"_"+key]=result[period].get(key)
        rows.append(row)
    pd.DataFrame(rows).to_csv(output/"summary.csv",index=False)
    pd.DataFrame({name:result["yearly_returns"] for name,result in results.items()}).to_csv(output/"yearly-returns.csv")
    public_manifest(output,results,json.loads((output/"protocol.json").read_text()))
    print("locked winner",lock,flush=True)
    print("family",inference["selection"]["family_candidate_count"],flush=True)
    return inference


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"data/quant-research/experiments/bank-selection-and-timing")
    parser.add_argument("--robustness",action="store_true")
    args=parser.parse_args()
    run(args.output,args.robustness)


if __name__=="__main__":
    main()
