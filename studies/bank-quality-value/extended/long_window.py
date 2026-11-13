"""固定五组规则的2016—2026回溯方向检查，早期区间单独报告。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
for entry in [ROOT/"src", BASE, HERE]:
    sys.path.insert(0, str(entry))

from account import BankAccount  # noqa: E402
from features import price_features, total_return_panel  # noqa: E402
from pit_valuation import pit_valuation_panel  # noqa: E402
from quant_research.backtest import BacktestConfig  # noqa: E402
from quant_research.result_export import (input_summary, local_code_source,  # noqa: E402
    prepare_result_directory, write_result_manifest)
from run_extended import ResearchMarket, simulate  # noqa: E402
import run_study as base  # noqa: E402


SCENARIOS = [
    dict(id="roe_value__none", selector="roe_value", timing="none"),
    dict(id="credit_dividend__none", selector="credit_dividend", timing="none"),
    dict(id="dividend__none", selector="dividend", timing="none"),
    dict(id="equal__none", selector="equal", timing="none"),
    dict(id="roe_value__stock_sma120_band", selector="roe_value", timing="stock_sma120_band"),
]


def long_market():
    market = ResearchMarket()
    inputs = market.inputs
    known_values = inputs.valuation.drop(columns=["pb"], errors="ignore")
    expanded = base.Market(inputs, "2015-01-02", "2026-10-23", frozen=None)
    pit = pit_valuation_panel(market.bps, expanded.bars, inputs.corporate_actions, market.rights,
                              availability_policy="deadline", cash_policy="none", share_basis="notice")
    # 2018年前没有供应商估值，PB独立重建；未取得的市值和PE不前瞻回填。
    inputs.valuation = pit[["symbol", "trade_date", "pb"]].merge(
        known_values, on=["symbol", "trade_date"], how="left")
    for name in ["market_cap", "pe_ttm"]:
        if name not in inputs.valuation:
            inputs.valuation[name] = np.nan
    expanded.inputs = inputs
    expanded.snapshots = {}
    market.base = expanded
    market.calendar = expanded.calendar
    market.pit_valuation = pit
    market.price = price_features(total_return_panel(expanded.bars, inputs.corporate_actions))
    market.price_lookup = {(r.trade_date, r.symbol): r for r in market.price.itertuples(index=False)}
    market.price_groups = {symbol: group for symbol, group in market.price.groupby("symbol")}
    market.snapshots = {}
    market._paths = {}
    market._relative_features()
    market.template = BankAccount(expanded.bars, expanded.state, calendar=market.calendar,
        corporate_actions=inputs.corporate_actions,
        config=BacktestConfig(initial_cash=1e6, maximum_volume_ratio=.01,
                             slippage_rate=.0005, minimum_state_quality="B"))
    if pit.bps_available_date.gt(pit.trade_date).any():
        raise ValueError("future BPS in extended calendar")
    return market


def period_metrics(output, start, end):
    equity = pd.read_parquet(output/"equity.parquet")
    equity = equity[equity.trade_date.between(start, end)]
    trades = pd.read_parquet(output/"trades.parquet")
    if len(trades):
        trades = trades[trades.trade_date.between(start, end)]
    if len(equity)<2:
        return None
    result = base.metrics(equity, trades)
    result["average_exposure"] = float((equity.positions_value/equity.total_value).mean())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--only")
    args = parser.parse_args()
    output = prepare_result_directory(args.output, experiment="bank-long-history", repo_root=ROOT)
    market = long_market()
    results = json.loads((output/"metrics.json").read_text()) if args.only and (output/"metrics.json").exists() else {}
    for original in SCENARIOS:
        if args.only and original["id"] not in args.only.split(","):
            continue
        scenario = dict(original, start="2016-01-04")
        print("running", scenario["id"], flush=True)
        result = simulate(market, scenario, output/scenario["id"])
        result["early_2016_2018"] = period_metrics(output/scenario["id"], "2016-01-04", "2018-12-31")
        result["later_2019_2026"] = period_metrics(output/scenario["id"], "2019-01-01", "2026-10-23")
        results[scenario["id"]] = result
        base.write_json(output/scenario["id"]/"metrics.json", result)
        early = result["early_2016_2018"]
        print(f"{scenario['id']}: early CAGR {early['annualized_return']:.2%}, "
              f"DD {early['maximum_drawdown']:.2%}; full CAGR {result['annualized_return']:.2%}", flush=True)
    base.write_json(output/"metrics.json", results)
    yearly = pd.DataFrame({name:result["yearly_returns"] for name,result in results.items()})
    yearly.index.name = "year"
    yearly.to_csv(output/"yearly-returns.csv")
    protocol = dict(start="2016-01-04", end="2026-10-23", warmup="2015-01-02",
        scenarios=SCENARIOS, selection="延续已固定的五组规则，不依据早期表现调整参数",
        interpretation="回溯方向检查，不是真正前瞻样本外；早期区间单列",
        valuation="deadline披露门禁、原BPS、notice股份单位、现金不机械扣减",
        missing="2018年前市值和PE保持空值，不参与五组规则排名")
    base.write_json(output/"protocol.json", protocol)
    metadata = dict(schema_version=1, study_id="bank-quality-value", experiment="bank-long-history",
        platform="local-cn", period={"start":"2016-01-04", "end":"2026-10-23"},
        source=local_code_source([HERE/"long_window.py", HERE/"run_extended.py", HERE/"features.py",
            HERE/"pit_valuation.py", BASE/"run_study.py", BASE/"account.py"], repo_root=ROOT),
        inputs=[input_summary("bank-market-and-disclosures", dict(provider="公开Qlib/东方财富/申万",
            version="2026-10-23市场数据与2026-11-12公告表", symbol_count=42,
            date_range={"start":"2015-01-02", "end":"2026-10-23"}, quality_grade="B/C",
            source_url="https://datacenter.eastmoney.com/securities/api/data/get"))],
        protocol=protocol, metrics=results)
    write_result_manifest(output, base.clean(metadata), repo_root=ROOT)
    print(output, flush=True)


if __name__=="__main__":
    main()
