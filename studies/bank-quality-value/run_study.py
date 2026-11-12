"""冻结的银行盈利代理、价值与红利组合研究。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from quant_research.backtest import BacktestConfig, CostModel, performance_metrics  # noqa: E402
from quant_research.data.research_panel import read_qlib_daily  # noqa: E402
from quant_research.data.store import ResearchDataStore  # noqa: E402
from quant_research.paths import data_path  # noqa: E402
from account import BankAccount  # noqa: E402


def score_candidates(frame):
    frame = frame.copy()
    frame["quality"] = (frame.annual_count.ge(3) & frame.roe_mean_3y.ge(8)
        & frame.roe_min_3y.ge(6) & frame.latest_profit_growth.ge(-.2))
    frame["earnings_power"] = frame.roe_mean_3y / frame.pb.where(frame.pb.gt(0))
    frame["score"] = (.5*frame.dividend_yield.rank(pct=True)
                      + .5*frame.earnings_power.rank(pct=True))
    if "npl_ratio" in frame:
        frame["bank_quality"] = (frame.quality & frame.npl_ratio.le(2)
            & frame.provision_coverage.ge(200) & frame.cet1_ratio.ge(9))
    return frame


def buffered_selection(frame, incumbents, count=8):
    ranked = frame.sort_values(["score", "symbol"], ascending=[False, True])
    buffer = ranked.head(math.ceil(1.5*count))
    keep = buffer[buffer.symbol.isin(incumbents)].symbol.tolist()[:count]
    for symbol in ranked.symbol:
        if symbol not in keep and len(keep)<count:
            keep.append(symbol)
    return ranked[ranked.symbol.isin(keep)].symbol.tolist()


def trailing_dividends(actions, symbol, observation_date):
    actions = actions.copy()
    actions["action_date"] = pd.to_datetime(actions.action_date)
    visible = actions[actions.symbol.eq(symbol) & actions.action_date.le(observation_date)]
    cash = visible[visible.action_type.eq("cash_dividend")
                   & visible.action_date.gt(observation_date-pd.Timedelta(days=365))]
    result = 0.0
    for action in cash.itertuples(index=False):
        bonuses = visible[visible.action_type.isin(["bonus", "split"])
                          & visible.action_date.ge(action.action_date)]
        multiplier = bonuses.share_multiplier.prod() if len(bonuses) else 1.
        result += action.cash_per_share/multiplier
    return result


def rebalance_indices(calendar, frequency="quarterly"):
    calendar = pd.DatetimeIndex(calendar)
    periods = calendar.to_period("Y" if frequency=="annual" else "Q")
    first = set(np.flatnonzero(np.r_[True, periods[1:]!=periods[:-1]]).tolist())
    first.discard(0)
    if len(calendar)>1:
        first.add(1)
    return first


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, payload):
    path.write_text(json.dumps(clean(payload), ensure_ascii=False, indent=2)+"\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(equity, trades):
    result = performance_metrics(equity, trades)
    years = (pd.Timestamp(equity.trade_date.iloc[-1])-pd.Timestamp(equity.trade_date.iloc[0])).days/365.25
    result["annualized_return"] = (1+result["total_return"])**(1/years)-1
    result["annualized_two_sided_turnover"] = result["turnover"]/years
    values = pd.Series(equity.total_value.to_numpy(),index=pd.DatetimeIndex(equity.trade_date))
    prior = values.reindex(values.index-pd.DateOffset(years=3),method="ffill").to_numpy()
    result["worst_3y_total_return"] = np.nanmin(values.to_numpy()/prior-1) if np.isfinite(prior).any() else np.nan
    result["stages"] = {}
    for label, start, end in [("2018-2021", "2018-01-01", "2021-12-31"),
                              ("2022-2026", "2022-01-01", "2026-10-23")]:
        part = equity[equity.trade_date.between(start, end)]
        if len(part)>2:
            r = performance_metrics(part)
            stage_years = (pd.Timestamp(part.trade_date.iloc[-1])-pd.Timestamp(part.trade_date.iloc[0])).days/365.25
            r["annualized_return"] = (1+r["total_return"])**(1/stage_years)-1
            result["stages"][label] = {k:r[k] for k in ["total_return", "annualized_return", "maximum_drawdown"]}
    return clean(result)


class Market:
    def __init__(self, inputs, start, end, frozen=None):
        self.inputs = inputs
        if frozen is not None:
            self.bars = pd.read_parquet(frozen/"bars.parquet")
            self.state = pd.read_parquet(frozen/"state.parquet")
            self.calendar = pd.DatetimeIndex(pd.read_parquet(frozen/"calendar.parquet").trade_date)
            self.symbols = sorted(inputs.master.symbol.unique())
            self._index()
            return
        self.store = ResearchDataStore()
        qlib = data_path("qlib/cn_data")
        full_calendar = pd.DatetimeIndex(pd.to_datetime((qlib/"calendars/day.txt").read_text().splitlines()))
        self.calendar = full_calendar[(full_calendar>=pd.Timestamp(start)) & (full_calendar<=pd.Timestamp(end))]
        self.symbols = sorted(inputs.master.symbol.unique())
        frames = []
        for symbol in self.symbols:
            frame = read_qlib_daily(qlib, symbol, full_calendar)
            for col in ["open", "high", "low", "close"]:
                frame[col] = (frame[col]/frame.factor).round(2)
            frame["raw_volume"] = (frame.volume*frame.factor*100).round()
            frame["volume"] = frame.raw_volume.fillna(0).rolling(20, min_periods=20).mean().shift(1)
            frames.append(frame[frame.trade_date.between(start, end)])
        self.bars = pd.concat(frames, ignore_index=True)
        self.state = self.store.read_symbol_partitions("daily_market_state", self.symbols)
        self.state = self.state[self.state.trade_date.between(start, end)].copy()
        self._index()

    def _index(self):
        self.bars_lookup = {(row.trade_date, row.symbol): row for row in self.bars.itertuples(index=False)}
        self.state_lookup = {(row.trade_date, row.symbol): row for row in self.state.itertuples(index=False)}
        self.snapshots = {}

    def candidates(self, observation_date):
        if observation_date in self.snapshots:
            return self.snapshots[observation_date].copy()
        from data_inputs import financial_snapshot, bank_symbols_on, special_snapshot
        members = bank_symbols_on(self.inputs.industry, self.inputs.master, observation_date,
                                  min_listing_days=365)
        frame = financial_snapshot(self.inputs.financials, observation_date)
        frame = pd.DataFrame({"symbol":members}).merge(frame, on="symbol", how="left")
        frame = frame.rename(columns={"annual_roe_3y_mean":"roe_mean_3y",
            "annual_roe_3y_min":"roe_min_3y", "annual_roe_count":"annual_count",
            "latest_profit_growth_yoy":"latest_profit_growth"})
        if frame.financial_notice_date.gt(observation_date).any():
            raise ValueError("future financial notice")
        special = special_snapshot(self.inputs.bank_special,observation_date)
        frame = frame.merge(special,on="symbol",how="left")
        for name in ["npl_ratio","provision_coverage","cet1_ratio","net_interest_margin"]:
            if frame[name+"_notice_date"].gt(observation_date).any():
                raise ValueError("future bank-specific notice")
        value = self.inputs.valuation
        value = value[value.symbol.isin(members) & value.trade_date.le(observation_date)
                      & value.trade_date.ge(observation_date-pd.Timedelta(days=10))]
        value = value.sort_values(["trade_date", "symbol"]).groupby("symbol").tail(1)
        frame = frame.merge(value[["symbol", "pb", "pe_ttm", "market_cap", "trade_date"]],
                            on="symbol", how="inner")
        records = []
        master = self.inputs.master.set_index("symbol")
        for row in frame.to_dict("records"):
            symbol = row["symbol"]
            price = self.bars_lookup.get((observation_date, symbol))
            state = self.state_lookup.get((observation_date, symbol))
            if price is None or state is None or (observation_date-master.loc[symbol,"listing_date"]).days<365:
                continue
            if (state.paused or pd.isna(state.is_st) or state.is_st
                    or not np.isfinite(price.volume) or price.volume<=0):
                continue
            if not all(getattr(state, f) in {"A", "B"} for f in ["status_quality", "st_quality", "limit_quality"]):
                continue
            if price.close<=0 or not np.isfinite(row["pb"]) or row["pb"]<=0:
                continue
            row["dividend_yield"] = trailing_dividends(self.inputs.corporate_actions, symbol, observation_date)/price.close
            records.append(row)
        result = score_candidates(pd.DataFrame(records)) if records else pd.DataFrame()
        self.snapshots[observation_date] = result.copy()
        return result


def scenario_matrix():
    main = [dict(id=name, selection=name) for name in ["bank_equal", "quality_equal", "quality_value_8",
        "dividend_8", "low_pb_8", "small_quality_value_8", "bank_quality_equal",
        "bank_quality_value_8", "small_bank_quality_value_8"]]
    extra = [dict(id=base+"_"+suffix, selection=base+"_8", **options)
        for base in ["quality_value","bank_quality_value"] for suffix, options in [
            ("6", {"count":6}), ("10", {"count":10}), ("annual", {"frequency":"annual"}),
            ("delay5", {"delay":5}), ("cost2", {"cost_multiplier":2}),
            ("tax0", {"tax_mode":"none"}), ("tax20", {"tax_mode":"flat20"}),
            ("pay0", {"payment_lag":0}), ("pay20", {"payment_lag":20})]]
    random = [dict(id=f"random8_{seed:02}", selection="random", seed=seed) for seed in range(20)]
    # 首轮发现早期合格数不足8；单列可投资性诊断，不替换原规则或择优。
    capped = [dict(id="bank_quality_value_cap20",selection="bank_quality_value_8",weight_cap=.2)]
    return main+extra+random+capped


def choose(frame, scenario, incumbents):
    selection = scenario["selection"]
    frame = frame.copy()
    if "small" in selection:
        frame = frame[frame.market_cap.le(frame.market_cap.median())]
    if "bank_quality" in selection:
        frame = frame[frame.bank_quality]
    elif selection.startswith("quality") or "small_quality" in selection:
        frame = frame[frame.quality]
    if frame.empty:
        return []
    if selection.endswith("equal"):
        return sorted(frame.symbol.tolist())
    if selection=="random":
        # 同一个种子给每只证券固定随机优先级，上市可见后才进入池，避免高频随机换仓。
        frame["score"] = [int(hashlib.sha256(f"{scenario['seed']}:{s}".encode()).hexdigest()[:12],16)
                          for s in frame.symbol]
    elif selection=="dividend_8":
        frame["score"] = frame.dividend_yield
    elif selection=="low_pb_8":
        frame["score"] = -frame.pb
    return buffered_selection(frame, incumbents, scenario.get("count",8))


def simulate(market, scenario, output):
    multiplier = scenario.get("cost_multiplier",1)
    book = BankAccount(market.bars, market.state, calendar=market.calendar,
        payment_lag=scenario.get("payment_lag",10), tax_mode=scenario.get("tax_mode","fifo"),
        corporate_actions=market.inputs.corporate_actions,
        config=BacktestConfig(initial_cash=1e6, maximum_volume_ratio=.01,
                             slippage_rate=.0005*multiplier, minimum_state_quality="B"),
        costs=CostModel(buy_commission=.0003*multiplier, sell_commission=.0003*multiplier,
                        minimum_commission=5*multiplier))
    schedule = rebalance_indices(market.calendar, scenario.get("frequency","quarterly"))
    delay = scenario.get("delay",0)
    due = {i+delay:i for i in schedule if i+delay<len(market.calendar)}
    signals, audits = [], []
    targets, attempts = None, 0
    for i, day in enumerate(market.calendar):
        book._start_session(day)
        if i in due:
            obs = market.calendar[due[i]-1]
            frame = market.candidates(obs)
            selected = choose(frame, scenario, set(book.positions)) if not frame.empty else []
            targets = {s:min(.98/len(selected),scenario.get("weight_cap",1.))
                       for s in selected} if selected else {}
            attempts = 5
            for row in frame.to_dict("records"):
                signals.append(dict(row, observation_date=obs, execution_date=day,
                                    selected=row["symbol"] in selected))
            audits.append(dict(trade_date=day, observation_date=obs, candidates=len(frame),
                               quality_count=int(frame.quality.sum()) if len(frame) else 0,
                               bank_quality_count=int(frame.bank_quality.sum()) if len(frame) else 0,
                               selected=len(selected)))
        if targets is not None and attempts>0:
            before_orders = len(book.order_records)
            book.rebalance_to_weights(day, targets)
            attempts -= 1
            if not any(row["unfilled_shares"]>0 for row in book.order_records[before_orders:]):
                attempts = 0
        book.mark_close(day)
    output.mkdir(parents=True)
    for name, frame in {"equity":book.equity, "trades":book.trades, "holdings":book.holdings,
                        "orders":book.orders, "cash":book.cash_ledger,
                        "corporate_actions":book.corporate_actions,
                        "signals":pd.DataFrame(signals), "rebalances":pd.DataFrame(audits)}.items():
        frame.to_parquet(output/(name+".parquet"), index=False)
    result = metrics(book.equity, book.trades)
    result.update(scenario=scenario, gross_dividends=book.gross_dividends,
                  dividend_tax_paid=book.dividend_tax_paid,
                  terminal_dividend_tax_liability=book.tax_liability(market.calendar[-1]),
                  minimum_cash=float(book.equity.cash.min()),
                  rejections=book.rejections.reason.value_counts().to_dict() if len(book.rejections) else {})
    write_json(output/"metrics.json",result)
    return result


def simulate_benchmark(item, calendar, output):
    bars = item.bars.copy()
    bars["volume"] = bars.adv20
    state = bars[["symbol", "trade_date"]].copy()
    state["paused"] = bars.adv20.isna() | bars.adv20.le(0) | item.bars.volume.le(0)
    state = state.assign(is_st=False, buy_blocked=False, sell_blocked=False,
                         status_quality="B", st_quality="B", limit_quality="B")
    calendar = calendar[calendar>=bars.trade_date.min()]
    book = BankAccount(bars, state, calendar=calendar, tax_mode="none",
        corporate_actions=item.actions,
        asset_types={item.symbol:"etf"},
        config=BacktestConfig(initial_cash=1e6, maximum_volume_ratio=.01, slippage_rate=.0005,
                             minimum_state_quality="B"))
    target_shares = None
    entry_start = None
    entry_end = None
    entry_complete = False
    for i, day in enumerate(calendar):
        bar = book._bar(day,item.symbol)
        if i>0 and not entry_complete and bar is not None and np.isfinite(bar["volume"]) and bar["volume"]>0:
            if target_shares is None:
                target_shares = int(.98e6/bar["open"] / 100)*100
                entry_start = str(day.date())
            position = book.positions.get(item.symbol)
            current = position.shares if position else 0
            affordable = max(0,int((book.cash-20000-5)/(bar["open"]*1.0005*1.0003)/100)*100)
            if current<target_shares and affordable>0:
                book.order_target(day,item.symbol,min(target_shares,current+affordable))
            current = book.positions[item.symbol].shares if item.symbol in book.positions else 0
            if current>=target_shares or book.cash-20000<bar["open"]*100*1.001+5:
                entry_complete = True
                entry_end = str(day.date())
        book.mark_close(day)
    output.mkdir(parents=True)
    for name, frame in {"equity":book.equity,"trades":book.trades,"holdings":book.holdings,
                        "corporate_actions":book.corporate_actions}.items():
        frame.to_parquet(output/(name+".parquet"), index=False)
    result = metrics(book.equity,book.trades)
    result["metadata"] = item.metadata
    result["entry_start"] = entry_start
    result["entry_end"] = entry_end
    write_json(output/"metrics.json",result)
    return result


def paired_inference(output, results):
    curves = {name:pd.read_parquet(output/name/"equity.parquet").set_index("trade_date")
              for name in results}
    common_start = pd.Timestamp("2019-02-22")
    common = {}
    for name, frame in curves.items():
        part = frame.loc[common_start:].reset_index()
        common[name] = metrics(part,pd.DataFrame())
    random = [value["annualized_return"] for key,value in results.items() if key.startswith("random8_")]
    paired = pd.concat([curves["bank_quality_value_8"].daily_return,
                        curves["bank_equal"].daily_return],axis=1).dropna().to_numpy()
    rng = np.random.default_rng(20261112)
    n = len(paired)
    differences = []
    for _ in range(2000):
        starts = rng.integers(0,n,size=math.ceil(n/63))
        indices = np.concatenate([(start+np.arange(63))%n for start in starts])[:n]
        sample = paired[indices]
        cagr = np.exp(np.log1p(sample).sum(axis=0)*252/n)-1
        differences.append(cagr[0]-cagr[1])
    result = {"common_start":str(common_start.date()), "common_period":common,
        "bank_quality_value_minus_equal_bootstrap": {"block":63,"samples":2000,
        "annualized_difference_interval_95":np.quantile(differences,[.025,.975]).tolist(),
        "positive_fraction":float(np.mean(np.array(differences)>0))},
        "random8_cagr_quantiles": np.quantile(random,[.1,.5,.9]).tolist(),
        "bank_quality_value_beats_random_fraction": float(np.mean(np.array(random)<results["bank_quality_value_8"]["annualized_return"]))}
    write_json(output/"comparison.json",result)
    yearly = pd.DataFrame({name:value["yearly_returns"] for name,value in results.items()})
    yearly.index.name="year"
    yearly.to_csv(output/"yearly-returns.csv")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", default="all")
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    from data_inputs import BankInputs, load_bank_inputs
    protocol = json.loads((HERE/"protocol.json").read_text())
    if args.inputs:
        for filename,digest in json.loads((args.inputs.parent/"input-sha256.json").read_text()).items():
            if sha(args.inputs/filename)!=digest:
                raise ValueError("frozen input checksum mismatch: "+filename)
        inputs = BankInputs(**{name:pd.read_parquet(args.inputs/(name+".parquet")) for name in
            ["industry","master","financials","valuation","corporate_actions","bank_special"]},
            audit=json.loads((args.inputs/"audit.json").read_text()))
    else:
        inputs = load_bank_inputs(bank_special_path=data_path("quant-research/experiments/bank-quality-value/bank-special-2026-11-12/bank_special.parquet"))
    market = Market(inputs, protocol["start"], protocol["end"],args.inputs)
    args.output.mkdir(parents=True)
    write_json(args.output/"input-audit.json",inputs.audit)
    shutil.copy2(HERE/"protocol.json",args.output/"protocol.json")
    frozen = args.output/"inputs"
    frozen.mkdir()
    for name in ["industry","master","financials","valuation","corporate_actions","bank_special"]:
        getattr(inputs,name).to_parquet(frozen/(name+".parquet"),index=False)
    market.bars.to_parquet(frozen/"bars.parquet",index=False)
    market.state.to_parquet(frozen/"state.parquet",index=False)
    pd.DataFrame({"trade_date":market.calendar}).to_parquet(frozen/"calendar.parquet",index=False)
    write_json(frozen/"audit.json",inputs.audit)
    results = {}
    for scenario in scenario_matrix():
        if args.only!="all" and scenario["id"] not in args.only.split(","):
            continue
        print("running",scenario["id"],flush=True)
        results[scenario["id"]] = simulate(market, scenario, args.output/scenario["id"])
        print(scenario["id"],results[scenario["id"]]["annualized_return"],flush=True)
    if args.only=="all":
        from benchmarks import BenchmarkInput, load_benchmark_details
        if args.inputs:
            details = {symbol:BenchmarkInput(symbol,
                pd.read_parquet(args.inputs/("etf_"+symbol+"_bars.parquet")),
                pd.read_parquet(args.inputs/("etf_"+symbol+"_actions.parquet")),
                json.loads((args.inputs/("etf_"+symbol+"_metadata.json")).read_text()))
                for symbol in ["SH512800","SH512890"]}
        else:
            details = load_benchmark_details(protocol["start"],protocol["end"])
        for symbol,item in details.items():
            name = "etf_"+symbol
            print("running",name,flush=True)
            results[name] = simulate_benchmark(item, market.calendar,args.output/name)
            item.bars.to_parquet(frozen/(name+"_bars.parquet"),index=False)
            item.actions.to_parquet(frozen/(name+"_actions.parquet"),index=False)
            write_json(frozen/(name+"_metadata.json"),item.metadata)
        paired_inference(args.output,results)
    write_json(args.output/"metrics.json",results)
    source = args.output/"source"
    source.mkdir()
    for path in [HERE/"run_study.py",HERE/"account.py",HERE/"data_inputs.py",HERE/"benchmarks.py",
                 ROOT/"src/quant_research/backtest.py",ROOT/"src/quant_research/data/research_panel.py"]:
        shutil.copy2(path, source/path.name)
    write_json(args.output/"source-sha256.json",{p.name:sha(p) for p in source.iterdir()})
    write_json(args.output/"input-sha256.json",{p.name:sha(p) for p in frozen.iterdir()})
    print("completed",args.output,flush=True)


if __name__=="__main__":
    main()
