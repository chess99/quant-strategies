"""从既有VCP账户账本生成交易例子与诊断，不改变交易规则或原有指标。"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quant_research.data.store import ResearchDataStore
from quant_research.result_export import (
    input_summary,
    local_code_source,
    prepare_result_directory,
    public_metadata,
)


def closed_statistics(closed, open_positions_at_end=0):
    returns = pd.to_numeric(closed.net_return, errors="raise")
    if not np.isfinite(returns).all():
        raise ValueError("closed net returns must be finite")
    wins, losses = returns[returns > 0], returns[returns < 0]
    return {
        "closed_trades": len(returns),
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "flat_trades": int(returns.eq(0).sum()),
        "win_rate": float(returns.gt(0).mean()) if len(returns) else None,
        "average_win": float(wins.mean()) if len(wins) else None,
        "average_loss": float(losses.mean()) if len(losses) else None,
        "open_positions_at_end": int(open_positions_at_end),
    }


def close_excursions(prices, entry_date, exit_date, adjusted_entry_price):
    """开盘入场，退出前一交易日为最后可计入的持仓收盘；不使用退出当日收盘。"""
    empty = {"maximum_close_gain": None, "minimum_close_gain": None,
             "maximum_close_gain_date": None, "observed_closes": 0}
    if not math.isfinite(adjusted_entry_price) or adjusted_entry_price <= 0:
        return empty
    dates = pd.to_datetime(prices.trade_date)
    close = pd.to_numeric(prices.adj_close, errors="coerce")
    mask = (dates.ge(pd.Timestamp(entry_date)) & dates.lt(pd.Timestamp(exit_date))
            & close.gt(0) & np.isfinite(close))
    values = pd.Series(close.loc[mask].to_numpy(), index=dates.loc[mask])
    if values.empty:
        return empty
    gains = values / adjusted_entry_price - 1
    return {
        "maximum_close_gain": float(gains.max()),
        "minimum_close_gain": float(gains.min()),
        "maximum_close_gain_date": str(gains.idxmax().date()),
        "observed_closes": len(gains),
    }


def account_impact(entry_cost, net_cash, previous_nav):
    if entry_cost <= 0 or previous_nav <= 0:
        raise ValueError("entry cost and previous account NAV must be positive")
    return {
        "net_trade_return": net_cash / entry_cost,
        "entry_weight": entry_cost / previous_nav,
        "pnl_over_entry_account_nav": net_cash / previous_nav,
    }


def episode_key(row):
    return (str(row.symbol), str(pd.Timestamp(row.entry_date).date()),
            str(pd.Timestamp(row.exit_date).date()))


def example_groups(closed):
    """时间顺序样本与事后极端诊断分开标记；不会据结果改变持仓或卖点。"""
    groups = {}
    rules = [
        ("first-five-by-entry", closed.sort_values(["entry_date", "symbol", "exit_date"]).head(5)),
        ("best-net-return-three-ex-post", closed.sort_values(
            ["net_return", "entry_date", "symbol"], ascending=[False, True, True]).head(3)),
        ("worst-net-return-three-ex-post", closed.sort_values(
            ["net_return", "entry_date", "symbol"], ascending=[True, True, True]).head(3)),
        ("floating-gain-then-net-loss-case", closed[
            closed.symbol.eq("SH600019") & closed.entry_date.eq(pd.Timestamp("2021-08-27"))]),
        ("down-limit-execution-case", closed[
            closed.symbol.eq("SZ002647") & closed.entry_date.eq(pd.Timestamp("2020-10-13"))]),
    ]
    for label, rows in rules:
        for row in rows.itertuples():
            groups.setdefault(episode_key(row), []).append(label)
    return groups


def load_prices(store, symbols, start, end):
    manifest = store.read_manifest("price_liquidity_panel")
    frames = []
    for item in manifest["data_files"]:
        year = item.get("partition_values", {}).get("year")
        if year is not None and not pd.Timestamp(start).year <= int(year) <= pd.Timestamp(end).year:
            continue
        frames.append(pd.read_parquet(
            store.root / item["path"],
            columns=["symbol", "trade_date", "open", "adj_open", "adj_close"],
            filters=[("symbol", "in", list(symbols))],
        ))
    frame = pd.concat(frames, ignore_index=True)
    frame["trade_date"] = pd.to_datetime(frame.trade_date)
    if frame.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("price panel contains duplicate security dates")
    return frame.sort_values(["symbol", "trade_date"]), input_summary(
        "price_liquidity_panel", manifest)


def analyze(result_dir, store):
    raw = Path(result_dir) / "raw" / "vcp"
    closed = pd.read_csv(raw / "closed_trades.csv.gz", parse_dates=["entry_date", "exit_date"])
    trades = pd.read_csv(raw / "trades.csv.gz", parse_dates=["trade_date"])
    cash = pd.read_csv(raw / "cash.csv.gz", parse_dates=["trade_date"])
    orders = pd.read_csv(raw / "orders.csv.gz", parse_dates=["trade_date"])
    decisions = pd.read_csv(raw / "decisions.csv.gz", parse_dates=["trade_date"])
    equity = pd.read_csv(raw / "equity.csv.gz", parse_dates=["trade_date"])
    holdings = pd.read_csv(raw / "positions.csv.gz", parse_dates=["trade_date"])
    master = store.read_parquet("security_master").set_index("symbol")
    prices, panel_summary = load_prices(store, sorted(closed.symbol.unique()),
                                        closed.entry_date.min(), closed.exit_date.max())
    price_groups = {str(symbol): group for symbol, group in prices.groupby("symbol", observed=True)}
    selections = example_groups(closed)
    examples, all_excursions = [], []
    for row in closed.itertuples():
        fills = trades[trades.symbol.eq(row.symbol) & trades.trade_date.between(row.entry_date, row.exit_date)]
        buys, sells = fills[fills.side.eq("buy")], fills[fills.side.eq("sell")]
        if buys.empty or sells.empty or not buys.trade_date.eq(row.entry_date).all():
            raise ValueError("expected the existing no-pyramiding complete trade episodes")
        episode_cash = cash[cash.symbol.eq(row.symbol) & cash.trade_date.between(row.entry_date, row.exit_date)]
        if not np.isclose(episode_cash.amount.sum(), row.net_cash, atol=1e-6, rtol=0):
            raise ValueError("closed episode does not reconcile with its net cash flows")
        entry_price = float(np.average(buys.price, weights=buys.filled_shares))
        data = price_groups[row.symbol]
        entry_data = data[data.trade_date.eq(row.entry_date)]
        adjusted_entry = float("nan")
        if len(entry_data) == 1 and entry_data.iloc[0].open > 0:
            adjusted_entry = entry_price * entry_data.iloc[0].adj_open / entry_data.iloc[0].open
        excursion = close_excursions(data, row.entry_date, row.exit_date, adjusted_entry)
        all_excursions.append({"net_return": row.net_return, **excursion})
        key = episode_key(row)
        if key not in selections:
            continue
        previous = equity[equity.trade_date.lt(row.entry_date)]
        if previous.empty:
            previous_nav = float(cash.loc[cash.event.eq("initial_cash"), "amount"].iloc[0])
        else:
            previous_nav = float(previous.total_value.iloc[-1])
        rejected = orders[orders.symbol.eq(row.symbol) & orders.side.eq("sell")
                          & orders.trade_date.between(row.entry_date, row.exit_date)
                          & orders.filled_shares.eq(0)]
        exits = decisions[decisions.symbol.eq(row.symbol) & decisions.action.eq("sell")
                          & decisions.trade_date.between(row.entry_date, row.exit_date)]
        examples.append({
            "symbol": row.symbol, "display_name_current": master.loc[row.symbol, "display_name"],
            "selection_groups": ";".join(selections[key]), "entry_date": key[1], "exit_date": key[2],
            "entry_price": entry_price,
            "exit_price_weighted": float(np.average(sells.price, weights=sells.filled_shares)),
            "entry_shares": int(buys.filled_shares.sum()), "exit_shares": int(sells.filled_shares.sum()),
            "buy_fills": len(buys), "sell_fills": len(sells),
            "entry_cost": row.entry_cost, "net_cash_pnl": row.net_cash,
            "previous_account_nav": previous_nav,
            **account_impact(row.entry_cost, row.net_cash, previous_nav), **excursion,
            "first_exit_signal_date": str(exits.trade_date.iloc[0].date()) if len(exits) else None,
            "first_exit_reason": exits.reason.iloc[0] if len(exits) else None,
            "failed_sell_orders": len(rejected),
            "failed_open_down_limit_orders": int(rejected.reason.eq("down_limit").sum()),
        })
    observations = pd.DataFrame(all_excursions)
    losses = observations[observations.net_return.lt(0)]
    final_holdings = holdings[holdings.trade_date.eq(equity.trade_date.iloc[-1])]
    diagnostics = {
        "schema_version": 1, "experiment": "vcp-proxy", "analysis": "closed-trade-diagnostics",
        "source": local_code_source([Path(__file__)], repo_root=ROOT),
        "inputs": [panel_summary, input_summary("security_master", store.read_manifest("security_master")),
                   input_summary("existing_vcp_account_ledgers", {
                       "provider": "local-vcp-proxy", "date_range": {
                           "start": str(equity.trade_date.min().date()),
                           "end": str(equity.trade_date.max().date())},
                       "row_count": len(closed), "symbol_count": int(closed.symbol.nunique())})],
        "statistics": closed_statistics(closed, final_holdings.symbol.nunique()),
        "unique_closed_symbols": int(closed.symbol.nunique()),
        "unique_traded_symbols": int(trades.symbol.nunique()),
        "closed_episodes_without_valid_close_window": int(observations.maximum_close_gain.isna().sum()),
        "losing_trades_with_positive_close_gain": int(losses.maximum_close_gain.gt(0).sum()),
        "losing_trades_with_close_gain_at_least_10pct": int(losses.maximum_close_gain.ge(.10).sum()),
        "example_count": len(examples),
        "definitions": {
            "win_rate": "已完全清仓且税费和分红计入后净盈利的交易数/所有闭合交易数；未平仓不进入分母。",
            "maximum_close_gain": "含滑点买价换算到连续复权单位，取入场日收盘至退出前一日收盘最高涨幅；不含费，不含退出当日收盘，不等于可实现止盈。",
            "pnl_over_entry_account_nav": "该笔净现金盈亏/入场前账户净值；不是同段整个账户收益。",
            "display_name_current": "当前证券主表显示名，仅用于代码识别，不声称为交易时历史名称。",
            "selection": "先取按入场日和代码排序的前5笔，再标记事后最好/最差各3笔及两项解释案例；不筛选或优化买卖点。",
            "scope": "对既有账户的事后解释，未改变规则、净值或原指标；不作为AI盲测输入。",
        },
    }
    return pd.DataFrame(examples).sort_values(["entry_date", "symbol"]), diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=STUDY / "results" / "vcp-proxy")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    examples, diagnostics = analyze(args.result_dir, ResearchDataStore())
    output = prepare_result_directory(args.output_dir, experiment="jlaw-vcp-trade-diagnostics", repo_root=ROOT)
    examples.to_csv(output / "trade_examples.csv", index=False)
    payload = public_metadata(diagnostics, repo_root=ROOT)
    (output / "trade_diagnostics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"examples": len(examples), **diagnostics["statistics"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
