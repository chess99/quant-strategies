"""冻结协议的A股趋势突破与VCP量价代理研究；完全离线，不调参。"""

from __future__ import annotations

import argparse
import json
import socket
import sys
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd


STUDY = Path(__file__).resolve().parent
ROOT = next(p for p in STUDY.parents if (p / "src/quant_research/backtest.py").is_file())
sys.path.insert(0, str(ROOT / "src"))
from quant_research.backtest import BacktestConfig, CostModel, DailyBacktester, performance_metrics
from quant_research.data.store import ResearchDataStore


def symbol_signals(prices):
    """只使用行当日及以前数据，返回未加横截面相对强度的量价信号。"""
    p = prices.sort_values("trade_date").reset_index(drop=True)
    factor = p.adj_close / p.close.where(p.close > 0)
    close = p.adj_close
    high, low = p.high * factor, p.low * factor
    volume = p.volume / factor
    ma50 = close.rolling(50, min_periods=50).mean()
    ma200 = close.rolling(200, min_periods=200).mean()
    pivot = high.shift(1).rolling(20, min_periods=20).max()
    window_high = high.rolling(10, min_periods=10).max()
    window_low = low.rolling(10, min_periods=10).min()
    ranges = [window_high.shift(k) / window_low.shift(k) - 1 for k in (21, 11, 1)]
    volume_recent = volume.shift(1).rolling(10, min_periods=10).mean()
    volume_earlier = volume.shift(11).rolling(20, min_periods=20).mean()
    eligible = (
        ~p.paused.fillna(True).astype(bool)
        & ~p.is_st.fillna(True).astype(bool)
        & p.state_known.fillna(False).astype(bool)
        & p.close.gt(0) & p.money.gt(0)
    )
    momentum = close / close.shift(252) - 1
    relative_universe = eligible & momentum.notna() & np.isfinite(momentum)
    trend_liquid = (
        eligible & close.gt(ma50) & ma50.gt(ma200) & ma200.gt(ma200.shift(20))
        & close.ge(high.rolling(252, min_periods=252).max() * .85)
        & p.money.rolling(20, min_periods=20).mean().ge(20_000_000)
    )
    common = trend_liquid & close.gt(pivot) & close.le(pivot * 1.05) & relative_universe
    contraction = (
        ranges[0].gt(ranges[1]) & ranges[1].gt(ranges[2]) & ranges[2].lt(.10)
        & volume_recent.lt(volume_earlier)
    )
    return pd.DataFrame({
        "ma50": ma50, "momentum": momentum, "relative_universe": relative_universe,
        "trend_liquid": trend_liquid,
        "extension": close / pivot, "breakout": common, "vcp": common & contraction,
        "range1": ranges[0], "range2": ranges[1], "range3": ranges[2],
    })


class ResearchCosts(CostModel):
    def fees(self, asset_type, side, gross, trade_date):
        commission, tax = super().fees(asset_type, side, gross, trade_date)
        transfer = .00001 if pd.Timestamp(trade_date) >= pd.Timestamp("2022-04-29") else .00002
        return commission, tax + (gross * transfer if asset_type == "stock" else 0)


def costs_for(multiplier):
    return ResearchCosts(buy_commission=.0003 * multiplier,
                         sell_commission=.0003 * multiplier,
                         minimum_commission=5 * multiplier)


def entry_shares(previous_nav, exposure, cash, open_price, cost_multiplier):
    if not np.isfinite(open_price) or open_price <= 0:
        return 0
    allowed = min(previous_nav * min(.005 / .05, .10),
                  max(0, previous_nav * .95 - exposure), cash)
    # 预留最低佣金、比例佣金和过户费；成交仍由共享引擎作最终现金校验。
    usable = max(0, allowed - 5 * cost_multiplier)
    unit = open_price * (1 + .001 * cost_multiplier) * (1 + .0003 * cost_multiplier + .00002)
    return int(usable / unit) // 100 * 100


def input_values(group, name):
    if name in ("paused", "is_st", "state_known"):
        return group[name].fillna(name != "state_known").to_numpy(dtype=bool)
    return pd.to_numeric(group[name], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def normalize_identities(frame, master):
    """旧码与当前代码是同一经济证券；有效旧码优先，重叠行情须一致。"""
    migrated = master[master.lifecycle_status.eq("code_migrated")]
    mappings = {str(r.symbol): str(r.canonical_symbol) for r in migrated.itertuples(index=False)}
    frame = frame.copy()
    frame["symbol"] = frame.symbol.astype(str)
    audit = []
    for row in migrated.itertuples(index=False):
        old, canonical = str(row.symbol), str(row.canonical_symbol)
        mask = frame.symbol.isin([old, canonical])
        part = frame.loc[mask].copy()
        if part.empty or not part.symbol.eq(old).any():
            continue
        old_frame = part[part.symbol.eq(old)].set_index("trade_date")
        new_frame = part[part.symbol.eq(canonical)].set_index("trade_date")
        common = old_frame[["close"]].join(new_frame[["close"]], lsuffix="_old", rsuffix="_new", how="inner")
        valid = common.close_old.gt(0) & common.close_new.gt(0)
        conflicts = int((common.loc[valid, "close_old"] - common.loc[valid, "close_new"]).abs().gt(.011).sum())
        if conflicts:
            raise ValueError(f"canonical raw price conflict: {old}->{canonical}: {conflicts}")
        # 统一复权尺度，旧码有效期内优先旧码原始OHLC与交易状态。
        for name in ("adj_open", "adj_close"):
            canonical_values = part.trade_date.map(new_frame[name])
            part[name] = canonical_values.where(canonical_values.gt(0), part[name])
        part["_valid"] = part.close.gt(0)
        part["_priority"] = np.where(part.symbol.eq(old) & part.trade_date.le(row.end_date), 2,
                                      np.where(part.symbol.eq(canonical), 1, -1))
        part = part[part._priority.ge(0)]
        part = part.sort_values(["trade_date", "_valid", "_priority"], ascending=[True, False, False])
        part = part.drop_duplicates("trade_date", keep="first").drop(columns=["_valid", "_priority"])
        part["symbol"] = canonical
        audit.append({"old_symbol": old, "canonical_symbol": canonical,
                      "old_valid_until": str(pd.Timestamp(row.end_date).date()),
                      "overlap_rows": len(common), "valid_overlap_rows": int(valid.sum()),
                      "raw_price_conflicts": conflicts, "removed_duplicate_rows": int(mask.sum()-len(part))})
        frame = pd.concat([frame.loc[~mask], part], ignore_index=True)
    return frame, audit, mappings


class Market:
    def __init__(self, store):
        self.store = store
        panel_manifest = store.read_manifest("price_liquidity_panel")
        columns = ["symbol", "trade_date", "open", "high", "low", "close", "adj_open",
                   "adj_close", "volume", "money", "paused", "is_st", "state_known",
                   "high_limit", "low_limit"]
        frame = pd.concat([pd.read_parquet(store.root / a["path"], columns=columns)
                           for a in panel_manifest["data_files"]], ignore_index=True)
        self.master = store.read_parquet("security_master")
        self.source_rows = len(frame)
        frame, self.identity_audit, self.identity_mappings = normalize_identities(frame, self.master)
        frame = frame.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
        self.calendar = pd.DatetimeIndex(frame.trade_date.unique()).sort_values()
        self.symbols = sorted(frame.symbol.astype(str).unique())
        self.symbol_index = {s: j for j, s in enumerate(self.symbols)}
        self.day_index = {d: i for i, d in enumerate(self.calendar)}
        shape = len(self.calendar), len(self.symbols)
        self.arrays = {name: np.full(shape, np.nan) for name in (
            "open", "close", "adj_open", "adj_close", "volume", "high_limit", "low_limit",
            "ma50", "extension", "momentum")}
        for name in ("paused", "is_st"):
            self.arrays[name] = np.ones(shape, dtype=bool)
        for name in ("state_known", "relative_universe", "trend_liquid", "breakout", "vcp"):
            self.arrays[name] = np.zeros(shape, dtype=bool)
        raw_fields = [name for name in self.arrays if name in frame.columns]
        for number, (symbol, group) in enumerate(frame.groupby("symbol", observed=True), 1):
            group = group.reset_index(drop=True)
            rows = self.calendar.get_indexer(group.trade_date)
            col = self.symbol_index[str(symbol)]
            for name in raw_fields:
                self.arrays[name][rows, col] = input_values(group, name)
            feature = symbol_signals(group)
            for name in ("ma50", "extension", "momentum", "relative_universe", "trend_liquid", "breakout", "vcp"):
                self.arrays[name][rows, col] = feature[name].to_numpy()
            if number % 500 == 0:
                print(f"features {number}/{len(self.symbols)}", flush=True)
        self.input_rows = len(frame)
        del frame
        for i in range(len(self.calendar)):
            values = pd.Series(self.arrays["momentum"][i]).where(self.arrays["relative_universe"][i])
            rank = values.rank(pct=True, method="average").ge(.89).to_numpy()
            self.arrays["breakout"][i] &= rank
            self.arrays["vcp"][i] &= rank
            self.arrays["trend_liquid"][i] &= rank
        self.actions = self._corporate_actions()
        benchmark = store.read_parquet("benchmark_total_return")
        self.benchmark = benchmark.set_index("trade_date").close.reindex(self.calendar)

    def _corporate_actions(self):
        actions = self.store.read_parquet("corporate_actions").copy()
        actions["symbol"] = actions.symbol.replace(self.identity_mappings)
        actions = actions[actions.symbol.isin(self.symbols)].copy()
        actions.loc[actions.action_type.eq("cash_dividend"), "cash_per_share"] *= .8
        additions = []
        for row in self.master.itertuples(index=False):
            if (row.symbol not in self.symbol_index or pd.isna(row.delisting_date)
                    or row.lifecycle_status == "code_migrated"):
                continue
            idx = self.calendar.searchsorted(pd.Timestamp(row.delisting_date), side="left")
            if idx < len(self.calendar):
                additions.append({"symbol": row.symbol, "action_date": self.calendar[idx],
                                  "action_type": "delisting", "cash_per_share": 0.0})
        if additions:
            actions = pd.concat([actions, pd.DataFrame(additions)], ignore_index=True)
        priority = {"cash_dividend": 0, "bonus": 1, "split": 1, "delisting": 2}
        actions["_priority"] = actions.action_type.map(priority).fillna(1)
        return actions.sort_values(["action_date", "_priority", "symbol"]).drop(columns="_priority")

    def point(self, day, symbol):
        i, j = self.day_index.get(pd.Timestamp(day)), self.symbol_index.get(symbol)
        return None if i is None or j is None else (i, j)

    def candidates(self, observation_index, require_contraction):
        flag = "vcp" if require_contraction else "breakout"
        js = np.flatnonzero(self.arrays[flag][observation_index])
        order = np.lexsort((js, self.arrays["extension"][observation_index, js]))
        return js[order]


class ReplayBook(DailyBacktester):
    def __init__(self, market, cost_multiplier):
        empty = pd.DataFrame({"trade_date": pd.Series(dtype="datetime64[ns]"),
                              "symbol": pd.Series(dtype=str)})
        super().__init__(empty, empty, config=BacktestConfig(initial_cash=1_000_000,
            maximum_volume_ratio=.01, slippage_rate=.001 * cost_multiplier,
            minimum_state_quality="B"), costs=costs_for(cost_multiplier),
            corporate_actions=market.actions)
        self.market = market

    def _bar(self, trade_date, symbol):
        point = self.market.point(trade_date, symbol)
        if point is None:
            return None
        return {name: self.market.arrays[name][point] for name in ("open", "close", "volume")}

    def _state(self, trade_date, symbol):
        point = self.market.point(trade_date, symbol)
        if point is None:
            return None
        a = self.market.arrays
        price, high, low = (a[name][point] for name in ("open", "high_limit", "low_limit"))
        quality = "B" if a["state_known"][point] else "C"
        return {"paused": bool(a["paused"][point]), "is_st": bool(a["is_st"][point]),
                "buy_blocked": bool(price >= high - .001) if np.isfinite(high) else pd.NA,
                "sell_blocked": bool(price <= low + .001) if np.isfinite(low) else pd.NA,
                "status_quality": quality, "st_quality": quality, "limit_quality": quality}


def event_diagnostics(market, output):
    records = []
    a = market.arrays
    bench = market.benchmark.to_numpy()
    for kind in ("breakout", "vcp"):
        indices = np.argwhere(a[kind])
        for i, j in indices:
            if market.calendar[i] < pd.Timestamp("2015-01-01") or i + 1 >= len(market.calendar):
                continue
            entry = a["adj_open"][i + 1, j]
            row = {"kind": kind, "signal_date": market.calendar[i], "symbol": market.symbols[j],
                   "next_open_valid": bool(np.isfinite(entry) and entry > 0)}
            for horizon in (20, 60):
                end = i + horizon
                ret = np.nan
                br = np.nan
                if end < len(market.calendar) and np.isfinite(entry) and entry > 0:
                    ret = a["adj_close"][end, j] / entry - 1
                    br = bench[end] / bench[i] - 1
                row[f"endpoint_status_{horizon}"] = (
                    "beyond_sample_end" if end >= len(market.calendar) else
                    "missing_entry_open" if not np.isfinite(entry) or entry <= 0 else
                    "missing_terminal_price" if not np.isfinite(ret) else "valid")
                row[f"return_{horizon}"] = ret
                row[f"benchmark_close_return_{horizon}"] = br
                row[f"excess_{horizon}"] = ret - br
            records.append(row)
    events = pd.DataFrame(records)
    events.to_csv(output / "signal_events.csv.gz", index=False, compression="gzip")
    summaries = []
    for (kind, year), group in events.groupby(["kind", events.signal_date.dt.year]):
        row = {"kind": kind, "year": int(year), "signals": len(group)}
        for h in (20, 60):
            sample = group[f"return_{h}"].dropna()
            row.update({f"observations_{h}": len(sample), f"mean_return_{h}": sample.mean(),
                        f"median_return_{h}": sample.median(), f"positive_ratio_{h}": sample.gt(0).mean(),
                        f"mean_excess_{h}": group[f"excess_{h}"].mean()})
            for status, count in group[f"endpoint_status_{h}"].value_counts().items():
                row[f"endpoint_{h}_{status}"] = int(count)
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(output / "event_diagnostics_by_year.csv", index=False)
    return {kind: {"signals": int(len(g)), "mean_20d_return": float(g.return_20.mean()),
                   "mean_60d_return": float(g.return_60.mean()),
                   "mean_20d_excess": float(g.excess_20.mean()),
                   "mean_60d_excess": float(g.excess_60.mean())}
            for kind, g in events.groupby("kind")}


def coverage_diagnostics(market, output):
    a = market.arrays
    rows = []
    for i, day in enumerate(market.calendar):
        if day < pd.Timestamp("2015-01-01"):
            continue
        historical = np.isfinite(a["close"][i]) & (a["close"][i] > 0)
        known = historical & a["state_known"][i]
        tradable_pool = known & ~a["paused"][i] & ~a["is_st"][i]
        rows.append({"trade_date": day, "historical_pool": int(historical.sum()),
                     "known_state_pool": int(known.sum()), "non_st_non_paused_pool": int(tradable_pool.sum()),
                     "trend_liquid_relative_strength_pool": int(a["trend_liquid"][i].sum()),
                     "breakout_candidates": int(a["breakout"][i].sum()),
                     "vcp_candidates": int(a["vcp"][i].sum())})
    daily = pd.DataFrame(rows)
    daily.to_csv(output / "universe_coverage_daily.csv.gz", index=False, compression="gzip")
    annual = daily.drop(columns="trade_date").groupby(daily.trade_date.dt.year).agg(["mean", "min", "max", "sum"])
    annual.columns = ["_".join(c) for c in annual.columns]
    annual["known_state_pool_ratio"] = annual.known_state_pool_sum / annual.historical_pool_sum
    annual["vcp_to_breakout_ratio"] = annual.vcp_candidates_sum / annual.breakout_candidates_sum
    annual.to_csv(output / "universe_coverage_by_year.csv", index_label="year")


def simulate(market, scenario):
    multiplier = scenario["cost_multiplier"]
    book = ReplayBook(market, multiplier)
    entries, episodes, closed, decisions = {}, {}, [], []
    ledger_cursor = 1
    a = market.arrays
    for i, day in enumerate(market.calendar):
        if day < pd.Timestamp("2015-01-01"):
            continue
        previous_nav = book.equity_records[-1]["total_value"] if book.equity_records else 1_000_000
        book._start_session(day)
        exited = set()
        for symbol in sorted(list(book.positions)):
            j = market.symbol_index[symbol]
            entry = entries[symbol]
            previous_close, previous_ma = a["adj_close"][i - 1, j], a["ma50"][i - 1, j]
            reasons = []
            if np.isfinite(previous_close) and previous_close < entry["adjusted_price"] * .95:
                reasons.append("fixed_stop")
            if np.isfinite(previous_close) and np.isfinite(previous_ma) and previous_close < previous_ma:
                reasons.append("below_ma50")
            if i - entry["index"] >= 60:
                reasons.append("max_holding")
            if reasons:
                exited.add(symbol)
                decisions.append({"trade_date": day, "observation_date": market.calendar[i-1],
                                  "symbol": symbol, "action": "sell", "reason": "+".join(reasons)})
                book.order_target(day, symbol, 0, "open")
        # 公司行动强制退出当日不重入。
        exited.update(symbol for symbol in episodes if symbol not in book.positions)
        for j in market.candidates(i - 1, scenario["require_contraction"]):
            symbol = market.symbols[j]
            if symbol in book.positions or symbol in exited:
                continue
            if len(book.positions) >= 10:
                break
            exposure = sum(p.shares * book._price_for_equity(day, s, "open")
                           for s, p in book.positions.items())
            shares = entry_shares(previous_nav, exposure, book.cash, a["open"][i, j], multiplier)
            if shares <= 0:
                continue
            decisions.append({"trade_date": day, "observation_date": market.calendar[i-1],
                              "symbol": symbol, "action": "buy", "reason": scenario["id"]})
            filled = book.order_target(day, symbol, shares, "open")
            if filled > 0:
                entries[symbol] = {"index": i, "adjusted_price": a["adj_open"][i, j] * (1 + .001 * multiplier)}
                episodes[symbol] = {"symbol": symbol, "entry_date": day, "net_cash": 0.0,
                                    "entry_cost": 0.0}
        for cash in book.cash_records[ledger_cursor:]:
            symbol = cash["symbol"]
            if symbol in episodes:
                episodes[symbol]["net_cash"] += cash["amount"]
                if cash["event"] == "buy":
                    episodes[symbol]["entry_cost"] -= cash["amount"]
        ledger_cursor = len(book.cash_records)
        for symbol in list(episodes):
            if symbol not in book.positions:
                episode = episodes.pop(symbol)
                episode.update(exit_date=day, net_return=episode["net_cash"] / episode["entry_cost"])
                closed.append(episode)
                entries.pop(symbol, None)
        book.mark_close(day)
    return book, pd.DataFrame(closed), pd.DataFrame(decisions)


def metrics_with_benchmark(market, equity, trades):
    metrics = performance_metrics(equity, trades)
    dates = pd.DatetimeIndex(equity.trade_date)
    metrics["annualized_two_way_turnover"] = metrics["turnover"] / (len(equity) / 252)
    start = market.calendar.get_loc(dates[0])
    previous = max(0, start - 1)
    baseline = market.benchmark.iloc[previous]
    benchmark_equity = pd.DataFrame({"trade_date": dates,
        "total_value": market.benchmark.reindex(dates).to_numpy() / baseline})
    benchmark_equity["daily_return"] = benchmark_equity.total_value.pct_change(fill_method=None)
    benchmark_equity.loc[0, "daily_return"] = benchmark_equity.loc[0, "total_value"] - 1
    metrics["benchmark"] = performance_metrics(benchmark_equity)
    return metrics


def summarize(market, book, closed):
    equity, trades = book.equity, book.trades
    metrics = metrics_with_benchmark(market, equity, trades)
    metrics["closed_trades"] = len(closed)
    if not closed.empty:
        wins, losses = closed.net_return[closed.net_return > 0], closed.net_return[closed.net_return < 0]
        metrics.update(win_rate=float(closed.net_return.gt(0).mean()),
                       average_win=float(wins.mean()), average_loss=float(losses.mean()),
                       profit_loss_ratio=float(wins.mean() / -losses.mean()))
    metrics["open_positions_at_end"] = len(book.positions)
    metrics["filled_orders"] = len(trades)
    metrics["rejections"] = (book.rejections.reason.value_counts().to_dict()
                             if not book.rejections.empty else {})
    metrics["fees_total"] = float(book.fees_ledger.total_fees.sum()) if not book.fees_ledger.empty else 0
    metrics["segments"] = {}
    for label, start, end in (("2015-2018", "2015-01-01", "2018-12-31"),
                              ("2019-2022", "2019-01-01", "2022-12-31"),
                              ("2023-2026", "2023-01-01", "2026-10-23")):
        eq = equity[equity.trade_date.between(start, end)].reset_index(drop=True)
        tx = trades[trades.trade_date.between(start, end)] if not trades.empty else trades
        metrics["segments"][label] = metrics_with_benchmark(market, eq, tx)
    return metrics


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def write_json(path, value):
    path.write_text(json.dumps(clean_json(value), ensure_ascii=False, indent=2) + "\n")


def public_metadata(value):
    """结果只包含公开来源和仓库相对路径，不复制机器专属目录。"""
    if isinstance(value, dict):
        result = {key: public_metadata(item) for key, item in value.items()}
        return {key: item for key, item in result.items() if item is not None}
    if isinstance(value, (list, tuple)):
        return [item for item in (public_metadata(item) for item in value) if item is not None]
    if isinstance(value, (str, Path)):
        value = str(value)
        if PureWindowsPath(value).is_absolute() and not Path(value).is_absolute():
            return None
        if Path(value).is_absolute() or PureWindowsPath(value).is_absolute():
            try:
                return Path(value).resolve().relative_to(ROOT).as_posix()
            except ValueError:
                return None
    return value


def input_summary(dataset, manifest):
    """保留数据范围，避免嵌入下载缓存、原文件位置和机器审计清单。"""
    fields = ("provider", "date_range", "row_count", "quality_grade")
    return public_metadata(dict(dataset=dataset, **{
        key: manifest[key] for key in fields if key in manifest}))


def study_manifest(protocol, market, metrics, study, code, sources):
    configuration_keys = ("universe", "signal", "portfolio", "capital", "paper_rules",
                          "clenow_rules", "execution", "share_exchange_events", "scenarios")
    metric_keys = ("total_return", "annualized_return", "maximum_drawdown", "sharpe",
                   "annualized_two_way_turnover", "longest_underwater_trading_days",
                   "average_cash_ratio", "closed_trades", "win_rate", "average_win",
                   "average_loss", "filled_orders", "open_positions_at_end", "fees_total")
    inputs = [input_summary(name, market.store.read_manifest(name)) for name in (
        "price_liquidity_panel", "corporate_actions", "security_master", "benchmark_total_return")]
    return public_metadata({
        "schema_version": 1, "platform": "local-cn-daily", "study": study,
        "start": "2015-01-05", "end": str(market.calendar[-1].date()),
        "benchmark": protocol.get("analysis", {}).get("benchmark", "H00905 CSI500 total return"),
        "costs": protocol.get("execution", {}),
        "configuration": {key: protocol[key] for key in configuration_keys if key in protocol},
        "code": code, "inputs": inputs, "sources": sources,
        "input_rows": market.input_rows, "historical_symbols": len(market.symbols),
        "metrics_file": "metrics.json", "metrics": {
            name: {key: values[key] for key in metric_keys if key in values}
            for name, values in metrics.items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((STUDY / "protocol.json").read_text())
    def reject_network(instance, address):
        raise RuntimeError("offline study forbids IP network access")
    socket.socket.connect = reject_network
    store = ResearchDataStore()
    market = Market(store)
    raw = output / "raw"
    raw.mkdir(exist_ok=True)
    coverage_diagnostics(market, raw)
    write_json(raw / "identity_normalization.json", market.identity_audit)
    event_summary = event_diagnostics(market, raw)
    print("event diagnostics completed", flush=True)
    metrics = {}
    for scenario in protocol["scenarios"]:
        book, closed, decisions = simulate(market, scenario)
        target = raw / scenario["id"]
        target.mkdir(exist_ok=True)
        for name, frame in {"equity": book.equity, "trades": book.trades, "orders": book.orders,
                            "positions": book.holdings, "cash": book.cash_ledger,
                            "fees": book.fees_ledger, "corporate_actions": book.corporate_actions,
                            "closed_trades": closed, "decisions": decisions}.items():
            frame.to_csv(target / (name + ".csv.gz"), index=False, compression="gzip")
        applied_terminal = book.corporate_actions
        if not applied_terminal.empty:
            applied_terminal = applied_terminal[applied_terminal.action_type.eq("delisting")
                                                & applied_terminal.shares_before.gt(0)]
        applied_terminal.to_csv(target / "delisting_settlements.csv", index=False)
        rejected = book.rejections
        if not rejected.empty:
            rejected.groupby([rejected.trade_date.dt.year, "side", "reason"]).size().rename("orders").to_csv(
                target / "rejections_by_year.csv")
        else:
            (target / "rejections_by_year.csv").unlink(missing_ok=True)
        metrics[scenario["id"]] = summarize(market, book, closed)
        print(scenario["id"] + " " + json.dumps(clean_json(metrics[scenario["id"]]), ensure_ascii=False), flush=True)
        write_json(output / "metrics.json", metrics)
    manifest = study_manifest(protocol, market, metrics, "jlaw-vcp-a-share",
        [Path(__file__).relative_to(ROOT).as_posix(), "src/quant_research/backtest.py"],
        {"video": protocol["source_video"]})
    manifest["event_diagnostics"] = event_summary
    write_json(output / "manifest.json", manifest)
    print("completed " + str(output), flush=True)


if __name__ == "__main__":
    main()
