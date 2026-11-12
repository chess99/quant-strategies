"""固定协议：52周高与6月动量论文适配，以及存档Clenow社区策略。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import gzip
import importlib.util
import json
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd


STUDY = Path(__file__).resolve().parent
ROOT = next(p for p in STUDY.parents if (p / "src/quant_research/backtest.py").is_file())
sys.path.insert(0, str(ROOT / "src"))


def import_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SUPPORT_PATH = STUDY.parent / "run_study.py"
support = import_path("jlaw_vcp_support", SUPPORT_PATH)
from quant_research.data.store import ResearchDataStore
from quant_research.backtest import Position


def paper_scores(close, observation):
    """描述Tables I-IV口径：12个日历月近高比、6个日历月累计收益，不跳月。"""
    observation = pd.Timestamp(observation)
    history = close.loc[:observation]
    recent = history.loc[history.index > observation - pd.DateOffset(years=1)]
    high = history.iloc[-1] / recent.max()
    anchor = (observation.to_period("M") - 6).end_time.normalize()
    prior = history.loc[:anchor]
    momentum = history.iloc[-1] / prior.iloc[-1] - 1 if len(prior) else history.iloc[-1] * np.nan
    return high, momentum


def select_top(scores, eligible, fraction):
    values = scores.where(eligible).replace([np.inf, -np.inf], np.nan).dropna()
    order = pd.DataFrame({"score": values, "symbol": values.index}).sort_values(
        ["score", "symbol"], ascending=[False, True])
    return order.symbol.iloc[:int(np.ceil(len(order) * fraction))].tolist()


def cohort_weights(cohorts):
    weights = {}
    for cohort in cohorts[-6:]:
        for symbol in cohort:
            weights[symbol] = weights.get(symbol, 0.0) + .95 / 6 / len(cohort)
    return weights


def clenow_features(close, high, low):
    close, high, low = (pd.Series(x).reset_index(drop=True) for x in (close, high, low))
    y = np.log(close.where(close > 0)).to_numpy()
    n = 90
    score = np.full(len(close), np.nan)
    if len(close) >= n:
        x = np.arange(n) - (n - 1) / 2
        xy = np.convolve(y, x[::-1], mode="valid")
        sy = np.convolve(y, np.ones(n), mode="valid")
        syy = np.convolve(y * y, np.ones(n), mode="valid") - sy * sy / n
        xx = np.dot(x, x)
        slope = xy / xx
        r2 = np.divide(xy * xy, xx * syy, out=np.zeros_like(xy), where=syy > 1e-12)
        score[n-1:] = np.expm1(250 * slope) * np.clip(r2, 0, 1)
    previous = close.shift(1)
    tr = pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1).max(axis=1)
    tr[previous.isna()] = np.nan
    atr = tr.rolling(20, min_periods=20).mean()
    # 原码仅取100根再shift(2)，故max覆盖窗口内最后98个两日gap。
    gap = (low / high.shift(2) - 1).rolling(98, min_periods=98).max()
    ma100 = close.rolling(100, min_periods=100).mean()
    good = close.ge(ma100) & gap.le(.15) & np.isfinite(score)
    return pd.DataFrame({"score": score, "atr": atr, "good": good})


def clenow_pool(scores, good, membership, count=60):
    values = scores.where(membership).replace([np.inf, -np.inf], np.nan).dropna()
    order = pd.DataFrame({"score": values, "symbol": values.index}).sort_values(
        ["score", "symbol"], ascending=[False, True]).symbol.iloc[:count]
    return [symbol for symbol in order if bool(good.get(symbol, False))]


def clenow_trading_features(prices, paused):
    p = prices.reset_index(drop=True)
    factor = p.adj_close / p.close.where(p.close > 0)
    valid = (~np.asarray(paused, dtype=bool) & p.close.gt(0).to_numpy()
             & p.high.gt(0).to_numpy() & p.low.gt(0).to_numpy()
             & p.adj_close.gt(0).to_numpy())
    features = clenow_features(p.adj_close[valid], (p.high * factor)[valid], (p.low * factor)[valid])
    features.index = np.flatnonzero(valid)
    features["good"] = features.good.astype(float)
    result = features.reindex(np.arange(len(p))).ffill()
    result["good"] = result.good.eq(1)
    return result


def clenow_target(nav, price, atr):
    return nav * .001 * price / atr if np.isfinite(atr) and atr > 0 and np.isfinite(price) and price > 0 else 0.0


def members_on(intervals, observation):
    mask = intervals.start_date.le(observation) & intervals.end_date.ge(observation)
    return set(intervals.loc[mask, "symbol"])


def weekly_execution_days(dates):
    dates = pd.DatetimeIndex(dates)
    groups = pd.Series(dates, index=dates).groupby(dates.to_period("W-SUN"))
    return {g.iloc[min(2, len(g)-1)] for _, g in groups}


class Book(support.ReplayBook):
    def __init__(self, market, multiplier, initial_cash):
        super().__init__(market, multiplier)
        self.config = replace(self.config, initial_cash=initial_cash)
        self.cash = float(initial_cash)
        self.cash_records[0]["amount"] = self.cash
        self.cash_records[0]["cash_after"] = self.cash

    def _apply_corporate_actions(self, trade_date):
        super()._apply_corporate_actions(trade_date)
        for event in getattr(self.market, "merger_events", []):
            if pd.Timestamp(event["tradable_date"]) != trade_date:
                continue
            old, new = event["old_symbol"], event["new_symbol"]
            previous = self.positions.pop(old, None)
            if previous is None:
                continue
            exact = previous.shares * event["ratio"]
            received = int(np.floor(exact + 1e-9))
            existing = self.positions.get(new)
            shares_before = 0 if existing is None else existing.shares
            previous_value = previous.market_value
            original_cost = previous.average_cost * previous.shares
            total_cost = original_cost + (0 if existing is None else existing.average_cost * existing.shares)
            carried_value = previous_value + (0 if existing is None else existing.market_value)
            available = received + (0 if existing is None else int(existing.available_shares))
            total_shares = shares_before + received
            if total_shares:
                self.positions[new] = Position(new, total_shares, total_cost / total_shares,
                                               carried_value / total_shares,
                                               available_shares=available)
            self.corporate_action_records.append({"trade_date": trade_date, "symbol": old,
                "action_type": "share_exchange", "new_symbol": new,
                "shares_before": previous.shares, "shares_after": 0,
                "received_shares": received, "new_shares_before": shares_before,
                "new_shares_after": total_shares, "ratio": event["ratio"],
                "discarded_fractional_shares": exact - received, "cash_change": 0.0,
                "status": "applied", "carried_market_value": previous_value,
                "source_url": event["source_urls"][0]})

    def _state(self, trade_date, symbol):
        state = super()._state(trade_date, symbol)
        date = pd.Timestamp(trade_date)
        for event in getattr(self.market, "merger_events", []):
            if (symbol == event["old_symbol"] and pd.Timestamp(event["rights_date"]) <= date
                    < pd.Timestamp(event["tradable_date"]) and state is not None):
                state = dict(state, paused=True)
            if (symbol == event["new_symbol"] and date == pd.Timestamp(event["tradable_date"])
                    and event.get("no_price_limit_on_first_day", False)):
                point = self.market.point(date, symbol)
                if point is not None and self._valid_price(self.market.arrays["open"][point]):
                    state = {"paused": False, "is_st": False, "buy_blocked": False,
                             "sell_blocked": False, "status_quality": "B", "st_quality": "B",
                             "limit_quality": "A"}
        return state


class RelatedMarket(support.Market):
    def __init__(self, store):
        super().__init__(store)
        self.merger_events = json.loads((STUDY / "protocol.json").read_text()).get("share_exchange_events", [])
        covered = {event["old_symbol"] for event in self.merger_events}
        self.actions = self.actions[~(self.actions.action_type.eq("delisting") & self.actions.symbol.isin(covered))].copy()
        for name in ("ma50", "extension", "momentum", "relative_universe", "trend_liquid", "breakout", "vcp"):
            del self.arrays[name]
        shape = self.arrays["close"].shape
        for name in ("score90", "atr20"):
            self.arrays[name] = np.full(shape, np.nan)
        self.arrays["good"] = np.zeros(shape, dtype=bool)
        manifests = store.read_manifest("price_liquidity_panel")
        columns = ["symbol", "trade_date", "close", "high", "low", "adj_close", "adj_open"]
        frame = pd.concat([pd.read_parquet(store.root / a["path"], columns=columns)
                           for a in manifests["data_files"]], ignore_index=True)
        frame, _, _ = support.normalize_identities(frame, self.master)
        for symbol, g in frame.groupby("symbol", observed=True):
            g = g.sort_values("trade_date")
            rows, j = self.calendar.get_indexer(g.trade_date), self.symbol_index[str(symbol)]
            features = clenow_trading_features(g, self.arrays["paused"][rows, j])
            self.arrays["score90"][rows, j] = features.score.to_numpy()
            self.arrays["atr20"][rows, j] = features.atr.to_numpy()
            self.arrays["good"][rows, j] = features.good.fillna(False).to_numpy(dtype=bool)
        del frame
        self.close_frame = pd.DataFrame(self.arrays["adj_close"], index=self.calendar, columns=self.symbols)
        self.valid_history_count = np.cumsum(np.isfinite(self.arrays["adj_close"]), axis=0)
        self.membership_path = ROOT / "data/qlib/cn_data/instruments/csi300.txt"
        self.membership = pd.read_csv(self.membership_path, sep="\t", names=["symbol", "start_date", "end_date"])
        for field in ("start_date", "end_date"):
            self.membership[field] = pd.to_datetime(self.membership[field])
        self.membership["symbol"] = self.membership.symbol.replace(self.identity_mappings)
        self.membership = self.membership.drop_duplicates()
        # 直接读一个已预载Qlib二进制指数序列，避免建立额外网络或远程数据依赖。
        qroot = ROOT / "data/qlib/cn_data"
        qdates = pd.DatetimeIndex(pd.to_datetime((qroot / "calendars/day.txt").read_text().splitlines()))
        self.index_path = qroot / "features/sh000300/close.day.bin"
        raw = np.fromfile(self.index_path, dtype="<f4")
        first = int(raw[0])
        self.index = pd.Series(raw[1:].astype(float), index=qdates[first:first+len(raw)-1]).reindex(self.calendar)
        self.index_good = self.index.gt(self.index.rolling(200, min_periods=200).mean())


def eligible(market, index):
    a = market.arrays
    return (a["state_known"][index] & ~a["paused"][index] & ~a["is_st"][index]
            & np.isfinite(a["adj_close"][index]) & (a["adj_close"][index] > 0)
            & (market.valid_history_count[index] >= 253))


def flush_positions(book, handle, writer):
    if not book.position_records:
        return writer
    if writer is None:
        writer = csv.DictWriter(handle, fieldnames=list(book.position_records[0]))
        writer.writeheader()
    writer.writerows(book.position_records)
    book.position_records.clear()
    return writer


def simulate(market, scenario, destination, initial_cash):
    book = Book(market, scenario["cost_multiplier"], initial_cash)
    dates = market.calendar[market.calendar >= pd.Timestamp("2015-01-05")]
    weekly = weekly_execution_days(dates)
    cohorts, selections, targets_log, diagnostics = [], [], [], []
    weekly_counter = 0
    writer = None
    a = market.arrays
    with gzip.open(destination / "positions.csv.gz", "wt", newline="") as positions_file:
        for day in dates:
            i = market.day_index[day]
            observation = market.calendar[i-1]
            book._start_session(day)
            is_month = day.to_period("M") != observation.to_period("M")
            if scenario["model"] in ("gh", "jt") and is_month:
                gh, jt = paper_scores(market.close_frame, observation)
                scores = gh if scenario["model"] == "gh" else jt
                formation = pd.Series(eligible(market, i-1), index=market.symbols) & np.isfinite(gh) & np.isfinite(jt)
                pool = select_top(scores, formation, .30)
                cohorts.append(pool)
                cohorts = cohorts[-6:]
                weights = cohort_weights(cohorts)
                for symbol in pool:
                    selections.append({"signal_date": observation, "execution_date": day, "symbol": symbol,
                                       "score": scores[symbol], "cohort_month": str(observation.to_period("M"))})
                for symbol, weight in weights.items():
                    targets_log.append({"trade_date": day, "observation_date": observation,
                                        "symbol": symbol, "target_weight": weight})
                diagnostics.append({"trade_date": day, "eligible": int(eligible(market, i-1).sum()),
                                    "common_score_pool": int(formation.sum()),
                                    "gh_score_missing": int(gh.isna().sum()), "jt_score_missing": int(jt.isna().sum()),
                                    "selected": len(pool), "active_cohorts": len(cohorts),
                                    "target_symbols": len(weights), "target_weight": sum(weights.values())})
                book.rebalance_to_weights(day, weights, "open")
            elif scenario["model"] == "clenow" and day in weekly:
                members = members_on(market.membership, observation)
                in_members = pd.Series([s in members for s in market.symbols], index=market.symbols)
                # 选股只需原源码90/100日所需历史；253日门槛仅属于论文组。
                valid = (a["state_known"][i-1] & ~a["paused"][i-1] & ~a["is_st"][i-1])
                membership = in_members
                pool = clenow_pool(pd.Series(a["score90"][i-1], index=market.symbols),
                                   pd.Series(a["good"][i-1], index=market.symbols), membership)
                diagnostics.append({"trade_date": day, "observation_date": observation,
                    "historical_index_members": len(members),
                    "covered_mainboard_members": int(in_members.sum()),
                    "valid_members": int((in_members & pd.Series(valid, index=market.symbols)).sum()), "selected": len(pool),
                    "market_gate": bool(market.index_good.iloc[i-1]),
                    "adjust_enabled": weekly_counter % 2 == 0})
                for symbol in pool:
                    selections.append({"signal_date": observation, "execution_date": day,
                                       "symbol": symbol, "score": a["score90"][i-1, market.symbol_index[symbol]]})
                for symbol in sorted(list(book.positions)):
                    j = market.symbol_index[symbol]
                    if symbol not in pool or not a["good"][i-1, j]:
                        book.order_target_value(day, symbol, 0, "open")
                if market.index_good.iloc[i-1]:
                    for symbol in pool:
                        j = market.symbol_index[symbol]
                        target = clenow_target(book.total_value(day, "open"), a["adj_close"][i-1,j], a["atr20"][i-1,j])
                        targets_log.append({"trade_date": day, "observation_date": observation,
                            "symbol": symbol, "phase": "trade", "target_value": target})
                        if target <= 0:
                            continue
                        if book.cash > target:
                            book.order_target_value(day, symbol, target, "open")
                        else:
                            break
                if weekly_counter % 2 == 0:
                    for symbol in sorted(list(book.positions)):
                        j = market.symbol_index[symbol]
                        target = clenow_target(book.total_value(day, "open"), a["adj_close"][i-1,j], a["atr20"][i-1,j])
                        if target <= 0:
                            continue
                        now = book.positions[symbol].shares * book._price_for_equity(day, symbol, "open")
                        if abs(now / target - 1) > .1 and book.cash > target - now:
                            targets_log.append({"trade_date": day, "observation_date": observation,
                                "symbol": symbol, "phase": "adjust", "target_value": target})
                            book.order_target_value(day, symbol, target, "open")
                weekly_counter += 1
            book.mark_close(day)
            writer = flush_positions(book, positions_file, writer)
    return book, pd.DataFrame(selections), pd.DataFrame(targets_log), pd.DataFrame(diagnostics)


def summarize(market, book):
    metrics = support.metrics_with_benchmark(market, book.equity, book.trades)
    metrics["filled_orders"] = len(book.trades)
    metrics["open_positions_at_end"] = len(book.positions)
    metrics["fees_total"] = float(book.fees_ledger.total_fees.sum()) if not book.fees_ledger.empty else 0
    metrics["rejections"] = book.rejections.reason.value_counts().to_dict() if not book.rejections.empty else {}
    metrics["segments"] = {}
    for label, start, end in (("2015-2018", "2015-01-01", "2018-12-31"),
                              ("2019-2022", "2019-01-01", "2022-12-31"),
                              ("2023-2026", "2023-01-01", "2026-10-23")):
        eq = book.equity[book.equity.trade_date.between(start,end)].reset_index(drop=True)
        tx = book.trades[book.trades.trade_date.between(start,end)] if not book.trades.empty else book.trades
        metrics["segments"][label] = support.metrics_with_benchmark(market, eq, tx)
    return metrics


def export_book(book, selections, targets, diagnostics, target):
    frames = {"equity": book.equity, "trades": book.trades, "orders": book.orders,
              "cash": book.cash_ledger, "fees": book.fees_ledger,
              "corporate_actions": book.corporate_actions, "selections": selections,
              "targets": targets, "schedule_diagnostics": diagnostics}
    for name, frame in frames.items():
        frame.to_csv(target / f"{name}.csv.gz", index=False, compression="gzip")
    actions = book.corporate_actions
    terminal = actions[actions.action_type.eq("delisting") & actions.shares_before.gt(0)] if not actions.empty else actions
    terminal.to_csv(target / "delisting_settlements.csv", index=False)
    rejected = book.rejections
    if not rejected.empty:
        rejected.groupby([rejected.trade_date.dt.year,"side","reason"]).size().rename("orders").to_csv(target / "rejections_by_year.csv")
    else:
        (target / "rejections_by_year.csv").unlink(missing_ok=True)
    if "historical_index_members" in diagnostics:
        monthly = diagnostics.copy()
        monthly["month"] = pd.to_datetime(monthly.trade_date).dt.to_period("M").astype(str)
        monthly.groupby("month")[["historical_index_members", "covered_mainboard_members", "valid_members"]].mean().to_csv(target / "index_coverage_by_month.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="结果目录；默认写入忽略的数据目录")
    args = parser.parse_args()
    output = support.prepare_result_directory(args.output, experiment="clenow-community-a-share", repo_root=ROOT)
    protocol = json.loads((STUDY / "protocol.json").read_text())
    def reject_network(instance, address):
        raise RuntimeError("offline related study forbids IP network access")
    socket.socket.connect = reject_network
    store = ResearchDataStore()
    market = RelatedMarket(store)
    raw = output / "raw"
    raw.mkdir(exist_ok=True)
    support.write_json(raw / "identity_normalization.json", market.identity_audit)
    source_events = support.public_metadata([
        {key: item[key] for key in ("path", "source_url") if key in item}
        for item in protocol.get("source_event_files", [])])
    if source_events:
        support.write_json(raw / "share_exchange_sources.json", source_events)
    else:
        (raw / "share_exchange_sources.json").unlink(missing_ok=True)
    pd.DataFrame({"trade_date": market.calendar, "close": market.index,
                  "above_ma200": market.index_good}).to_csv(raw / "csi300_index.csv", index=False)
    metrics = {}
    for scenario in protocol["scenarios"]:
        target = raw / scenario["id"]
        target.mkdir(exist_ok=True)
        book, selections, targets, diagnostics = simulate(market, scenario, target, protocol["capital"]["initial_cash"])
        export_book(book, selections, targets, diagnostics, target)
        metrics[scenario["id"]] = summarize(market, book)
        support.write_json(output / "metrics.json", metrics)
        print(scenario["id"] + " " + json.dumps(support.clean_json(metrics[scenario["id"]]), ensure_ascii=False), flush=True)
        del book, selections, targets, diagnostics
    manifest = support.study_manifest(protocol, market, metrics, protocol["study"],
        [Path(__file__).relative_to(ROOT).as_posix(), SUPPORT_PATH.relative_to(ROOT).as_posix(),
         "src/quant_research/backtest.py"], protocol["sources"])
    if source_events:
        manifest["event_sources"] = source_events
    support.write_result_manifest(output, manifest, repo_root=ROOT)
    print("completed " + str(output), flush=True)


if __name__ == "__main__":
    main()
