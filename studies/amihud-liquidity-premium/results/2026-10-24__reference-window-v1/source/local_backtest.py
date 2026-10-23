"""在本机公开数据与自有撮合器上回放 Amihud 策略族。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import socket
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from quant_research.backtest import DailyBacktester, BacktestConfig, CostModel, performance_metrics  # noqa: E402
from quant_research.data.store import ResearchDataStore, sha256_file  # noqa: E402
from quant_research.data.security_master import normalize_symbol, to_joinquant_symbol  # noqa: E402

STUDY = Path(__file__).resolve().parent


def policy_module():
    spec = importlib.util.spec_from_file_location("amihud_signal_research", STUDY / "research.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def forbid_network():
    os.environ["QUANT_RESEARCH_OFFLINE"] = "1"
    if getattr(socket.socket.connect, "_quant_offline_guard", False):
        return
    original = socket.socket.connect

    def guarded(instance, address):
        if instance.family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError("offline research forbids IP socket connections")
        return original(instance, address)

    guarded._quant_offline_guard = True
    socket.socket.connect = guarded


class ResearchCosts(CostModel):
    def fees(self, asset_type, side, gross, trade_date):
        commission, tax = super().fees(asset_type, side, gross, trade_date)
        transfer = (
            (0.00001 if pd.Timestamp(trade_date) >= pd.Timestamp("2022-04-29") else 0.00002)
            if asset_type == "stock"
            else 0.0
        )
        return commission, tax + gross * transfer


class Market:
    def __init__(self, store):
        self.store = store
        manifest = store.read_manifest("price_liquidity_panel")
        frames = [pd.read_parquet(store.root / a["path"]) for a in manifest["data_files"]]
        self.frame = pd.concat(frames, ignore_index=True)
        if not self.frame.trade_date.is_monotonic_increasing:
            self.frame = self.frame.sort_values(["trade_date", "symbol"])
        del frames
        self.calendar = pd.DatetimeIndex(self.frame.trade_date.unique()).sort_values()
        self.symbols = sorted(self.frame.symbol.unique())
        self.day_index = {d: i for i, d in enumerate(self.calendar)}
        self.symbol_index = {s: i for i, s in enumerate(self.symbols)}
        shape = (len(self.calendar), len(self.symbols))
        d = self.calendar.get_indexer(self.frame.trade_date)
        s = pd.Index(self.symbols).get_indexer(self.frame.symbol)
        self.arrays = {}
        for name in (
            "open",
            "close",
            "volume",
            "high_limit",
            "low_limit",
            "previous_reference_close",
        ):
            matrix = np.full(shape, np.nan, dtype=float)
            matrix[d, s] = pd.to_numeric(self.frame[name], errors="coerce")
            self.arrays[name] = matrix
        for name, missing in (("paused", True), ("is_st", True), ("state_known", False)):
            matrix = np.full(shape, missing, dtype=bool)
            matrix[d, s] = self.frame[name].fillna(missing).to_numpy(dtype=bool)
            self.arrays[name] = matrix
        self.frame = self.frame.set_index("trade_date")
        self.actions = store.read_parquet("corporate_actions")
        self.master = store.read_parquet("security_master")
        self.benchmark = store.read_parquet("benchmark_total_return").set_index("trade_date").close
        self.rank_cache = {}
        self.policies = policy_module()

    def cross(self, day):
        frame = self.frame.loc[[pd.Timestamp(day)]].reset_index()
        return frame

    def point(self, day, symbol):
        i = self.day_index.get(pd.Timestamp(day))
        j = self.symbol_index.get(symbol)
        if i is None or j is None:
            return None
        return i, j

    def status(self, codes, day):
        frame = self.cross(day).set_index("code")
        part = frame.reindex(codes)
        part["tradable"] = part.tradable.fillna(False).astype(bool)
        part["eligible"] = part.eligible.fillna(False).astype(bool)
        return part[["close", "amount_med20", "tradable", "eligible", "industry"]]

    def corporate_actions(self, tax, terminal):
        actions = self.actions.copy()
        cash = actions.action_type.eq("cash_dividend")
        actions.loc[cash, "cash_per_share"] *= 1 - float(tax)
        additions = []
        for row in self.master.itertuples(index=False):
            if (
                row.symbol not in self.symbol_index
                or row.active_at_source_end
                or pd.isna(row.delisting_date)
            ):
                continue
            terminal_date = pd.Timestamp(row.delisting_date)
            location = self.calendar.searchsorted(terminal_date, side="left")
            if location >= len(self.calendar):
                continue
            date = self.calendar[location]
            price = 0.0
            if terminal == "last_quote":
                values = self.arrays["close"][: location + 1, self.symbol_index[row.symbol]]
                valid = values[np.isfinite(values) & (values > 0)]
                price = float(valid[-1]) if len(valid) else 0.0
            additions.append(
                {
                    "action_date": date,
                    "symbol": row.symbol,
                    "action_type": "delisting",
                    "cash_per_share": price,
                }
            )
        if additions:
            actions = pd.concat([actions, pd.DataFrame(additions)], ignore_index=True)
        priority = {"cash_dividend": 0, "bonus": 1, "split": 1, "delisting": 2}
        actions["_priority"] = actions.action_type.map(priority)
        return actions.sort_values(["action_date", "_priority", "symbol"]).drop(columns="_priority")


class ReplayBook(DailyBacktester):
    def __init__(self, market, scenario):
        empty = pd.DataFrame(
            {"symbol": pd.Series(dtype=str), "trade_date": pd.Series(dtype="datetime64[ns]")}
        )
        super().__init__(
            empty,
            empty,
            config=BacktestConfig(
                initial_cash=scenario.capital,
                maximum_volume_ratio=0.01,
                slippage_rate=scenario.slippage_bps / 10000,
                minimum_state_quality="B",
            ),
            costs=ResearchCosts(
                buy_commission=0.0003, sell_commission=0.0003, minimum_commission=5
            ),
            corporate_actions=market.corporate_actions(scenario.dividend_tax, scenario.terminal),
        )
        self.market = market

    def _bar(self, trade_date, symbol):
        point = self.market.point(trade_date, symbol)
        if point is None:
            return None
        return {
            field: array[point]
            for field, array in self.market.arrays.items()
            if field in ("open", "close", "volume")
        }

    def _state(self, trade_date, symbol):
        point = self.market.point(trade_date, symbol)
        if point is None:
            return None
        a = self.market.arrays
        price = a["open"][point]
        high = a["high_limit"][point]
        low = a["low_limit"][point]
        known = a["state_known"][point]
        return {
            "paused": bool(a["paused"][point]),
            "is_st": bool(a["is_st"][point]),
            "buy_blocked": bool(np.isfinite(high) and price >= high - 0.001),
            "sell_blocked": bool(np.isfinite(low) and price <= low + 0.001),
            "status_quality": "B" if known else "C",
            "st_quality": "B" if known else "C",
            "limit_quality": "B" if known else "C",
        }


class PortfolioView:
    def __init__(self, book):
        self.book = book
        self.day = None
        self.phase = "before_open"
        self.previous_nav = book.cash

    @property
    def positions(self):
        return {
            to_joinquant_symbol(s): SimpleNamespace(
                total_amount=p.shares, closeable_amount=int(p.available_shares or 0)
            )
            for s, p in self.book.positions.items()
            if p.shares > 0
        }

    @property
    def available_cash(self):
        return self.book.cash

    @property
    def total_value(self):
        if self.phase == "before_open":
            return self.previous_nav
        return self.book.total_value(self.day, "open" if self.phase == "open" else "close")


@dataclass(frozen=True)
class Scenario:
    name: str
    variant: str = "baseline"
    capital: float = 1_000_000
    slippage_bps: int = 15
    phase: int = 0
    holding_days: int = 30
    holdings: int = 10
    dividend_tax: float = 0.0
    terminal: str = "zero"
    control_seed: int | None = None


def simulate(market, scenario, start, end, *, retain=False):
    model = market.policies.load_models()[scenario.variant]
    model.N_HOLDINGS = scenario.holdings
    model.HOLD_SESSIONS = scenario.holding_days
    model.ONE_WAY_SLIPPAGE = scenario.slippage_bps / 10000
    book = ReplayBook(market, scenario)
    view = PortfolioView(book)
    context = SimpleNamespace(portfolio=view, current_dt=None, previous_date=None)
    model.g = SimpleNamespace()
    model.log = SimpleNamespace(info=lambda *a: None, warn=lambda *a: None, error=lambda *a: None)
    model.set_option = lambda *a, **k: None
    model.set_benchmark = lambda *a: None
    model.set_slippage = lambda *a, **k: None
    model.PriceRelatedSlippage = lambda value: value
    model.run_daily = lambda *a, **k: None
    model.get_open_orders = lambda: {}
    model.cancel_order = lambda order: None
    model.record = lambda **k: None

    def trade_days(start_date=None, end_date=None, count=None):
        dates = market.calendar
        if start_date is not None:
            dates = dates[dates >= pd.Timestamp(start_date)]
        if end_date is not None:
            dates = dates[dates <= pd.Timestamp(end_date)]
        return dates[-count:] if count is not None else dates

    model.get_trade_days = trade_days
    original_rank = model.rank_amihud

    def rank(frame):
        day = pd.Timestamp(frame.trade_date.iloc[0])
        key = (scenario.variant, day, scenario.control_seed)
        if key not in market.rank_cache:
            ranking, diag = original_rank(frame)
            if scenario.control_seed is not None and ranking:
                targets = ranking[: scenario.holdings]
                pairs = market.policies.matched_controls(
                    frame, targets, str(day.date()), scenario.control_seed
                )
                names = [pairs[c] for c in targets]
                # 对照保持相同准入规模带，补位排名也不读取未来收益。
                cap_pct = frame.loc[frame.eligible & frame.cap_lag.gt(0), "cap_lag"].rank(pct=True)
                in_band = cap_pct.reindex(frame.index).between(0.1, 0.4)
                remaining = frame.loc[frame.eligible & frame.tradable & in_band, "code"].tolist()
                remaining = sorted(
                    set(remaining) - set(names),
                    key=lambda c: hashlib.sha256(
                        f"{scenario.control_seed}|{day}|{c}".encode()
                    ).hexdigest(),
                )
                ranking = names + remaining
            market.rank_cache[key] = (ranking, diag)
        ranking, diag = market.rank_cache[key]
        return list(ranking), dict(diag)

    model.rank_amihud = rank
    model.load_cross_section = lambda day: market.cross(day)
    model.daily_status = lambda codes, day: market.status(codes, day)

    class Snapshots(dict):
        def __missing__(self, code):
            symbol = normalize_symbol(code)
            point = market.point(view.day, symbol)
            if point is None:
                value = SimpleNamespace(
                    last_price=np.nan, paused=True, is_st=True, high_limit=np.nan, low_limit=np.nan
                )
            else:
                a = market.arrays
                value = SimpleNamespace(
                    last_price=float(a["open"][point]),
                    paused=bool(a["paused"][point]),
                    is_st=bool(a["is_st"][point] or not a["state_known"][point]),
                    high_limit=float(a["high_limit"][point]),
                    low_limit=float(a["low_limit"][point]),
                )
            self[code] = value
            return value

    model.get_current_data = lambda: Snapshots()
    model.order_target = lambda code, target: book.order_target(
        view.day, normalize_symbol(code), int(target), "open"
    )
    model.initialize(context)
    dates = market.calendar[
        (market.calendar >= pd.Timestamp(start)) & (market.calendar <= pd.Timestamp(end))
    ]
    signals = []
    errors = []
    blocked_sell_days = set()

    def record_warning(*args):
        if "减仓尚未完成" in str(args):
            blocked_sell_days.add(view.day)

    model.log.warn = record_warning
    model.log.error = lambda *args: errors.append(str(args))
    for number, day in enumerate(dates):
        view.day = day
        view.phase = "before_open"
        context.current_dt = day + pd.Timedelta(hours=8, minutes=50)
        position = market.day_index[day]
        context.previous_date = market.calendar[position - 1].date() if position > 0 else None
        book._start_session(day)
        if number >= scenario.phase:
            previous_rebalance = model.g.last_rebalance
            model.prepare(context)
            if model.g.last_rebalance != previous_rebalance:
                signals.append(
                    {
                        "trade_date": day,
                        "observation_date": context.previous_date,
                        "names": "|".join(model.g.names),
                        "target_weight_sum": sum(model.g.target_weights.values()),
                    }
                )
            view.phase = "open"
            context.current_dt = day + pd.Timedelta(hours=9, minutes=30)
            model.execute(context)
        view.phase = "close"
        context.current_dt = day + pd.Timedelta(hours=15)
        row = book.mark_close(day)
        view.previous_nav = row["total_value"]
    metrics = performance_metrics(book.equity, book.trades)
    initial = float(scenario.capital)
    calendar_years = (dates[-1] - market.calendar[market.day_index[dates[0]] - 1]).days / 365.25
    metrics["calendar_cagr"] = (book.equity.total_value.iloc[-1] / initial) ** (
        1 / calendar_years
    ) - 1
    benchmark = market.benchmark.reindex(dates)
    previous = market.benchmark.loc[market.benchmark.index < dates[0]].iloc[-1]
    if benchmark.isna().any():
        raise ValueError("benchmark coverage is incomplete")
    benchmark_returns = benchmark.pct_change()
    benchmark_returns.iloc[0] = benchmark.iloc[0] / previous - 1
    metrics["benchmark_calendar_cagr"] = (benchmark.iloc[-1] / previous) ** (1 / calendar_years) - 1
    metrics["calendar_excess_pp"] = metrics["calendar_cagr"] - metrics["benchmark_calendar_cagr"]
    gross = float(book.trades.gross_value.sum()) if not book.trades.empty else 0.0
    metrics["annualized_one_sided_turnover"] = gross / (
        2 * book.equity.total_value.mean() * calendar_years
    )
    metrics["fees_total"] = (
        (book.trades.commission + book.trades.tax).sum() if not book.trades.empty else 0.0
    )
    metrics["trade_count"] = len(book.trade_records)
    metrics["rejected_order_count"] = len(book.rejections)
    metrics["data_error_days"] = len(errors)
    metrics["blocked_sell_wait_days"] = len(blocked_sell_days)
    metrics["cash_over_80pct_days"] = int(book.equity.cash_ratio.gt(0.8).sum())
    metrics["terminal_events_with_position"] = sum(
        x["action_type"] == "delisting" and x["status"] == "applied"
        for x in book.corporate_action_records
    )
    metrics["dividend_net_cash"] = sum(
        x["cash_change"]
        for x in book.corporate_action_records
        if x["action_type"] == "cash_dividend"
    )
    metrics["positive_years"] = sum(v > 0 for v in metrics["yearly_returns"].values())
    # 账户现金与最终持仓须守恒，避免旧复权估值与现金账混用。
    cash = float(book.cash_ledger.amount.sum())
    assert abs(cash - book.cash) < 1e-5
    assert book.cash >= -1e-5
    result = {
        "scenario": scenario.__dict__,
        "metrics": metrics,
        "equity": book.equity,
        "benchmark_returns": benchmark_returns.reset_index(drop=True),
        "signals": pd.DataFrame(signals),
    }
    if retain:
        result.update(
            {
                "trades": book.trades,
                "orders": book.orders,
                "holdings": book.holdings,
                "cash": book.cash_ledger,
                "corporate_actions": book.corporate_actions,
            }
        )
    return result


def scenario_matrix():
    variants = policy_module().VARIANTS
    rows = []
    for variant in variants:
        for capital in (200_000, 1_000_000, 2_000_000, 70_000, 10_000_000):
            rows.append(Scenario(f"{variant}__capital-{capital}", variant, capital))
        for slip in (30, 50):
            rows.append(Scenario(f"{variant}__slippage-{slip}", variant, slippage_bps=slip))
        for phase in (5, 10, 15, 20, 25):
            rows.append(Scenario(f"{variant}__phase-{phase}", variant, phase=phase))
        rows.append(Scenario(f"{variant}__dividend-tax-20pct", variant, dividend_tax=0.2))
        rows.append(Scenario(f"{variant}__terminal-last-quote", variant, terminal="last_quote"))
    for holding in (20, 40):
        rows.append(Scenario(f"baseline__holding-{holding}", holding_days=holding))
    for n in (8, 12):
        rows.append(Scenario(f"baseline__names-{n}", holdings=n))
    for seed in range(20):
        rows.append(Scenario(f"matched-control__seed-{seed}", control_seed=seed))
    return rows


_MARKET = None


def worker(scenario, start, end, output):
    global _MARKET
    forbid_network()
    if _MARKET is None:
        _MARKET = Market(ResearchDataStore())
    retain = (
        scenario.capital == 1_000_000 and scenario.name == f"{scenario.variant}__capital-1000000"
    )
    result = simulate(_MARKET, scenario, start, end, retain=retain)
    folder = Path(output) / scenario.name
    folder.mkdir(parents=True)
    for name, value in result.items():
        if isinstance(value, pd.DataFrame):
            value.to_parquet(folder / f"{name}.parquet", index=False)
    (folder / "result.json").write_text(
        json.dumps(
            {"scenario": result["scenario"], "metrics": result["metrics"]},
            ensure_ascii=False,
            indent=2,
            default=lambda x: float(x),
        )
        + "\n"
    )
    return result["scenario"] | result["metrics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2015-01-05")
    parser.add_argument("--end", default="2026-10-23")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--scenario", choices=["all", "primary", "smoke"], default="all")
    args = parser.parse_args()
    # 先加载本地manifest，任何缺项在产生收益结果之前失败。
    store = ResearchDataStore()
    for name in ("price_liquidity_panel", "corporate_actions", "benchmark_total_return"):
        store.read_manifest(name)
    scenarios = scenario_matrix()
    if args.scenario == "primary":
        scenarios = [s for s in scenarios if s.name == f"{s.variant}__capital-1000000"]
    if args.scenario == "smoke":
        scenarios = [scenarios[1]]
    args.output.mkdir(parents=True, exist_ok=True)
    run_plan = {
        "start": args.start,
        "end": args.end,
        "mode": args.scenario,
        "runner_sha256": sha256_file(Path(__file__)),
        "engine_sha256": sha256_file(ROOT / "src/quant_research/backtest.py"),
        "policy_sha256": {
            v: sha256_file(policy_module().source_path(v)) for v in policy_module().VARIANTS
        },
        "protocol_sha256": sha256_file(STUDY / "protocol-local-market-v1.json"),
        "inputs": {
            n: sha256_file(store.manifest_path(n))
            for n in (
                "price_liquidity_panel",
                "corporate_actions",
                "security_master",
                "benchmark_total_return",
            )
        },
    }
    plan_path = args.output / "run-plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != run_plan:
            raise ValueError("existing run inputs/source changed; choose a new run-id")
    else:
        plan_path.write_text(json.dumps(run_plan, indent=2) + "\n")
    completed = []
    pending = []
    for s in scenarios:
        file = args.output / s.name / "result.json"
        if file.exists():
            r = json.loads(file.read_text())
            completed.append(r["scenario"] | r["metrics"])
        else:
            pending.append(s)
    if args.workers == 1:
        for s in pending:
            row = worker(s, args.start, args.end, args.output)
            completed.append(row)
            print(s.name, row["calendar_cagr"], flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {
                pool.submit(worker, s, args.start, args.end, str(args.output)): s for s in pending
            }
            for future in as_completed(jobs):
                row = future.result()
                completed.append(row)
                print(row["name"], row["calendar_cagr"], flush=True)
    simple = []
    for row in completed:
        item = {k: v for k, v in row.items() if k != "yearly_returns"}
        item.update({f"return_{k}": v for k, v in row["yearly_returns"].items()})
        simple.append(item)
    pd.DataFrame(simple).sort_values("name").to_csv(args.output / "metrics.csv", index=False)
    (args.output / "execution.json").write_text(
        json.dumps(
            {
                "start": args.start,
                "end": args.end,
                "scenarios": len(completed),
                "network_guard": "IP socket connections disabled in each worker",
                "backend": "local raw-price account replay",
                "source_sha256": sha256_file(Path(__file__)),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
