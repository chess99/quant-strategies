"""H2 冻结实验运行与汇总；输入未验收或成交资格不成立时不发布净值。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.backtest import performance_metrics
from quant_research.result_export import (
    input_summary, prepare_result_directory, write_local_result_manifest,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = json.loads((HERE / "h2-protocol.json").read_text())
SYMBOLS = tuple(PROTOCOL["pool"]) + (PROTOCOL["extra_benchmark_symbol"],)
METHODS = tuple(item["id"] for item in PROTOCOL["methods"])
TRENDS = ("trend_equal", "trend_epo")


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODEL = _load("personal_h2_frozen_model", "h2_research.py")
ACCOUNT = _load("personal_h2_raw_account", "account.py")


def clean_json(value):
    if isinstance(value, dict):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return None if pd.isna(value) else pd.Timestamp(value).isoformat()
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    return value


def _json(path, value):
    Path(path).write_text(json.dumps(clean_json(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def case_registry():
    cases = []
    def add(kind, method, suffix="", **changes):
        row = dict(case_id=f"{kind}__{method}" + suffix, kind=kind, method=method,
                   momentum_days=34, top_k=3, delay_sessions=0, initial_cash=1_000_000.,
                   commission=.0003, min_commission=5., slippage=.001)
        row.update(changes)
        cases.append(row)
    for method in METHODS:
        add("base", method)
        add("doublecost", method, commission=.0006, min_commission=10., slippage=.002)
    for delay in (1, 3):
        for method in TRENDS:
            add("delay", method, f"__d{delay}", delay_sessions=delay)
    for capital in (200_000., 2_000_000.):
        for method in METHODS:
            add("capital", method, f"__c{int(capital)}", initial_cash=capital)
    for momentum in (27, 34, 41):
        for count in (2, 3, 4):
            if momentum == 34 and count == 3:
                continue  # 主点已经由 base 两条趋势记录执行，不重复计算。
            for method in TRENDS:
                add("neighbor", method, f"__m{momentum}-k{count}",
                    momentum_days=momentum, top_k=count)
    return cases


def load_inputs(directory):
    directory = Path(directory)
    audit = json.loads((directory / "audit.json").read_text())
    if audit.get("confirmation_ready") is not True:
        raise ValueError("H2 confirmation input audit is not ready")
    if (set(audit.get("frozen_pool", [])) != set(PROTOCOL["pool"])
            or {item.get("symbol") for item in audit.get("assets", [])} != set(SYMBOLS)
            or not all(item.get("confirmation_ready") is True for item in audit["assets"])):
        raise ValueError("confirmation audit does not approve the complete frozen universe")
    frames, action_frames = [], []
    for symbol in SYMBOLS:
        try:
            frame = pd.read_csv(directory / symbol / "raw-bars.csv")
            actions = pd.read_csv(directory / symbol / "actions.csv")
        except (OSError, pd.errors.ParserError) as error:
            raise ValueError(f"missing or invalid raw input for {symbol}") from error
        required = {"symbol", "trade_date", "open", "close", "volume", "price_kind", "volume_unit"}
        if required - set(frame) or frame.empty or set(frame.symbol) != {symbol}:
            raise ValueError("invalid raw bars: " + symbol)
        if (not frame.price_kind.eq("raw-executable").all()
                or not frame.volume_unit.eq("fund-shares").all()):
            raise ValueError("raw execution price or share unit mismatch: " + symbol)
        frame["trade_date"] = pd.to_datetime(frame.trade_date).dt.normalize()
        frames.append(frame)
        actions = actions.rename(columns={"action_date": "ex_date", "source_url": "source_ref"})
        if not actions.empty:
            if set(actions.symbol) != {symbol}:
                raise ValueError("action symbol mismatch")
            for field in ("ex_date", "pay_date"):
                actions[field] = pd.to_datetime(actions[field]).dt.normalize()
            action_frames.append(actions)
    calendar = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(directory / "calendar.csv").trade_date)).normalize()
    if calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError("calendar must be unique and increasing")
    bars = pd.concat(frames, ignore_index=True).sort_values(["symbol", "trade_date"])
    if bars.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("duplicate raw bars")
    actions = (pd.concat(action_frames, ignore_index=True) if action_frames else pd.DataFrame(
        columns=["symbol", "ex_date", "pay_date", "cash_per_share", "share_multiplier", "source_ref"]))
    evaluation = calendar[(calendar >= PROTOCOL["period"]["start"])
                          & (calendar <= PROTOCOL["period"]["end"])]
    if evaluation.empty:
        raise ValueError("no evaluation sessions in the frozen period")
    return dict(bars=bars, actions=actions, calendar=calendar, evaluation=evaluation, audit=audit)


def post_trade_audit(trades, bars):
    """仅在回放完成后检查实际成交日资格；不修改信号、订单或成交结果。"""
    if trades.empty:
        return {"valid": True, "checked_trade_count": 0, "violations": []}
    actual = bars[["trade_date", "symbol", "open", "volume"]].copy()
    actual["trade_date"] = pd.to_datetime(actual.trade_date)
    merged = trades.merge(actual, on=["trade_date", "symbol"], how="left", validate="many_to_one")
    invalid = (~np.isfinite(merged.open) | merged.open.le(0) | ~np.isfinite(merged.volume)
               | merged.volume.le(0) | merged.filled_shares.gt(merged.volume + 1e-8))
    violations = merged.loc[invalid, ["trade_date", "symbol", "filled_shares", "open", "volume"]].to_dict("records")
    totals = merged.groupby(["trade_date", "symbol"]).agg(filled=("filled_shares", "sum"),
                                                          actual_volume=("volume", "first"))
    for (date, symbol), row in totals[totals.filled.gt(totals.actual_volume + 1e-8)].iterrows():
        violations.append(dict(trade_date=date, symbol=symbol, aggregate_fill=row.filled,
                               actual_volume=row.actual_volume))
    return dict(valid=not violations, checked_trade_count=len(trades), violations=clean_json(violations))


def summarize_account(account):
    equity, trades = account["equity"], account["trades"]
    metrics = performance_metrics(equity, trades, trading_days=250)
    daily_gross = (trades.groupby("trade_date").gross_value.sum() if not trades.empty
                   else pd.Series(dtype=float))
    nav = equity.set_index("trade_date").total_value
    metrics["annualized_half_side_turnover"] = float(
        (daily_gross.reindex(nav.index, fill_value=0.) / (2 * nav)).sum() * 250 / len(nav))
    initial = equity.total_value.iloc[0] / (1 + equity.daily_return.iloc[0])
    values = np.r_[initial, equity.total_value.to_numpy()]
    metrics["worst_750_session_return"] = (float(np.min(values[750:] / values[:-750] - 1))
                                           if len(values) > 750 else None)
    metrics["half_side_turnover_definition"] = "sum(daily gross traded value / (2 * daily NAV)) * 250 / sessions"
    return clean_json(metrics)


def paired_bootstrap(left, right, *, block_sessions=63, replications=2000, seed=20261113):
    paired = pd.concat([left.rename("left"), right.rename("right")], axis=1)
    if (paired.empty or paired.isna().any().any() or not np.isfinite(paired).all().all()
            or (paired <= -1).any().any() or len(left) != len(right)):
        raise ValueError("paired returns require identical finite aligned sessions")
    logs = np.log1p(paired.to_numpy())
    def difference(sample):
        cagr = np.expm1(sample.mean(axis=0) * 250)
        return float(cagr[0] - cagr[1])
    random = np.random.default_rng(seed)
    draws = []
    for _ in range(replications):
        starts = random.integers(0, len(logs), size=math.ceil(len(logs) / block_sessions))
        indices = ((starts[:, None] + np.arange(block_sessions)) % len(logs)).ravel()[:len(logs)]
        draws.append(difference(logs[indices]))
    return dict(annualized_difference=difference(logs), ci95=np.quantile(draws, [.025, .975]).tolist(),
                block_sessions=block_sessions, replications=replications, seed=seed,
                interpretation="paired circular time-block retrospective uncertainty; not independent OOS",
                sample_warning="fewer than two full blocks" if len(logs) < 2 * block_sessions else None)


def holding_contributions(account):
    """持仓账本损益分解（含费用与应收），不冒充选股alpha或因子归因。"""
    equity = account["equity"]
    dates = pd.DatetimeIndex(equity.trade_date)
    holdings, cash, claims = account["holdings"], account["cash"], account["receivables"]
    symbols = set(holdings.symbol) if not holdings.empty else set()
    if not cash.empty:
        symbols.update(cash.symbol.dropna())
    if not claims.empty:
        symbols.update(claims.symbol)
    rows, total_pnl = [], pd.Series(0., index=dates)
    for symbol in sorted(symbols):
        market = (holdings.loc[holdings.symbol.eq(symbol)].set_index("trade_date").market_value
                  .reindex(dates, fill_value=0.) if not holdings.empty else pd.Series(0., index=dates))
        moves = (cash.loc[cash.symbol.eq(symbol)].groupby("trade_date").amount.sum()
                 .reindex(dates, fill_value=0.) if not cash.empty else pd.Series(0., index=dates))
        unpaid = pd.Series(0., index=dates)
        if not claims.empty:
            for claim in claims[claims.symbol.eq(symbol)].itertuples():
                mask = dates >= pd.Timestamp(claim.ex_date)
                if pd.notna(claim.paid_date):
                    mask &= dates < pd.Timestamp(claim.paid_date)
                unpaid.loc[mask] += claim.amount
        pnl = market.diff().fillna(market.iloc[0]) + moves + unpaid.diff().fillna(unpaid.iloc[0])
        total_pnl += pnl
        rows.extend(dict(trade_date=date, symbol=symbol, pnl=float(value)) for date, value in pnl.items())
    initial = equity.total_value.iloc[0] / (1 + equity.daily_return.iloc[0])
    expected = equity.set_index("trade_date").total_value.diff()
    expected.iloc[0] = equity.total_value.iloc[0] - initial
    interest = pd.Series(0., index=dates)
    if not cash.empty and "event" in cash:
        interest = (cash.loc[cash.symbol.isna() & cash.event.eq("interest")]
                    .groupby("trade_date").amount.sum().reindex(dates, fill_value=0.))
    residual = expected - total_pnl - interest
    daily = pd.DataFrame(rows, columns=["trade_date", "symbol", "pnl"])
    asset, years, classes, asset_years, stage_contributions = [], [], [], [], []
    class_map = {"SH518880": "gold", "SZ159985": "commodity-futures-etf",
                 "SH513100": "overseas-us-equity", "SZ159740": "overseas-hk-equity",
                 "SH511010": "government-bond"}
    if not daily.empty:
        totals = daily.groupby("symbol").pnl.sum()
        denominator = totals.clip(lower=0).sum()
        asset = [dict(symbol=symbol, pnl=float(value),
                      positive_contribution_share=float(max(0., value) / denominator) if denominator > 0 else None)
                 for symbol, value in totals.items()]
        daily["year"] = daily.trade_date.dt.year
        daily["asset_class"] = daily.symbol.map(lambda symbol: class_map.get(symbol, "domestic-equity"))
        years = daily.groupby("year").pnl.sum().reset_index().to_dict("records")
        classes = daily.groupby("asset_class").pnl.sum().reset_index().to_dict("records")
        asset_years = daily.groupby(["year", "symbol"]).pnl.sum().reset_index().to_dict("records")
        for index, (start, end) in enumerate(PROTOCOL["planned_diagnostics"]["fixed_calendar_stages"]):
            selected = daily[daily.trade_date.between(start, end)]
            stage_contributions.append(dict(period=f"stage_{index + 1}", start=start, end=end,
                by_asset=selected.groupby("symbol").pnl.sum().reset_index().to_dict("records")))
    return dict(by_asset=asset, by_year=years, by_asset_class=classes, by_asset_year=asset_years,
                by_stage=stage_contributions, cash_interest_pnl=float(interest.sum()),
                reconciliation_max_abs_error=float(residual.abs().max()),
                unallocated_pnl=float(residual.sum()),
                interpretation="holding P&L including fees/receivables; not signal or factor alpha attribution")


def _stages(account):
    rows = []
    equity, trades = account["equity"], account["trades"]
    stages = [(str(year), f"{year}-01-01", f"{year}-12-31") for year in sorted(equity.trade_date.dt.year.unique())]
    stages += [(f"stage_{i + 1}", start, end) for i, (start, end) in enumerate(
        PROTOCOL["planned_diagnostics"]["fixed_calendar_stages"])]
    for label, start, end in stages:
        mask = equity.trade_date.between(start, end)
        if mask.any():
            selected = trades[trades.trade_date.between(start, end)] if not trades.empty else trades
            rows.append(dict(period=label, start=start, end=end,
                             **summarize_account(dict(equity=equity[mask], trades=selected))))
    return rows


def _remove_generated(output):
    manifest = output / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old.get("study_id") != "personal-active-quant-h2":
            raise ValueError("output belongs to another study")
        for artifact in old.get("artifacts", []):
            path = output / artifact["path"]
            if not path.resolve().is_relative_to(output.resolve()):
                raise ValueError("unsafe existing artifact path")
            path.unlink(missing_ok=True)
        manifest.unlink()


def _report(summaries, comparisons, analysis=None):
    lines = ["# H2 固定跨资产趋势研究", "", "本次为已观察历史的回溯实验，不构成独立样本外或部署批准。",
             "原始价格成交、已核验公司行动、分红应收及支付日现金分开记账；四方法使用同一事前风险预算。", "",
             "| 方法 | 年化 | 最大回撤 | Sharpe | 实现波动 | 平均现金 | 年化半边换手 | 最长水下交易日 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def number(value, percent=False):
        return "—" if value is None else (f"{value:.2%}" if percent else f"{value:.3f}")
    for row in summaries:
        if row["kind"] == "base":
            lines.append(f"| {row['method']} | {number(row['annualized_return'], True)} | {number(row['maximum_drawdown'], True)} | "
                         f"{number(row['sharpe'])} | {number(row['annualized_volatility'], True)} | "
                         f"{number(row['average_cash_ratio'], True)} | {number(row['annualized_half_side_turnover'])} | {row['longest_underwater_trading_days']} |")
    lines += ["", "## 主比较", ""]
    for label, comparison in comparisons.items():
        lo, hi = comparison["ci95"]
        lines.append(f"- {label}：年化交易成本后差 {comparison['annualized_difference']:.2%}，63日配对区块区间 [{lo:.2%}, {hi:.2%}]；"
                     f"固定2个百分点维护门槛按点估计{'达到' if comparison['point_estimate_meets_hurdle'] else '未达到'}。")
    lines += ["", "四方法的63日滞后风险预算相同，实现波动和实际仓位仍有差异；没有用全样本事后缩放制造可投资的风险匹配结果。",
              "收益已扣模型交易费用与滑点，未另扣固定数据、研究与维护支出；2个百分点是事前经济决策门槛，不是预测或统计分界。", "",
              "## 成本、延迟与容量", "", "| 方法 | 基准年化 | 双倍成本年化 | 延迟1日 | 延迟3日 | 20万元年化 | 200万元年化 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    def find(method, kind, **criteria):
        return next((row for row in summaries if row['method'] == method and row['kind'] == kind
                     and all(row.get(key) == value for key, value in criteria.items())), {})
    for method in METHODS:
        selected = [find(method, "base"), find(method, "doublecost"),
                    find(method, "delay", delay_sessions=1), find(method, "delay", delay_sessions=3),
                    find(method, "capital", initial_cash=200_000.),
                    find(method, "capital", initial_cash=2_000_000.)]
        lines.append("| " + method + " | " + " | ".join(number(row.get('annualized_return'), True)
                                                               for row in selected) + " |")
    lines += ["", "20万与200万结果仅为预注册缩放诊断，不能用其中更好的一档替换100万元主场景。现金既来自事前波动预算，也可能来自成交额度、未完成卖单及有限重试；不能将全部空仓归因为趋势判断。", "",
              "## 参数邻域", "", "| 方法 | 含主点的9组年化范围 | 正收益组数 |", "|---|---:|---:|"]
    for method in TRENDS:
        values = [row['annualized_return'] for row in summaries
                  if row['method'] == method and row['kind'] in {"base", "neighbor"}]
        lines.append(f"| {method} | {min(values):.2%}—{max(values):.2%} | {sum(value > 0 for value in values)}/9 |")
    lines += ["", "邻域用于识别敏感性，不将最优窗口或持仓数写回主策略。", ""]
    if analysis:
        lines += ["## 分阶段与年度", "", "阶段为同一连续账户切片，不是每段重新建仓；最后一段不足一年，不以其年化值描述长期收益。", "",
                  "| 阶段 | 方法 | 累计收益 | 最大回撤 |", "|---|---|---:|---:|"]
        for method in METHODS:
            for row in analysis[method]['stages']:
                if row['period'].startswith('stage_'):
                    lines.append(f"| {row['start']}—{row['end']} | {method} | {row['total_return']:.2%} | {row['maximum_drawdown']:.2%} |")
        years = sorted({row['period'] for row in analysis[METHODS[0]]['stages']
                        if not row['period'].startswith('stage_')})
        lines += ["", "| 年度 | 同池等权 | 趋势等权 | 趋势EPO | 股债黄金 |", "|---|---:|---:|---:|---:|"]
        for year in years:
            values = [next(row['total_return'] for row in analysis[method]['stages']
                           if row['period'] == year) for method in METHODS]
            lines.append("| " + year + ("，截至11月12日" if year == "2026" else "") + " | "
                         + " | ".join(number(value, True) for value in values) + " |")
        lines += ["", "## 收益集中度", "", "以下为包含费用、分红应收与支付的账本损益，金额会受复利路径影响，不代表各资产具有独立alpha。", "",
                  "| 方法 | 主要3只正贡献资产 | 占全部正贡献 | 逐日账本对账最大差 |", "|---|---|---:|---:|"]
        for method in TRENDS:
            contribution = analysis[method]['contributions']
            top = sorted(contribution['by_asset'], key=lambda row: row['pnl'], reverse=True)[:3]
            share = sum(row['positive_contribution_share'] or 0 for row in top)
            lines.append(f"| {method} | {', '.join(row['symbol'] for row in top)} | {share:.2%} | {contribution['reconciliation_max_abs_error']:.8f}元 |")
    lines += ["", "全部成本、延迟、资金和邻域实验见 case-summary.csv；没有选择历史赢家替换主规格。",
              "收益分解只解释持仓账本损益，不能证明因子alpha。置信区间、尾部风险、共同回撤和维护成本需要共同判断；不以单一p值晋级。",
              "开盘gap屏障是C级执行代理；实际当日成交量仅用于回放后的资格审计。QDII缺历史NAV限制归因与生产准备度。", ""]
    return "\n".join(lines)


def run_study(input_directory, output=None, *, progress=None):
    output = prepare_result_directory(output, experiment="personal-active-quant-h2", repo_root=ROOT)
    _remove_generated(output)
    cases = case_registry()
    registry = [{**case, "status": "not-run"} for case in cases]
    try:
        data = load_inputs(input_directory)
        close = MODEL.total_return_index(data["bars"], data["actions"])
        execution_bars = MODEL.conservative_execution_bars(data["bars"], data["actions"])
        schedules, bases, summaries, analysis = {}, {}, [], {}
        for case, record in zip(cases, registry):
            key = (case["method"], case["momentum_days"], case["top_k"], case["delay_sessions"])
            if key not in schedules:
                schedules[key] = MODEL.build_schedule(close, data["calendar"], case["method"],
                    start=PROTOCOL["period"]["start"], end=PROTOCOL["period"]["end"],
                    delay_sessions=case["delay_sessions"], momentum_days=case["momentum_days"], top_k=case["top_k"])
            account = ACCOUNT.run_account(execution_bars, data["evaluation"], schedules[key], data["actions"],
                initial_cash=case["initial_cash"], commission=case["commission"],
                min_commission=case["min_commission"], slippage=case["slippage"],
                max_adv=PROTOCOL["account"]["maximum_fill_participation"],
                retry_days=PROTOCOL["account"]["retry_sessions"], cash_rate=0.)
            audit = post_trade_audit(account["trades"], data["bars"])
            if not audit["valid"]:
                record.update(status="invalid-execution-input", audit=audit)
                raise ValueError("post-trade actual-volume/open qualification failed: " + case["case_id"])
            summary = {**case, **summarize_account(account)}
            summaries.append(summary)
            record.update(status="completed", checked_trade_count=audit["checked_trade_count"])
            if case["kind"] == "base":
                bases[case["method"]] = (account, schedules[key])
                analysis[case["method"]] = dict(stages=_stages(account), contributions=holding_contributions(account))
            if progress:
                progress(dict(case_id=case["case_id"], status="completed"))
        comparisons = {}
        bootstrap = PROTOCOL["planned_diagnostics"]["paired_bootstrap"]
        for label, left, right in (("trend_selection", "trend_equal", "equal_pool"),
                                   ("epo_increment", "trend_epo", "trend_equal")):
            a = bases[left][0]["equity"].set_index("trade_date").daily_return
            b = bases[right][0]["equity"].set_index("trade_date").daily_return
            comparison = paired_bootstrap(a, b, **{key: bootstrap[key] for key in ("block_sessions", "replications", "seed")})
            comparison["point_estimate_meets_hurdle"] = comparison["annualized_difference"] >= PROTOCOL["primary_economic_hurdle"]["annualized_net_return_increment"]
            comparisons[label] = comparison
        artifacts = []
        def save_json(relative, payload):
            _json(output / relative, payload)
            artifacts.append({"path": relative})
        pd.DataFrame(summaries).to_csv(output / "case-summary.csv", index=False)
        artifacts.append({"path": "case-summary.csv"})
        save_json("registry.json", registry)
        save_json("analysis.json", dict(base=analysis, comparisons=comparisons))
        for method, (account, schedule) in bases.items():
            directory = output / "raw" / ("base__" + method)
            directory.mkdir(parents=True, exist_ok=True)
            for name, frame in account.items():
                if isinstance(frame, pd.DataFrame):
                    path = directory / (name + ".csv")
                    frame.to_csv(path, index=False)
                    artifacts.append({"path": path.relative_to(output).as_posix()})
            save_json((directory / "schedule.json").relative_to(output).as_posix(), schedule)
        (output / "report.md").write_text(_report(summaries, comparisons, analysis), encoding="utf-8")
        artifacts.append({"path": "report.md"})
        inputs = [input_summary("h2-raw-etf-and-verified-actions", dict(provider="Tencent + verified public action sources",
                   version=data["audit"].get("created_utc"), start=data["bars"].trade_date.min().date().isoformat(),
                   end=data["bars"].trade_date.max().date().isoformat(), rows=len(data["bars"]),
                   symbols=list(SYMBOLS), quality_grade="B market data / C execution proxy"))]
        metadata = clean_json(dict(schema_version=1, study_id="personal-active-quant-h2", platform="local",
                    period=PROTOCOL["period"], initial_cash=1_000_000, status="completed-retrospective",
                    protocol_sha256=hashlib.sha256((HERE / "h2-protocol.json").read_bytes()).hexdigest(),
                    cases=len(cases), inputs=inputs, comparisons=comparisons, artifacts=artifacts))
        source = [HERE / name for name in ("h2_run.py", "h2_research.py", "account.py", "h2-protocol.json", "h2_data.py")]
        source += [ROOT / "strategies/joinquant/multi-asset-etf-momentum-epo/baseline.py",
                   ROOT / "src/quant_research/backtest.py"]
        write_local_result_manifest(output, metadata, source_paths=source, repo_root=ROOT)
        (output / "failure.json").unlink(missing_ok=True)
        return dict(status="completed", cases=len(cases), comparisons=clean_json(comparisons))
    except (ValueError, OSError, KeyError) as error:
        # 正式写文件在全部账户通过成交资格审计以后进行，失败只留原因与尝试登记。
        failure = dict(status="blocked", reason=type(error).__name__ + ": " + str(error), registry=registry,
                       investment_equity_published=False)
        _json(output / "failure.json", failure)
        return clean_json(failure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_study(args.inputs, args.output, progress=lambda value: print(json.dumps(value), flush=True))
    print(json.dumps(clean_json(result), ensure_ascii=False, allow_nan=False))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
