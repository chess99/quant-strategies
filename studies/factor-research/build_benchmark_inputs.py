"""免费恢复可交易ETF基准输入；仅原价、份额量、权益和缺失审计，不计算收益。

独立S5范围，不修改既有H2冻结池。510500复用已审H2解码与现金双源核对，
2015/2022拆分显式区分登记/法定折算日和首个新单位交易日。
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from quant_research.paths import data_path

H2 = ROOT / "studies/personal-active-quant"
SYMBOLS = ("SH510300", "SH510500", "SH511010", "SH518880")
END = "2026-10-23"


def _module(name):
    spec = importlib.util.spec_from_file_location("benchmark_" + name, H2 / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def accept_prices(raw, secondary, calendar, symbol, *, third=None, allow_unresolved=False, require_amount=True):
    """对照不复权独立行情；完整日历保留缺行，不填价格/量或计算收益。"""
    raw, secondary = raw.copy(), secondary.copy()
    dates = pd.DatetimeIndex(calendar)
    for frame in (raw, secondary):
        require(frame.symbol.eq(symbol).all(), "benchmark price identity differs")
        require(frame.price_kind.eq("raw-executable").all(), "benchmark requires raw execution prices")
        require(frame.volume_unit.eq("fund-shares").all(), "benchmark volume must be fund shares")
        frame["trade_date"] = pd.to_datetime(frame.trade_date)
        require(not frame.trade_date.duplicated().any(), "duplicate benchmark date")
    raw = raw[raw.trade_date.isin(dates)].copy()
    secondary = secondary[secondary.trade_date.isin(dates)].copy()
    require(len(raw) > 0, "no actual ETF prices")
    for field in ("open", "high", "low", "close", "volume", "amount"):
        values = raw[field].dropna() if field == "amount" and not require_amount else raw[field]
        require(np.isfinite(values).all(), "missing/invalid original ETF numeric field")
        require((values > 0).all() if field in {"open", "high", "low", "close"} else (values >= 0).all(),
                "invalid original ETF unit")
    vwap = raw.amount / raw.volume.where(raw.volume.gt(0))
    require((vwap.isna() | (vwap.ge(raw.low * .98) & vwap.le(raw.high * 1.02))).all(), "ETF amount/volume units disagree")
    paired = raw.merge(secondary, on="trade_date", suffixes=("_primary", "_secondary"), validate="one_to_one")
    require(len(paired) == len(raw), "independent ETF source does not cover all primary quotes")
    resolved, unresolved = [], []
    third_rows = None if third is None else third.set_index("trade_date")
    for field in ("open", "high", "low", "close", "volume"):
        tolerance = np.maximum(100., paired.volume_primary * .001) if field == "volume" else .0011
        mismatch = paired[(paired[field + "_primary"] - paired[field + "_secondary"]).abs() > tolerance]
        for row in mismatch.to_dict("records"):
            day = row["trade_date"]
            tol = max(100., row["volume_primary"] * .001) if field == "volume" else .0011
            chosen = None
            if third_rows is not None and day in third_rows.index:
                value = float(third_rows.loc[day, field])
                agree_primary = abs(value - row[field + "_primary"]) <= tol
                agree_secondary = abs(value - row[field + "_secondary"]) <= tol
                if agree_primary != agree_secondary:
                    chosen = row[field + ("_primary" if agree_primary else "_secondary")]
            audit = dict(date=day.strftime("%Y-%m-%d"), field=field)
            if chosen is not None:
                raw.loc[raw.trade_date.eq(day), field] = chosen
                audit.update(selected_provider="sina-primary" if agree_primary else "tencent-secondary",
                             corroborating_provider="eastmoney-unadjusted")
                if not agree_primary and "price_source" in raw:
                    raw.loc[raw.trade_date.eq(day), "price_source"] = "sina;" + field + "=tencent+eastmoney"
                resolved.append(audit)
            else:
                require(allow_unresolved, "independent unadjusted ETF prices/volume disagree")
                raw.loc[raw.trade_date.eq(day), field] = np.nan
                unresolved.append(audit)
    frame = raw.set_index("trade_date").reindex(dates).rename_axis("trade_date").reset_index()
    missing = frame.open.isna()
    frame["symbol"] = symbol
    partial = frame[["open", "high", "low", "close", "volume"]].isna().any(axis=1)
    frame["quote_status"] = np.where(missing, "missing_raw_quote", np.where(partial, "partial_raw_quote", "ok"))
    frame["available_at"] = frame.trade_date.dt.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=16)
    frame.loc[missing, "available_at"] = pd.NaT
    return frame, dict(calendar_rows=len(frame), actual_quote_rows=len(raw), missing_sessions=int(missing.sum()),
        missing_dates=frame.loc[missing, "trade_date"].dt.strftime("%Y-%m-%d").tolist(),
        crosschecked_sessions=len(paired), price_basis="unadjusted-market-OHLC-CNY", volume_unit="fund-shares",
        amount_unit="CNY", quality_grade="B-two-public-market-sources", computed_returns=False,
        resolved_conflicts=resolved, unresolved_conflicts=unresolved, missing_amount_rows=int(frame.amount.isna().sum()))


def split_reviews():
    return [
        dict(symbol="SH510500", action_type="split", action_date="2015-04-15", ex_date="2015-04-15",
            record_date="2015-04-13", official_conversion_date="2015-04-14", first_new_unit_trade_date="2015-04-15",
            pay_date=None, tradable_date="2015-04-15", share_available_date="2015-04-15", cash_per_share=0.,
            share_multiplier=.28032483, share_rounding_policy="floor", source_publication_date="2015-04-15",
            source_url="https://www.sse.com.cn/disclosure/fund/announcement/c/2015-04-15/510500_20150415_2.pdf",
            source_ref="https://www.sse.com.cn/disclosure/fund/announcement/c/2015-04-15/510500_20150415_2.pdf",
            timing_note="4/14官方折算日停牌并完成登记；4/15恢复交易才有新单位报价。公开日只有日期精度，未声称开盘前时点已认证。"),
        dict(symbol="SH510500", action_type="split", action_date="2022-08-29", ex_date="2022-08-29",
            record_date="2022-08-26", official_conversion_date="2022-08-26", first_new_unit_trade_date="2022-08-29",
            pay_date=None, tradable_date="2022-08-29", share_available_date="2022-08-29", cash_per_share=0.,
            share_multiplier=1.14539, share_rounding_policy="ceil", source_publication_date="2022-08-23",
            source_url="https://pdf.dfcfw.com/pdf/H2_AN202208231577485269_1.pdf",
            source_ref="https://pdf.dfcfw.com/pdf/H2_AN202208231577485269_1.pdf",
            result_source_url="https://pdf.dfcfw.com/pdf/H2_AN202208291577764682_1.pdf",
            timing_note="8/23计划已明确倍率及上进位，8/26日终登记；8/26市场价仍旧单位，8/29为首个新单位报价，不能提前给旧报价乘新份额。"),
    ]


def check_split_candidates(candidates):
    observed = {(row["first_adjusted_trade_date"], round(float(row["share_multiplier"]), 8)) for row in candidates}
    require(observed == {("2015-04-15", .28032483), ("2022-08-26", 1.14539)},
            "unreviewed or inexact ETF split candidate")


def build(output, *, execute=False, start="2014-01-02"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source = _module("h2_data")
    model = _module("h2_research")
    existing = ROOT / "data/quant-research/experiments/personal-active-quant/inputs/h2"
    calendar_path = data_path("qlib/cn_data") / "calendars/day.txt"
    all_dates = pd.DatetimeIndex(pd.to_datetime(calendar_path.read_text().splitlines()))
    dates = all_dates[(all_dates >= start) & (all_dates <= END)]
    require(len(dates) > 0, "empty benchmark input calendar")
    raw_dir = output / "raw"

    def get(url):
        key = hashlib.sha256(url.encode()).hexdigest()
        require(execute or ((raw_dir / (key + ".bin")).is_file() and (raw_dir / (key + ".meta.json")).is_file()),
                "public input not cached; use explicit --execute for free retrieval")
        return source.cached_get(raw_dir, url)

    symbol = "SH510500"
    history_url = "https://finance.sina.com.cn/realstock/company/sh510500/hisdata_klc2/klc_kl.js"
    decoder = (existing / "primary-documents/sina-hk-js-decode.js").read_text()
    primary = source.decode_sina_history(get(history_url), symbol, decoder)
    secondary = []
    for year in range(pd.Timestamp(start).year, 2027):
        end = str(year) + "-12-31" if year < 2026 else END
        url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh510500,day," + str(year) + "-01-01," + end + ",640,"
        second = source.parse_tencent(get(url), symbol, "raw")
        secondary.append(second[second.trade_date.between(str(year) + "-01-01", end)])
    third = []
    for begin, finish in (("2015-12-01", "2016-01-08"), ("2014-04-21", "2014-04-25")):
        try:
            third.append(source.parse_eastmoney(get(source.eastmoney_url(symbol, begin, finish)), symbol))
        except Exception:
            # 公共源失败只留下未解字段；不使用别的日期或同源重复响应假装交叉通过。
            pass
    new_bars, new_audit = accept_prices(primary, pd.concat(secondary, ignore_index=True), dates, symbol,
        third=pd.concat(third, ignore_index=True) if third else None, allow_unresolved=True)
    east = source.parse_action_candidates(get("https://fundf10.eastmoney.com/fhsp_510500.html"), symbol)
    sina = source.parse_sina_actions(get("https://finance.sina.com.cn/realstock/company/sh510500/hfq.js"), symbol)
    cross = source.crosscheck_actions(symbol, east, sina)
    require(cross["cash_crosscheck_match"], "ETF cash distributions disagree between two sources")
    check_split_candidates(cross["share_change_candidates"])
    review = dict(cross, share_actions_complete=True, events=list(cross["events"]) + split_reviews())
    # 使用既有明确验证/双源规则，拆分由本次官方原件审查授权，不从价格猜倍率。
    for event in review["events"]:
        if event["action_type"] == "split":
            event["verified"] = True
    new_actions = source.reviewed_actions(symbol, {symbol: review})
    for field in ("official_conversion_date", "first_new_unit_trade_date", "share_available_date", "share_rounding_policy", "source_publication_date", "timing_note", "result_source_url"):
        mapping = {row["action_date"]: row.get(field) for row in split_reviews()}
        new_actions[field] = new_actions.action_date.dt.strftime("%Y-%m-%d").map(mapping)
    new_actions = new_actions[new_actions.action_date.between(start, END)].copy()
    require(pd.to_datetime(new_actions.record_date).notna().all(), "ETF action record date missing")
    frames, action_frames, audits = [new_bars], [new_actions], {symbol: new_audit}
    existing_audit = json.loads((existing / "audit.json").read_text())
    require(existing_audit.get("confirmation_ready") is True, "existing H2 raw inputs not audited")
    for symbol in ("SH510300", "SH511010", "SH518880"):
        raw = pd.read_csv(existing / symbol / "raw-bars.csv", parse_dates=["trade_date"])
        # 已验输入不重新用自身伪作独立源；这里只核范围/单位，原双源审计身份另保留。
        bars, audit = accept_prices(raw, raw, dates, symbol, require_amount=False)
        inherited = next(row for row in existing_audit["assets"] if row["symbol"] == symbol)
        audit.update(quality_grade="B-prior-H2-audited-raw-input", crosscheck_inherited=True, crosschecked_sessions=None,
                     inherited_crosscheck_start=inherited.get("independent_price_crosscheck_start"),
                     original_audit_sha256=sha(existing / "audit.json"))
        actions = pd.read_csv(existing / symbol / "actions.csv", parse_dates=["action_date"])
        frames.append(bars)
        action_frames.append(actions[actions.action_date.between(start, END)].copy())
        audits[symbol] = audit
    bars, actions = pd.concat(frames, ignore_index=True), pd.concat(action_frames, ignore_index=True)
    actions = actions.rename(columns={"action_date": "ex_date", "source_url": "source_ref"})
    for field in ("ex_date", "record_date", "pay_date", "tradable_date"):
        actions[field] = pd.to_datetime(actions[field], errors="coerce")
    # 原H2开盘代理仅在实际行情上计算，缺交易日原样保留，不让NaN改变真实单位。
    quoted = bars[bars.open.notna() & bars.close.notna()].copy()
    execution = model.conservative_execution_bars(quoted, actions)
    state = execution[["symbol", "trade_date", "buy_blocked", "sell_blocked"]]
    bars = bars.merge(state, on=["symbol", "trade_date"], how="left", validate="one_to_one")
    bars[["buy_blocked", "sell_blocked"]] = bars[["buy_blocked", "sell_blocked"]].fillna(True).astype(bool)
    main_inputs_complete = bool(bars.loc[bars.trade_date.ge("2023-01-01"), ["open", "close", "volume"]].notna().all().all())
    artifacts = {}
    for name, table in (("bars", bars), ("actions", actions), ("calendar", pd.DataFrame({"trade_date": dates}))):
        path = output / (name + ".parquet")
        table.to_parquet(path, index=False)
        artifacts[name] = dict(path=path.name, sha256=sha(path), rows=len(table))
    summary = dict(status="input-only-accepted-with-explicit-source-and-execution-limits", confirmation_ready=main_inputs_complete,
        evaluation_required_price_volume_complete=main_inputs_complete,
        period=dict(start=start, end=END), symbols=list(SYMBOLS), calendar_rows=len(dates), assets=audits,
        actions_rows=len(actions), artifacts=artifacts, split_reviews=split_reviews(),
        new_510500_cash_sources=dict(grade=cross["evidence_grade"], matched=cross["cash_crosscheck_match"],
            cash_events=len(cross["events"]), source_urls=cross["source_urls"]),
        computed_returns=False, computed_accounts=False, performance_inspected=False,
        generation_source_sha256={name: sha(ROOT / name) for name in (
            "studies/factor-research/build_benchmark_inputs.py", "studies/personal-active-quant/h2_data.py",
            "studies/personal-active-quant/h2_research.py")},
        source=dict(kind="local-reference", files=["studies/factor-research/build_benchmark_inputs.py",
            "studies/personal-active-quant/h2_data.py", "studies/personal-active-quant/h2_research.py"]),
        limitations=["实际原价/份额量是B级公共源及已验H2输入；不认证完整历史vintage。",
            "只输出输入；未计算2023后收益、波动或策略表现。",
            "方向状态为已冻H2开盘代理，不是精确涨跌停/盘口可成交证明。缺行情保留NaN与拒单。",
            "原H2三只ETF成交额amount列为空，未补造；实际开盘/收盘/份额成交量支持账户回放和价格风险估计。",
            "2015折算4/14停牌，4/15新单位；2022拆分8/26日终登记，8/29新单位。源标示日和报价单位日均保留。",
            "2015个户份额floor、2022ceil来自原件；账户是否精确处理ceil需另核，不能将比例单位输入冒充个户舍入实现。"])
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/quant-research/experiments/factor-research/benchmark-inputs")
    parser.add_argument("--execute", action="store_true", help="显式允许免费公共HTTP请求；无付费接口")
    args = parser.parse_args()
    summary = build(args.output, execute=args.execute)
    print(json.dumps({key: summary[key] for key in ("status", "confirmation_ready", "period", "symbols", "calendar_rows", "actions_rows", "computed_returns")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
