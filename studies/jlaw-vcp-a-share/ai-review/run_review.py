"""匿名历史图形复核：先准备只含观察日前缀的资料，再锁决策并评价未来。"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import socket
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd


STUDY = Path(__file__).resolve().parent
ROOT = next(p for p in STUDY.parents if (p / "src/quant_research/backtest.py").is_file())
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("jlaw_ai_support", STUDY.parent / "run_study.py")
support = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = support
spec.loader.exec_module(support)
from quant_research.data.store import ResearchDataStore, sha256_file
from quant_research.result_export import input_summary, local_code_source, prepare_result_directory, write_result_manifest


SEED = "jlaw-ai-review-2026-11-15"
EXPERIMENT = "jlaw-ai-review-pilot"
PREPARE_END = pd.Timestamp("2026-06-30")
EXCLUDED = {"SH600343", "SZ000930", "SZ000890", "SH600120", "SH600548", "SH600019",
            "SZ002647", "SH603226", "SZ002568", "SH600179", "SH600593"}
QUOTAS = {**{year: 3 for year in range(2016, 2026)}, 2026: 2}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(support.clean_json(value), ensure_ascii=False,
                                  indent=2, allow_nan=False) + "\n")


def adjusted_prices(prices):
    p = prices.sort_values("trade_date").reset_index(drop=True)
    factor = p.adj_close / p.close.where(p.close > 0)
    return p, pd.DataFrame({"open": p.adj_open, "high": p.high * factor,
        "low": p.low * factor, "close": p.adj_close, "volume": p.volume / factor})


def candidate_features(prices):
    """全部窗口后向；首回踩只检查已发生且截至该行的历史。"""
    p, a = adjusted_prices(prices)
    n = len(p)
    close, high, low, volume = (a[k] for k in ("close", "high", "low", "volume"))
    ma = {k: close.rolling(k, min_periods=k).mean() for k in (10, 20, 50, 200)}
    prior_volume = volume.shift(1).rolling(20, min_periods=20).mean()
    prior_high = high.shift(1).rolling(20, min_periods=20).max()
    breakout = close.gt(prior_high) & volume.ge(prior_volume * 1.25)
    eligible = (~p.paused.fillna(True).astype(bool) & ~p.is_st.fillna(True).astype(bool)
                & p.state_known.fillna(False).astype(bool) & p.close.gt(0) & p.money.gt(0))
    momentum = close / close.shift(252) - 1
    finite_momentum = momentum.notna() & np.isfinite(momentum)
    strength = (eligible & finite_momentum & close.gt(ma[50]) & ma[50].gt(ma[200])
                & ma[50].gt(ma[50].shift(20)) & ma[200].gt(ma[200].shift(20))
                & close.ge(high.rolling(252, min_periods=252).max() * .85)
                & p.money.rolling(20, min_periods=20).mean().ge(20_000_000))
    stop = low.rolling(5, min_periods=5).min() * .995
    stop_risk = 1 - stop / close
    common = strength & volume.lt(prior_volume) & stop_risk.between(.01, .08)
    chosen_pivot = np.full(n, np.nan)
    chosen_breakout = np.full(n, np.nan)
    # 若多个既往突破同时符合，固定采用最近一个，避免事后挑枢轴。
    for lag in range(2, 11):
        pivot = prior_high.shift(lag)
        touch = low.le(pivot * 1.02) & high.ge(pivot * .98)
        valid = common & breakout.shift(lag, fill_value=False) & touch & close.ge(pivot * .98) & close.le(pivot * 1.03)
        for ago in range(1, lag):
            earlier_touch = low.shift(ago).le(pivot * 1.02) & high.shift(ago).ge(pivot * .98)
            valid &= ~earlier_touch
        valid &= ~np.isfinite(chosen_pivot)
        indices = np.flatnonzero(valid.to_numpy())
        chosen_pivot[indices] = pivot.iloc[indices].to_numpy()
        chosen_breakout[indices] = indices - lag
    return pd.DataFrame({"candidate": np.isfinite(chosen_pivot), "pivot": chosen_pivot,
        "breakout_index": chosen_breakout, "stop": stop, "stop_risk": stop_risk,
        "momentum": momentum, "relative_universe": eligible & finite_momentum,
        "prior_volume": prior_volume, **{f"ma{k}": v for k, v in ma.items()}})


def financial_packet(financial, symbol, observation):
    """不输出身份、报告年份或绝对财务金额；双重时点门禁仍非vintage保证。"""
    empty = {"visible_reports": 0, "latest_revenue_growth_yoy": None,
             "previous_revenue_growth_yoy": None, "growth_acceleration": None,
             "notice_age_days": None, "vintage_verified": False,
             "status": "missing_or_excluded_by_date_revision_gate"}
    if financial.empty:
        return empty
    d = pd.Timestamp(observation)
    f = financial[financial.symbol.eq(symbol)].copy()
    if f.empty or "update_date" not in f:
        return empty
    f = f[(pd.to_datetime(f.notice_date) < d) & (pd.to_datetime(f.update_date) < d)]
    if f.empty:
        return empty
    f = f.sort_values(["report_date", "notice_date", "update_date"]).drop_duplicates("report_date", keep="last")
    latest = f.iloc[-1]
    result = dict(empty, visible_reports=int(len(f)),
                  notice_age_days=int((d - pd.Timestamp(latest.notice_date)).days),
                  status="visible_date_gated_supplier_values_not_verified_vintage")
    def growth(row):
        period = pd.Timestamp(row.report_date).to_period("Q")
        old = f[pd.to_datetime(f.report_date).dt.to_period("Q").eq(period - 4)]
        now = row.get("quarter_revenue")
        before = np.nan if old.empty else old.iloc[-1].get("quarter_revenue")
        return float(now / before - 1) if pd.notna(now) and pd.notna(before) and before > 0 else None
    result["latest_revenue_growth_yoy"] = growth(latest)
    previous = f[pd.to_datetime(f.report_date).dt.to_period("Q").eq(pd.Timestamp(latest.report_date).to_period("Q") - 1)]
    if not previous.empty:
        result["previous_revenue_growth_yoy"] = growth(previous.iloc[-1])
    if result["latest_revenue_growth_yoy"] is not None and result["previous_revenue_growth_yoy"] is not None:
        result["growth_acceleration"] = result["latest_revenue_growth_yoy"] - result["previous_revenue_growth_yoy"]
    return result


def visible_packet(case_id, prices, row_index, finance):
    # 即使调用方传入未来行，也先截断，图形和数值只依据此前数据。
    prefix = prices.sort_values("trade_date").reset_index(drop=True).iloc[:row_index + 1]
    p, a = adjusted_prices(prefix)
    f = candidate_features(prefix)
    scale = 100 / float(a.close.iloc[-1])
    volume_scale = float(a.volume.iloc[-50:].mean())
    bars = []
    for i in range(max(0, len(p) - 252), len(p)):
        record = {"day": i - len(p) + 1}
        for field in ("open", "high", "low", "close"):
            value = a[field].iloc[i] * scale
            record[field] = round(float(value), 6) if np.isfinite(value) else None
        value = a.volume.iloc[i] / volume_scale
        record["volume"] = round(float(value), 6) if np.isfinite(value) else None
        for window in (10,20,50,200):
            value = f[f"ma{window}"].iloc[i] * scale
            record[f"ma{window}"] = round(float(value), 6) if np.isfinite(value) else None
        bars.append(record)
    last = f.iloc[-1]
    def normalized(value):
        return round(float(value) * scale, 6) if np.isfinite(value) else None
    financial_context = {"visible_reports": finance.get("visible_reports", 0),
        "notice_age_days": finance.get("notice_age_days"), "latest_revenue_growth_yoy": None,
        "previous_revenue_growth_yoy": None, "growth_acceleration": None,
        "vintage_verified": False, "status": "not_supplied_unverified_original_disclosure"}
    return {"case_id": case_id, "normalization": "D0_close=100; volume/preceding_inclusive_50bar_mean",
        "bars": bars, "features": {"pivot": normalized(last.pivot), "planned_stop": normalized(last.stop),
        "stop_fraction_at_D0": round(float(last.stop_risk),6) if np.isfinite(last.stop_risk) else None,
        "breakout_relative_day": int(last.breakout_index - row_index) if np.isfinite(last.breakout_index) else None,
        "volume_vs_preceding_20": round(float(a.volume.iloc[-1] / last.prior_volume),6) if last.prior_volume > 0 else None,
        **{f"ma{k}": normalized(last[f"ma{k}"]) for k in (10,20,50,200)}},
        "financial_context": financial_context,
        "not_supplied": ["earnings_expectation_surprise", "analyst_consensus", "announcement_original_vintage",
                         "intraday_tape", "sector_story", "company_identity", "future_prices"]}


def case_fingerprint(cases):
    values = [{"case_id": c["case_id"], "symbol": c["symbol"],
               "signal_date": str(pd.Timestamp(c["signal_date"]).date())} for c in cases]
    return digest(values)


def sample_candidates(candidates):
    selected, used = [], set()
    for year, quota in QUOTAS.items():
        rows = [dict(c) for c in candidates if pd.Timestamp(c["signal_date"]).year == year
                and c["symbol"] not in EXCLUDED]
        rows.sort(key=lambda c: hashlib.sha256(f'{SEED}|sample|{c["symbol"]}|{pd.Timestamp(c["signal_date"]).date()}'.encode()).hexdigest())
        kept = []
        for row in rows:
            if row["symbol"] not in used:
                kept.append(row); used.add(row["symbol"])
            if len(kept) == quota:
                break
        if len(kept) < quota:
            raise ValueError(f"insufficient causal candidates in {year}: {len(kept)} < {quota}; do not relax after outcomes")
        selected.extend(kept)
    selected.sort(key=lambda c: hashlib.sha256(f'{SEED}|blind-order|{c["symbol"]}|{pd.Timestamp(c["signal_date"]).date()}'.encode()).hexdigest())
    for number, item in enumerate(selected, 1):
        item["case_id"] = f"C{number:02d}"
    return selected


def load_prepare_data():
    store = ResearchDataStore()
    manifest = store.read_manifest("price_liquidity_panel")
    columns = ["symbol", "trade_date", "open", "high", "low", "close", "adj_open", "adj_close",
               "volume", "money", "paused", "is_st", "state_known"]
    frames = [pd.read_parquet(store.root / record["path"], columns=columns,
                             filters=[("trade_date", "<=", PREPARE_END)]) for record in manifest["data_files"]]
    frame = pd.concat(frames, ignore_index=True)
    # 非价格日历允许知道研究截止日，绝不按未来缺价/涨跌/退市筛样。
    calendar = pd.DatetimeIndex(pd.read_parquet(store.normalized_path("benchmark_total_return"), columns=["trade_date"]).trade_date).sort_values().unique()
    master = store.read_parquet("security_master")
    frame, _, _ = support.normalize_identities(frame, master)
    financial = pd.DataFrame()
    return store, frame.sort_values(["symbol", "trade_date"]), calendar, financial


def render_sheets(packets, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    for page in range(4):
        fig = plt.figure(figsize=(16, 19), dpi=140)
        outer = fig.add_gridspec(4, 2, hspace=.32, wspace=.14)
        for slot, packet in enumerate(packets[page*8:(page+1)*8]):
            inner = outer[slot//2, slot%2].subgridspec(2, 1, height_ratios=[3,1], hspace=.04)
            ax, av = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
            bars = pd.DataFrame(packet["bars"]).tail(180)
            for bar in bars.itertuples():
                if not all(pd.notna(v) for v in (bar.open,bar.high,bar.low,bar.close)):
                    continue
                color = "#b7443e" if bar.close >= bar.open else "#287b6a"
                ax.plot([bar.day,bar.day],[bar.low,bar.high], color=color,linewidth=.6)
                ax.add_patch(Rectangle((bar.day-.32,min(bar.open,bar.close)),.64,max(.04,abs(bar.close-bar.open)),facecolor=color,edgecolor=color,linewidth=.4))
                if pd.notna(bar.volume):av.bar(bar.day,bar.volume,color=color,width=.7,alpha=.7)
            for window,color in [(10,"#c88b18"),(20,"#3058a8"),(50,"#833f9d"),(200,"#7b7b7b")]:
                ax.plot(bars.day,bars[f"ma{window}"],label=f"MA{window}",linewidth=.8,color=color)
            features=packet["features"]
            for value,label,color in [(features["pivot"],"pivot","#2c8994"),(features["planned_stop"],"stop","#be4a47")]:
                if value is not None:ax.axhline(value,color=color,linestyle="--",linewidth=.8,label=f"{label} {value:.2f}")
            ax.set_title(f'{packet["case_id"]} | D0=100 | risk={features["stop_fraction_at_D0"]:.1%}',fontsize=11,loc="left")
            ax.tick_params(axis="x",labelbottom=False);ax.grid(alpha=.12);av.grid(axis="y",alpha=.12)
            ax.legend(fontsize=6,loc="upper left",ncol=3,frameon=False)
            av.set_xlabel("trading bars relative to D0",fontsize=7);av.tick_params(labelsize=7);ax.tick_params(labelsize=8)
            av.set_ylabel("vol / V50",fontsize=7)
            ax.spines[["top","right"]].set_visible(False);av.spines[["top","right"]].set_visible(False)
        fig.savefig(output / f"blind-sheet-{page+1:02d}.png",bbox_inches="tight",metadata={"Software":"anonymous-prefix-chart"})
        plt.close(fig)


def prepare(output=None):
    store, frame, calendar, financial = load_prepare_data()
    output = prepare_result_directory(output, experiment=EXPERIMENT, repo_root=ROOT)
    private_dir = prepare_result_directory(None, experiment=EXPERIMENT, repo_root=ROOT)
    if (private_dir / "decisions.lock.json").exists():
        raise ValueError("decisions already locked; do not silently regenerate their review packet")
    symbols = sorted(frame.symbol.unique())
    index = {symbol:i for i,symbol in enumerate(symbols)}
    day_index = {date:i for i,date in enumerate(calendar)}
    momentum = np.full((len(calendar),len(symbols)),np.nan)
    candidates, groups = [], {}
    for number,(symbol,group) in enumerate(frame.groupby("symbol",observed=True),1):
        group=group.sort_values("trade_date").reset_index(drop=True)
        features=candidate_features(group)
        rows=calendar.get_indexer(group.trade_date)
        visible=features.relative_universe.to_numpy()
        momentum[rows[visible],index[symbol]]=features.momentum.to_numpy()[visible]
        possible=np.flatnonzero(features.candidate.to_numpy())
        for row in possible:
            day=pd.Timestamp(group.trade_date.iloc[row])
            if day.year not in QUOTAS or day>PREPARE_END or symbol in EXCLUDED:
                continue
            if day_index[day]+61>=len(calendar):
                continue
            candidates.append({"symbol":str(symbol),"signal_date":day,"row_index":int(row)})
        if len(possible):groups[str(symbol)]=group
        if number%500==0:print(f"prepared causal features {number}/{len(symbols)}",flush=True)
    ranked=[]
    for day,day_candidates in pd.DataFrame(candidates).groupby("signal_date",sort=True):
        ranks=pd.Series(momentum[day_index[pd.Timestamp(day)]]).rank(method="average",pct=True)
        for candidate in day_candidates.to_dict("records"):
            if ranks.iloc[index[candidate["symbol"]]]>=.89:ranked.append(candidate)
    counts={str(year):sum(pd.Timestamp(c["signal_date"]).year==year for c in ranked) for year in QUOTAS}
    write_json(output / "candidate_counts.json",counts)
    print("causal candidate counts "+json.dumps(counts),flush=True)
    chosen=sample_candidates(ranked)
    financial=store.read_symbol_partitions("fundamentals_pit",[c["symbol"] for c in chosen],
        columns=["symbol","report_date","notice_date","update_date","quarter_revenue"],
        filters=[("notice_date","<",PREPARE_END),("update_date","<",PREPARE_END)],strict=False)
    packets=[]
    for case in chosen:
        finance=financial_packet(financial,case["symbol"],case["signal_date"])
        packet=visible_packet(case["case_id"],groups[case["symbol"]],case["row_index"],finance)
        packets.append(packet)
        write_json(output/"cases"/(case["case_id"]+".json"),packet)
    for case in chosen:case["signal_date"]=str(pd.Timestamp(case["signal_date"]).date())
    private={"seed":SEED,"fingerprint":case_fingerprint(chosen),"cases":chosen}
    write_json(private_dir/"private_mapping.json",private)
    write_json(output/"blind_cases.json",packets)
    summary=[{k:v for k,v in p.items() if k!="bars"} for p in packets]
    write_json(output/"visible_summary.json",summary)
    render_sheets(packets,output)
    metadata={"phase":"prepared-no-future-evaluation","experiment":EXPERIMENT,"seed":SEED,
        "case_ids":[p["case_id"] for p in packets],"case_count":len(packets),"year_counts":counts,
        "case_fingerprint":private["fingerprint"],"visible_pack_sha256":digest(packets),
        "source":local_code_source([Path(__file__),STUDY.parent/"run_study.py"],repo_root=ROOT),
        "inputs":[input_summary("price_liquidity_panel",store.read_manifest("price_liquidity_panel")),
                  input_summary("fundamentals_pit",store.read_manifest("fundamentals_pit"))],
        "limitations":["historical anonymized pilot, not a prospective independent test",
                        "not the complete JLaw system; no verified consensus surprise or original-vintage financial archive"]}
    write_result_manifest(output,metadata,repo_root=ROOT)
    print("PREPARED "+str(output),flush=True)
    return output


def validate_decisions(payload, packets):
    rows=payload.get("decisions",[])
    expected={p["case_id"] for p in packets}
    if len(rows)!=len(expected) or {r.get("case_id") for r in rows}!=expected:
        raise ValueError("decisions must contain exactly one entry for every prepared case")
    if any(r.get("decision") not in {"accept","watch","reject"} for r in rows):
        raise ValueError("decision must be accept, watch, or reject")
    return {r["case_id"]:r for r in rows}


def lock_decisions(prepared, decision_file):
    prepared=Path(prepared)
    packets=json.loads((prepared/"blind_cases.json").read_text())
    metadata=json.loads((prepared/"manifest.json").read_text())
    if digest(packets)!=metadata["visible_pack_sha256"]:
        raise ValueError("visible packet changed after preparation")
    payload=json.loads(Path(decision_file).read_text())
    decisions=validate_decisions(payload,packets)
    for row in decisions.values():
        if not isinstance(row.get("reason"),str) or not row["reason"].strip():
            raise ValueError("each locked decision requires a nonempty reason")
        evidence=row.get("evidence_bars")
        if not isinstance(evidence,list) or not evidence:
            raise ValueError("each locked decision requires relative-bar evidence")
        for pair in evidence:
            if not isinstance(pair,list) or len(pair)!=2 or not all(isinstance(v,int) for v in pair) or not -251<=pair[0]<=pair[1]<=0:
                raise ValueError("evidence interval must satisfy -251 <= start <= end <= 0")
    lock={"visible_pack_sha256":metadata["visible_pack_sha256"],
          "case_fingerprint":metadata["case_fingerprint"],
          "protocol_sha256":digest(json.loads((STUDY/"protocol.json").read_text())),
          "decisions":[decisions[p["case_id"]] for p in packets],
          "locked_before_future_evaluation":True}
    lock["decision_sha256"]=digest(lock["decisions"])
    private=prepare_result_directory(None,experiment=EXPERIMENT,repo_root=ROOT)
    path=private/"decisions.lock.json"
    if path.exists() and json.loads(path.read_text())!=lock:
        raise ValueError("decisions already locked; outcome-driven replacement is forbidden")
    write_json(path,lock)
    return lock


def should_trade(decision, arm):
    return arm=="mechanical" or decision["decision"]=="accept"


def planned_shares(nav, raw_open, raw_stop, raw_pivot):
    entry=raw_open*1.001
    risk=1-raw_stop/entry if entry>0 else np.nan
    if not np.isfinite(risk) or not .01<=risk<=.08 or not raw_pivot*.98<=entry<=raw_pivot*1.02:
        return 0
    budget=min(nav*.0035/risk,nav*.10,nav)
    return max(0,int((budget-5)/(entry*1.00032)))//100*100


def entry_guard_reason(raw_open,raw_stop,raw_pivot):
    entry=raw_open*1.001
    risk=1-raw_stop/entry if entry>0 else np.nan
    if not np.isfinite(entry) or entry<=0:return "missing_or_invalid_next_open"
    if entry<raw_pivot*.98:return "below_pivot_support_band"
    if entry>raw_pivot*1.02:return "above_maximum_chase_price"
    if not np.isfinite(risk) or risk>.08:return "stop_distance_above_8pct"
    if risk<.01:return "stop_distance_below_1pct"
    return "below_100_share_minimum_or_budget"


def case_summary(cases):
    filled=[c for c in cases if c["filled"]]
    closed=[c for c in filled if c["status"]=="closed"]
    invalid=[c for c in cases if c["status"]=="input_invalid"]
    return {"case_count":len(cases),"filled_trades":len(filled),"closed_trades":len(closed),
            "winning_trades":sum(c["net_pnl"]>0 for c in closed),
            "win_rate":sum(c["net_pnl"]>0 for c in closed)/len(closed) if closed else None,
            "mean_closed_trade_return":float(np.mean([c["net_return"] for c in closed])) if closed else None,
            "input_invalid_cases":len(invalid),
            "mean_account_return_all_original_cases":None if invalid else float(np.mean([c.get("account_return",0) for c in cases])) if cases else None,
            "account_returns_not_annualized":True}


class CaseBook(support.ReplayBook):
    def __init__(self,market,symbol):
        super().__init__(market,1.0)
        self.execution_field="open"
        actions=self.corporate_actions_frame
        self.unsupported_dates=set(pd.to_datetime(actions.loc[actions.symbol.eq(symbol)&actions.action_type.eq("delisting"),"action_date"]))
        self.corporate_actions_frame=actions[actions.symbol.eq(symbol)&~actions.action_type.eq("delisting")].copy()

    def _execute(self,trade_date,symbol,side,requested_shares,execution="open"):
        self.execution_field=execution
        return super()._execute(trade_date,symbol,side,requested_shares,execution)

    def _state(self,trade_date,symbol):
        result=super()._state(trade_date,symbol)
        if result is None or self.execution_field=="open":return result
        point=self.market.point(trade_date,symbol)
        a=self.market.arrays
        price,high,low=(a[name][point] for name in ("close","high_limit","low_limit"))
        result["buy_blocked"]=bool(price>=high-.001) if np.isfinite(high) else pd.NA
        result["sell_blocked"]=bool(price<=low+.001) if np.isfinite(low) else pd.NA
        return result


def endpoint_diagnostics(prices,calendar,observation):
    p,a=adjusted_prices(prices)
    values=a.copy();values.index=pd.DatetimeIndex(p.trade_date)
    i=calendar.get_loc(pd.Timestamp(observation))
    entry=values.reindex([calendar[i+1]]).open.iloc[0]
    result={}
    for horizon in (20,60):
        end=i+horizon
        if end>=len(calendar) or not np.isfinite(entry) or entry<=0:
            result[f"event_return_{horizon}"]=None
            result[f"event_endpoint_{horizon}"]="missing_entry_or_calendar"
            continue
        window=values.reindex(calendar[i+1:end+1])
        terminal=window.close.iloc[-1]
        result[f"event_return_{horizon}"]=float(terminal/entry-1) if np.isfinite(terminal) else None
        result[f"event_endpoint_{horizon}"]="valid" if np.isfinite(terminal) else "missing_terminal_price"
        result[f"event_mfe_{horizon}"]=float(window.high.max()/entry-1) if window.high.notna().any() else None
        result[f"event_mae_{horizon}"]=float(window.low.min()/entry-1) if window.low.notna().any() else None
    return result


def evaluate_case(market,case,packet,enabled=True):
    symbol=case["symbol"]
    observation=pd.Timestamp(case["signal_date"])
    i=market.day_index[observation]
    j=market.symbol_index[symbol]
    prices=market.review_frames[symbol]
    events=endpoint_diagnostics(prices,market.calendar,observation)
    result={"case_id":case["case_id"],"symbol":symbol,"observation_date":str(observation.date()),
        "status":"filtered_out" if not enabled else "not_filled","filled":False,
        "net_pnl":0.0,"net_return":0.0,"account_return":0.0,**events}
    if not enabled:return result,None
    book=CaseBook(market,symbol)
    frame=prices.sort_values("trade_date").reset_index(drop=True)
    _,adjusted=adjusted_prices(frame)
    adjusted.index=pd.DatetimeIndex(frame.trade_date)
    ma20=adjusted.close.rolling(20,min_periods=20).mean().reindex(market.calendar)
    d0close=market.arrays["adj_close"][i,j]
    pivot=packet["features"]["pivot"]*d0close/100
    active_stop=packet["features"]["planned_stop"]*d0close/100
    entry_day=market.calendar[i+1]
    entry_raw=market.arrays["open"][i+1,j]
    adjusted_open=market.arrays["adj_open"][i+1,j]
    factor=adjusted_open/entry_raw if np.isfinite(entry_raw) and entry_raw>0 else np.nan
    if np.isfinite(factor):
        result.update(next_open=float(entry_raw),next_open_with_slippage=float(entry_raw*1.001),
            entry_pivot_raw=float(pivot/factor),entry_stop_raw=float(active_stop/factor),
            entry_stop_fraction=float(1-active_stop/adjusted_open/1.001))
    shares=planned_shares(1_000_000,entry_raw,active_stop/factor,pivot/factor) if np.isfinite(factor) else 0
    if shares<=0:
        result["entry_reason"]=entry_guard_reason(entry_raw,active_stop/factor,pivot/factor) if np.isfinite(factor) else "missing_or_invalid_next_open"
        return result,book
    fill=book.order_target(entry_day,symbol,shares,"open")
    if not fill:
        result["entry_reason"]=book.orders.iloc[-1].reason
        return result,book
    result["filled"]=True
    buy=book.trades.iloc[-1]
    entry_cost=float(buy.gross_value+buy.commission+buy.tax)
    entry_adjusted=float(buy.price*factor)
    breakeven_stop=entry_cost/fill*factor
    result.update(entry_date=str(entry_day.date()),entry_price=float(buy.price),entry_shares=int(fill),entry_cash=entry_cost,
                  initial_stop_normalized=packet["features"]["planned_stop"],entry_reason="filled")
    pending=None
    last_index=min(i+61,len(market.calendar)-1)
    for index in range(i+1,last_index+1):
        day=market.calendar[index]
        if day in book.unsupported_dates and symbol in book.positions:
            result.update(status="input_invalid",net_pnl=None,net_return=None,account_return=None,
                          data_issue="held_security_requires_unmodeled_delisting_or_exchange")
            return result,book
        book._start_session(day)
        if index>i+1:
            previous=market.arrays["adj_close"][index-1,j]
            if np.isfinite(previous) and previous>=entry_adjusted*1.10:
                active_stop=max(active_stop,breakeven_stop)
            if pending is None and np.isfinite(previous):
                if previous<=active_stop:pending="previous_close_stop"
                elif np.isfinite(ma20.iloc[index-1]) and previous<ma20.iloc[index-1]:pending="previous_close_below_ma20"
            if pending is not None:book.order_target(day,symbol,0,"open")
        holding_age=index-i
        if holding_age==60 and symbol in book.positions:
            pending=pending or "maximum_60_sessions"
            book.order_target(day,symbol,0,"close")
        book.mark_close(day)
        if symbol not in book.positions:
            result.update(status="closed",exit_date=str(day.date()),exit_reason=pending,
                          exit_price=float(book.trades.iloc[-1].price),exit_execution=book.trades.iloc[-1].execution)
            break
    net_pnl=float(book.equity.iloc[-1].total_value-1_000_000)
    result.update(net_pnl=net_pnl,net_return=net_pnl/entry_cost,account_return=net_pnl/1_000_000,
                  holding_sessions=int(len(book.equity)),fees=float(book.fees_ledger.total_fees.sum()) if not book.fees_ledger.empty else 0,
                  rejections=book.rejections.reason.value_counts().to_dict() if not book.rejections.empty else {})
    if symbol in book.positions:result["status"]="open"
    return result,book


def load_evaluation_market(private):
    market=support.Market(ResearchDataStore())
    symbols={c["symbol"] for c in private["cases"]}
    aliases={old for old,new in market.identity_mappings.items() if new in symbols}
    columns=["symbol","trade_date","open","high","low","close","adj_open","adj_close","volume","money","paused","is_st","state_known"]
    manifest=market.store.read_manifest("price_liquidity_panel")
    frames=[pd.read_parquet(market.store.root/r["path"],columns=columns,
            filters=[("symbol","in",sorted(symbols|aliases))]) for r in manifest["data_files"]]
    frame=pd.concat(frames,ignore_index=True)
    frame,_,_=support.normalize_identities(frame,market.master)
    market.review_frames={s:g.sort_values("trade_date").reset_index(drop=True) for s,g in frame.groupby("symbol",observed=True)}
    return market


def evaluate(prepared,decision_file,output=None):
    # 决策必须先完整验证并落锁，再导入任何未来价格/执行账本。
    lock=lock_decisions(prepared,decision_file)
    private_dir=prepare_result_directory(None,experiment=EXPERIMENT,repo_root=ROOT)
    private=json.loads((private_dir/"private_mapping.json").read_text())
    if private["fingerprint"]!=lock["case_fingerprint"] or case_fingerprint(private["cases"])!=lock["case_fingerprint"]:
        raise ValueError("private mapping changed after preparation")
    packets=json.loads((Path(prepared)/"blind_cases.json").read_text())
    packet_by_id={p["case_id"]:p for p in packets}
    decisions={d["case_id"]:d for d in lock["decisions"]}
    market=load_evaluation_market(private)
    # 此前已落锁；实际输入前缀须仍与actor所见逐案相同，不能静默换身份或数据版本。
    for case in private["cases"]:
        prices=market.review_frames[case["symbol"]]
        matches=np.flatnonzero(pd.to_datetime(prices.trade_date).eq(pd.Timestamp(case["signal_date"])).to_numpy())
        if len(matches)!=1:raise ValueError("observation identity missing or duplicated")
        actual=visible_packet(case["case_id"],prices,int(matches[0]),{})
        expected=packet_by_id[case["case_id"]]
        if actual["bars"]!=expected["bars"] or actual["features"]!=expected["features"]:
            raise ValueError("actual historical prefix differs from the locked review packet")
    output=prepare_result_directory(output,experiment=EXPERIMENT+"-evaluation",repo_root=ROOT)
    results={"mechanical":[],"ai":[]}
    raw=output/"raw";raw.mkdir(exist_ok=True)
    for case in private["cases"]:
        for arm in results:
            result,book=evaluate_case(market,case,packet_by_id[case["case_id"]],should_trade(decisions[case["case_id"]],arm))
            result["arm"]=arm;result["decision"]=decisions[case["case_id"]]["decision"]
            results[arm].append(result)
            if book is not None:
                ledgers={"orders":book.orders}
                if result["filled"]:ledgers.update(trades=book.trades,equity=book.equity,cash=book.cash_ledger,corporate_actions=book.corporate_actions)
                for label,frame in ledgers.items():
                    if not frame.empty:
                        frame.assign(case_id=case["case_id"],arm=arm).to_csv(raw/f'{case["case_id"]}-{arm}-{label}.csv.gz',index=False,compression="gzip")
    metrics={arm:case_summary(rows) for arm,rows in results.items()}
    pairs=[]
    for mechanical,ai in zip(results["mechanical"],results["ai"]):
        valid=mechanical["account_return"] is not None and ai["account_return"] is not None
        pairs.append({"case_id":mechanical["case_id"],"mechanical_account_return":mechanical["account_return"],
                      "ai_account_return":ai["account_return"],"difference":ai["account_return"]-mechanical["account_return"] if valid else None})
    write_json(output/"metrics.json",metrics)
    write_json(output/"review_lock.json",{key:lock[key] for key in
        ("visible_pack_sha256","protocol_sha256","decision_sha256","locked_before_future_evaluation")})
    write_json(output/"case_results.json",results)
    pd.DataFrame([r for rows in results.values() for r in rows]).to_csv(raw/"case_results.csv",index=False)
    pd.DataFrame(pairs).to_csv(raw/"paired_account_returns.csv",index=False)
    assets=output/"assets";assets.mkdir(exist_ok=True)
    with gzip.open(assets/"review_packets.json.gz","wt",encoding="utf-8") as handle:
        json.dump(packets,handle,ensure_ascii=False,allow_nan=False)
    for page in range(1,5):
        shutil.copyfile(Path(prepared)/f"blind-sheet-{page:02d}.png",assets/f"blind-sheet-{page:02d}.png")
    metadata={"experiment":EXPERIMENT,"phase":"evaluated-after-decision-lock","source":local_code_source([Path(__file__),STUDY/"protocol.json",Path(decision_file),STUDY.parent/"run_study.py"],repo_root=ROOT),
        "seed":SEED,"case_count":len(packets),"decision_sha256":lock["decision_sha256"],
        "visible_pack_sha256":lock["visible_pack_sha256"],"protocol":json.loads((STUDY/"protocol.json").read_text()),
        "metrics":metrics,"inputs":[input_summary(name,market.store.read_manifest(name)) for name in
            ("price_liquidity_panel","fundamentals_pit","security_master","corporate_actions","benchmark_total_return")],
        "limitations":["historical anonymized chart pilot; no portfolio annualization; not a verified prospective test",
                        "unverified financial performance values not supplied to the actor; no consensus surprise or intraday tape"]}
    write_result_manifest(output,metadata,repo_root=ROOT)
    print("EVALUATED "+str(output),flush=True)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("prepare");p.add_argument("--output",type=Path)
    l=sub.add_parser("lock");l.add_argument("--prepared",type=Path,required=True);l.add_argument("--decisions",type=Path,required=True)
    e=sub.add_parser("evaluate");e.add_argument("--prepared",type=Path,required=True);e.add_argument("--decisions",type=Path,required=True);e.add_argument("--output",type=Path)
    args=parser.parse_args()
    def reject_network(instance,address):raise RuntimeError("offline AI chart pilot forbids IP network access")
    socket.socket.connect=reject_network
    if args.command=="prepare":prepare(args.output)
    elif args.command=="lock":lock_decisions(args.prepared,args.decisions);print("DECISIONS LOCKED")
    else:evaluate(args.prepared,args.decisions,args.output)


if __name__=="__main__":main()
