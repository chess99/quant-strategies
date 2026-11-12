"""银行历史成员及公告日财务代理输入；不把盈利代理称为资产质量。"""

from dataclasses import dataclass, field
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from quant_research.data.store import sha256_file
from quant_research.paths import data_path


FINANCIAL_COLUMNS = [
    "symbol", "report_date", "notice_date", "update_date", "is_annual",
    "fiscal_year", "fiscal_quarter", "revision_sequence", "roe", "parent_net_profit",
    "basic_eps", "total_equity", "quality_grade",
]

SPECIAL_FIELD_MAP = {
    "NONPERLOAN": "npl_ratio",
    "BLDKBBL": "provision_coverage",
    "HXYJBCZL": "cet1_ratio",
    "NEWCAPITALADER": "capital_adequacy_ratio",
    "FIRST_ADEQUACY_RATIO": "tier1_ratio",
    "NET_INTEREST_MARGIN": "net_interest_margin",
    "NET_INTEREST_SPREAD": "net_interest_spread",
    "OVERDUE_LOANS": "overdue_loans",
    "GROSSLOANS": "gross_loans",
    "NON_PERFORMING_LOAN": "nonperforming_loans",
    "LOAN_PROVISION_RATIO": "loan_provision_ratio",
    "BPS": "reported_bps",
}


@dataclass
class BankInputs:
    industry: pd.DataFrame
    master: pd.DataFrame
    financials: pd.DataFrame
    valuation: pd.DataFrame
    corporate_actions: pd.DataFrame
    audit: dict
    bank_special: pd.DataFrame = field(default_factory=pd.DataFrame)


def _dates(frame, columns):
    frame = frame.copy()
    for column in columns:
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors="coerce").dt.normalize()
    return frame


def bank_symbols_on(industry, master, observation_date, min_listing_days=0):
    """观察日历史银行集合，不使用当前成员倒推过去。"""
    date = pd.Timestamp(observation_date).normalize()
    history = _dates(industry, ["start_date", "end_date"])
    members = history[
        history.classification.eq("sw_l1")
        & history.industry_code.astype(str).eq("480000")
        & history.start_date.le(date)
        & history.end_date.ge(date)
    ]
    securities = _dates(master, ["listing_date", "delisting_date"])
    allowed = securities[
        securities.asset_type.eq("stock")
        & securities.listing_date.le(date - pd.Timedelta(days=min_listing_days))
        & (securities.delisting_date.isna() | securities.delisting_date.ge(date))
    ]
    return sorted(set(members.symbol).intersection(allowed.symbol))


def financial_snapshot(financials, observation_date, symbols=None):
    """只用已公告记录计算年报ROE与盈利持续性代理。

    ``roe`` 是供应商年报加权ROE的百分数，绝不以单季度ROE乘四。
    三年窗口必须是连续的最近三个财年；缺年不跨过缺口凑数。
    """
    date = pd.Timestamp(observation_date).normalize()
    frame = _dates(financials, ["report_date", "notice_date", "update_date"])
    frame = frame[frame.notice_date.le(date) & frame.report_date.le(date)].copy()
    if symbols is not None:
        frame = frame[frame.symbol.isin(symbols)]
    sort_columns = [c for c in ["symbol", "report_date", "notice_date", "update_date",
                               "revision_sequence"] if c in frame]
    frame = frame.sort_values(sort_columns).drop_duplicates(["symbol", "report_date"], keep="last")
    records = []
    for symbol, history in frame.groupby("symbol", sort=True):
        history = history.sort_values("report_date")
        latest = history.iloc[-1]
        annuals = history[history.is_annual.astype(bool)].copy()
        record = {
            "symbol": symbol,
            "latest_report_date": latest.report_date,
            "latest_notice_date": latest.notice_date,
            "latest_profit_growth_yoy": np.nan,
            "annual_report_date": pd.NaT,
            "annual_notice_date": pd.NaT,
            "annual_roe": np.nan,
            "annual_roe_3y_mean": np.nan,
            "annual_roe_3y_min": np.nan,
            "annual_roe_count": 0,
            "annual_parent_net_profit": np.nan,
            "annual_basic_eps": np.nan,
            "annual_profit_growth": np.nan,
            "financial_notice_date": latest.notice_date,
            "proxy_quality": True,
        }
        consumed = [latest.notice_date]
        previous_date = latest.report_date - pd.DateOffset(years=1)
        previous = history[history.report_date.eq(previous_date)]
        if len(previous):
            denominator = previous.iloc[-1].parent_net_profit
            if pd.notna(denominator) and denominator > 0:
                record["latest_profit_growth_yoy"] = latest.parent_net_profit / denominator - 1
            consumed.append(previous.iloc[-1].notice_date)
        if len(annuals):
            annual = annuals.iloc[-1]
            record.update({
                "annual_report_date": annual.report_date,
                "annual_notice_date": annual.notice_date,
                "annual_roe": annual.roe,
                "annual_parent_net_profit": annual.parent_net_profit,
                "annual_basic_eps": annual.basic_eps,
            })
            consumed.append(annual.notice_date)
            latest_year = annual.report_date.year
            window = annuals[annuals.report_date.dt.year.isin(range(latest_year - 2, latest_year + 1))]
            valid_roe = pd.to_numeric(window.roe, errors="coerce").dropna()
            record["annual_roe_count"] = int(len(valid_roe))
            if len(window) == 3 and len(valid_roe) == 3:
                record["annual_roe_3y_mean"] = float(valid_roe.mean())
                record["annual_roe_3y_min"] = float(valid_roe.min())
                consumed.extend(window.notice_date.tolist())
            prior_annual = annuals[annuals.report_date.dt.year.eq(latest_year - 1)]
            if len(prior_annual):
                denominator = prior_annual.iloc[-1].parent_net_profit
                if pd.notna(denominator) and denominator > 0:
                    record["annual_profit_growth"] = annual.parent_net_profit / denominator - 1
                consumed.append(prior_annual.iloc[-1].notice_date)
        record["financial_notice_date"] = max(consumed)
        records.append(record)
    return pd.DataFrame(records)


def valuation_snapshot(valuation, observation_date, max_age_days=7):
    """最新可见估值；对长期停牌或缺失值不无限前填。"""
    date = pd.Timestamp(observation_date).normalize()
    frame = _dates(valuation, ["trade_date"])
    frame = frame[
        frame.trade_date.le(date)
        & frame.trade_date.ge(date - pd.Timedelta(days=max_age_days))
    ]
    return frame.sort_values(["symbol", "trade_date"]).drop_duplicates("symbol", keep="last").reset_index(drop=True)


def trailing_dividend_per_share(corporate_actions, observation_date, days=365):
    """已生效现金分红，按观察日股份单位调整送转；不包含未来实施事件。"""
    date = pd.Timestamp(observation_date).normalize()
    frame = _dates(corporate_actions, ["action_date"])
    frame = frame[frame.action_date.le(date)]
    dividends = frame[
        frame.action_type.eq("cash_dividend")
        & frame.action_date.gt(date - pd.Timedelta(days=days))
    ]
    result = {}
    for symbol, cash_events in dividends.groupby("symbol", sort=True):
        share_events = frame[
            frame.symbol.eq(symbol) & frame.share_multiplier.notna()
            & frame.share_multiplier.gt(0)
        ]
        amount = 0.0
        for cash in cash_events.itertuples(index=False):
            multiplier = share_events.loc[
                share_events.action_date.ge(cash.action_date), "share_multiplier"
            ].prod()
            if pd.notna(cash.cash_per_share):
                amount += float(cash.cash_per_share) / float(multiplier)
        result[symbol] = amount
    return pd.Series(result, name="trailing_dividend_per_share", dtype=float)


def normalize_bank_special(symbol, rows):
    """东方财富银行专用字段；比率保留原百分数单位，缺项保持空值。"""
    frame = pd.DataFrame(rows).rename(columns={
        "REPORT_DATE": "report_date", "NOTICE_DATE": "notice_date",
        "UPDATE_DATE": "update_date", **SPECIAL_FIELD_MAP,
    })
    for column in ["report_date", "notice_date", "update_date", *SPECIAL_FIELD_MAP.values()]:
        if column not in frame:
            frame[column] = np.nan
    frame["symbol"] = symbol
    frame = _dates(frame, ["report_date", "notice_date", "update_date"])
    for column in SPECIAL_FIELD_MAP.values():
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame[frame.notice_date.notna() & frame.report_date.notna()]
    frame = frame[frame.notice_date.ge(frame.report_date)]
    frame["source"] = "eastmoney/RPT_F10_FINANCE_MAINFINADATA/ALL"
    frame["quality_grade"] = "B"
    return frame[["symbol", "report_date", "notice_date", "update_date",
                  *SPECIAL_FIELD_MAP.values(), "source", "quality_grade"]].sort_values(
        ["symbol", "report_date", "notice_date", "update_date"]
    ).drop_duplicates(["symbol", "report_date", "notice_date"], keep="last").reset_index(drop=True)


def special_snapshot(bank_special, observation_date, max_report_age_days=550):
    """每个指标取最新可见非空披露，并保留各自报告/公告日供审计。"""
    if bank_special.empty:
        return pd.DataFrame(columns=["symbol", *SPECIAL_FIELD_MAP.values()])
    date = pd.Timestamp(observation_date).normalize()
    frame = _dates(bank_special, ["report_date", "notice_date", "update_date"])
    frame = frame[frame.notice_date.le(date) & frame.report_date.le(date)
                  & frame.report_date.ge(date - pd.Timedelta(days=max_report_age_days))]
    frame = frame.sort_values([c for c in ["symbol", "report_date", "notice_date", "update_date"] if c in frame])
    frame = frame.drop_duplicates(["symbol", "report_date"], keep="last")
    records = []
    for symbol, history in frame.groupby("symbol", sort=True):
        record = {"symbol": symbol}
        for metric in SPECIAL_FIELD_MAP.values():
            available = history[history[metric].notna()] if metric in history else pd.DataFrame()
            record[metric] = available.iloc[-1][metric] if len(available) else np.nan
            record[f"{metric}_report_date"] = available.iloc[-1].report_date if len(available) else pd.NaT
            record[f"{metric}_notice_date"] = available.iloc[-1].notice_date if len(available) else pd.NaT
        records.append(record)
    return pd.DataFrame(records)


def fetch_bank_special_inputs(symbols, output, workers=4):
    """有限银行池公开指标下载；独立目录保留原始响应，不覆盖通用财务缓存。"""
    import requests
    from concurrent.futures import ThreadPoolExecutor

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    def fetch(symbol):
        path = output / f"{symbol}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            return normalize_bank_special(symbol, payload["rows"])
        params = {"type": "RPT_F10_FINANCE_MAINFINADATA", "sty": "ALL",
                  "filter": f'(SECUCODE="{symbol[2:]}.{symbol[:2]}")', "p": 1, "ps": 200,
                  "sr": -1, "st": "REPORT_DATE", "source": "HSF10", "client": "PC"}
        response = requests.get("https://datacenter.eastmoney.com/securities/api/data/get",
                                params=params, timeout=30)
        response.raise_for_status()
        body = response.json()
        if not body.get("success"):
            raise RuntimeError(f"{symbol}: {body.get('message')}")
        result = body.get("result") or {}
        if int(result.get("pages") or 1) > 1:
            raise RuntimeError(f"{symbol}: more than 200 rows, refusing truncated history")
        rows = result.get("data") or []
        payload = {"symbol": symbol, "fetched_at": datetime.now(timezone.utc).isoformat(),
                   "provider": "eastmoney/RPT_F10_FINANCE_MAINFINADATA/ALL", "rows": rows}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return normalize_bank_special(symbol, rows)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        frames = list(executor.map(fetch, list(symbols)))
    combined = pd.concat(frames, ignore_index=True)
    combined.to_parquet(output / "bank_special.parquet", index=False)
    return combined


def taxable_bonus_rows(rows):
    records = []
    for row in rows:
        ratio = pd.to_numeric(row.get("BONUS_RATIO"),errors="coerce")
        date = pd.to_datetime(row.get("EX_DIVIDEND_DATE"),errors="coerce")
        if row.get("ASSIGN_PROGRESS")!="实施分配" or pd.isna(date) or not ratio>0:
            continue
        code = str(row["SECURITY_CODE"]).zfill(6)
        symbol = ("SH" if code.startswith("6") else "SZ")+code
        records.append({"symbol":symbol,"action_date":date.normalize(),
                        "taxable_stock_dividend_per_old_share":float(ratio)/10})
    return pd.DataFrame(records,columns=["symbol","action_date","taxable_stock_dividend_per_old_share"])


def load_bank_inputs(root=None, bank_special_path=None):
    """读取本地银行输入；root为quant-research数据目录，不下载或改写缓存。"""
    root = Path(root) if root is not None else data_path("quant-research")
    normalized = root / "normalized"
    all_industry = ds.dataset(normalized / "industry_membership", format="parquet", partitioning=None)
    industry = all_industry.to_table(
        filter=(ds.field("classification") == "sw_l1") & (ds.field("industry_code") == "480000")
    ).to_pandas()
    industry = _dates(industry, ["start_date", "end_date", "observed_date"])
    symbols = sorted(industry.symbol.unique())
    master = pd.read_parquet(normalized / "security_master/data.parquet")
    master = _dates(master[master.symbol.isin(symbols)], ["start_date", "end_date", "listing_date", "delisting_date"])
    files = [normalized / "security_master/data.parquet", normalized / "corporate_actions/data.parquet"]
    financial_frames, valuation_frames = [], []
    missing = {"fundamentals_pit": [], "daily_valuation": []}
    for symbol in symbols:
        industry_path = normalized / "industry_membership" / f"symbol={symbol}" / "data.parquet"
        if industry_path.exists():
            files.append(industry_path)
        for dataset, frames in [("fundamentals_pit", financial_frames), ("daily_valuation", valuation_frames)]:
            path = normalized / dataset / f"symbol={symbol}" / "data.parquet"
            if not path.exists():
                missing[dataset].append(symbol)
                continue
            frames.append(pd.read_parquet(path, columns=FINANCIAL_COLUMNS if dataset == "fundamentals_pit" else None))
            files.append(path)
    financials = _dates(pd.concat(financial_frames, ignore_index=True), ["report_date", "notice_date", "update_date"])
    valuation = _dates(pd.concat(valuation_frames, ignore_index=True), ["trade_date"])
    corporate_actions = pd.read_parquet(normalized / "corporate_actions/data.parquet")
    corporate_actions = _dates(corporate_actions[corporate_actions.symbol.isin(symbols)], ["action_date"])
    bonus_frames, bonus_files = [], []
    for path in sorted((root.parent/"downloads/corporate-actions").rglob("page-*.json")):
        body = json.loads(path.read_text())
        bonus = taxable_bonus_rows((body.get("result") or {}).get("data") or [])
        bonus = bonus[bonus.symbol.isin(symbols)]
        if len(bonus):
            bonus_frames.append(bonus)
            bonus_files.append(path)
    if not bonus_frames:
        raise ValueError("missing source records to distinguish taxable stock dividends")
    bonuses = pd.concat(bonus_frames).drop_duplicates(["symbol","action_date"])
    corporate_actions = corporate_actions.merge(bonuses,on=["symbol","action_date"],how="left")
    # 面值红股税基挂在同日现金事件上，避免送转事件再次计税。
    corporate_actions.loc[~corporate_actions.action_type.eq("cash_dividend"),
                          "taxable_stock_dividend_per_old_share"] = 0.
    files.extend(bonus_files)
    manifest_files = [root / "manifests" / f"{name}.json" for name in
                      ["industry_membership", "fundamentals_pit", "daily_valuation", "corporate_actions"]]
    files.extend(path for path in manifest_files if path.exists())
    audit = {
        "quality_mode": "proxy_quality",
        "bank_symbols_ever_in_history": symbols,
        "bank_count": len(symbols),
        "financial_rows": len(financials),
        "valuation_rows": len(valuation),
        "financial_report_start": str(financials.report_date.min().date()),
        "financial_notice_end": str(financials.notice_date.max().date()),
        "valuation_start": str(valuation.trade_date.min().date()),
        "valuation_end": str(valuation.trade_date.max().date()),
        "bank_total_equity_nonmissing": int(financials.total_equity.notna().sum()),
        "missing_partitions": missing,
        "bank_specific_fields": {name: False for name in ["npl_ratio", "provision_coverage", "cet1_ratio", "net_interest_margin"]},
        "limitations": [
            "年报加权ROE和利润持续性仅为盈利代理，不证明贷款资产质量或资本充足。",
            "银行通用资产负债表缓存为空，不能构建普通股权益桥或扣除永续债。",
            "供应商可能修订历史值，公告日约束不等同于严格历史版本数据。",
            "规范化公司行动按生效日记录，未保存全部银行实际付款日或权益登记日。",
            "银行成员按历史申万一级480000有效区间确定，不使用当前42家固定股票池。",
        ],
        "stock_dividend_tax_events": bonuses.assign(action_date=bonuses.action_date.astype(str)).to_dict("records"),
        "input_files": [{"path": str(path.relative_to(root)) if path.is_relative_to(root)
                         else str(Path("..")/path.relative_to(root.parent)), "bytes": path.stat().st_size,
                         "sha256": sha256_file(path)} for path in sorted(set(files))],
    }
    bank_special = pd.DataFrame()
    if bank_special_path is not None:
        path = Path(bank_special_path)
        bank_special = pd.read_parquet(path)
        bank_special = _dates(bank_special, ["report_date", "notice_date", "update_date"])
        def source_path(source):
            try:
                return str(source.resolve().relative_to(root.resolve()))
            except ValueError:
                return source.name
        audit["bank_special_input"] = {"path": source_path(path), "bytes": path.stat().st_size,
                                       "sha256": sha256_file(path)}
        audit["bank_special_source_files"] = [
            {"path": source_path(source), "bytes": source.stat().st_size,
             "sha256": sha256_file(source)}
            for source in sorted(path.parent.glob("*.json"))
            if source.stem in set(symbols)
        ]
        audit["bank_specific_fields"] = {
            metric: bool(bank_special[metric].notna().any())
            for metric in ["npl_ratio", "provision_coverage", "cet1_ratio", "net_interest_margin"]
        }
        audit["bank_special_rows"] = len(bank_special)
        audit["bank_special_coverage"] = {
            metric: int(bank_special[metric].notna().sum()) for metric in SPECIAL_FIELD_MAP.values()
        }
        audit["quality_mode"] = "proxy_quality_plus_bank_metrics"
        audit["limitations"][0] = "专用不良、拨备与资本指标来自可修订公开源，不能穿透或保证贷款真实回收。"
        calendar_path = normalized / "trading_calendar/data.parquet"
        calendar = pd.DatetimeIndex(pd.read_parquet(calendar_path).trade_date).sort_values()
        starts = pd.Series(valuation.trade_date.drop_duplicates().sort_values())
        quarterly_starts = starts.groupby(starts.dt.to_period("Q")).min()
        coverage = []
        for execution_date in quarterly_starts:
            prior = calendar[calendar < execution_date]
            if len(prior) == 0:
                continue
            observation_date = prior[-1]
            members = bank_symbols_on(industry, master, observation_date)
            snapshot = special_snapshot(bank_special, observation_date)
            snapshot = snapshot[snapshot.symbol.isin(members)]
            metrics = ["npl_ratio", "provision_coverage", "cet1_ratio", "net_interest_margin"]
            coverage.append({
                "execution_date": str(execution_date.date()),
                "observation_date": str(observation_date.date()),
                "historical_bank_count": len(members),
                **{metric: int(snapshot[metric].notna().sum()) for metric in metrics},
                "all_three_quality_metrics": int(snapshot[metrics[:3]].notna().all(axis=1).sum()),
            })
        audit["bank_special_quarterly_coverage"] = coverage
    return BankInputs(industry, master, financials, valuation, corporate_actions, audit, bank_special)
