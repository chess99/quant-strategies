"""本机日频价量研究面板与可重复的特征计算。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .contracts import DatasetManifest, QualityGrade
from .store import sha256_file
from ..paths import data_path


def read_qlib_daily(root, symbol, calendar):
    root = Path(root)
    fields = ("open", "high", "low", "close", "volume", "amount", "factor")
    values = {}
    interval = None
    for field in fields:
        path = root / "features" / symbol.lower() / f"{field}.day.bin"
        raw = np.fromfile(path, dtype="<f4")
        if len(raw) < 2 or not np.isfinite(raw[0]) or int(raw[0]) != raw[0]:
            raise ValueError(f"invalid Qlib header: {path}")
        start = int(raw[0])
        current = (start, len(raw) - 1)
        if interval is not None and current != interval:
            raise ValueError(f"field interval mismatch: {symbol}")
        if start < 0 or start + len(raw) - 1 > len(calendar):
            raise ValueError(f"feature exceeds calendar: {symbol}")
        interval = current
        values[field] = raw[1:].astype(float)
    frame = pd.DataFrame(values)
    frame.insert(0, "trade_date", calendar[interval[0] : sum(interval)])
    frame.insert(0, "symbol", symbol)
    return frame


def compute_symbol_features(prices, valuation, turnover, state, calendar, listing_date, industry):
    frame = prices.sort_values("trade_date").set_index("trade_date").copy()
    dates = pd.DatetimeIndex(frame.index)
    factor = frame.factor.where(frame.factor > 0)
    result = pd.DataFrame(index=dates)
    result["symbol"] = str(frame.symbol.iloc[0])
    symbol = str(frame.symbol.iloc[0])
    result["code"] = symbol[2:] + (".XSHG" if symbol.startswith("SH") else ".XSHE")
    result["adj_open"] = frame.open
    result["adj_close"] = frame.close
    for field in ("open", "high", "low", "close"):
        result[field] = (frame[field] / factor).round(2)
    result["volume"] = (frame.volume * factor * 100).round()
    result["money"] = frame.amount * 1000
    value = (
        valuation.set_index("trade_date").reindex(dates)
        if not valuation.empty
        else pd.DataFrame(index=dates)
    )
    reported = (
        turnover.set_index("trade_date").reindex(dates)
        if not turnover.empty
        else pd.DataFrame(index=dates)
    )
    cap = value.get("circulating_market_cap", pd.Series(np.nan, index=dates)).copy()
    fallback = reported.get("circulating_market_cap", pd.Series(np.nan, index=dates))
    result["cap_source"] = np.where(cap.notna(), 1, np.where(fallback.notna(), 2, 0)).astype("int8")
    cap = cap.fillna(fallback)
    result["cap_lag"] = cap.shift(1)
    shares = value.get("circulating_shares", pd.Series(np.nan, index=dates))
    reconstructed = result.volume / shares.where(shares > 0) * 100
    direct = reported.get("turn", pd.Series(np.nan, index=dates))
    turn = direct.where(direct >= 0).fillna(reconstructed)
    result["turn_source"] = np.where(
        direct.notna(), 1, np.where(reconstructed.notna(), 2, 0)
    ).astype("int8")
    result["turn_cv"] = turn.rolling(20, min_periods=20).std(ddof=1) / turn.rolling(
        20, min_periods=20
    ).mean().replace(0, np.nan)
    daily_return = frame.close.pct_change(fill_method=None)
    # 日期当时已可观察的异常标记；不据未来异常永久剔除证券。
    healthy = daily_return.abs().le(0.40) | daily_return.isna()
    result["amihud"] = (
        (daily_return.abs() / result.money.where(result.money > 0))
        .where(healthy)
        .rolling(20, min_periods=20)
        .mean()
    )
    result["amount_med20"] = result.money.rolling(20, min_periods=20).median()
    result["ovm"] = (frame.open / frame.close.shift(1) - 1).rolling(5, min_periods=5).mean()
    result["mom21"] = frame.close / frame.close.shift(21) - 1
    market = state.set_index("trade_date").reindex(dates)
    for field in ("paused", "is_st", "high_limit", "low_limit", "buy_blocked", "sell_blocked"):
        result[field] = market[field]
    known = market[["status_quality", "st_quality", "limit_quality"]].isin(["A", "B"]).all(axis=1)
    result["state_known"] = known
    up = pd.to_numeric(market.high_limit, errors="coerce")
    hits = pd.Series(
        np.where(up.notna() & up.gt(0), result.high.ge(up * 0.999).astype(float), np.nan),
        index=dates,
    )
    result["limit_freq"] = hits.rolling(20, min_periods=20).mean()
    listed_position = calendar.searchsorted(pd.Timestamp(listing_date), side="left")
    listed = (calendar.get_indexer(dates) - listed_position) >= 119
    legal = listed & market.is_st.eq(False).fillna(False).to_numpy() & known.to_numpy()
    result["eligible"] = (
        legal
        & ~market.paused.fillna(True).to_numpy()
        & result.amount_med20.ge(20_000_000).to_numpy()
        & result.money.gt(0).to_numpy()
        & result.close.gt(0).to_numpy()
    )
    result["tradable"] = (
        result.eligible & result.close.gt(result.low_limit) & result.close.lt(result.high_limit)
    )
    result["industry"] = "UNK"
    if not industry.empty:
        for row in industry.sort_values("start_date").itertuples(index=False):
            active = (dates >= pd.Timestamp(row.start_date)) & (dates <= pd.Timestamp(row.end_date))
            result.loc[active, "industry"] = str(row.industry_code)
    result["previous_reference_close"] = market.previous_raw_close
    result.index.name = "trade_date"
    return result.reset_index()


def build_local_panel(store, *, start="2014-01-01", end=None):
    root = data_path("qlib/cn_data")
    calendar = pd.DatetimeIndex(
        pd.to_datetime((root / "calendars/day.txt").read_text().splitlines())
    )
    end = pd.Timestamp(end or calendar[-1])
    master = store.read_parquet("security_master")
    stocks = master[
        master.symbol.str.startswith(("SH60", "SZ00"))
        & master.asset_type.eq("stock")
        & master.end_date.ge(pd.Timestamp(start))
    ]
    industry = store.read_symbol_partitions("industry_membership", stocks.symbol, strict=False)
    industry = industry[industry.classification.eq("sw_l1")]
    by_industry = {symbol: group for symbol, group in industry.groupby("symbol")}
    frames = []
    failures = []
    for count, row in enumerate(stocks.itertuples(index=False), 1):
        symbol = row.symbol
        try:
            prices = read_qlib_daily(root, symbol, calendar)
            prices = prices[
                (prices.trade_date >= pd.Timestamp(start) - pd.Timedelta(days=365))
                & (prices.trade_date <= end)
            ]
            if prices.empty:
                continue
            state = store.read_symbol_partitions("daily_market_state", [symbol])
            try:
                valuation = store.read_symbol_partitions("daily_valuation", [symbol])
            except FileNotFoundError:
                valuation = pd.DataFrame()
            try:
                turnover = store.read_symbol_partitions("daily_turnover", [symbol])
            except FileNotFoundError:
                turnover = pd.DataFrame()
            # 原始按证券表可能没有该证券，读取器返回空表。
            panel = compute_symbol_features(
                prices,
                valuation,
                turnover,
                state,
                calendar,
                row.listing_date,
                by_industry.get(symbol, pd.DataFrame()),
            )
            panel = panel[(panel.trade_date >= pd.Timestamp(start)) & (panel.trade_date <= end)]
            frames.append(panel)
        except Exception as exc:
            failures.append({"symbol": symbol, "error": str(exc)})
        if count % 250 == 0:
            print(f"local features: {count}/{len(stocks)}", flush=True)
    if not frames:
        raise RuntimeError("no local features could be built")
    panel = pd.concat(frames, ignore_index=True)
    del frames
    panel["industry"] = panel.industry.astype("category")
    panel["symbol"] = panel.symbol.astype("category")
    panel["code"] = panel.code.astype("category")
    groups = panel.groupby(["trade_date", "industry"], observed=True)["mom21"]
    panel["irm"] = (panel.mom21 - groups.transform("mean")).where(
        groups.transform("count").ge(5) & panel.industry.ne("UNK")
    )
    panel["observation_date"] = panel.trade_date
    panel["feature_available_on"] = panel.trade_date + pd.Timedelta(hours=15)
    lag_map = pd.Series(calendar[:-1], index=calendar[1:])
    panel["cap_observation_date"] = panel.trade_date.map(lag_map)
    panel = panel.sort_values(["trade_date", "code"]).reset_index(drop=True)
    artifacts = []
    for year, group in panel.groupby(panel.trade_date.dt.year, sort=True):
        artifact = store.write_parquet(
            "price_liquidity_panel", group, filename=f"year={year}/data.parquet"
        )
        artifact["partition_values"] = {"year": int(year)}
        artifacts.append(artifact)
    sources = []
    for name in (
        "security_master",
        "daily_valuation",
        "daily_turnover",
        "daily_market_state",
        "industry_membership",
        "corporate_actions",
    ):
        path = store.manifest_path(name)
        sources.append(
            {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        )
    coverage = panel.groupby(panel.trade_date.dt.year).agg(
        rows=("symbol", "size"), eligible=("eligible", "sum"), known_state=("state_known", "sum")
    )
    manifest = DatasetManifest(
        schema_version=1,
        dataset="price_liquidity_panel",
        provider="local-public-source-assembly",
        quality_grade=QualityGrade.C,
        row_count=len(panel),
        columns=list(panel.columns),
        data_files=artifacts,
        source_files=sources,
        date_range={
            "start": str(panel.trade_date.min().date()),
            "end": str(panel.trade_date.max().date()),
        },
        primary_key=["symbol", "trade_date"],
        partitioning={"style": "hive", "columns": ["year"]},
        coverage={
            "symbols": int(panel.symbol.nunique()),
            "by_year": coverage.reset_index().to_dict("records"),
        },
        failures=failures,
        limitations=[
            "流通市值和换手优先使用同日公开历史记录，缺失值不以后来的股本回填。",
            "历史行业采用申万一级有效区间，属于本地研究数据版本；不宣称与平台证监会行业分组完全相同。",
            "供应商历史数据可能修订，非严格vintage数据。",
        ],
        checks={
            "eligibility_requires_state_quality": "A_or_B",
            "duplicate_primary_keys": int(panel.duplicated(["symbol", "trade_date"]).sum()),
        },
    )
    store.write_manifest(manifest)
    return manifest
