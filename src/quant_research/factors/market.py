"""单证券原始市场输入：保留请求日网格，不计算收益、TRI或交易准入。

Qlib单位合同为原价=normalized/factor（人民币分精度），原始股数=
volume*factor*100，成交额=amount*1000。调用者必须独立确认普通A股/CNY身份；
本读取器不靠证券前缀推断身份，也不以普通持有人送转倍率重写行情单位。
日线及当日上下文采用16:00上海时区B级批处理假设，不是历史vintage认证。
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from weakref import WeakKeyDictionary

import numpy as np
import pandas as pd

from quant_research.data.research_panel import read_qlib_daily
from quant_research.data.security_master import normalize_symbol
from quant_research.data.store import sha256_file


TIMEZONE = "Asia/Shanghai"
QLIB_FIELDS = ("open", "high", "low", "close", "volume", "amount", "factor")
DATA_COLUMNS = {
    "daily_valuation": ("symbol", "trade_date", "market_cap", "circulating_market_cap",
                        "total_shares", "circulating_shares", "source", "quality_grade"),
    "daily_turnover": ("symbol", "trade_date", "turn", "circulating_shares", "circulating_market_cap"),
    "daily_market_state": ("symbol", "trade_date", "paused", "is_st", "high_limit", "low_limit",
        "no_price_limit", "status_source", "status_quality", "st_source", "st_quality",
        "limit_source", "limit_quality", "source"),
    "industry_membership": ("symbol", "classification", "industry_code", "start_date", "end_date",
                            "source", "quality_grade"),
    "security_master": ("symbol", "listing_date", "asset_type", "source", "quality_grade"),
}
_MANIFEST_CACHE = WeakKeyDictionary()


@dataclass(frozen=True)
class SymbolMarketInputs:
    bars: pd.DataFrame
    context: pd.DataFrame
    source_audit: dict


def _symbol(value):
    text = str(value).strip().upper()
    if re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", text):
        text = text[7:] + text[:6]
    return normalize_symbol(text)


def _day(value, name):
    if isinstance(value, (bool, int, float, np.number)):
        raise ValueError(name + " requires an explicit date-only value")
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError(name + " requires a date-only value")
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(TIMEZONE).tz_localize(None)
    if stamp != stamp.normalize():
        raise ValueError(name + " must be date-only")
    return stamp


def _dates(values, name):
    dates = pd.DatetimeIndex([_day(value, name) for value in values])
    if dates.has_duplicates or not dates.is_monotonic_increasing or dates.empty:
        raise ValueError(name + " must be a nonempty unique increasing calendar")
    return dates


def _manifest_index(store, dataset):
    """同一store轻量复用清单与分区索引；清单替换/修改后自动失效。"""
    path = store.manifest_path(dataset)
    try:
        stat = path.stat()
    except FileNotFoundError:
        _MANIFEST_CACHE.setdefault(store, {}).pop(dataset, None)
        return None
    tag = (str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
    cache = _MANIFEST_CACHE.setdefault(store, {})
    if dataset in cache and cache[dataset]["tag"] == tag:
        return cache[dataset]
    manifest = store.read_manifest(dataset)
    digest = sha256_file(path)
    end = path.stat()
    if (end.st_dev, end.st_ino, end.st_mtime_ns, end.st_size) != tag[1:]:
        raise ValueError("manifest changed during read: " + dataset)
    shared, symbols = [], {}
    for item in manifest["data_files"]:
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe declared dataset path")
        by_path = next((part[7:] for part in relative.parts if part.startswith("symbol=")), None)
        by_metadata = item.get("partition_values", {}).get("symbol")
        if by_path is not None and by_metadata is not None and _symbol(by_path) != _symbol(by_metadata):
            raise ValueError("declared partition symbol identities disagree")
        hint = by_metadata if by_metadata is not None else by_path
        if hint is None:
            shared.append((item, False))
        else:
            symbols.setdefault(_symbol(hint), []).append((item, True))
    entry = dict(tag=tag, manifest=manifest, sha256=digest, shared=shared, symbols=symbols)
    cache[dataset] = entry
    return entry


def _read(store, dataset, symbol):
    """只读取清单声明的匹配分区或共享表；分区SHA从不缓存跳过。"""
    columns = DATA_COLUMNS[dataset]
    empty = pd.DataFrame(columns=columns)
    entry = _manifest_index(store, dataset)
    if entry is None:
        return empty, dict(status="missing_manifest", verified_files=[])
    manifest = entry["manifest"]
    audit = dict(status="verified", manifest_sha256=entry["sha256"],
        manifest_quality_grade=manifest.get("quality_grade"),
        provider=manifest.get("provider"), verified_files=[])
    selected = entry["shared"] + entry["symbols"].get(symbol, [])
    if not selected:
        audit["status"] = "missing_declared_symbol_partition"
        return empty, audit
    frames = []
    declared_columns = manifest.get("columns", [])
    needed = [name for name in columns if name in declared_columns]
    if "symbol" not in needed:
        raise ValueError("declared dataset is missing symbol identity")
    for item, partition in selected:
        path = (store.root / item["path"]).resolve()
        if not path.is_relative_to(store.root.resolve()) or not path.is_file():
            raise ValueError("declared dataset file is missing or outside its root: " + dataset)
        if sha256_file(path) != item.get("sha256"):
            raise ValueError("declared dataset SHA mismatch: " + dataset)
        frame = pd.read_parquet(path, columns=needed,
                                filters=None if partition else [("symbol", "=", symbol)])
        if not frame.symbol.astype(str).map(_symbol).eq(symbol).all():
            raise ValueError("declared dataset contains another partition security")
        if sha256_file(path) != item["sha256"]:
            raise ValueError("declared dataset changed during read: " + dataset)
        frames.append(frame)
        audit["verified_files"].append(dict(path=item["path"], sha256=item["sha256"]))
    frame = pd.concat(frames, ignore_index=True).reindex(columns=columns)
    frame["symbol"] = symbol
    audit["symbol_rows"] = len(frame)
    if dataset in {"daily_valuation", "daily_turnover", "daily_market_state"}:
        frame["trade_date"] = [_day(value, "trade_date") for value in frame.trade_date]
        if frame.trade_date.duplicated().any():
            raise ValueError("duplicate symbol/date in " + dataset)
    elif dataset == "security_master" and len(frame) > 1:
        raise ValueError("duplicate security master identity")
    return frame, audit


def _numeric(frame, field, dates, *, positive=False):
    raw = frame[field].reindex(dates) if field in frame else pd.Series(np.nan, index=dates)
    values = pd.to_numeric(raw, errors="coerce")
    return values.where(np.isfinite(values) & (values.gt(0) if positive else values.ge(0)))


def _boolean(series):
    return series.map(lambda value: bool(value) if isinstance(value, (bool, np.bool_)) else pd.NA).astype("boolean")


def read_symbol_market(symbol, *, store, qlib_root, calendar, start, end):
    """返回完整[start,end]日段的bars/context/source_audit，所有日期均不作准入筛选。

    calendar必须是二进制头所索引的完整provider交易日历，不是请求日期切片。
    context.turnover为比例；direct turn百分数优先，缺失用原始股数/同日流通股数。
    security_master仅提供上市年龄描述，不使用当前存续或退市日期删行。
    """
    symbol = _symbol(symbol)
    calendar = _dates(calendar, "calendar")
    start, end = _day(start, "start"), _day(end, "end")
    if start > end or start < calendar[0] or end > calendar[-1]:
        raise ValueError("requested dates must be ordered inside the supplied calendar")
    dates = calendar[(calendar >= start) & (calendar <= end)]
    root = Path(qlib_root)
    calendar_path = root / "calendars/day.txt"
    provider_calendar_sha = None
    if calendar_path.is_file():
        provider_calendar = _dates(pd.to_datetime(calendar_path.read_text().splitlines()), "provider calendar")
        if not provider_calendar.equals(calendar):
            raise ValueError("supplied calendar differs from provider calendar")
        provider_calendar_sha = sha256_file(calendar_path)
    files = {field: root / "features" / symbol.lower() / (field + ".day.bin") for field in QLIB_FIELDS}
    before = {}
    for field, path in files.items():
        if not path.is_file():
            raise ValueError("missing required Qlib source field: " + field)
        before[field] = sha256_file(path)
    source = read_qlib_daily(root, symbol, calendar).set_index("trade_date").reindex(dates)
    if any(sha256_file(files[field]) != before[field] for field in QLIB_FIELDS):
        raise ValueError("Qlib source changed during read")
    batch = pd.Series(dates.tz_localize(TIMEZONE) + pd.Timedelta(hours=16), index=dates)
    factor = source.factor.where(np.isfinite(source.factor) & source.factor.gt(0))
    bars = pd.DataFrame(index=dates)
    bars["symbol"] = symbol
    for field in ("open", "high", "low", "close"):
        price = source[field] / factor
        bars["raw_" + field] = price.where(np.isfinite(price) & price.gt(0)).round(2)
    volume = source.volume * factor * 100
    bars["volume"] = volume.where(np.isfinite(volume) & volume.ge(0)).round()
    amount = source.amount * 1000
    bars["amount"] = amount.where(np.isfinite(amount) & amount.ge(0))
    bars["provider_factor"] = factor
    bars["adjusted_close_proxy"] = source.close.where(np.isfinite(source.close) & source.close.gt(0))
    present = source.loc[:, QLIB_FIELDS].notna().any(axis=1)
    bars["available_at"] = batch.where(present)
    bars["quote_status"] = np.where(~present, "missing_provider_values",
        np.where(bars[["raw_open", "raw_high", "raw_low", "raw_close", "volume", "amount"]].notna().all(axis=1),
                 "ok", "partial_or_invalid_input"))
    context = pd.DataFrame(index=dates)
    context["symbol"] = symbol
    tables, audits = {}, {}
    for dataset in DATA_COLUMNS:
        table, audit = _read(store, dataset, symbol)
        tables[dataset], audits[dataset] = table, audit
    value = tables["daily_valuation"].set_index("trade_date")
    reported = tables["daily_turnover"].set_index("trade_date")
    for field, original in (("total_market_cap", "market_cap"), ("circulating_market_cap", "circulating_market_cap"),
                            ("total_shares", "total_shares"), ("circulating_shares", "circulating_shares")):
        primary = _numeric(value, original, dates, positive=True)
        fallback = (_numeric(reported, original, dates, positive=True)
                    if field in {"circulating_market_cap", "circulating_shares"} else pd.Series(np.nan, index=dates))
        context[field] = primary.fillna(fallback)
        context[field + "_source"] = np.where(primary.notna(), "daily_valuation",
            np.where(fallback.notna(), "daily_turnover_exact_date", "missing"))
    direct = _numeric(reported, "turn", dates) / 100
    fallback = bars.volume / context.circulating_shares
    fallback = fallback.where(np.isfinite(fallback) & fallback.ge(0))
    context["turnover"] = direct.fillna(fallback)
    context["turnover_source"] = np.where(direct.notna(), "daily_turnover_percent",
        np.where(fallback.notna(), "raw_volume_over_exact_circulating_shares", "missing"))
    context["turnover_available_at"] = batch.where(context.turnover.notna())
    state = tables["daily_market_state"].set_index("trade_date").reindex(dates)
    context["reported_paused"] = _boolean(state.paused)
    context["is_st"] = _boolean(state.is_st)
    for field in ("high_limit", "low_limit", "no_price_limit", "status_source", "status_quality",
                  "st_source", "st_quality", "limit_source", "limit_quality"):
        context[field] = state[field]
    context["industry_code"] = pd.Series(pd.NA, index=dates, dtype=object)
    context["industry_source"] = pd.Series(pd.NA, index=dates, dtype=object)
    context["industry_quality"] = pd.Series(pd.NA, index=dates, dtype=object)
    industry = tables["industry_membership"]
    industry = industry[industry.classification.eq("sw_l1")].copy()
    assigned = pd.Series(False, index=dates)
    for row in industry.itertuples(index=False):
        first, last = _day(row.start_date, "industry start_date"), _day(row.end_date, "industry end_date")
        if first > last:
            raise ValueError("invalid historical industry interval")
        mask = (dates >= first) & (dates <= last)
        if assigned.loc[mask].any():
            raise ValueError("overlapping historical SW1 industry intervals")
        context.loc[mask, ["industry_code", "industry_source", "industry_quality"]] = [
            row.industry_code, row.source, row.quality_grade]
        assigned.loc[mask] = True
    context["listing_age_sessions"] = np.nan
    master = tables["security_master"]
    if len(master) and pd.notna(master.listing_date.iloc[0]):
        listing = _day(master.listing_date.iloc[0], "listing_date")
        elapsed = calendar.get_indexer(dates) - calendar.searchsorted(listing, side="left")
        context["listing_age_sessions"] = pd.Series(elapsed, index=dates).where(dates >= listing)
    audit = dict(symbol=symbol, start=start.date().isoformat(), end=end.date().isoformat(), rows=len(dates),
        units=dict(raw_prices="CNY,0.01 precision", volume="original shares, nearest integer", amount="CNY",
                   turnover="fraction, not percentage points"),
        caller_identity_required=True, identity_scope="caller must establish ordinary A-share/CNY and cohort; stock alone is insufficient",
        timing_assumption="16:00 Asia/Shanghai dated close-observable batch, grade B; not independent historical vintage certification",
        state_timing="reported_end_of_day_not_open_known", computed_total_return_index=False,
        calendar=dict(provider_file_sha256=provider_calendar_sha,
            supplied_dates_sha256=hashlib.sha256("\n".join(calendar.strftime("%Y-%m-%d")).encode()).hexdigest()),
        qlib=dict(verification="direct binary fingerprints and unchanged-during-read check; not second-vendor quote certification",
                  fields_sha256=before), datasets=audits,
        coverage=dict(quote_status_counts=bars.quote_status.value_counts().to_dict(),
                      turnover_source_counts=context.turnover_source.value_counts().to_dict(),
                      industry_rows=int(context.industry_code.notna().sum())))
    return SymbolMarketInputs(bars.rename_axis("trade_date").reset_index(),
                              context.rename_axis("observation_date").reset_index(), audit)
