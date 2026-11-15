"""H1 固定目标与匹配对照；只读滞后筛选字段，不读取价格或计算收益。

主/控共同数据池、行业小样本重叠规则来自冻结协议。目标中的空槽保留现金，
延迟诊断只移动成交日。此模块不决定成交、税费、公司行动或账户准入。
"""

from collections import Counter
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import random
import re

import numpy as np
import pandas as pd


_spec = importlib.util.spec_from_file_location("personal_h1_signal_for_portfolio",
                                             Path(__file__).with_name("h1_signal.py"))
_signal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_signal)
SLOT_WEIGHT = .95 / 30
MATCH_FIELDS = ("circulating_market_cap_lag", "amount_med20_lag")
SCHEDULE_COLUMNS = ["scheduled_date", "execution_date", "observation_date",
                    "feature_observation_date", "weights"]


@dataclass
class PortfolioSchedules:
    primary: pd.DataFrame
    controls: dict
    selections: pd.DataFrame
    audit: dict
    event_catalog: pd.DataFrame


def _calendar(values):
    days = pd.DatetimeIndex(pd.to_datetime(list(values))).normalize()
    if days.empty or days.isna().any() or days.has_duplicates or not days.is_monotonic_increasing:
        raise ValueError("calendar must be nonempty, unique and increasing")
    return days


def _local(value):
    value = str(value).upper()
    if re.fullmatch(r"\d{6}\.(?:SH|SZ)", value):
        return value[-2:] + value[:6]
    if re.fullmatch(r"(?:SH|SZ)\d{6}", value):
        return value
    raise ValueError("unsupported H1 stock symbol: " + value)


def _true(value):
    return not pd.isna(value) and isinstance(value, (bool, np.bool_)) and bool(value)


def _positive(value):
    try:
        return not isinstance(value, (bool, np.bool_)) and np.isfinite(float(value)) and float(value) > 0
    except (TypeError, ValueError):
        return False


def _eligibility(row, scheduled, previous, history_checker):
    reasons = []
    if pd.isna(row["observation_date"]) or row["observation_date"] != previous:
        reasons.append("noncausal-market-observation")
    if not _true(row["in_historical_universe"]):
        reasons.append("not-historical-universe")
    if pd.isna(row["industry"]) or str(row["industry"]).strip() == "":
        reasons.append("missing-industry")
    elif str(row["industry"]) in {"480000", "490000"}:
        reasons.append("excluded-industry")
    if not _true(row["screen_eligible"]):
        reasons.append("market-ineligible")
    if not all(_positive(row[name]) for name in MATCH_FIELDS):
        reasons.append("missing-matching-input")
    if not reasons and not _true(history_checker(row["symbol"], cutoff_date=scheduled)):
        reasons.append("financial-history")
    return reasons


def _validate(market, events, signal_calendar, start, end, delay_sessions, max_age, seeds):
    calendar, evaluation = _calendar(signal_calendar), _calendar(market.calendar)
    start = evaluation[0] if start is None else pd.Timestamp(start).normalize()
    end = evaluation[-1] if end is None else pd.Timestamp(end).normalize()
    if pd.isna(start) or pd.isna(end) or start > end or start < evaluation[0] or end > evaluation[-1]:
        raise ValueError("requested period must be inside market evaluation calendar")
    if (type(delay_sessions) is not int or delay_sessions < 0
            or type(max_age) is not int or max_age < 1):
        raise ValueError("delay must be nonnegative and max_age positive integer sessions")
    if seeds is None:
        seeds = range(20261114, 20261134)
    elif type(seeds) is int:
        seeds = range(20261114, 20261114 + seeds)
    seeds = list(seeds)
    if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique integers")
    publication = [pd.Timestamp(e["publication_date"]).normalize() for e in events
                   if e.get("publication_date")]
    if (calendar[0] >= pd.Timestamp("2014-01-01") or calendar[-1] < end
            or (publication and calendar[0] > min(publication))
            or not evaluation.equals(calendar[(calendar >= evaluation[0]) & (calendar <= evaluation[-1])])):
        raise ValueError("signal calendar must cover pre-2014 financial warmup, all events and evaluation")
    keys = [(e.get("symbol"), e.get("report_period")) for e in events]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate first event for symbol/report period")
    required = {"symbol", "trade_date", "observation_date", "industry", "screen_eligible",
                "in_historical_universe"}
    if required.difference(market.bars):
        raise ValueError("market bars missing selection fields: " + str(sorted(required.difference(market.bars))))
    # 精确投影：当前开收盘、未来市值和收益从不进入组合构建器。
    frame = market.bars.reindex(columns=list(required) + list(MATCH_FIELDS)).copy()
    frame["symbol"] = frame.symbol.map(_local)
    for name in ("trade_date", "observation_date"):
        frame[name] = pd.to_datetime(frame[name]).dt.normalize()
    if frame.trade_date.isna().any() or frame.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("missing date or duplicate market bar")
    return calendar, evaluation, start, end, seeds, frame


def _catalog(events, calendar, max_age):
    records = []
    for event_id, event in enumerate(events):
        record = {key: event.get(key) for key in ("report_period", "publication_date", "sue", "eligible", "source")}
        record.update(event_id=event_id, ts_symbol=event.get("symbol"),
                      reasons=list(event.get("reasons", [])), audit_flags=list(event.get("audit_flags", [])))
        try:
            record["symbol"] = _local(event.get("symbol"))
        except ValueError:
            record["symbol"] = event.get("symbol")
        published = pd.Timestamp(record["publication_date"]) if record["publication_date"] else pd.NaT
        record["publication_date"] = published
        first = calendar.searchsorted(published, side="right") if not pd.isna(published) else len(calendar)
        record["first_tradable_date"] = calendar[first] if first < len(calendar) else pd.NaT
        last = first + max_age - 1
        record["last_active_date"] = calendar[last] if last < len(calendar) else pd.NaT
        records.append(record)
    return pd.DataFrame(records, columns=["event_id", "ts_symbol", "symbol", "report_period", "publication_date",
        "sue", "eligible", "source", "reasons", "audit_flags", "first_tradable_date", "last_active_date"])


def build_schedules(market_inputs, events, signal_calendar, history_checker, *, start=None,
                    end=None, delay_sessions=0, max_age=60, seeds=None):
    """生成主目标、全部seed控制目标和候选/逐槽审计；不访问任何外部数据。

    ``signal_calendar`` 必须为从2014年前覆盖全部首发和评价期的完整交易日历。
    ``history_checker(local_symbol, cutoff_date=scheduled_date)`` 只允许严格日前信息。
    控制采用共同数据池的平均百分位秩 L1 距离；seed 仅在完全等距时破同分。
    ``observation_date`` 为原调仓日前一自然日；特征另记前一交易日，延迟不重算。
    ``event_catalog`` 每个输入事件仅存一次，逐期表只保留active候选与全部控制候选/槽；
    未公开、过期、财务不合格事件按期计数。``confirmation_ready`` 仅表示目标输入通过，
    账户/原件准入仍由调用方审计。
    """
    if not callable(history_checker):
        raise ValueError("a point-in-time financial history checker is required")
    events = list(events)
    calendar, evaluation, start, end, seeds, frame = _validate(
        market_inputs, events, signal_calendar, start, end, delay_sessions, max_age, seeds)
    iso = calendar.isocalendar()
    first_weekly = calendar[~pd.MultiIndex.from_arrays([iso.year, iso.week]).duplicated()]
    scheduled_days = evaluation[evaluation.isin(first_weekly) & (evaluation >= start) & (evaluation <= end)]
    primary, controls = [], {seed: [] for seed in seeds}
    selections, periods, missing_rows = [], [], []
    by_day = {day: group for day, group in frame.groupby("trade_date", sort=False)}
    catalog = _catalog(events, calendar, max_age)
    valid_event = catalog.eligible.map(_true) & catalog.sue.map(_positive)
    slim_events = [dict({key: e.get(key) for key in ("symbol", "report_period", "publication_date",
                                                   "sue", "eligible", "source")}, event_id=i)
                   for i, e in enumerate(events)]
    for scheduled in scheduled_days:
        index = calendar.get_loc(scheduled)
        previous, observation = calendar[index - 1], scheduled - pd.Timedelta(days=1)
        execution = calendar[index + delay_sessions] if index + delay_sessions < len(calendar) else pd.NaT
        metadata = dict(scheduled_date=scheduled, execution_date=execution,
                        observation_date=observation, feature_observation_date=previous)
        executable = not pd.isna(execution) and execution <= end and execution in evaluation
        day = by_day.get(scheduled, frame.iloc[:0]).sort_values("symbol").copy()
        pool, row_reasons, daily_reasons, primary_counts = {}, {}, [], Counter()
        market_rows = day.to_dict("records")
        market_industries = {row["symbol"]: row["industry"] for row in market_rows}
        if day.empty:
            daily_reasons.append("missing-market-day")
        for row in market_rows:
            reasons = _eligibility(row, scheduled, previous, history_checker)
            row_reasons[row["symbol"]] = reasons
            if "noncausal-market-observation" in reasons:
                daily_reasons.append("noncausal-market-observation")
            if "missing-matching-input" in reasons:
                missing_rows.append(dict(year=scheduled.year, industry=str(row["industry"]),
                                         symbol=row["symbol"]))
            if not reasons:
                pool[row["symbol"]] = row
            selection_row = {**row, "market_observation_date": row["observation_date"]}
            selection_row.pop("observation_date")
            selections.append(dict(metadata, role="control_candidate", seed=None, **selection_row,
                                   selected=not reasons, reason=reasons[0] if reasons else "eligible",
                                   reasons=reasons))
        ranks = pd.DataFrame(pool.values(), columns=["symbol", *MATCH_FIELDS]).set_index("symbol")
        for name in MATCH_FIELDS:
            # 平均秩为整数或半整数，先算精确距离再除共同N，避免百分位舍入破坏等距。
            ranks[name] = pd.to_numeric(ranks[name], errors="raise").rank(method="average")
        active = _signal.active_signals(slim_events, calendar, scheduled, max_age=max_age)
        chosen, industries, seen = [], {}, set()
        # active_signals 已按分数/symbol/报告期排序；跨报告期最高active SUE优先。
        candidates = active
        for event in candidates:
            event = dict(event)
            raw_symbol, symbol = event.pop("symbol"), None
            try:
                symbol = _local(raw_symbol)
            except ValueError:
                pass
            industry = market_industries.get(symbol)
            if symbol is None:
                reason = "unsupported-market"
            elif symbol not in row_reasons:
                reason = "missing-market-bar"
            elif row_reasons[symbol]:
                reason = row_reasons[symbol][0]
            elif symbol in seen:
                reason = "duplicate-symbol"
            elif industries.get(industry, 0) >= 4:
                reason = "industry-cap"
            elif len(chosen) >= 30:
                reason = "portfolio-full"
            else:
                reason = "selected"
                chosen.append(symbol)
                industries[industry] = industries.get(industry, 0) + 1
            if symbol in pool:
                seen.add(symbol)
            primary_counts[reason] += 1
            selections.append(dict(metadata, role="primary_candidate", seed=None, symbol=symbol or raw_symbol,
                                   industry=industry, **event, selected=reason == "selected", reason=reason,
                                   reasons=[] if reason == "selected" else row_reasons.get(symbol) or [reason]))
        weights = {symbol: SLOT_WEIGHT for symbol in chosen}
        overlap = sorted(industry for industry, count in industries.items()
                         if sum(row["industry"] == industry and symbol not in weights
                                for symbol, row in pool.items()) < count)
        vectors = {symbol: row.to_numpy(dtype=float) for symbol, row in ranks.iterrows()}
        match_options = {symbol: [(s, float(np.abs(vectors[s] - vectors[symbol]).sum()) / len(pool))
                                  for s, row in pool.items() if row["industry"] == pool[symbol]["industry"]
                                  and s not in weights] for symbol in chosen if pool[symbol]["industry"] not in overlap}
        daily_controls = {}
        for seed in seeds:
            generator, selected = random.Random(seed + scheduled.toordinal()), {}
            for slot, symbol in enumerate(chosen):
                industry = pool[symbol]["industry"]
                if industry in overlap:
                    match, distance, status, reason = symbol, 0., "overlap", "no-independent-selection-identification"
                else:
                    distances = {s: distance for s, distance in match_options[symbol] if s not in selected}
                    distance = min(distances.values())
                    tied = sorted(s for s in distances if distances[s] == distance)
                    match, status, reason = generator.choice(tied), "matched", "nearest-rank"
                selected[match] = SLOT_WEIGHT
                selections.append(dict(metadata, role="control_match", seed=seed, slot=slot,
                                       primary_symbol=symbol, symbol=match, industry=industry,
                                       selected=True, status=status, reason=reason, distance=distance))
            daily_controls[seed] = selected
            if executable:
                controls[seed].append(dict(metadata, weights=selected))
        if executable:
            primary.append(dict(metadata, weights=weights))
        not_public = valid_event & (catalog.publication_date.isna() | catalog.publication_date.ge(scheduled))
        signal_counts = {"ineligible-signal": int((~valid_event).sum()),
                         "not-yet-public": int(not_public.sum()), "active": len(active),
                         "signal-expired": int(valid_event.sum() - not_public.sum() - len(active))}
        period_dates = {key: None if pd.isna(value) else value.date().isoformat()
                        for key, value in metadata.items()}
        periods.append(dict(period_dates, executable=executable, primary_count=len(chosen),
            signal_reason_counts=signal_counts, primary_reason_counts=dict(primary_counts),
            market_rows=len(day), eligibility_reason_counts=dict(Counter(r for reasons in row_reasons.values() for r in reasons)),
            matching_eligible_count=len(pool), overlap_industries=overlap,
            missing_matching_symbols=sorted(symbol for symbol, reasons in row_reasons.items()
                                           if "missing-matching-input" in reasons),
            effective_distinct_controls=len({tuple(sorted(w)) for w in daily_controls.values()}),
            confirmation_ready=not daily_reasons, reasons=sorted(set(daily_reasons))))
    missing = pd.DataFrame(missing_rows, columns=["year", "industry", "symbol"])
    coverage = ([] if missing.empty else missing.groupby(["year", "industry"]).agg(
        observations=("symbol", "size"), symbols=("symbol", "nunique")).reset_index().to_dict("records"))
    controls = {seed: pd.DataFrame(rows, columns=SCHEDULE_COLUMNS) for seed, rows in controls.items()}
    signatures = {tuple(tuple(sorted(row["weights"])) for row in frame.to_dict("records"))
                  for frame in controls.values()}
    audit = dict(schema_version=1, confirmation_ready=all(p["confirmation_ready"] for p in periods if p["executable"]),
        period={"start": start.date().isoformat(), "end": end.date().isoformat()},
        max_age_sessions=max_age, delay_sessions=delay_sessions,
        periods=periods, seeds=seeds, effective_distinct_controls=len(signatures),
        matching="average percentile ranks on common eligible pool; L1 distance; seed breaks exact ties only",
        coverage_scope="scheduled stock observations with missing required lag matching inputs; conditional local-history pool",
        missing_matching_by_year_industry=coverage,
        selection_fields=["observation_date", "industry", "screen_eligible", "in_historical_universe", *MATCH_FIELDS])
    return PortfolioSchedules(pd.DataFrame(primary, columns=SCHEDULE_COLUMNS), controls,
                              pd.DataFrame(selections), audit, catalog)
