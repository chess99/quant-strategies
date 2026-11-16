"""冻结原信号的严格离线验收；显式场景由预注册控制器交付。

信号仍取旧Market全主板截面；执行逐证券复用H1原价/开盘状态适配与成熟账户。
只有实际持仓路径的行动、生命周期、成交报价及独立账本均通过后才导出净值。
失败只保留原因/具体事件，不归档错误财富曲线，不自动挑选或省略未知公司行动。
"""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import gc
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quant_research.data.store import ResearchDataStore, sha256_file
from quant_research.paths import data_path
from quant_research.result_export import write_local_result_manifest, public_metadata, input_summary


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


LEGACY = _load("amihud_cases_original_market", HERE / "local_backtest.py")
STRICT = _load("amihud_cases_strict_replay", HERE / "strict_replay.py")
MARKET = STRICT.MARKET_AUDIT
TUSHARE = _load("amihud_cases_tushare", ROOT / "studies/personal-active-quant/h1_tushare.py")
ACTION_AUDIT = _load("amihud_cases_action_evidence", ROOT / "studies/factor-research/audit_amihud_actions.py")
DEFAULT_OUTPUT = ROOT / "data/quant-research/experiments/amihud-strict-cases/frozen-primary"
SIGNAL_COLUMNS = ("trade_date", "code", "eligible", "tradable", "cap_lag", "amihud", "turn_cv",
                  "limit_freq", "close", "amount_med20", "industry", "cap_observation_date")
BAR_COLUMNS = ("symbol", "trade_date", "open", "close", "volume", "paused", "buy_blocked",
               "sell_blocked", "is_st", "high_limit", "low_limit", "no_price_limit")
BAR_SCHEMA = pa.schema([(field, pa.string() if field == "symbol" else pa.timestamp("ns")
    if field == "trade_date" else pa.float64() if field in {"open", "close", "volume", "high_limit", "low_limit"}
    else pa.bool_()) for field in BAR_COLUMNS])
PARAMETERS = dict(initial_cash=1_000_000., commission=.0003, min_commission=5., slippage=.0015,
                  max_adv=.01, cash_rate=0., asset_type="stock", cash_dividend_tax=0., stock_bonus_tax=.20)


def _json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(public_metadata(ACTION_AUDIT.clean(payload), repo_root=ROOT),
                      ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if str(path).endswith(".gz"):
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            stream.write(text)
    else:
        Path(path).write_text(text)


class NarrowSignalMarket(LEGACY.Market):
    """继承原cross/status，仅按年载入决策列，不构造全史稠密执行数组。"""

    def __init__(self, store):
        self.store = store
        self.manifest = store.read_manifest("price_liquidity_panel")
        self.files, dates, symbols = {}, set(), set()
        for item in self.manifest["data_files"]:
            path = store.root / item["path"]
            index = pd.read_parquet(path, columns=["trade_date", "symbol"])
            years = pd.DatetimeIndex(index.trade_date.unique()).year.unique()
            if len(years) != 1 or int(years[0]) in self.files:
                raise ValueError("signal panel requires one declared partition per year")
            self.files[int(years[0])] = path
            dates.update(pd.to_datetime(index.trade_date.unique()))
            symbols.update(index.symbol.unique())
        self.calendar = pd.DatetimeIndex(sorted(dates))
        self.symbols = sorted(symbols)
        self.day_index = {day: i for i, day in enumerate(self.calendar)}
        self.loaded_year, self.frame = None, None

    def cross(self, day):
        year = pd.Timestamp(day).year
        if year != self.loaded_year:
            columns = [field for field in SIGNAL_COLUMNS if field in self.manifest["columns"]]
            self.frame = pd.read_parquet(self.files[year], columns=columns).set_index("trade_date")
            self.loaded_year = year
        return super().cross(day)


@dataclass
class CaseInputs:
    market: object
    bars: pd.DataFrame
    calendar: pd.DatetimeIndex
    actions: pd.DataFrame
    unresolved_actions: list
    lifecycle_events: pd.DataFrame
    metadata: dict
    share_credit_events: object = None


def canonical_projection(actions, candidates, audit):
    """只投影明确选用的已验具体键；其他原始候选完整保留。"""
    frame = pd.DataFrame(actions)
    if frame.empty:
        frame = frame.reindex(columns=MARKET.ACTION_COLUMNS)
    frame = MARKET._action_fields(frame)
    accepted, rows = set(), []
    for event in audit["events"]:
        if event.get("economic_term_status") != "sufficient-for-this-known-key":
            continue
        symbol, ex = event["event_key"].split("@")
        terms = event["reviewed_terms"]
        if ACTION_AUDIT.term_problems(terms, ex):
            raise ValueError("canonical terms are incomplete or conflicting: " + event["event_key"])
        matched = frame.symbol.eq(symbol) & frame.ex_date.eq(pd.Timestamp(ex))
        if int(matched.sum()) > 1:
            raise ValueError("canonical key is ambiguous")
        base = frame.loc[matched].iloc[0].to_dict() if matched.any() else {}
        row = dict(base, **terms, symbol=symbol, ex_date=ex, quality_grade="B",
            source_ref="amihud-known-key-reviewed/" + event["event_key"],
            action_requires_manual_review=False, action_audit_status="explicit-canonical-projection",
            action_audit_flags=(), original_resolution_id=event["event_key"])
        rows.append(row); accepted.add(event["event_key"])
        frame = frame.loc[~matched]
    if rows:
        frame = pd.concat([frame, pd.DataFrame(rows)], ignore_index=True)
    output = MARKET._action_fields(frame)
    remaining = [dict(candidate) for candidate in candidates
                 if candidate["symbol"] + "@" + str(candidate.get("ex_date")) not in accepted]
    # reconciler的未解清单还不检查送股税基；补齐全部材料性字段检查，未知不变成零。
    by_key = {c["symbol"] + "@" + str(c.get("ex_date")): c for c in remaining}
    for row in output.to_dict("records"):
        ex = ACTION_AUDIT.day(row["ex_date"])
        problems = ACTION_AUDIT.term_problems(row, ex)
        if problems:
            key = row["symbol"] + "@" + ex
            entry = by_key.setdefault(key, dict(symbol=row["symbol"], ex_date=ex,
                record_date=ACTION_AUDIT.day(row.get("record_date")), reasons=[]))
            entry["reasons"] = sorted(set(entry["reasons"] + problems))
    return output.sort_values(["ex_date", "symbol"]).reset_index(drop=True), list(by_key.values())


def registration_constraints():
    """已有日期作为冲突约束；已知复杂资格不经普通登记日投影放行。"""
    known, complex_keys = {}, set()
    def remember(symbol, ex, record):
        ex, record = ACTION_AUDIT.day(ex), ACTION_AUDIT.day(record)
        if ex and record:
            known.setdefault(symbol + "@" + ex, set()).add(record)
    original = json.loads((ROOT / "studies/personal-active-quant/inputs/h1-original-action-review.json").read_text())
    for event in original["events"]:
        remember(event["symbol"], event["ex_date"], event.get("record_date"))
        if "重整" in json.dumps(event, ensure_ascii=False):
            complex_keys.add(event["symbol"] + "@" + event["ex_date"])
    reorganizations = json.loads((ROOT / "studies/factor-research/inputs/gross-reorganization-review.json").read_text())
    for event in reorganizations["events"] + original.get("third_party_capitalizations", []):
        complex_keys.add(event["symbol"] + "@" + event["vendor_event_date"])
    for event in json.loads((ROOT / "studies/personal-active-quant/inputs/h1-lifecycle-review.json").read_text())["events"]:
        complex_keys.add(event["symbol"] + "@" + event["exchange_date"])
    for event in json.loads((ROOT / "studies/factor-research/inputs/amihud-action-audit.json").read_text())["events"]:
        symbol, ex = event["event_key"].split("@")
        remember(symbol, ex, event["reviewed_terms"].get("record_date"))
    for event in json.loads((ROOT / "studies/factor-research/inputs/amihud-execution-action-review.json").read_text())["entries"]:
        symbol, ex = event["event_key"].split("@")
        remember(symbol, ex, event["terms"].get("record_date"))
    return known, complex_keys


def restore_registration_dates(actions, candidates, calendar, *, comparisons=(), known_dates=None, complex_keys=()):
    """仅恢复唯一有据登记日；不修现金/倍率，不解除任何经济条款或人工审查标记。"""
    frame, remaining, audit = actions.copy(deep=True), deepcopy(candidates), []
    sessions = {day.date().isoformat() for day in pd.DatetimeIndex(calendar)}
    known_dates, complex_keys = known_dates or {}, set(complex_keys)
    comparison_by_key = {c["symbol"] + "@" + str(c.get("ex_date")): c for c in comparisons}
    row_by_key = {symbol + "@" + ACTION_AUDIT.day(ex): i
                  for i, symbol, ex in zip(frame.index, frame.symbol, frame.ex_date)}
    complex_terms = ("conditional", "third-party", "reorganization", "share-exchange", "unassigned", "重整", "条件资格")
    for candidate in remaining:
        ex = ACTION_AUDIT.day(candidate.get("ex_date"))
        if ex is None:
            continue
        key = candidate["symbol"] + "@" + ex
        i = row_by_key.get(key)
        row = frame.loc[i].to_dict() if i is not None else {}
        flags = " ".join(map(str, [candidate.get("reasons", []), candidate.get("classification", ""),
            row.get("action_audit_flags", []), row.get("stock_component_source", "")])).lower()
        if (key in complex_keys or any(term in flags for term in complex_terms)
                or any(term in flags for term in ("date-conflict", "availability-date-conflict", "before-ex-date"))):
            continue
        comparison = comparison_by_key.get(key, {})
        versions = list(candidate.get("vendor_versions") or []) + list(comparison.get("vendor_versions") or [])
        if not versions or any((version.get("raw") or {}).get("div_proc") != "实施" for version in versions):
            continue
        dates = [ACTION_AUDIT.day(version.get("record_date")) for version in versions]
        if None in dates or len(set(dates)) != 1 or dates[0] not in sessions or dates[0] >= ex:
            continue
        record = dates[0]
        existing = {ACTION_AUDIT.day(value) for value in [row.get("record_date"), candidate.get("record_date"),
            comparison.get("record_date"), *known_dates.get(key, ())]}
        if any(value is not None and value != record for value in existing):
            continue
        sources = sorted({version.get("source_ref") for version in versions if version.get("source_ref")})
        if not sources:
            continue
        prior = ACTION_AUDIT.day(candidate.get("record_date"))
        changed = prior is None or i is not None and ACTION_AUDIT.day(row.get("record_date")) is None
        if not changed:
            continue
        if i is not None and ACTION_AUDIT.day(row.get("record_date")) is None:
            frame.at[i, "record_date"] = pd.Timestamp(record)
        evidence = dict(event_key=key, record_date=record, prior_candidate_record_date=prior,
            source_refs=sources, scope="registration-date-only", economic_fields_changed=False)
        candidate["record_date"] = record
        candidate["registration_date_qualification"] = evidence
        audit.append(evidence)
    return frame, remaining, audit


def drop_empty_quote_rows(bars):
    """源无开盘价、收盘价和成交量的占位不算行情；任何报价或真实零量均保留。"""
    empty = bars[["open", "close", "volume"]].isna().all(axis=1)
    result = bars.loc[~empty].reset_index(drop=True).copy()
    result.attrs["empty_quote_placeholders_removed"] = int(empty.sum())
    return result


def _raw_bars(store, symbols, actions, master, qlib_root, start, end, cache):
    """逐证券构造H1原价报价并直接写列式缓存，避免持有3409份中间表。"""
    calendar_file = qlib_root / "calendars/day.txt"
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar_file.read_text().splitlines()))
    first = calendar.searchsorted(pd.Timestamp(start))
    warmup = calendar[max(0, first - 63)]
    signature = dict(schema_version=1, start=str(start), end=str(end),
        symbols_sha256=hashlib.sha256("|".join(symbols).encode()).hexdigest(),
        calendar_sha256=sha256_file(calendar_file),
        state_manifest_sha256=sha256_file(store.manifest_path("daily_market_state")),
        qlib_source_sha256=sha256_file(qlib_root / "source-manifest.json"),
        adapter_sha256=sha256_file(ROOT / "studies/personal-active-quant/h1_market.py"))
    stamp = cache.with_suffix(".json")
    if not (cache.is_file() and stamp.is_file() and json.loads(stamp.read_text()) == signature):
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(".parquet.tmp")
        reader, writer = MARKET._Reader(store.root), None
        empty = pd.DataFrame()
        membership = pd.DataFrame(columns=["start_date", "end_date"])
        industry = pd.DataFrame(columns=["start_date", "end_date", "industry_code"])
        groups = {symbol: group for symbol, group in actions.groupby("symbol", sort=False)}
        try:
            for count, symbol in enumerate(symbols):
                security = master.loc[master.symbol.eq(symbol)].iloc[0]
                prices = MARKET._raw_prices(qlib_root, symbol, calendar, pd.Timestamp(end))
                prices = prices.loc[prices.index >= warmup]
                if prices.empty:
                    continue
                states = reader.read("daily_market_state", MARKET.STATE_COLUMNS, symbol=symbol,
                    filters=[("trade_date", ">=", warmup), ("trade_date", "<=", pd.Timestamp(end))])
                bars = MARKET._symbol_bars(symbol, security, prices, states, empty, empty, industry,
                    membership, groups.get(symbol, actions.iloc[:0]), calendar, warmup, pd.Timestamp(end))
                table = pa.Table.from_pandas(bars[list(BAR_COLUMNS)], schema=BAR_SCHEMA, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                writer.write_table(table)
                if (count + 1) % 300 == 0:
                    print(json.dumps(dict(stage="raw-bars", completed=count + 1, total=len(symbols))), flush=True)
        finally:
            if writer is not None:
                writer.close()
        if writer is None:
            raise ValueError("no raw execution bars")
        temporary.replace(cache)
        stamp.write_text(json.dumps(signature, sort_keys=True))
    bars = pd.read_parquet(cache)
    bars["symbol"] = bars.symbol.astype("category")
    return drop_empty_quote_rows(bars)


def prepare_inputs(store, cache_dir, action_audit, *, qlib_root=None, bars_cache=None,
                   start="2015-01-05", end="2026-10-23"):
    market = NarrowSignalMarket(store)
    review = json.loads(Path(action_audit).read_text())
    if review.get("scope", {}).get("event_keys") != 58 or review.get("minimum_remaining_original_requests"):
        raise ValueError("the selected 58-key action audit is incomplete")
    scope = json.loads((ROOT / "studies/personal-active-quant/inputs/h1-review.json").read_text())["symbols"]
    additions = json.loads(ACTION_AUDIT.READINESS.read_text())["dividend_request_scope"]["minimum_issuers"]
    # 对全池逐一重建公开请求键，只读已存在文件，不扫描私有财务正文或发网络请求。
    # 后续按实际缺口补下的新issuer缓存自然进入同规格重跑，不靠固定1457白名单。
    cache_scope = sorted(set(scope + additions + [symbol[2:] + "." + symbol[:2] for symbol in market.symbols]))
    vendor = TUSHARE.load_dividend_cache(cache_dir, cache_scope,
        start="20140102", end=pd.Timestamp(end).strftime("%Y%m%d"),
        share_multipliers=MARKET.local_action_share_multipliers(store.root, end=end))
    master = store.read_parquet("security_master")
    selected_master = master[master.symbol.isin(market.symbols)].copy()
    if set(market.symbols).difference(selected_master.symbol):
        raise ValueError("signal security missing from lifecycle master")
    lifecycle = MARKET._lifecycle_events(selected_master, pd.Timestamp(start), pd.Timestamp(end))
    lifecycle_review = ROOT / "studies/personal-active-quant/inputs/h1-lifecycle-review.json"
    reviewed_lifecycle = MARKET.apply_lifecycle_review(lifecycle, lifecycle_review,
        symbols=market.symbols, start=start, end=end)
    lifecycle = reviewed_lifecycle["lifecycle_events"]
    execution_symbols = sorted(set(market.symbols) | set(lifecycle.new_symbol.dropna()))
    raw = store.read_parquet("corporate_actions")
    local = MARKET._prepare_actions(raw[raw.symbol.isin(execution_symbols)], None,
        execution_symbols, "2014-01-02", end)
    reconciled = MARKET.reconcile_corporate_actions(local, vendor,
        symbols=execution_symbols, start="2014-01-02", end=end)
    actions, unresolved = canonical_projection(reconciled["actions"], reconciled["unresolved_candidates"], review)
    known_dates, complex_keys = registration_constraints()
    actions, unresolved, registration_audit = restore_registration_dates(actions, unresolved, market.calendar,
        comparisons=reconciled["comparisons"], known_dates=known_dates, complex_keys=complex_keys)
    cached = {source["symbol"] for source in vendor["cache_sources"]}
    for symbol in execution_symbols:
        if symbol[2:] + "." + symbol[:2] not in cached:
            unresolved.append(dict(symbol=symbol, ex_date=None, record_date=None,
                reasons=["vendor-dividend-coverage-unresolved"]))
    bars = _raw_bars(store, execution_symbols, actions, master,
        Path(qlib_root or data_path("qlib/cn_data")), start, end,
        Path(bars_cache or DEFAULT_OUTPUT.parent / "raw-execution-bars.parquet"))
    for pause in reviewed_lifecycle["pause_override_events"]:
        mask = bars.symbol.eq(pause["symbol"]) & bars.trade_date.between(pause["start_date"], pause["end_date"])
        bars.loc[mask, ["paused", "buy_blocked", "sell_blocked"]] = True
    calendar = market.calendar[(market.calendar >= pd.Timestamp(start)) & (market.calendar <= pd.Timestamp(end))]
    metadata = dict(period=[start, end], signal_symbols=len(market.symbols), execution_symbols=len(execution_symbols),
        execution_environment=dict(python=sys.version.split()[0], pandas=pd.__version__, numpy=np.__version__),
        raw_bar_rows=len(bars), raw_bars_memory_bytes=int(bars.memory_usage(index=True, deep=True).sum()),
        empty_quote_placeholders_removed=bars.attrs.get("empty_quote_placeholders_removed", 0),
        signal_panel_rows=market.manifest["row_count"], action_rows=len(actions),
        unresolved_action_candidates=len(unresolved), requested_ts_issuers=len(vendor["requested_symbols"]),
        ts_cache_status_counts=vendor["cache_status_counts"], action_audit_sha256=sha256_file(Path(action_audit)),
        canonical_projected_keys=58, source_input_acceptance="known canonical keys selected; actual path audits still required",
        registration_date_qualification=dict(restored_event_dates=len(registration_audit),
            economic_terms_or_manual_flags_changed=False, complex_event_keys_excluded=len(complex_keys),
            rule="unique implemented vendor date; no existing date conflict; native record-close shares determine rights"),
        source_sha256={path.relative_to(ROOT).as_posix(): sha256_file(path) for path in
            (Path(__file__), HERE / "strict_replay.py", HERE / "local_backtest.py",
             ROOT / "studies/personal-active-quant/account.py", ROOT / "studies/personal-active-quant/h1_market.py",
             ROOT / "studies/personal-active-quant/h1_tushare.py", ROOT / "studies/personal-active-quant/h1_validate.py",
             ROOT / "src/quant_research/share_credits.py",
             STRICT.RESEARCH.source_path("baseline"), STRICT.RESEARCH.source_path("low_touch"))},
        input_manifest_sha256={name: sha256_file(store.manifest_path(name)) for name in
            ("price_liquidity_panel", "corporate_actions", "security_master", "daily_market_state")},
        source_grade="B retrospective; selected specific official corrections")
    return CaseInputs(market, bars, calendar, actions, unresolved, lifecycle, metadata)


def _event_keys(rows):
    return sorted({row["symbol"] + "@" + (ACTION_AUDIT.day(row.get("ex_date"))
        or ACTION_AUDIT.day(row.get("exchange_date")) or ACTION_AUDIT.day(row.get("credit_date"))
        or ACTION_AUDIT.day(row.get("event_date")) or "undated")
        for row in rows})


def execution_provenance(inputs):
    """来源审计不放进会被摘要化的inputs；只保留明确白名单与数据集范围。"""
    metadata = inputs.metadata
    source_hashes = dict(metadata.get("source_sha256", {}))
    source_hashes.update(metadata.get("execution_wrapper_source_sha256", {}))
    keep = ("input_manifest_sha256", "action_audit_sha256", "additional_execution_action_reviews",
        "additional_execution_action_review_sha256", "additional_projection_source", "additional_projection_sha256",
        "canonical_projected_keys", "old_entitlement_scope", "empty_quote_placeholders_removed",
        "source_input_acceptance", "source_grade", "compensation_share_credit", "execution_environment")
    audit = {key: deepcopy(metadata[key]) for key in keep if key in metadata}
    signal = getattr(inputs.market, "manifest", {})
    quotes = dict(provider="raw execution quotes and dated market state", row_count=len(inputs.bars),
        symbol_count=int(inputs.bars.symbol.nunique()), date_range=dict(
            start=str(pd.Timestamp(inputs.bars.trade_date.min()).date()),
            end=str(pd.Timestamp(inputs.bars.trade_date.max()).date())))
    actions = dict(provider="reconciled cash/share actions and explicitly reviewed official terms",
        row_count=len(inputs.actions))
    summaries = [input_summary("price_liquidity_panel", signal or dict(provider="caller-supplied controlled signal cross",
            symbol_count=len(inputs.market.symbols))), input_summary("stock_raw_execution_quotes", quotes),
            input_summary("reviewed_cash_and_share_actions", actions)]
    credits = getattr(inputs, "share_credit_events", None)
    if credits is not None and len(credits):
        summaries.append(input_summary("non_dilutive_compensation_share_credits", dict(
            provider="exact official source plus explicitly registered accounting assumptions", row_count=len(credits))))
    return dict(execution_source_sha256=source_hashes, execution_input_audit=audit, inputs=summaries)


def run_case(inputs, variant, output, *, phase=0, cash_dividend_tax=0., initial_cash=1_000_000.,
             slippage_bps=15, max_adv=.01, execution_delay_sessions=0,
             policy_factory=None, policy_identity=None, extra_source_paths=()):
    if variant not in STRICT.VARIANTS or isinstance(phase, bool) or phase not in STRICT.PHASES:
        raise ValueError("only original versions and registered phases are accepted")
    if isinstance(cash_dividend_tax, bool) or cash_dividend_tax not in (0., .20):
        raise ValueError("cash tax must be the registered zero reference or twenty-percent pressure")
    if (isinstance(initial_cash, bool) or initial_cash not in (200_000., 1_000_000., 2_000_000., 10_000_000.)
            or isinstance(slippage_bps, bool) or slippage_bps not in (15, 30, 50)
            or isinstance(max_adv, bool) or max_adv not in (.005, .01)
            or isinstance(execution_delay_sessions, bool) or not isinstance(execution_delay_sessions, int)
            or execution_delay_sessions not in (0, 1, 2)):
        raise ValueError("unregistered cost, capital, delay or participation")
    parameters = dict(PARAMETERS, cash_dividend_tax=float(cash_dividend_tax), initial_cash=float(initial_cash),
                      slippage=float(slippage_bps) / 10_000., max_adv=float(max_adv))
    identity = dict(variant=variant, phase=phase, execution_delay_sessions=execution_delay_sessions,
                    policy_identity=policy_identity,
                    accounting_input_scenario=inputs.metadata.get("compensation_share_credit", {}).get("accounting_scenario"))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prior_manifest = output / "manifest.json"
    if prior_manifest.exists():
        prior = json.loads(prior_manifest.read_text())
        prior_identity = dict(variant=prior.get("variant"), phase=prior.get("phase"),
            execution_delay_sessions=prior.get("execution_delay_sessions", 0),
            policy_identity=prior.get("policy_identity"), accounting_input_scenario=prior.get("accounting_input_scenario"))
        if prior.get("parameters") != parameters or prior_identity != identity:
            raise ValueError("different experiments require separate output directories")
    # 同规格失败重跑不留下此前财富文件，目录仅为本runner拥有的稳定用例目录。
    for name in ("raw", "manifest.json", "validation.json", "execution-audit.json", "failure.json"):
        old = output / name
        if old.is_dir():
            shutil.rmtree(old)
        elif old.exists():
            old.unlink()
    policy = (policy_factory or STRICT.FrozenAmihudPolicy)(inputs.market, variant=variant, phase=phase,
        initial_cash=initial_cash, slippage_bps=slippage_bps, execution_delay_sessions=execution_delay_sessions)
    prefix = []
    def step(date, view):
        policy(date, view)
        prefix.extend(dict(trade_date=date, symbol=symbol, shares=position["shares"])
                      for symbol, position in view.positions().items())
        if policy.sessions % 250 == 0:
            print(json.dumps(dict(stage="account", variant=variant, sessions=policy.sessions,
                                  date=str(date.date()))), flush=True)
    documented = inputs.lifecycle_events
    if len(documented):
        documented = documented[documented.resolution_status.eq("documented-share-exchange")]
    try:
        credit_options = {}
        credits = getattr(inputs, "share_credit_events", None)
        if inputs.metadata.get("compensation_share_credit", {}).get("required_execution_ledger"):
            if credits is None or len(credits) == 0:
                raise STRICT.ACCOUNT.ShareCreditInputError(dict(symbol="SH600785"),
                    "mandatory-share-credit-input-missing", "required share-credit source was not routed to the account")
        if credits is not None and len(credits):
            credit_options["share_credit_events"] = credits
        account = STRICT.ACCOUNT.run_account(inputs.bars, inputs.calendar, [], actions=inputs.actions,
            lifecycle_events=documented, policy_step=step, policy_symbols=inputs.market.symbols, **parameters, **credit_options)
        if credit_options and not {"share_credit_inputs", "share_credits"}.issubset(account):
            raise STRICT.ACCOUNT.ShareCreditInputError(dict(symbol="SH600785"),
                "mandatory-share-credit-ledger-missing", "account omitted the required independent credit ledger")
    except (STRICT.ACCOUNT.EntitlementInputError, STRICT.ACCOUNT.LifecycleInputError,
            STRICT.ACCOUNT.ShareCreditInputError, STRICT.StrictReplayInputError) as error:
        witness = pd.DataFrame(prefix, columns=["trade_date", "symbol", "shares"])
        native = dict(error.audit)
        cutoff = (ACTION_AUDIT.day(native.get("ex_date")) or ACTION_AUDIT.day(native.get("exchange_date"))
                  or ACTION_AUDIT.day(native.get("credit_date"))
                  or ACTION_AUDIT.day(policy.last_date))
        observed_candidates = [candidate for candidate in inputs.unresolved_actions
            if ACTION_AUDIT.day(candidate.get("ex_date")) is None
            or cutoff is None or ACTION_AUDIT.day(candidate.get("ex_date")) <= cutoff]
        held = MARKET.audit_held_action_conflicts(witness, observed_candidates, inputs.calendar)
        if "symbol" in native:
            events = [native] + held.to_dict("records")
        else:
            events = held.to_dict("records")
        status = dict(status="input-failed", **identity, reason=type(error).__name__,
            parameters=parameters,
            native_input_failure=native, blocking_event_keys=_event_keys(events),
            failure_cutoff_date=cutoff,
            prefix_held_action_conflicts=held.to_dict("records"), inputs=inputs.metadata)
        _json(output / "failure.json", status)
        return status
    held = MARKET.audit_held_action_conflicts(account["holdings"], inputs.unresolved_actions, inputs.calendar)
    lifecycle = MARKET.audit_held_lifecycle_events(account["holdings"], inputs.lifecycle_events, inputs.calendar,
                                                   executed_lifecycle=account["lifecycle"])
    blocked_lifecycle = lifecycle[lifecycle.blocks_confirmation] if len(lifecycle) else lifecycle
    quote = MARKET.audit_executed_quote_validity(account["trades"], inputs.bars)
    if len(held) or len(blocked_lifecycle) or len(quote):
        status = dict(status="input-failed", **identity, reason="actual-held-path-input-unresolved",
            parameters=parameters,
            blocking_event_keys=_event_keys(held.to_dict("records") + blocked_lifecycle.to_dict("records")),
            held_action_conflicts=held.to_dict("records"), lifecycle_conflicts=blocked_lifecycle.to_dict("records"),
            invalid_executed_quotes=quote.to_dict("records"), inputs=inputs.metadata)
        _json(output / "failure.json", status)
        return status
    with tempfile.TemporaryDirectory(prefix="amihud-complete-ledger-") as folder:
        names = ["equity", "trades", "cash", "holdings", "actions", "receivables", "lifecycle"]
        if credit_options:
            names += ["share_credit_inputs", "share_credits"]
        for name in names:
            account[name].to_csv(Path(folder) / (name + ".csv"), index=False)
        validation = STRICT.VALIDATE.validate_account(folder, parameters=parameters, raw_bars=inputs.bars,
            expected_metrics=account["metrics"], require_full=True)
    if not validation["all_passed"]:
        status = dict(status="input-failed", **identity,
            parameters=parameters,
            reason="independent-ledger-validation-failed", blocking_event_keys=[], validation=validation,
            inputs=inputs.metadata)
        _json(output / "failure.json", status)
        return status
    raw = output / "raw"; raw.mkdir()
    for name, frame in account.items():
        if isinstance(frame, pd.DataFrame):
            frame.to_csv(raw / (name + ".csv.gz"), index=False)
    pd.DataFrame(policy.signals).to_csv(raw / "signals.csv.gz", index=False)
    if hasattr(policy, "ranking_diagnostics"):
        pd.DataFrame(policy.ranking_diagnostics).to_csv(raw / "ranking-diagnostics.csv.gz", index=False)
        _json(raw / "ranking-matches.json.gz", policy.ranker.details)
    _json(output / "validation.json", validation)
    _json(output / "execution-audit.json", dict(blocking_action_events=[], lifecycle=lifecycle.to_dict("records"),
        held_symbols=account["holdings"].symbol.nunique(), executed_quote_issues=0))
    status = dict(status="passed-private-account", **identity, parameters=parameters,
        metrics=account["metrics"], inputs=inputs.metadata, published=False)
    exported = dict(status, **execution_provenance(inputs))
    write_local_result_manifest(output, exported, source_paths=[Path(__file__), HERE / "strict_replay.py",
        ROOT / "studies/personal-active-quant/account.py", ROOT / "studies/personal-active-quant/h1_validate.py",
        ROOT / "src/quant_research/share_credits.py", STRICT.RESEARCH.source_path(variant),
        *extra_source_paths], repo_root=ROOT)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--ts-cache", type=Path, default=ACTION_AUDIT.DEFAULT_CACHE)
    parser.add_argument("--action-audit", type=Path, default=ROOT / "studies/factor-research/inputs/amihud-action-audit.json")
    parser.add_argument("--bars-cache", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cash-dividend-tax", type=float, choices=(0., .20), default=0.)
    parser.add_argument("--variants", nargs="+", choices=STRICT.VARIANTS, default=list(STRICT.VARIANTS))
    args = parser.parse_args()
    args.output = args.output or (DEFAULT_OUTPUT if args.cash_dividend_tax == 0. else DEFAULT_OUTPUT / "cash-tax-20")
    LEGACY.forbid_network()
    inputs = prepare_inputs(ResearchDataStore(args.store), args.ts_cache, args.action_audit, bars_cache=args.bars_cache)
    inputs.metadata["cash_dividend_tax_assumption"] = args.cash_dividend_tax
    inputs.metadata["tax_model"] = "fixed reserve; not holding-period FIFO or actual broker debit timing"
    _json(args.output / "input-summary.json", inputs.metadata)
    _json(args.output / "unresolved-actions.json.gz", inputs.unresolved_actions)
    _json(args.output / "lifecycle-inputs.json.gz", inputs.lifecycle_events.to_dict("records"))
    print(json.dumps(dict(stage="inputs-ready", **inputs.metadata)), flush=True)
    missing_issuers, failures = set(), []
    for variant in args.variants:
        status = run_case(inputs, variant, args.output / (variant + "__phase-0"), cash_dividend_tax=args.cash_dividend_tax)
        for row in status.get("prefix_held_action_conflicts", status.get("held_action_conflicts", [])):
            if "vendor-dividend-coverage-unresolved" in row["reasons"]:
                missing_issuers.add(row["symbol"])
        brief = {key: status[key] for key in ("status", "variant", "phase", "reason", "native_input_failure") if key in status}
        brief["blocking_key_count"] = len(status.get("blocking_event_keys", []))
        brief["blocking_event_keys_first_12"] = status.get("blocking_event_keys", [])[:12]
        print(json.dumps(brief, default=str, ensure_ascii=False), flush=True)
        failures.append(brief)
        gc.collect()
    _json(args.output / "needed-dividend-scope.json", dict(
        ts_codes=sorted(symbol[2:] + "." + symbol[:2] for symbol in missing_issuers),
        cases=failures, request="all available dividend history for witnessed missing-cache issuers",
        changes_strategy_universe=False, contains_wealth_results=False))


if __name__ == "__main__":
    main()
