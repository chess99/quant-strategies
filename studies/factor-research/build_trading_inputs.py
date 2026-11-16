"""S5外层股票输入接线：原生报价/权益与冻结风险来源分离，不运行账户或模型。"""

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quant_research.data.store import ResearchDataStore, sha256_file
from quant_research.factors.market import read_symbol_market
from quant_research.factors.total_return import build_total_return
from quant_research.paths import data_path


HERE = Path(__file__).resolve().parent
START, END = "2023-01-01", "2026-10-23"
RISK_SOURCE_FILES = ("src/quant_research/factors/market.py", "src/quant_research/factors/total_return.py")
REVIEW_FILES = {
    "original": "studies/personal-active-quant/inputs/h1-original-action-review.json",
    "lifecycle": "studies/personal-active-quant/inputs/h1-lifecycle-review.json",
    "dividend": "studies/personal-active-quant/inputs/h1-dividend-review.json",
    "canonical": "studies/factor-research/inputs/amihud-action-audit.json",
    "execution": "studies/factor-research/inputs/amihud-execution-action-review.json",
    "initial_execution": "studies/factor-research/inputs/initial16-execution-action-review.json",
    "reorganization": "studies/factor-research/inputs/gross-reorganization-review.json",
}
BAR_COLUMNS = ("symbol", "trade_date", "open", "close", "volume", "paused", "buy_blocked",
    "sell_blocked", "is_st", "high_limit", "low_limit", "no_price_limit", "state_known")
BAR_SCHEMA = pa.schema([(name, pa.string() if name == "symbol" else pa.timestamp("ns")
    if name == "trade_date" else pa.float64() if name in {"open", "close", "volume", "high_limit", "low_limit"}
    else pa.bool_()) for name in BAR_COLUMNS])


def _load(name, path):
    spec = importlib.util.spec_from_file_location("trading_inputs_" + name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = result
    spec.loader.exec_module(result)
    return result


@lru_cache(maxsize=1)
def modules():
    return dict(market=_load("market", ROOT / "studies/personal-active-quant/h1_market.py"),
        vendor=_load("vendor", ROOT / "studies/personal-active-quant/h1_tushare.py"),
        independent=_load("independent", ROOT / "studies/personal-active-quant/h1_sina_actions.py"),
        cases=_load("cases", ROOT / "studies/amihud-liquidity-premium/run_strict_cases.py"),
        gross=_load("gross", HERE / "build_gross_inputs.py"))


def _write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(modules()["gross"]._plain(value), ensure_ascii=False,
        indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _symbol(value):
    value = str(value).strip().upper()
    return value[7:]+value[:6] if value[6:7] == "." else value


def _true(value):
    return isinstance(value, (bool, np.bool_)) and bool(value)


def _known_industry(value):
    return isinstance(value, str) and value.strip().upper() not in {"", "UNKNOWN", "NONE", "NAN", "<NA>", "UNAVAILABLE"}


def observation_context(context, *, start=START, end=END):
    """观察资格只取已验initial分区；不使用当前市场重建或填补旧资格。"""
    frame = pd.DataFrame(context).copy()
    required = {"symbol", "forecast_date", "cohort_eligible", "common16_feature_eligible", "industry", "is_st", "st_quality"}
    if required.difference(frame):
        raise ValueError("accepted initial context lacks required observation fields")
    frame["forecast_date"] = pd.to_datetime(frame.forecast_date)
    frame = frame.loc[frame.forecast_date.between(start, end)].copy()
    if frame.duplicated(["symbol", "forecast_date"]).any():
        raise ValueError("duplicate accepted context identity")
    normal = frame.is_st.map(lambda value: isinstance(value, (bool, np.bool_)) and not bool(value))
    frame["buy_allowed"] = (frame.cohort_eligible.map(_true) & frame.common16_feature_eligible.map(_true)
        & frame.industry.map(_known_industry) & normal & frame.st_quality.isin(["A", "B"]))
    return frame.reset_index(drop=True)


def validate_risk_binding(summary, acceptance, *, summary_sha256, gross_sha256,
                          calendar_sha256, risk_source_sha256):
    if (acceptance.get("passed") is not True or acceptance.get("summary_sha256") != summary_sha256
            or acceptance.get("run_signature") != summary.get("run_signature")):
        raise ValueError("initial source is not bound to passed independent acceptance")
    versions = summary["versions"]
    if versions["gross_summary_sha256"] != gross_sha256 or versions["calendar_sha256"] != calendar_sha256:
        raise ValueError("frozen gross action/calendar risk basis changed")
    if any(versions["source_sha256"].get(name) != risk_source_sha256[name] for name in RISK_SOURCE_FILES):
        raise ValueError("accepted causal price/TRI code changed; cannot silently rebuild risk")


def materialize_symbol(symbol, market, context, calendar, *, native_actions, gross_events,
                       security, instrument_scope, bar_start, risk_start, start=START, end=END,
                       pause_events=()):
    """逐证券薄适配；新native条款从不传入冻结TRI。"""
    adapter = modules()["market"]
    calendar = pd.DatetimeIndex(calendar)
    raw = market.bars.set_index("trade_date").copy()
    prices = raw.rename(columns=dict(raw_open="open", raw_high="high", raw_low="low",
        raw_close="close", amount="money", provider_factor="factor"))[
        ["symbol", "open", "high", "low", "close", "volume", "money", "factor"]].drop(columns="symbol")
    states = market.context.rename(columns={"observation_date": "trade_date", "reported_paused": "paused"})
    states = states.reindex(columns=adapter.STATE_COLUMNS)
    actions = adapter._action_fields(pd.DataFrame(native_actions).reindex(columns=adapter.ACTION_COLUMNS))
    empty = pd.DataFrame()
    native = adapter._symbol_bars(symbol, security, prices, states, empty, empty,
        pd.DataFrame(columns=["start_date", "end_date", "industry_code"]),
        pd.DataFrame(columns=["start_date", "end_date"]), actions, calendar, pd.Timestamp(bar_start), pd.Timestamp(end))
    for event in pause_events:
        if event["symbol"] == symbol:
            lower, published = pd.Timestamp(event["start_date"]), pd.Timestamp(event["source_publication_date"])
            if pd.isna(published) or published > lower or not event.get("source_ref"):
                raise ValueError("lifecycle pause needs its actual pre-event source")
            mask = native.trade_date.between(event["start_date"], event["end_date"])
            native.loc[mask, ["paused", "buy_blocked", "sell_blocked"]] = True
    native["state_known"] = native.buy_blocked.notna() & native.sell_blocked.notna()
    native = native.loc[:, BAR_COLUMNS].copy()
    state_audit = dict(rows_before_placeholder_prune=len(native),
        known_rows_before_placeholder_prune=int(native.state_known.sum()),
        unknown_buy_rows=int(native.buy_blocked.isna().sum()), unknown_sell_rows=int(native.sell_blocked.isna().sum()))
    absent = native[["open", "close", "volume"]].isna().all(axis=1)
    state_audit["all_nan_quote_placeholders_removed"] = int(absent.sum())
    # 仅执行报价去掉无实际行情占位；已报价但量未知、真实量0及风险全日历均保留。
    native = native.loc[~absent].reset_index(drop=True)
    first = max(0, calendar.get_loc(pd.Timestamp(risk_start))-1)
    risk_calendar = calendar[first:calendar.searchsorted(pd.Timestamp(end), side="right")]
    if instrument_scope == "ordinary_a_share":
        quote = market.bars.loc[market.bars.trade_date.between(risk_start, end),
            ["symbol", "trade_date", "raw_close", "available_at"]]
        tri = build_total_return(quote, risk_calendar, actions=gross_events["actions"],
            unresolved=gross_events["unresolved"], lifecycle=gross_events["lifecycle"])
        risk, risk_audit = tri.frame.copy(), tri.source_audit
    else:
        risk = pd.DataFrame(dict(symbol=symbol, trade_date=risk_calendar, total_return_close=np.nan,
            segment_id=pd.array([pd.NA]*len(risk_calendar), dtype="Int64"), status="unsupported_instrument_units",
            reason_codes=[("unsupported_instrument_units",)]*len(risk_calendar),
            available_at=pd.Series(pd.NaT, index=range(len(risk_calendar)), dtype="datetime64[ns, Asia/Shanghai]")))
        risk_audit = dict(status="unsupported_instrument_units", computed_total_return_index=False)
    risk["daily_return"] = risk.total_return_close.pct_change(fill_method=None)
    risk = risk.loc[risk.trade_date.between(bar_start, end)].reset_index(drop=True)
    return dict(bars=native, risk=risk, context=observation_context(context, start=start, end=end),
        audit=dict(symbol=symbol, market=market.source_audit, risk=risk_audit,
            native_quote_rows=len(native), native_known_rows=int(native.state_known.sum()),
            native_state_audit=state_audit, legacy_screen_inherited=False, execution_actions_used_for_risk=False))


def project_native_actions(reconciliation, symbols, calendar, *, start, end, original_review,
                           canonical_review, known_dates=None, complex_keys=None, execution_reviews=()):
    """沿用既有审查投影；唯一登记日期修复不会消除经济未知或人工标记。"""
    helpers = modules()
    cases, adapter = helpers["cases"], helpers["market"]
    if known_dates is None or complex_keys is None:
        known, complex_known = cases.registration_constraints()
        known_dates = known if known_dates is None else known_dates
        complex_keys = complex_known if complex_keys is None else complex_keys
    original = adapter.apply_original_action_evidence(reconciliation, original_review,
        symbols=symbols, start=start, end=end)
    events=list(canonical_review['events']);keys={row['event_key'] for row in events}
    for review in execution_reviews:
        if review.get('changes_strategy_rules') is not False or not isinstance(review.get('entries'),list):
            raise ValueError('invalid supplemental execution review')
        for entry in review['entries']:
            key=entry['event_key'];ex=key.split('@')[1]
            if key in keys or cases.ACTION_AUDIT.term_problems(entry['terms'],ex) or not entry['document'].get('url'):
                raise ValueError('duplicate or incomplete supplemental execution review: '+key)
            events.append(dict(event_key=key,reviewed_terms=entry['terms'],
                economic_term_status='sufficient-for-this-known-key',original_document_ids=[entry['document']['url']]))
            keys.add(key)
    selected = set(symbols)
    canonical = dict(canonical_review, events=[row for row in events
        if row["event_key"].split("@")[0] in selected and
        pd.Timestamp(start) <= pd.Timestamp(row["event_key"].split("@")[1]) <= pd.Timestamp(end)])
    actions, unresolved = cases.canonical_projection(original["actions"], original["unresolved_candidates"], canonical)
    actions, unresolved, registration = cases.restore_registration_dates(actions, unresolved, calendar,
        comparisons=original.get("comparisons", []), known_dates=known_dates, complex_keys=complex_keys)
    actions = actions.loc[actions.symbol.isin(symbols) & actions.ex_date.between(start, end)].reset_index(drop=True)
    return dict(actions=actions, unresolved=unresolved, registration=registration,
                original_resolution=original.get("original_resolution", []))


def _read_json(path):
    return json.loads(Path(path).read_text())


def _artifact(directory, item):
    relative = Path(item["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("unsafe initial artifact path")
    path = Path(directory)/relative
    if not path.is_file() or sha256_file(path) != item["sha256"]:
        raise ValueError("accepted initial artifact changed")
    return path


def _dataset(store, name):
    manifest = store.read_manifest(name)
    frames = []
    for item in manifest["data_files"]:
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe source dataset path")
        path = store.root/relative
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise ValueError("declared execution dataset changed")
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True)


def _native_sources(store, master, requested, calendar, *, bar_start, cache):
    helpers = modules()
    adapter, vendor, cases = helpers["market"], helpers["vendor"], helpers["cases"]
    reviews = {name: _read_json(ROOT/path) for name, path in REVIEW_FILES.items()}
    selected_master = master.loc[master.symbol.isin(requested)].copy()
    if set(requested).difference(selected_master.symbol):
        raise ValueError("requested source security lacks current execution lifecycle metadata")
    lifecycle = adapter._lifecycle_events(selected_master, pd.Timestamp(START), pd.Timestamp(END))
    life = adapter.apply_lifecycle_review(lifecycle, reviews["lifecycle"], symbols=requested, start=START, end=END)
    lifecycle = life["lifecycle_events"]
    documented = lifecycle.loc[lifecycle.resolution_status.eq("documented-share-exchange")].copy()
    successors = sorted(set(documented.new_symbol.dropna()).difference(requested))
    if any(symbol.startswith("SH689") for symbol in successors):
        raise ValueError("documented execution-only successor is outside ordinary A-share units")
    execution_symbols = sorted(set(requested)|set(successors))
    independent = helpers["independent"].load_sina_actions(
        data_path("quant-research/experiments/personal-active-quant/h1-sina-actions"))
    report = vendor.load_dividend_cache(cache, [symbol[2:]+"."+symbol[:2] for symbol in execution_symbols],
        start=pd.Timestamp(bar_start).strftime("%Y%m%d"), end=pd.Timestamp(END).strftime("%Y%m%d"),
        share_multipliers=adapter.local_action_share_multipliers(store.root, symbols=execution_symbols, end=END),
        review=reviews["dividend"], cash_evidence=independent["cash_evidence"])
    raw = _dataset(store, "corporate_actions")
    local = adapter._prepare_actions(raw.loc[raw.symbol.isin(execution_symbols)], None,
        execution_symbols, bar_start, END)
    reconciliation = adapter.reconcile_corporate_actions(local, report, symbols=execution_symbols,
        start=bar_start, end=END, independent_actions=independent["actions"])
    projected = project_native_actions(reconciliation, execution_symbols, calendar, start=bar_start, end=END,
        original_review=reviews["original"], canonical_review=reviews["canonical"],
        execution_reviews=[reviews['execution'],reviews['initial_execution']])
    cache_sources, cache_bindings = [], []
    for row in report["cache_sources"]:
        path = Path(cache)/row["cache_file"]
        fingerprint = sha256_file(path) if path.is_file() else None
        if row.get("sha256") and row["sha256"] != fingerprint:
            raise ValueError("dividend response changed while building native inputs")
        cache_bindings.append((row["cache_file"], fingerprint))
        cache_sources.append(dict({key: row.get(key) for key in
            ("symbol", "sha256", "status", "effective_coverage_status", "fetched_at_utc")},
            response_file_sha256=fingerprint))
    return dict(**projected, lifecycle=lifecycle, documented_exchanges=documented,
        execution_only_symbols=successors, execution_symbols=execution_symbols, pause_events=life["pause_override_events"],
        cache_bindings=cache_bindings,
        audit=dict(vendor_status_counts=report["cache_status_counts"], cache_sources=cache_sources,
            request_history_complete_proven=report["complete_history_proven"],
            accepted_supplements=report.get("accepted_supplement_count", 0),
            independent_scope=independent.get("scope_summary", {}),
            original_resolution_count=len(projected["original_resolution"]),
            registration_date_only_count=len(projected["registration"]),
            market_or_tax_completeness_certified=False))


def _file_manifest(path, *, rows):
    return dict(path=Path(path).name, sha256=sha256_file(path), rows=rows)


def materialize(output, initial_panel, gross_dir, ts_cache, *, store=None, qlib_root=None, symbols=None):
    """只构建外层输入；完整权益/生命周期及成交路径仍由调用方逐账户验收。"""
    output, initial_panel, gross_dir = Path(output), Path(initial_panel), Path(gross_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    progress = dict(status="loading-source-bindings", computed_models=False,
        computed_account_returns=False, computed_ic=False, symbols_done=0)
    _write(output/"summary.json", progress)
    _write(output/"progress.json", progress)
    store = store if store is not None else ResearchDataStore()
    qlib_root = Path(qlib_root) if qlib_root is not None else data_path("qlib/cn_data")
    summary_path, acceptance_path = initial_panel/"summary.json", initial_panel/"acceptance.json"
    initial, accepted = _read_json(summary_path), _read_json(acceptance_path)
    calendar_file = qlib_root/"calendars/day.txt"
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar_file.read_text().splitlines()))
    if calendar.empty or calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError("invalid execution calendar")
    calendar_hash = sha256_file(calendar_file)
    initial_hash, acceptance_hash = sha256_file(summary_path), sha256_file(acceptance_path)
    gross_hash = sha256_file(gross_dir/"summary.json")
    risk_code = {name: sha256_file(ROOT/name) for name in RISK_SOURCE_FILES}
    validate_risk_binding(initial, accepted, summary_sha256=initial_hash,
        gross_sha256=gross_hash, calendar_sha256=calendar_hash, risk_source_sha256=risk_code)
    if accepted.get("verifier_sha256") != sha256_file(HERE/"verify_initial_panel.py"):
        raise ValueError("initial independent acceptance verifier version changed")
    registered_file = ROOT/"studies/personal-active-quant/inputs/h1-review.json"
    registered = sorted(_symbol(value) for value in _read_json(registered_file)["symbols"])
    if len(registered) != 1403 or initial["versions"]["symbols_sha256"] != sha256_file(registered_file):
        raise ValueError("frozen1403 source registry changed")
    requested = registered if symbols is None else sorted(_symbol(value) for value in symbols)
    if not requested or len(set(requested)) != len(requested) or set(requested).difference(registered):
        raise ValueError("explicit trading subset lies outside frozen source registry")
    partitions = {row["symbol"]: row for row in initial["partitions"]}
    if set(requested).difference(partitions):
        raise ValueError("accepted initial inputs lack requested securities")
    first = calendar.searchsorted(pd.Timestamp(START))
    if first < 63 or pd.Timestamp(END) > calendar[-1]:
        raise ValueError("execution calendar cannot supply63-session warmup and declared end")
    bar_start = calendar[first-63]
    risk_start = pd.Timestamp(initial["observation_grid"]["needed_warmup_start"])
    if risk_start > bar_start:
        raise ValueError("accepted risk prefix cannot cover execution warmup")
    gross_summary = _read_json(gross_dir/"summary.json")
    if (pd.Timestamp(gross_summary["period"]["start"]) > risk_start
            or pd.Timestamp(gross_summary["period"]["end"]) < pd.Timestamp(END)):
        raise ValueError("frozen gross risk action period is insufficient")
    gross = {name: defaultdict(list) for name in ("actions", "unresolved", "lifecycle")}
    for name, fingerprint in gross_summary["artifacts_sha256"].items():
        path = gross_dir/(name+".json")
        if sha256_file(path) != fingerprint:
            raise ValueError("accepted frozen gross risk artifact changed")
        if name in gross:
            for row in _read_json(path):
                gross[name][row["symbol"]].append(row)
    source_files = ["studies/factor-research/build_trading_inputs.py", *RISK_SOURCE_FILES,
        "studies/personal-active-quant/h1_market.py", "studies/personal-active-quant/h1_tushare.py",
        "studies/personal-active-quant/h1_sina_actions.py", "studies/amihud-liquidity-premium/run_strict_cases.py",
        "studies/factor-research/audit_amihud_actions.py", "src/quant_research/data/store.py",
        "src/quant_research/data/research_panel.py"]
    source_hashes = {name: sha256_file(ROOT/name) for name in source_files}
    review_hashes = {name: sha256_file(ROOT/path) for name, path in REVIEW_FILES.items()}
    master = _dataset(store, "security_master")
    master = master.loc[master.asset_type.eq("stock")].copy()
    progress.update(status="loading-native-entitlement-inputs", symbols_requested=len(requested))
    _write(output/"progress.json", progress)
    native = _native_sources(store, master, requested, calendar, bar_start=bar_start, cache=ts_cache)
    manifests = {name: sha256_file(store.manifest_path(name)) for name in
        ("security_master", "corporate_actions", "daily_market_state", "daily_valuation", "daily_turnover", "industry_membership")
        if store.manifest_path(name).is_file()}
    actions_by_symbol = {symbol: group for symbol, group in native["actions"].groupby("symbol", sort=False)}
    contexts, risk_series, audits, risk_audits, gaps = [], {}, [], [], []
    bar_rows = 0
    risk_dates = calendar[(calendar >= bar_start) & (calendar <= END)]
    bar_path = output/"native-bars.parquet"
    temporary = bar_path.with_suffix(".parquet.tmp")
    with pq.ParquetWriter(temporary, BAR_SCHEMA, compression="zstd") as writer:
        for number, symbol in enumerate(native["execution_symbols"], 1):
            model_source = symbol in partitions and symbol in requested
            progress.update(status="materializing", symbol=symbol, symbols_done=number-1,
                            execution_symbols=len(native["execution_symbols"]), elapsed_seconds=time.monotonic()-started)
            _write(output/"progress.json", progress)
            try:
                market = read_symbol_market(symbol, store=store, qlib_root=qlib_root, calendar=calendar,
                    start=risk_start if model_source else bar_start, end=pd.Timestamp(END))
                securities = master.loc[master.symbol.eq(symbol)]
                if len(securities) != 1:
                    raise ValueError("ambiguous execution security lifecycle metadata")
                if model_source:
                    items = partitions[symbol]["artifacts"]
                    prior = _read_json(_artifact(initial_panel, items["source_audit"]))
                    if prior["market"]["qlib"]["fields_sha256"] != market.source_audit["qlib"]["fields_sha256"]:
                        raise ValueError("accepted initial raw price/volume fingerprint changed")
                    original_context = pd.read_parquet(_artifact(initial_panel, items["context"]))
                    if not original_context.symbol.eq(symbol).all() or len(original_context) != items["context"]["rows"]:
                        raise ValueError("accepted context security/grid changed")
                    scope = prior["instrument_scope"]
                else:
                    original_context = pd.DataFrame(columns=["symbol", "forecast_date", "cohort_eligible",
                        "common16_feature_eligible", "industry", "is_st", "st_quality"])
                    scope = "execution-only-successor"
                data = materialize_symbol(symbol, market, original_context, calendar,
                    native_actions=actions_by_symbol.get(symbol, native["actions"].iloc[:0]),
                    gross_events={name: groups[symbol] for name, groups in gross.items()} if model_source else
                        dict(actions=[], unresolved=[], lifecycle=[]), security=securities.iloc[0],
                    instrument_scope=scope, bar_start=bar_start, risk_start=risk_start if model_source else bar_start,
                    start=START, end=END, pause_events=native["pause_events"])
            except (OSError, ValueError, KeyError) as error:
                if model_source:
                    raise
                gaps.append(dict(symbol=symbol, scope="execution-only-successor", reason=type(error).__name__,
                    required="documented successor raw quote/state/lifecycle input; do not remove old exchange event"))
                continue
            table = pa.Table.from_pandas(data["bars"], schema=BAR_SCHEMA, preserve_index=False)
            writer.write_table(table)
            bar_rows += len(data["bars"])
            data["audit"]["scope"] = "model-source" if model_source else "execution-only-successor"
            audits.append(data["audit"])
            if model_source:
                contexts.append(data["context"])
                risk_series[symbol] = data["risk"].set_index("trade_date").daily_return.reindex(risk_dates)
                risk_audits.append(dict(symbol=symbol, source=data["audit"]["risk"],
                    native_entitlements_used=False, frozen_gross_summary_sha256=gross_hash))
            progress.update(symbols_done=number, elapsed_seconds=time.monotonic()-started)
            _write(output/"progress.json", progress)
            print(json.dumps(dict(symbol=symbol, symbols_done=number, execution_symbols=len(native["execution_symbols"]))), flush=True)
    temporary.replace(bar_path)
    if set(risk_series) != set(requested):
        raise ValueError("risk source security grid is incomplete")
    risks = pd.DataFrame(risk_series, index=risk_dates).reindex(columns=requested).rename_axis("trade_date")
    risks.to_parquet(output/"risk-returns.parquet")
    context = pd.concat(contexts, ignore_index=True)
    context.to_parquet(output/"context.parquet", index=False)
    payloads = dict(actions=native["actions"].to_dict("records"), unresolved_actions=native["unresolved"],
        lifecycle=native["lifecycle"].to_dict("records"), documented_exchanges=native["documented_exchanges"].to_dict("records"),
        source_audits=audits, risk_audits=risk_audits, execution_input_gaps=gaps)
    artifacts = dict(native_bars=_file_manifest(bar_path, rows=bar_rows),
        risk_returns=_file_manifest(output/"risk-returns.parquet", rows=len(risks)),
        context=_file_manifest(output/"context.parquet", rows=len(context)))
    for name, payload in payloads.items():
        path = output/(name.replace("_", "-")+".json")
        _write(path, payload)
        artifacts[name] = _file_manifest(path, rows=len(payload))
    if (sha256_file(summary_path) != initial_hash or sha256_file(acceptance_path) != acceptance_hash
            or sha256_file(gross_dir/"summary.json") != gross_hash):
        raise ValueError("accepted source bindings changed during trading input materialization")
    if any(sha256_file(ROOT/name) != value for name, value in source_hashes.items()):
        raise ValueError("trading input source code changed during materialization")
    if any(sha256_file(ROOT/REVIEW_FILES[name]) != value for name, value in review_hashes.items()):
        raise ValueError("execution entitlement review changed during materialization")
    if any(sha256_file(store.manifest_path(name)) != value for name, value in manifests.items()):
        raise ValueError("execution source dataset manifest changed during materialization")
    for name, fingerprint in native.get("cache_bindings", []):
        path = Path(ts_cache)/name
        current = sha256_file(path) if path.is_file() else None
        if current != fingerprint:
            raise ValueError("dividend cache source changed during materialization")
    versions = dict(source_sha256=source_hashes, review_sha256=review_hashes, dataset_manifest_sha256=manifests,
        initial_summary_sha256=initial_hash, initial_acceptance_sha256=acceptance_hash,
        gross_summary_sha256=gross_hash, calendar_sha256=calendar_hash,
        initial_run_signature=initial["run_signature"], risk_source_sha256=risk_code,
        artifact_sha256={name: item["sha256"] for name, item in artifacts.items()})
    summary = dict(status="complete-trading-inputs-pending-actual-held-path-acceptance",
        period=dict(start=START, end=END), start=START, end=END, bar_warmup_start=bar_start,
        bar_warmup_sessions=63, frozen_risk_prefix_start=risk_start,
        requested_scope="registered1403-source" if symbols is None else "explicit-source-subset",
        model_symbols=requested, execution_symbols=native["execution_symbols"],
        execution_only_symbols=native["execution_only_symbols"], artifacts=artifacts, versions=versions,
        model_input_signature=initial["run_signature"],
        risk_index=dict(complete_provider_trading_calendar=True, provider_calendar_sha256=calendar_hash,
            start=risk_dates[0], end=risk_dates[-1], rows=len(risk_dates), nan_quote_gaps_preserved=True,
            scope="only-frozen-model-source-symbols"),
        initial_summary_sha256=initial_hash, initial_acceptance_sha256=acceptance_hash, gross_summary_sha256=gross_hash,
        native_entitlement_audit=native["audit"], registration_date_qualification=native["registration"],
        observation_rows=len(context), observation_buy_allowed=int(context.buy_allowed.sum()),
        native_bar_rows=bar_rows, risk_rows=len(risks), execution_input_gaps=gaps,
        computed_models=False, computed_account_returns=False, computed_ic=False,
        source=dict(kind="local-reference", files=source_files),
        limitations=["Native actions are execution inputs; all unresolved candidates and lifecycle rows require actual-held-path acceptance before publishing account wealth.",
            "Frozen gross actions and causal price/TRI code are the accepted initial16 risk basis; later execution-source repairs never rewrite model or risk history.",
            "Observation eligibility is the accepted initial context with explicit known-false A/B ST only; next-open native gates remain separate.",
            "Native states/raw quotes retain grade-B/C retrospective limitations; no existing screen, age,20m or current-survivor filter is inherited.",
            "Documented successor quotes expand execution-only resources, never the alpha universe, risk columns or score coverage."])
    summary["run_signature"] = hashlib.sha256(json.dumps(modules()["gross"]._plain(versions), sort_keys=True).encode()).hexdigest()
    _write(output/"summary.json", summary)
    progress.update(status="complete-inputs-only", elapsed_seconds=time.monotonic()-started)
    _write(output/"progress.json", progress)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=data_path("quant-research/experiments/factor-research/trading-inputs"))
    parser.add_argument("--initial-panel", type=Path, default=data_path("quant-research/experiments/factor-research/initial-panel"))
    parser.add_argument("--gross-dir", type=Path, default=data_path("quant-research/experiments/factor-research/gross-prewarmup"))
    parser.add_argument("--ts-cache", type=Path, default=data_path("quant-research/experiments/personal-active-quant/h1-tushare"))
    parser.add_argument("--symbols", nargs="+")
    args = parser.parse_args()
    result = materialize(args.output, args.initial_panel, args.gross_dir, args.ts_cache, symbols=args.symbols)
    print(json.dumps(dict(status=result["status"], model_symbols=len(result["model_symbols"]),
        execution_symbols=len(result["execution_symbols"]), computed_account_returns=False)))


if __name__ == "__main__":
    main()
